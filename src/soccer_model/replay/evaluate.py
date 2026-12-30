"""Compare market-only and football policies on a time-split replay sample."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.replay.engine import (
    PROB,
    Replay,
    prepare_matches,
    prepare_quotes,
    signal_rows,
    simulate,
    utc,
)
from soccer_model.replay.quotes import OUTCOMES

FOOTBALL = [f"football_{p}" for p in PROB]


def combine(log_market, disagreement, params):
    outcomes = log_market.shape[1]
    shift = params[0] * log_market + np.r_[params[1:outcomes], 0]
    if len(params) > outcomes:
        shift += params[-1] * disagreement
    return softmax(log_market + shift, axis=1)


def fit_policy(
    market: np.ndarray, model: np.ndarray, actual: np.ndarray, with_football: bool, penalty: float
) -> np.ndarray:
    market = np.log(market)
    disagreement = np.log(model) - market
    result = minimize(
        lambda params: (
            log_loss(combine(market, disagreement, params), actual).mean()
            + penalty * np.dot(params, params)
        ),
        np.zeros(market.shape[1] + int(with_football)),
        method="BFGS",
    )
    if not result.success:
        raise RuntimeError(f"Policy fit failed: {result.message}")
    return result.x


def attach_forecasts(signals: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    required = ["match_id", "recorded_utc", "model", "revision", "fixture_sha256", *PROB]
    forecasts = forecasts[required].copy()
    if forecasts[required].isna().any().any() or len(forecasts["model"].unique()) != 1:
        raise ValueError("Supply complete forecasts for exactly one model version")
    forecasts["match_id"] = forecasts["match_id"].astype(str)
    forecasts["recorded_utc"] = utc(forecasts["recorded_utc"])
    values = forecasts[PROB].to_numpy()
    if not (np.isfinite(values) & (values > 0)).all() or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Invalid football forecast probabilities")
    if forecasts.duplicated(["match_id", "recorded_utc"]).any():
        raise ValueError("Ambiguous simultaneous forecasts")
    return pd.merge_asof(
        signals.sort_values("decision_at"),
        forecasts.rename(columns=dict(zip(PROB, FOOTBALL, strict=True))).sort_values(
            "recorded_utc"
        ),
        left_on="decision_at",
        right_on="recorded_utc",
        by="match_id",
        direction="backward",
    ).reset_index(drop=True)


def block_interval(dates: pd.Series, numerator, denominator, weeks: int = 1) -> list[float] | None:
    """Sample contiguous calendar blocks, preserving shared match outcomes and gaps."""
    if not len(dates):
        return None
    block_dates = dates.dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("W").dt.start_time
    block = (block_dates - block_dates.min()).dt.days // (7 * weeks)
    grouped = pd.DataFrame({"n": numerator, "d": denominator, "block": block.to_numpy()})
    sums = (
        grouped.groupby("block")[["n", "d"]]
        .sum()
        .reindex(range(int(block.max()) + 1), fill_value=0)
    )
    if len(sums) < 4 or sums["d"].gt(0).sum() < 4:
        return None
    idx = np.random.default_rng(42).integers(len(sums), size=(2000, len(sums)))
    aggregate = sums.to_numpy()[idx].sum(axis=1)
    positive = aggregate[:, 1] > 0
    ratios = aggregate[positive, 0] / aggregate[positive, 1]
    return np.quantile(ratios, [0.025, 0.975]).tolist()


def summary(audit: pd.DataFrame, bankroll: float) -> dict:
    result = {"decisions": len(audit), "statuses": audit["status"].value_counts().to_dict()}
    fills = audit.loc[audit["status"].isin(["paper_depth", "paper_indicative"])]
    if fills.empty:
        return result | {"fills": 0, "turnover": 0}
    settled = fills.dropna(subset=["profit"]) if "profit" in fills else fills.iloc[:0]
    close = fills.dropna(subset=["net_clv"])
    result |= {"fills": len(fills), "turnover": float(fills["stake"].sum())}
    if not close.empty:
        weighted = close["net_clv"] * close["stake"]
        result["net_clv"] = float(weighted.sum() / close["stake"].sum())
        result["close_matches"] = len(close)
        result["net_clv_intervals"] = {
            str(weeks): block_interval(close["kickoff_at"], weighted, close["stake"], weeks)
            for weeks in (1, 2)
        }
    if not settled.empty:
        path = settled.groupby("settled_at")["profit"].sum().sort_index().cumsum() + bankroll
        peak = path.cummax().clip(lower=bankroll)
        result |= {
            "settled_fills": len(settled),
            "net_profit": float(settled["profit"].sum()),
            "roi": float(settled["profit"].sum() / settled["stake"].sum()),
            "settled_equity_max_drawdown": float((1 - path / peak).max()),
            "roi_intervals": {
                str(weeks): block_interval(
                    settled["kickoff_at"], settled["profit"], settled["stake"], weeks
                )
                for weeks in (1, 2)
            },
        }
    return result


def compare(
    signals: pd.DataFrame, forecasts: pd.DataFrame, split: pd.Timestamp, penalty: float
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    data = attach_forecasts(signals, forecasts)
    complete = data[[*PROB, *FOOTBALL]].notna().all(axis=1)
    graded = data["result"].isin(OUTCOMES)
    train = data.loc[complete & graded & data["settled_at"].lt(split)]
    later = data.loc[data["decision_at"].ge(split)].reset_index(drop=True)
    seen = set(train["result"])
    if seen != set(OUTCOMES) or later.empty:
        raise ValueError(
            "Need earlier settled training fixtures with all outcomes and later fixtures"
        )
    # The same availability mask applies to each policy in the comparative report.
    valid = later[[*PROB, *FOOTBALL]].notna().all(axis=1).to_numpy()
    market = np.log(later.loc[valid, PROB].to_numpy())
    discrepancy = np.log(later.loc[valid, FOOTBALL].to_numpy()) - market
    policies = {}
    metrics = {"fit_fixtures": len(train), "paired_forecast_fixtures": 0, "coefficients": {}}
    for name in ("raw", "market", "football"):
        probs = np.full((len(later), 3), np.nan)
        if name == "raw":
            probs[valid] = np.exp(market)
        else:
            params = fit_policy(
                train[PROB].to_numpy(),
                train[FOOTBALL].to_numpy(),
                result_index(train["result"]),
                name == "football",
                penalty,
            )
            metrics["coefficients"][name] = params.tolist()
            probs[valid] = combine(market, discrepancy, params)
        policies[name] = probs
    score = valid & later["result"].isin(OUTCOMES).to_numpy()
    if score.any():
        actual = result_index(later.loc[score, "result"])
        losses = {key: log_loss(values[score], actual) for key, values in policies.items()}
        ones = np.ones(score.sum())
        metrics["paired_forecast_fixtures"] = int(score.sum())
        metrics["log_loss"] = {key: float(value.mean()) for key, value in losses.items()}
        metrics["football_minus_market_intervals"] = {
            str(weeks): block_interval(
                later.loc[score, "kickoff_at"], losses["football"] - losses["market"], ones, weeks
            )
            for weeks in (1, 2)
        }
    return later, policies, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fixtures", "quotes", "config", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--fit-before")
    parser.add_argument("--penalty", type=float, default=0.1)
    args = parser.parse_args()
    if bool(args.forecasts) != bool(args.fit_before) or args.penalty <= 0:
        parser.error("Supply both forecasts and fit-before for calibration, and a positive penalty")
    if args.out.exists():
        parser.error("Output already exists; choose a fresh output directory")
    config = json.loads(args.config.read_text())
    cfg = Replay(**config)
    quotes = prepare_quotes(pd.read_csv(args.quotes), cfg)
    fixtures = prepare_matches(pd.read_csv(args.fixtures))
    if fixtures.empty:
        parser.error("No fixtures to replay")
    signals = signal_rows(fixtures, quotes, cfg)
    metrics = {}
    if args.forecasts:
        split = utc(pd.Series([args.fit_before])).iloc[0]
        signals, policies, metrics = compare(
            signals, pd.read_csv(args.forecasts), split, args.penalty
        )
    else:
        policies = {"raw": signals[PROB].to_numpy()}
    inputs = [args.fixtures, args.quotes, args.config]
    if args.forecasts:
        inputs.append(args.forecasts)
    manifest = {
        "schema": "pre_match_replay_v1",
        "config": {f.name: getattr(cfg, f.name) for f in fields(cfg)},
        "market": "full_time_1x2",
        "fit_before": args.fit_before,
        "penalty": args.penalty,
        "inputs": [
            {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as staging:
        output = Path(staging) / "report"
        output.mkdir()
        for name, probabilities in policies.items():
            audit = simulate(signals, quotes, cfg, probabilities)
            audit["policy"] = name
            audit["quote_mode"] = cfg.mode
            audit[[f"policy_{p}" for p in PROB]] = probabilities
            audit.to_csv(output / f"{name}.csv", index=False)
            metrics[name] = summary(audit, cfg.bankroll)
        (output / "report.json").write_text(json.dumps(manifest | {"metrics": metrics}, indent=2))
        output.rename(args.out)


if __name__ == "__main__":
    main()
