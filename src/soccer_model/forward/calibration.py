"""Fit single-outcome adjustments on past Dixon–Coles forecasts and compare them prospectively."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation.report import paired_bootstrap
from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.forward.ledger import P12
from soccer_model.models.walk_forward import DEV_SEASONS, SELECTION_SEASONS

CONFIG = Path(__file__).with_name("calibration.json")
OUTCOMES = {"home": 0, "draw": 1}
GRID = np.arange(90, 111) / 100
VERSION = "dc_calibration_v1"
SUMMARY = [
    "experiment",
    "outcome",
    "multiplier",
    "matches",
    "observed_rate",
    "mean_baseline",
    "mean_adjusted",
    "log_loss_baseline",
    "log_loss_adjusted",
    "gap_low",
    "gap_high",
]
BINS = ["experiment", "outcome", "lower", "upper", "variant", "matches", "forecast", "observed"]


def adjusted_columns(outcome: str) -> list[str]:
    return [f"{column}_{outcome}_shadow" for column in P12]


def adjust(probabilities: np.ndarray, outcome: str, multiplier: float) -> np.ndarray:
    weights = np.ones(3)
    weights[OUTCOMES[outcome]] = multiplier
    weighted = probabilities * weights
    return weighted / weighted.sum(axis=1, keepdims=True)


def diagnostics(p: np.ndarray, y: np.ndarray, outcome: str) -> dict:
    losses = [float(log_loss(adjust(p, outcome, weight), y).mean()) for weight in GRID]
    best = min(range(len(GRID)), key=lambda i: (losses[i], abs(GRID[i] - 1)))
    return {
        "matches": len(y),
        "forecast_rate": float(p[:, OUTCOMES[outcome]].mean()),
        "observed_rate": float((y == OUTCOMES[outcome]).mean()),
        "best_multiplier": float(GRID[best]),
        "grid_log_loss": dict(zip((f"{w:.2f}" for w in GRID), losses, strict=True)),
    }


def record(forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    forecasts = forecasts.copy()
    p = forecasts[P12].to_numpy()
    for outcome, multiplier in config["multipliers"].items():
        forecasts[adjusted_columns(outcome)] = adjust(p, outcome, multiplier)
        forecasts[f"{outcome}_multiplier"] = multiplier
    return forecasts.assign(calibration_experiment=config["experiment"])


def compare(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, bins = [], []
    # A row qualifies only if both probabilities were recorded before kickoff and it settled.
    for outcome, index in OUTCOMES.items():
        columns = adjusted_columns(outcome)
        keys = ["calibration_experiment", f"{outcome}_multiplier"]
        if not set(columns + keys).issubset(games.columns):
            continue
        eligible = games.dropna(subset=["result", *keys, *columns])
        for (version, weight), group in eligible.groupby(keys):
            actual = result_index(group["result"])
            hit = actual == index
            base = group[[f"{c}_model" for c in P12]].to_numpy()
            adj = group[columns].to_numpy()
            original, changed = log_loss(base, actual), log_loss(adj, actual)
            _, low, high = (
                paired_bootstrap(changed - original) if len(group) > 1 else (0, np.nan, np.nan)
            )
            rows.append(
                {
                    "experiment": version,
                    "outcome": outcome,
                    "multiplier": weight,
                    "matches": len(group),
                    "observed_rate": hit.mean(),
                    "mean_baseline": base[:, index].mean(),
                    "mean_adjusted": adj[:, index].mean(),
                    "log_loss_baseline": original.mean(),
                    "log_loss_adjusted": changed.mean(),
                    "gap_low": low,
                    "gap_high": high,
                }
            )
            for variant, p in (("Baseline", base[:, index]), ("Adjusted", adj[:, index])):
                buckets = np.minimum((p * 10).astype(int), 9)
                for bucket in np.unique(buckets):
                    mask = buckets == bucket
                    bins.append(
                        {
                            "experiment": version,
                            "outcome": outcome,
                            "lower": bucket / 10,
                            "upper": (bucket + 1) / 10,
                            "variant": variant,
                            "matches": int(mask.sum()),
                            "forecast": p[mask].mean(),
                            "observed": hit[mask].mean(),
                        }
                    )
    return pd.DataFrame(rows, columns=SUMMARY), pd.DataFrame(bins, columns=BINS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("data/processed/predictions_dcxg.parquet")
    )
    parser.add_argument("--matches", type=Path, default=Path("data/processed/matches.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    predictions = pd.read_parquet(args.predictions, columns=["match_id", "season", *P12])
    results = pd.read_parquet(args.matches, columns=["match_id", "result"])
    joined = predictions.merge(results, on="match_id", how="left", validate="one_to_one")
    splits = {
        "development": DEV_SEASONS,
        "selection": SELECTION_SEASONS,
        "pooled": DEV_SEASONS + SELECTION_SEASONS,
    }
    fits = {}
    for name, seasons in splits.items():
        split = joined.loc[joined["season"].isin(seasons)]
        if split.empty or split["result"].isna().any():
            raise ValueError(f"Missing historical predictions or results for {name}")
        p, y = split[P12].to_numpy(), result_index(split["result"])
        fits[name] = {outcome: diagnostics(p, y, outcome) for outcome in OUTCOMES}
    args.out.write_text(
        json.dumps(
            {
                "experiment": VERSION,
                "multipliers": {
                    outcome: fits["selection"][outcome]["best_multiplier"] for outcome in OUTCOMES
                },
                "fit_split": "selection",
                "diagnostics": fits,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
