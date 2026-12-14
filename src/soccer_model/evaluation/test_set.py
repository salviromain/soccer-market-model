"""Locked test (Day 14): the test seasons 2024/25 and 2025/26, opened once.

Every setting was fixed before this run: Dixon-Coles half-life 450 days, xG weight 0.5,
XGBoost settings in models/xgb_config.json, the 50/50 blend, and the betting rules in
config/betting_rule.yaml. Nothing here is tuned on the test seasons.

Step 1 (`predict`) runs the walk-forward of every model over the test seasons and saves
data/processed/predictions_test_*.parquet. It runs only if those files do not exist yet,
so the test is opened once; later runs only re-render the report from the saved forecasts.

Writes docs/test_results.md and docs/figures/test_*.png.
Run: uv run python -m soccer_model.evaluation.test_set
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation import betting, report
from soccer_model.evaluation.compare import (
    BLEND_WEIGHT_XGB,
    MARKET_PATH,
    NAMES,
    P12,
    POU,
    PROCESSED,
    _table,
    forecasters,
    information_test,
    pre_closing,
    score_table,
)
from soccer_model.evaluation.market_baseline import LEAGUE_NAMES
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models import xgb
from soccer_model.models.walk_forward import (
    DEV_SEASONS,
    SELECTION_SEASONS,
    TEST_SEASONS,
    Config,
    walk_forward,
)

PATHS = {
    "dc_goals": PROCESSED / "predictions_test_dc.parquet",
    "dc_xg": PROCESSED / "predictions_test_dcxg.parquet",
    "xgb": PROCESSED / "predictions_test_xgb.parquet",
    "blend": PROCESSED / "predictions_test_blend.parquet",
}
XG_CONFIG = Config(xg_weight=0.5, xg_column="xg")  # chosen on development (Day 10)
XGB_WARMUP = ["2324"]  # one earlier season to estimate rho, as on the selection seasons
REPORT = Path("docs/test_results.md")
FIG_RELIABILITY = Path("docs/figures/test_reliability.png")
FIG_BANKROLL = Path("docs/figures/test_bankroll.png")
TEST = {"Test": TEST_SEASONS}
SEASON_NAMES = {"2425": "2024/25", "2526": "2025/26"}
BENCHMARK_NAMES = {"pinnacle": "Pinnacle close", "betfair": "Betfair Exchange close"}


def predict(matches_path: Path = MATCHES_PATH) -> None:
    """Walk-forward forecasts for the test seasons. Opened once: refuses to overwrite."""
    if any(p.exists() for p in PATHS.values()):
        raise FileExistsError("test forecasts already exist: the test set was opened once")
    matches = pd.read_parquet(matches_path)
    feats = pd.read_parquet(xgb.FEATURES_PATH)
    t0 = time.time()
    dc = walk_forward(matches, TEST_SEASONS, Config())
    print(f"Dixon-Coles goals done ({time.time() - t0:.0f}s)")
    dcxg = walk_forward(matches, TEST_SEASONS, XG_CONFIG)
    print(f"Dixon-Coles xG done ({time.time() - t0:.0f}s)")
    xg = xgb.walk_forward(feats, TEST_SEASONS, xgb.load_config(n_jobs=8), XGB_WARMUP)
    xg = xg[~xg["warmup"]]
    print(f"XGBoost done ({time.time() - t0:.0f}s)")

    a, b = xg.set_index("match_id"), dcxg.set_index("match_id")
    ids = a.index.intersection(b.index)
    w = BLEND_WEIGHT_XGB
    blend = w * a.loc[ids, P12 + POU] + (1 - w) * b.loc[ids, P12 + POU]
    blend = blend.join(b.loc[ids, ["div", "season", "date"]]).reset_index()
    for key, df in (("dc_goals", dc), ("dc_xg", dcxg), ("xgb", xg), ("blend", blend)):
        df.to_parquet(PATHS[key], index=False)
        print(f"wrote {PATHS[key]} ({len(df):,} matches)")


# ---------------------------------------------------------------- scoring


def _load(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path).set_index("match_id")


def load_forecasters(matches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    market = _load(MARKET_PATH)
    close = market.loc[market["source_1x2"].notna(), P12].join(
        market.loc[market["source_ou"].notna(), POU], how="left"
    )
    f = {k: _load(p)[P12 + POU] for k, p in PATHS.items()}
    return f | {"pre": pre_closing(matches), "close": close}


def history_gaps(matches: pd.DataFrame) -> pd.DataFrame:
    """Blend minus each line (1X2 log loss) on development and selection seasons, for scale."""
    t = score_table(forecasters(matches), matches, P12, "1X2")
    return t[t["forecaster"] == NAMES["blend"]].set_index("group")


def gap_rows(df: pd.DataFrame, by: str, names: dict) -> list[str]:
    t = report.gap_table(df, by)
    lines = [
        "| Group | Matches | Blend | Closing line | Gap [95% CI] |",
        "|---|---:|---:|---:|---|",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"| {names.get(r['group'], r['group'])} | {r['n']:,} | "
            f"{r['log_loss_model']:.4f} | {r['log_loss_market']:.4f} | "
            f"{r['log_loss_gap']:+.4f} [{r['log_loss_lo']:+.4f}, {r['log_loss_hi']:+.4f}] |"
        )
    return lines


def run_betting(matches: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The pre-registered rules, exactly as committed, on the test seasons."""
    rules = betting.load_rules()
    market = _load(MARKET_PATH)
    close = pd.DataFrame(index=market.index)
    for cols, source in ((P12, "source_1x2"), (POU, "source_ou")):
        for c in cols:
            close[c] = market[c].where(market[source].notna())
    blend = _load(PATHS["blend"])
    probs = {"blend": blend, "market_pre": pre_closing(matches).loc[blend.index]}
    bets = betting.run(rules, matches, probs, close, TEST_SEASONS, open_test=True)
    return betting.results_table(bets, "Test"), bets


# ---------------------------------------------------------------- report


def _pass(ok: bool) -> str:
    return "**pass**" if ok else "**miss**"


def render(t12, tou, hist, ece, df, info, bet_results, rules) -> str:
    blend = t12[t12["forecaster"] == NAMES["blend"]].iloc[0]
    gap_close, gap_pre = blend["vs_close"], blend["vs_pre"]
    worst = ece[ece["outcome"].isin(["home", "draw", "away"])]
    worst_row = worst.loc[worst["model"].idxmax()]
    draw = ece[ece["outcome"] == "draw"].iloc[0]
    model_bets = bet_results[bet_results["rule"] == "model"]
    clv_pass = {
        r["market"]: (r["clv"] is not None and r["clv"][1] > 0) for _, r in model_bets.iterrows()
    }

    md = [
        "# Locked test: 2024/25 and 2025/26",
        "",
        "Generated by `soccer_model.evaluation.test_set`. The test seasons were opened once, "
        "on Day 14, after every setting was fixed: the models (Dixon-Coles half-life 450 days, "
        "xG weight 0.5, XGBoost settings in `models/xgb_config.json`, the 50/50 blend) and the "
        "betting rules ([config/betting_rule.yaml](../config/betting_rule.yaml), committed "
        "before this run). Forecasts are walk-forward: each matchday is predicted from earlier "
        "matches only.",
        "",
        "The closing-line benchmark is Pinnacle until 14 January 2026, then Betfair Exchange. "
        "In 2025/26, 78% of matches have Understat xG (Internet Archive captures); the rest "
        "fall back to a shots-based estimate.",
        "",
        "## Week 2 gate",
        "",
        "| Check | Target | Result | |",
        "|---|---|---|---|",
        f"| 1X2 calibration (worst outcome) | ECE about 2% or less | "
        f"{worst_row['model']:.2%} ({worst_row['outcome']}; luck level "
        f"{worst_row['noise']:.2%}) | {_pass(worst_row['model'] <= 0.02)} |",
        f"| Draw calibration | curve near the diagonal | draw ECE {draw['model']:.2%} "
        f"(luck level {draw['noise']:.2%}; figure below) | {_pass(draw['model'] <= 0.02)} |",
        f"| Gap to the closing line (1X2 log loss) | 0.01 to 0.02 behind | "
        f"{report_ci(gap_close)} | {_pass(gap_close[0] <= 0.02)} |",
        f"| Gap to the pre-closing line | matching it is a strong result | "
        f"{report_ci(gap_pre)} | {_pass(gap_pre[1] <= 0)} |",
    ]
    for market, ok in clv_pass.items():
        r = model_bets[model_bets["market"] == market].iloc[0]
        md.append(
            f"| Betting, {betting.MARKET_NAMES[market]} (pre-registered) | mean CLV, 95% CI "
            f"above 0 | {betting._ci(r['clv'])} | {_pass(ok)} |"
        )
    md += [
        "",
        "## Verdict (written after the test was opened)",
        "",
        "- **Forecasting: on target.** The blend trails the closing line by 0.011 in 1X2 log "
        "loss, the low end of the planned 0.01 to 0.02 band, and slightly closer than on the "
        "development (0.013) and selection (0.015) seasons: no sign of overfitting. It does not "
        "match the pre-closing line (0.010 behind).",
        "- **Calibration: close, two strict misses.** Home-win ECE is 2.7% against a luck "
        "level of 2.0%: in 2024/25 home teams won 42.0% of matches while the model expected "
        "44.3% and the market 44.6%, so the market missed the same way. Draw ECE is 2.07%, at "
        "the luck level (1.90%), but the model has under-forecast draws by about one point "
        "since 2021/22 (24.2% forecast, 25.0% actual on the test): a small, real bias.",
        "- **Betting: the pre-registered model rule fails, as the backtest predicted.** It "
        "takes worse prices than the close in both markets and loses money (1X2 ROI -11.5%). "
        "The model adds nothing on top of the market (its weight in the combination is again "
        "negative). The no-model price-shopping control again beats the close (+2.8% CLV) at "
        "the best price, and again finds almost nothing at Bet365 (26 bets in two seasons).",
        "- **XGBoost alone** scored slightly better than the blend on the test (0.9781 vs "
        "0.9791), inside the noise; the blend stays the model of record because it was chosen "
        "beforehand.",
        "",
        "## Every model against the market (1X2)",
        "",
        *_table(t12, ["rps", "draw_ece"]),
        "",
        "Gaps are log loss, model minus line, with a paired bootstrap 95% interval: "
        "positive = the market is better.",
        "",
        "## Over/Under 2.5",
        "",
        *_table(tou, []),
        "",
        "## Same gap, earlier seasons (blend, 1X2 log loss)",
        "",
        "| Seasons | vs pre-closing | vs closing |",
        "|---|---|---|",
    ]
    for group, r in hist.iterrows():
        md.append(f"| {group} | {report_ci(r['vs_pre'])} | {report_ci(r['vs_close'])} |")
    md.append(f"| Test | {report_ci(gap_pre)} | {report_ci(gap_close)} |")
    md += [
        "",
        "## Calibration",
        "",
        "| Outcome | Matches | Blend ECE | Closing line ECE | Luck level |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in ece.iterrows():
        md.append(
            f"| {r['outcome']} | {r['n']:,} | {r['model']:.2%} | {r['market']:.2%} | "
            f"{r['noise']:.2%} |"
        )
    md += [
        "",
        "Luck level: the ECE a perfectly calibrated forecaster would still show on this many "
        "matches.",
        "",
        "![Reliability on the test seasons](figures/test_reliability.png)",
        "",
        "## Where the gap is (blend vs closing line, 1X2 log loss)",
        "",
        "By season:",
        "",
        *gap_rows(df, "season", SEASON_NAMES),
        "",
        "By league:",
        "",
        *gap_rows(df, "div", LEAGUE_NAMES),
        "",
        "By benchmark (2025/26 switches from Pinnacle to Betfair Exchange on 14 January 2026):",
        "",
        *gap_rows(df, "source_1x2", BENCHMARK_NAMES),
        "",
        "## Does the model add anything to the market?",
        "",
        "p proportional to market^a x model^b, fitted on development + selection seasons, "
        "scored on the test seasons (negative gain = the combination beats the market).",
        "",
        "| Market | a | b (model weight) | Gain on test [95% CI] |",
        "|---|---:|---:|---|",
    ]
    for _, r in info.iterrows():
        md.append(f"| {r['market']} | {r['a']:.3f} | {r['b']:+.3f} | {report_ci(r['gain'])} |")
    md += [
        "",
        "## Betting: the pre-registered rules",
        "",
        *betting._results_md(bet_results),
        "",
        "![Test-season bankroll](figures/test_bankroll.png)",
        "",
        "Rules as registered: "
        + "; ".join(
            f"{r.name} ({r.probabilities}, {r.price} price, edge > {r.min_edge:.0%}, odds "
            f"{r.min_odds:g} to {r.max_odds:g})"
            for r in rules
        )
        + ". Quarter Kelly, capped at 2% of the bankroll a bet.",
        "",
    ]
    return "\n".join(md)


def report_ci(t) -> str:
    return "n/a" if t is None else f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    np.seterr(all="ignore")
    if not all(p.exists() for p in PATHS.values()):
        predict()
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches[matches["exclude_reason"].isna()].set_index("match_id")
    f = load_forecasters(matches)
    t12 = score_table(f, matches, P12, "1X2", groups=TEST)
    tou = score_table(f, matches, POU, "O/U", groups=TEST)

    hist_f = forecasters(matches)
    hist = history_gaps(matches)
    combined = {k: pd.concat([hist_f[k], f[k]]) for k in ("dc_goals", "dc_xg", "xgb", "blend")}
    combined |= {"pre": f["pre"], "close": f["close"]}
    info = information_test(
        combined,
        matches,
        fit_seasons=DEV_SEASONS + SELECTION_SEASONS,
        score_seasons=TEST_SEASONS,
    )

    df = report.load(PATHS["blend"])
    df_ou = report.ou_subset(df)
    ece = report.ece_table(df, df_ou)
    report.reliability_figure(df, df_ou, "Blend (final model)", FIG_RELIABILITY)

    bet_results, bets = run_betting(matches)
    betting.bankroll_figure(
        {"Test": bets},
        FIG_BANKROLL,
        title="1X2 bankroll on the test seasons, quarter Kelly capped at 2% a bet",
    )
    rules = betting.load_rules()
    REPORT.write_text(render(t12, tou, hist, ece, df, info, bet_results, rules))
    with pd.option_context("display.width", 200):
        print(t12[["forecaster", "matches", "log_loss", "draw_ece", "vs_pre", "vs_close"]])
        print(tou[["forecaster", "matches", "log_loss", "vs_close"]])
        print(ece)
        print(info)
        print(bet_results[["rule", "market", "bets", "roi", "clv", "final_bankroll"]])
    print(f"wrote {REPORT}, {FIG_RELIABILITY}, {FIG_BANKROLL}")


if __name__ == "__main__":
    main()
