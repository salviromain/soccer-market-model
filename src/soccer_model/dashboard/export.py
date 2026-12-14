"""Export the small tables the public dashboard reads (app/exports/).

The full data folder is not published, so the dashboard runs on these summaries only:
season chances, the score table, calibration curves and the betting results.

Run: uv run python -m soccer_model.dashboard.export
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation import betting, report
from soccer_model.evaluation.compare import NAMES, P12, forecasters, score_table
from soccer_model.evaluation.market_baseline import LEAGUE_NAMES
from soccer_model.evaluation.test_set import (
    PATHS,
    TEST,
    load_forecasters,
    run_betting,
)
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH

OUT = Path("app/exports")
SEASON = "2627"


def _part(ci, i: int) -> float:
    """Element i of a (mean, lo, hi) interval; NaN where there is none."""
    return float(ci[i]) if isinstance(ci, tuple) else np.nan


def season_table() -> pd.DataFrame:
    t = pd.read_parquet(f"data/processed/season_sim_{SEASON}.parquet")
    t["league"] = t["div"].map(LEAGUE_NAMES)
    cols = ["league", "team", "played", "pts", "gd", "exp_pts", "p_title", "p_top4", "p_bottom3"]
    return t[cols + ["as_of"]]


def scores(matches: pd.DataFrame) -> pd.DataFrame:
    """1X2 log loss per forecaster and season group, with the gap to the closing line."""
    hist = score_table(forecasters(matches), matches, P12, "1X2")
    test = score_table(load_forecasters(matches), matches, P12, "1X2", groups=TEST)
    t = pd.concat([hist, test], ignore_index=True)
    for side in ("pre", "close"):
        cis = t[f"vs_{side}"].tolist()
        for i, part in enumerate(("", "_lo", "_hi")):
            t[f"vs_{side}{part}"] = [_part(v, i) for v in cis]
    return t[
        ["group", "forecaster", "matches", "log_loss", "rps", "draw_ece"]
        + [f"vs_{s}{p}" for s in ("pre", "close") for p in ("", "_lo", "_hi")]
    ]


def reliability() -> pd.DataFrame:
    """Calibration curves on the locked test: final model and closing line."""
    df = report.load(PATHS["blend"])
    df_ou = report.ou_subset(df)
    hits = report.outcome_hits(df)
    rows = []
    for outcome, data, hit in (
        ("Home win", df, hits["home"]),
        ("Draw", df, hits["draw"]),
        ("Away win", df, hits["away"]),
        ("Over 2.5 goals", df_ou, df_ou["over_2_5"].to_numpy(bool)),
    ):
        col = {"Home win": "home", "Draw": "draw", "Away win": "away"}.get(outcome, "over")
        for who, name in (("model", NAMES["blend"]), ("market", NAMES["close"])):
            b = report.calibration_bins(data[f"p_{col}_{who}"].to_numpy(), hit)
            rows.append(b.assign(outcome=outcome, forecaster=name))
    return pd.concat(rows, ignore_index=True)


def bets(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    results, placed = run_betting(matches)
    flat = results.copy()
    for col in ("roi", "clv"):
        cis = results[col].tolist()
        for i, part in enumerate(("", "_lo", "_hi")):
            flat[f"{col}{part}"] = [_part(v, i) for v in cis]
    keep = ["rule", "market", "bets", "avg_odds", "hit_rate", "roi", "roi_lo", "roi_hi"]
    keep += ["clv", "clv_lo", "clv_hi", "final_bankroll", "max_drawdown"]
    paths = []
    for (rule, market), b in placed.items():
        p = betting.bankroll_path(b)
        paths.append(
            pd.DataFrame(
                {"date": p.index, "bankroll": p.to_numpy(), "rule": rule, "market": market}
            )
        )
    return flat[keep], pd.concat(paths, ignore_index=True)


def main() -> None:
    np.seterr(all="ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches[matches["exclude_reason"].isna()].set_index("match_id")
    season = season_table()
    season.drop(columns="as_of").to_parquet(OUT / "season.parquet", index=False)
    scores(matches).to_parquet(OUT / "scores.parquet", index=False)
    reliability().to_parquet(OUT / "reliability.parquet", index=False)
    results, paths = bets(matches)
    results.to_parquet(OUT / "bets.parquet", index=False)
    paths.to_parquet(OUT / "bankroll.parquet", index=False)
    meta = {
        "season": "2026/27",
        "results_up_to": str((season["as_of"].iloc[0] - pd.Timedelta(days=1)).date()),
        "test_seasons": "2024/25 and 2025/26",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    for f in sorted(OUT.iterdir()):
        print(f"{f}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
