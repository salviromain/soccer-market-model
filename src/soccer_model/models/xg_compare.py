"""Does xG beat goals? Goals-only Dixon-Coles vs the goals-xG blend.

1. Development seasons: walk-forward for each blend weight w (rates fitted to
   (1 - w) * goals + w * xG); the best log loss picks w.
2. Selection seasons (2022/23, 2023/24): goals-only and the chosen blend, compared match by
   match with a paired bootstrap 95% interval, overall and by league, and each against the
   closing line.

Writes docs/xg_dixon_coles.md and data/processed/predictions_dc_selection.parquet,
data/processed/predictions_dcxg.parquet (development + selection seasons, chosen blend).

Run: uv run python -m soccer_model.models.xg_compare [--dev-grid predictions.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation import scoring
from soccer_model.evaluation.market_baseline import DEFAULT_OUT as MARKET_PATH
from soccer_model.evaluation.market_baseline import LEAGUE_NAMES
from soccer_model.evaluation.report import paired_bootstrap
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.walk_forward import (
    DEV_SEASONS,
    SELECTION_SEASONS,
    Config,
    walk_forward,
)

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
REPORT = Path("docs/xg_dixon_coles.md")
SELECTION_GOALS = Path("data/processed/predictions_dc_selection.parquet")
XG_PATH = Path("data/processed/predictions_dcxg.parquet")


def per_match_log_loss(preds: pd.DataFrame, results: pd.Series) -> pd.Series:
    """1X2 log loss per match, indexed by match_id."""
    p = preds.set_index("match_id")[["p_home", "p_draw", "p_away"]]
    y = scoring.result_index(results.reindex(p.index))
    return pd.Series(scoring.log_loss(p.to_numpy(), y), index=p.index)


def dev_grid(matches: pd.DataFrame, weights=WEIGHTS) -> pd.DataFrame:
    return pd.concat(
        [walk_forward(matches, DEV_SEASONS, Config(xg_weight=w)) for w in weights],
        ignore_index=True,
    )


def grid_table(grid: pd.DataFrame, results: pd.Series) -> pd.DataFrame:
    rows = []
    for (w, col), g in grid.groupby(["xg_weight", "xg_column"]):
        ll = per_match_log_loss(g, results)
        rows.append({"xg_weight": w, "xg_column": col, "matches": len(ll), "log_loss": ll.mean()})
    return pd.DataFrame(rows).sort_values(["xg_column", "xg_weight"], ignore_index=True)


def compare(
    a: pd.Series, b: pd.Series, divs: pd.Series, label_a: str, label_b: str
) -> pd.DataFrame:
    """Per league and overall: mean log loss of a and b, gap (a - b) with 95% CI."""
    both = pd.DataFrame({"a": a, "b": b, "div": divs}).dropna()
    rows = []
    groups = [(d, both[both["div"] == d]) for d in LEAGUE_NAMES if d in set(both["div"])]
    for key, g in [*groups, ("All", both)]:
        mean, lo, hi = paired_bootstrap((g["a"] - g["b"]).to_numpy())
        rows.append(
            {
                "group": LEAGUE_NAMES.get(key, "All leagues"),
                "matches": len(g),
                label_a: g["a"].mean(),
                label_b: g["b"].mean(),
                "gap": mean,
                "lo": lo,
                "hi": hi,
            }
        )
    return pd.DataFrame(rows)


def _md(t: pd.DataFrame, a: str, b: str) -> str:
    lines = [
        f"| League | Matches | {a} | {b} | Gap ({a} minus {b}) [95% CI] |",
        "|---|---:|---:|---:|---|",
    ]
    for _, d in t.iterrows():
        lines.append(
            f"| {d['group']} | {d['matches']:,} | {d[a]:.4f} | {d[b]:.4f} |"
            f" {d['gap']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dev-grid", type=Path, help="walk_forward output with the weight grid")
    args = ap.parse_args(argv)

    matches = pd.read_parquet(MATCHES_PATH)
    results = matches.set_index("match_id")["result"]
    grid = pd.read_parquet(args.dev_grid) if args.dev_grid else dev_grid(matches)
    table = grid_table(grid, results)
    best = table.loc[table["log_loss"].idxmin()]
    w, col = float(best["xg_weight"]), str(best["xg_column"])
    print(table.to_string(index=False))
    print(f"chosen: xg_weight={w}, column={col}")

    cfg_xg = Config(xg_weight=w, xg_column=col)
    sel_goals = walk_forward(matches, SELECTION_SEASONS, Config())
    sel_xg = walk_forward(matches, SELECTION_SEASONS, cfg_xg)
    dev_xg = grid[(grid["xg_weight"] == w) & (grid["xg_column"] == col)]
    sel_goals.to_parquet(SELECTION_GOALS, index=False)
    pd.concat([dev_xg, sel_xg], ignore_index=True).to_parquet(XG_PATH, index=False)

    market = pd.read_parquet(MARKET_PATH).set_index("match_id")
    market = market[market["source_1x2"].notna()]
    y = scoring.result_index(market["result"])
    mkt_ll = pd.Series(
        scoring.log_loss(market[["p_home", "p_draw", "p_away"]].to_numpy(), y),
        index=market.index,
    )
    ll_goals = per_match_log_loss(sel_goals, results)
    ll_xg = per_match_log_loss(sel_xg, results)
    divs = sel_goals.set_index("match_id")["div"]

    head = compare(ll_xg, ll_goals, divs, "xG blend", "goals only")
    vs_mkt_goals = compare(ll_goals, mkt_ll, divs, "goals only", "market")
    vs_mkt_xg = compare(ll_xg, mkt_ll, divs, "xG blend", "market")
    o = head.iloc[-1]

    dev_rows = [f"| {r.xg_weight:.2f} | {r.log_loss:.4f} |" for r in table.itertuples(index=False)]
    md = [
        "# Does xG beat goals? Dixon-Coles fitted to a goals-xG blend",
        "",
        "Generated by `soccer_model.models.xg_compare`. The scoring rates are fitted to "
        "(1 - w) x goals + w x xG; the low-score correction (0-0, 1-0, 0-1, 1-1) still uses "
        "the real score. Where xG is missing it is estimated from shots and shots on target. "
        "Everything else (half-life 450 days, promoted-team prior, weekly refits on past "
        "matches only) is as in the goals-only model. Lower log loss is better.",
        "",
        "## 1. Choosing the weight (development seasons)",
        "",
        f"Walk-forward over {', '.join(DEV_SEASONS)} ({int(table['matches'].iloc[0]):,} "
        "matches), 1X2 log loss:",
        "",
        "| xG weight w | Log loss |",
        "|---:|---:|",
        *dev_rows,
        "",
        f"Chosen: **w = {w:g}** ({col}).",
        "",
        "## 2. The test (selection seasons 2022/23 and 2023/24)",
        "",
        f"On {o['matches']:,} matches the xG blend scores **{o['xG blend']:.4f}** against "
        f"goals-only **{o['goals only']:.4f}**: a gap of **{o['gap']:+.4f}** (95% CI "
        f"{o['lo']:+.4f} to {o['hi']:+.4f}). Negative means xG helps.",
        "",
        _md(head, "xG blend", "goals only"),
        "",
        "## 3. Against the closing line (same seasons)",
        "",
        "Goals only:",
        "",
        _md(vs_mkt_goals, "goals only", "market"),
        "",
        "xG blend:",
        "",
        _md(vs_mkt_xg, "xG blend", "market"),
        "",
        "Intervals: paired bootstrap over matches, 2,000 resamples. The selection seasons were "
        "not used to choose the weight or the half-life.",
        "",
    ]
    REPORT.write_text("\n".join(md))
    print(f"wrote {REPORT}")
    print(head.to_string(index=False))
    print(vs_mkt_goals.iloc[-1].to_dict(), vs_mkt_xg.iloc[-1].to_dict())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
