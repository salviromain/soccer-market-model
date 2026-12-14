"""Market baseline: how good are the closing odds as forecasts? This is the bar to beat.

Benchmark = de-vigged closing odds: Pinnacle where it has them (to 14 Jan 2026), else
Betfair Exchange (docs/decisions.md). Writes:

- data/processed/market.parquet: per-match benchmark probabilities (power method)
- docs/market_baseline.md: scores per league-season, de-vig methods compared, checks

Run: uv run python -m soccer_model.evaluation.market_baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation import devig, scoring
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH

DEFAULT_OUT = Path("data/processed/market.parquet")
DEFAULT_REPORT = Path("docs/market_baseline.md")
LEAGUE_NAMES = {"E0": "EPL", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}


def odds(df: pd.DataFrame, prefix: str, outcomes: tuple[str, ...]) -> np.ndarray:
    return df[[f"{prefix}_{o}" for o in outcomes]].to_numpy(dtype=float)


def has_all(df: pd.DataFrame, prefix: str, outcomes: tuple[str, ...]) -> pd.Series:
    """Every price present and a real price (> 1; a few odds are recorded as 0)."""
    return (df[[f"{prefix}_{o}" for o in outcomes]] > 1).all(axis=1)


def benchmark_odds(df: pd.DataFrame, outcomes: tuple[str, ...]) -> tuple[np.ndarray, pd.Series]:
    """Pinnacle closing where complete, else Betfair Exchange closing. Returns odds, source."""
    pin = has_all(df, "pin_close", outcomes)
    bfe = has_all(df, "bfe_close", outcomes)
    source = pd.Series(np.select([pin, bfe], ["pinnacle", "betfair"], None), index=df.index)
    chosen = np.where(
        pin.to_numpy()[:, None], odds(df, "pin_close", outcomes), odds(df, "bfe_close", outcomes)
    )
    return chosen, source


def scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": scoring.log_loss(p, y).mean(),
        "brier": scoring.brier(p, y).mean(),
        "rps": scoring.rps(p, y).mean(),
    }


def build(matches: pd.DataFrame) -> pd.DataFrame:
    """Per-match benchmark probabilities for 1X2 and Over/Under 2.5 (power method)."""
    m = matches[matches["exclude_reason"].isna()].copy()
    x12, src12 = benchmark_odds(m, ("h", "d", "a"))
    ou, src_ou = benchmark_odds(m, ("over", "under"))
    p12, pou = devig.power(x12), devig.power(ou)
    return pd.DataFrame(
        {
            "match_id": m["match_id"],
            "div": m["div"],
            "season": m["season"],
            "date": m["date"],
            "result": m["result"],
            "over_2_5": (m["home_goals"] + m["away_goals"]) > 2.5,
            "source_1x2": src12,
            "margin_1x2": devig.overround(x12),
            "p_home": p12[:, 0],
            "p_draw": p12[:, 1],
            "p_away": p12[:, 2],
            "source_ou": src_ou,
            "margin_ou": devig.overround(ou),
            "p_over": pou[:, 0],
            "p_under": pou[:, 1],
        }
    ).reset_index(drop=True)


# --- Report sections ----------------------------------------------------------------


def _md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, float | np.floating):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def per_league_season(market: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (season, div), g in market.groupby(["season", "div"]):
        g12 = g[g["source_1x2"].notna()]
        y = scoring.result_index(g12["result"])
        s = scores(g12[["p_home", "p_draw", "p_away"]].to_numpy(), y)
        gou = g[g["source_ou"].notna()]
        ou_ll = (
            scoring.log_loss(
                gou[["p_over", "p_under"]].to_numpy(), (~gou["over_2_5"]).astype(int).to_numpy()
            ).mean()
            if len(gou)
            else np.nan
        )
        rows.append(
            {
                "Season": f"20{season[:2]}/{season[2:]}",
                "League": LEAGUE_NAMES[div],
                "Matches": len(g12),
                "Pinnacle %": round(100 * (g12["source_1x2"] == "pinnacle").mean()),
                "Margin %": 100 * g12["margin_1x2"].mean(),
                "1X2 log loss": s["log_loss"],
                "Brier": s["brier"],
                "RPS": s["rps"],
                "O/U log loss": ou_ll,
            }
        )
    return pd.DataFrame(rows)


def compare_methods(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The three de-vig methods on the same Pinnacle closing 1X2 lines.

    Returns overall scores, and calibration of low-probability outcomes (longshots), where
    the methods differ.
    """
    m = matches[matches["exclude_reason"].isna() & has_all(matches, "pin_close", ("h", "d", "a"))]
    x = odds(m, "pin_close", ("h", "d", "a"))
    y = scoring.result_index(m["result"])
    overall, calib = [], []
    hit = np.eye(3)[y].ravel()
    bins = [0, 0.10, 0.20, 0.30, 0.45, 0.60, 1.0]
    for name, method in devig.METHODS.items():
        p = method(x)
        overall.append({"Method": name, **{k: v for k, v in scores(p, y).items()}})
        cut = pd.cut(p.ravel(), bins)
        g = pd.DataFrame({"bin": cut, "p": p.ravel(), "hit": hit}).groupby("bin", observed=True)
        for b, grp in g:
            calib.append(
                {
                    "Method": name,
                    "Probability band": str(b),
                    "Outcomes": len(grp),
                    "Predicted %": 100 * grp["p"].mean(),
                    "Happened %": 100 * grp["hit"].mean(),
                }
            )
    calib = pd.DataFrame(calib)
    calib["Gap (pts)"] = calib["Predicted %"] - calib["Happened %"]
    return pd.DataFrame(overall), calib


def pinnacle_vs_betfair(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches[
        matches["exclude_reason"].isna()
        & has_all(matches, "pin_close", ("h", "d", "a"))
        & has_all(matches, "bfe_close", ("h", "d", "a"))
    ]
    y = scoring.result_index(m["result"])
    pin = devig.power(odds(m, "pin_close", ("h", "d", "a")))
    bfe = devig.power(odds(m, "bfe_close", ("h", "d", "a")))
    return pd.DataFrame(
        [
            {
                "Closing line": "Pinnacle",
                "Matches": len(m),
                "Margin %": 100
                * np.nanmean(devig.overround(odds(m, "pin_close", ("h", "d", "a")))),
                **scores(pin, y),
            },
            {
                "Closing line": "Betfair Exchange",
                "Matches": len(m),
                "Margin %": 100
                * np.nanmean(devig.overround(odds(m, "bfe_close", ("h", "d", "a")))),
                **scores(bfe, y),
            },
        ]
    ), float(np.abs(pin - bfe).mean() * 100)


def closing_vs_earlier(matches: pd.DataFrame) -> pd.DataFrame:
    """Pinnacle pre-closing vs closing on the same matches: the close should be sharper."""
    m = matches[
        matches["exclude_reason"].isna()
        & has_all(matches, "pin_close", ("h", "d", "a"))
        & has_all(matches, "pin_pre", ("h", "d", "a"))
    ]
    y = scoring.result_index(m["result"])
    rows = []
    for label, prefix in [("Pinnacle pre-closing", "pin_pre"), ("Pinnacle closing", "pin_close")]:
        p = devig.power(odds(m, prefix, ("h", "d", "a")))
        rows.append({"Line": label, "Matches": len(m), **scores(p, y)})
    return pd.DataFrame(rows)


def render(matches: pd.DataFrame, market: pd.DataFrame) -> str:
    overall_methods, calib = compare_methods(matches)
    pvb, mean_abs_diff = pinnacle_vs_betfair(matches)
    table = per_league_season(market)
    graded = market["source_1x2"].notna()
    y = scoring.result_index(market.loc[graded, "result"])
    total = scores(market.loc[graded, ["p_home", "p_draw", "p_away"]].to_numpy(), y)
    longshot = calib[calib["Probability band"] == "(0.0, 0.1]"][
        ["Method", "Outcomes", "Predicted %", "Happened %", "Gap (pts)"]
    ]

    return "\n".join(
        [
            "# Market baseline",
            "",
            f"The de-vigged closing line scores a 1X2 log loss of **{total['log_loss']:.4f}** over "
            f"{graded.sum():,} matches (RPS {total['rps']:.4f}, Brier {total['brier']:.4f}). "
            "This is the bar the models have to beat. Lower is better; always guessing "
            f"one third each would score {np.log(3):.4f}.",
            "",
            "Benchmark: Pinnacle closing odds where available (to 14 January 2026), Betfair "
            "Exchange closing after; margin removed with the power method. No-crowd and awarded "
            "matches excluded; matches with neither closing line are not graded.",
            "Regenerate with `uv run python -m soccer_model.evaluation.market_baseline`.",
            "",
            "## De-vig methods compared (Pinnacle closing 1X2)",
            "",
            _md(overall_methods),
            "",
            "Where they differ: outcomes priced at 10% or less (longshots).",
            "",
            _md(longshot, "{:.2f}"),
            "",
            "## Pinnacle vs Betfair Exchange (matches with both closing lines)",
            "",
            _md(pvb),
            "",
            f"Mean absolute difference between their probabilities: {mean_abs_diff:.2f} "
            "percentage points per outcome.",
            "",
            "## Closing vs pre-closing (Pinnacle)",
            "",
            _md(closing_vs_earlier(matches)),
            "",
            "## By league and season (benchmark close, power method)",
            "",
            _md(table),
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matches", type=Path, default=MATCHES_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    matches = pd.read_parquet(args.matches)
    market = build(matches)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    market.to_parquet(args.out, index=False)
    args.report.write_text(render(matches, market))
    print(f"wrote {args.out} ({len(market)} matches) and {args.report}")


if __name__ == "__main__":
    main()
