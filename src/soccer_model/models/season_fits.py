"""Sanity check: fit Dixon-Coles to each league-season on its own and report the parameters.

Not a forecasting model (it sees the whole season); it shows the fitted numbers are sensible.
Writes docs/dixon_coles_season_fits.md.

Run: uv run python -m soccer_model.models.season_fits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.dixon_coles import DixonColes

DEFAULT_REPORT = Path("docs/dixon_coles_season_fits.md")
LEAGUES = {"E0": "EPL", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}


def season_fits(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    usable = matches[matches["exclude_reason"].isna()]
    for (season, div), g in usable.groupby(["season", "div"]):
        m = DixonColes.fit(g.home_team, g.away_team, g.home_goals, g.away_goals)
        r = m.ratings()
        best_def = r.sort_values("defence").iloc[0]
        rows.append(
            {
                "Season": f"20{season[:2]}/{season[2:]}",
                "League": LEAGUES[div],
                "Matches": m.n_matches,
                "Home advantage (x goals)": float(np.exp(m.home_advantage)),
                "rho": m.rho,
                "Best attack": r.iloc[0]["team"],
                "Best defence": best_def["team"],
            }
        )
    return pd.DataFrame(rows)


def render(fits: pd.DataFrame) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    cols = list(fits.columns)
    lines = [
        "# Dixon-Coles fitted to each league-season",
        "",
        "Sanity check, not a forecast: each row is fitted on that whole season. Home advantage "
        "is the multiplier on the home side's expected goals (1.25 = 25% more goals at home). "
        "rho below 0 means more 0-0 and 1-1 draws than independent goals would give. "
        "No-crowd and awarded matches excluded.",
        "",
        f"Median home advantage {fits['Home advantage (x goals)'].median():.3f}; "
        f"median rho {fits['rho'].median():.3f}; rho < 0 in "
        f"{(fits['rho'] < 0).sum()} of {len(fits)} league-seasons.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
        *["| " + " | ".join(fmt(v) for v in r) + " |" for r in fits.itertuples(index=False)],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matches", type=Path, default=MATCHES_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    fits = season_fits(pd.read_parquet(args.matches))
    args.report.write_text(render(fits))
    print(f"wrote {args.report} ({len(fits)} league-seasons)")


if __name__ == "__main__":
    main()
