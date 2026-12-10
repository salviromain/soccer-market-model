"""Odds coverage per league-season in the raw Football-Data snapshots.

Answers: for each league and season, what share of matches has the odds we grade against
(the benchmark) and the odds we would bet at? See docs/decisions.md for why these groups.

Run: uv run python -m soccer_model.ingest.coverage
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from soccer_model.ingest.football_data import DEFAULT_ROOT, LEAGUES

DEFAULT_OUT = Path("docs/football_data_coverage.md")

# Each group lists alternative column sets: a match is covered if every column of at least
# one alternative is filled. Alternatives exist because Football-Data renamed columns over time.
ODDS_GROUPS: dict[str, list[list[str]]] = {
    "Pinnacle closing 1X2 (benchmark to Jan 2026)": [["PSCH", "PSCD", "PSCA"]],
    "Pinnacle closing O/U 2.5": [["PC>2.5", "PC<2.5"]],
    "Betfair Exchange closing 1X2 (benchmark from Jan 2026)": [["BFECH", "BFECD", "BFECA"]],
    "Betfair Exchange closing O/U 2.5": [["BFEC>2.5", "BFEC<2.5"]],
    "Best price pre-closing 1X2 (bet price)": [
        ["MaxH", "MaxD", "MaxA"],
        ["BbMxH", "BbMxD", "BbMxA"],
    ],
    "Best price pre-closing O/U 2.5 (bet price)": [
        ["Max>2.5", "Max<2.5"],
        ["BbMx>2.5", "BbMx<2.5"],
    ],
}


def _quote(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


def _covered_expr(alternatives: list[list[str]], available: set[str]) -> str:
    """SQL boolean: true when any alternative column set is fully non-null."""
    usable = [alt for alt in alternatives if set(alt) <= available]
    if not usable:
        return "false"
    return " or ".join(
        "(" + " and ".join(f"{_quote(c)} is not null" for c in alt) + ")" for alt in usable
    )


def coverage_table(root: Path = DEFAULT_ROOT, as_of: str | None = None) -> pd.DataFrame:
    """One row per (season, div): match count and % of matches covered per odds group.

    Uses the latest snapshot of each file on or before `as_of` (ISO date), or the latest overall.
    """
    pattern = (Path(root) / "*" / "*" / "????-??-??.csv").as_posix()
    con = duckdb.connect()
    con.execute(
        f"""
        create view raw as
        select *, regexp_extract(filename, '(\\d{{4}}-\\d{{2}}-\\d{{2}})\\.csv$', 1) as snapshot
        from read_csv('{pattern}', hive_partitioning = true, hive_types_autocast = false,
                      union_by_name = true,
                      all_varchar = true, filename = true)
        where HomeTeam is not null
        """
    )
    available = {row[0] for row in con.execute("describe raw").fetchall()}

    as_of_filter = f"where snapshot <= '{as_of}'" if as_of else ""
    shares = ",\n".join(
        f"round(100 * avg(({_covered_expr(alts, available)})::int), 1) as {_quote(name)}"
        for name, alts in ODDS_GROUPS.items()
    )
    return con.execute(
        f"""
        with eligible as (select * from raw {as_of_filter}),
        latest as (
            select * from eligible
            qualify snapshot = max(snapshot) over (partition by season, div)
        )
        select season, div as "div", max(snapshot) as snapshot, count(*) as matches,
            {shares}
        from latest
        group by season, div
        order by season, div
        """
    ).df()


def _grid(table: pd.DataFrame, value: str) -> pd.DataFrame:
    """Seasons as rows, leagues as columns (in LEAGUES order)."""
    grid = table.pivot(index="season", columns="div", values=value)
    grid = grid[[d for d in LEAGUES if d in grid.columns]]
    grid.index = [f"20{s[:2]}/{s[2:]}" for s in grid.index]
    return grid


def _markdown(df: pd.DataFrame, fmt) -> str:
    header = "| Season | " + " | ".join(df.columns) + " |"
    sep = "|---|" + "---:|" * len(df.columns)
    rows = [
        f"| {idx} | " + " | ".join("" if pd.isna(v) else fmt(v) for v in row) + " |"
        for idx, row in zip(df.index, df.to_numpy(), strict=True)
    ]
    return "\n".join([header, sep, *rows])


def render_markdown(table: pd.DataFrame) -> str:
    snapshots = sorted(table["snapshot"].unique())
    lines = [
        "# Football-Data odds coverage",
        "",
        "Share of matches (%) with every price filled, per league and season.",
        f"Built from raw snapshots dated {', '.join(snapshots)} (UTC).",
        "Regenerate with `uv run python -m soccer_model.ingest.coverage`.",
        "",
        "Leagues: " + ", ".join(f"{k} = {v}" for k, v in LEAGUES.items()) + ".",
        "",
        "## Matches",
        "",
        _markdown(_grid(table, "matches"), lambda v: f"{int(v)}"),
    ]
    for name in ODDS_GROUPS:
        lines += ["", f"## {name}", "", _markdown(_grid(table, name), lambda v: f"{v:g}")]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--as-of", help="use snapshots on or before this ISO date")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    table = coverage_table(args.root, args.as_of)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(table))
    print(f"wrote {args.out} ({len(table)} league-seasons)")


if __name__ == "__main__":
    main()
