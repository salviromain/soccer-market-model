"""The match table: one row per Football-Data match, with Understat xG joined on.

    data/processed/matches.parquet

- Football-Data is the spine (results, shots, odds); every one of its matches gets a row.
- Understat xG is joined through a reviewed team-name map (team_names.csv, committed).
- `exclude_reason` marks matches that models must skip (see docs/decisions.md):
  "no_crowd" (1 March 2020 to the end of 2020/21) and "awarded" (result decided off the pitch).

Run: uv run python -m soccer_model.ingest.matches
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import duckdb
import pandas as pd

from soccer_model.ingest import understat
from soccer_model.ingest.football_data import DEFAULT_ROOT as FD_ROOT

DEFAULT_OUT = Path("data/processed/matches.parquet")
TEAM_NAMES_CSV = Path(__file__).with_name("team_names.csv")

NO_CROWD_START = pd.Timestamp("2020-03-01")
NO_CROWD_SEASONS = {"1920", "2021"}

# Results decided off the pitch; found where Football-Data and Understat scores disagree.
AWARDED = {
    ("F1", "1617", "Bastia", "Lyon"),  # abandoned at half-time (fans attacked players), 0-3
    ("D1", "2425", "Union Berlin", "Bochum"),  # played 1-1, awarded 0-2 (lighter hit keeper)
    ("I1", "1617", "Sassuolo", "Pescara"),  # played 2-1, awarded 0-3 (ineligible player)
}

# Our column -> Football-Data columns to try in order (names changed over the years).
COLUMNS: dict[str, list[str]] = {
    "home_goals": ["FTHG"],
    "away_goals": ["FTAG"],
    "home_ht_goals": ["HTHG"],
    "away_ht_goals": ["HTAG"],
    "home_shots": ["HS"],
    "away_shots": ["AS"],
    "home_sot": ["HST"],
    "away_sot": ["AST"],
    "home_reds": ["HR"],
    "away_reds": ["AR"],
    # Pinnacle (benchmark until 14 Jan 2026)
    "pin_close_h": ["PSCH"],
    "pin_close_d": ["PSCD"],
    "pin_close_a": ["PSCA"],
    "pin_pre_h": ["PSH"],
    "pin_pre_d": ["PSD"],
    "pin_pre_a": ["PSA"],
    "pin_close_over": ["PC>2.5"],
    "pin_close_under": ["PC<2.5"],
    "pin_pre_over": ["P>2.5"],
    "pin_pre_under": ["P<2.5"],
    # Betfair Exchange (benchmark after that)
    "bfe_close_h": ["BFECH"],
    "bfe_close_d": ["BFECD"],
    "bfe_close_a": ["BFECA"],
    "bfe_pre_h": ["BFEH"],
    "bfe_pre_d": ["BFED"],
    "bfe_pre_a": ["BFEA"],
    "bfe_close_over": ["BFEC>2.5"],
    "bfe_close_under": ["BFEC<2.5"],
    "bfe_pre_over": ["BFE>2.5"],
    "bfe_pre_under": ["BFE<2.5"],
    # Best pre-closing price across bookmakers (the bet price)
    "best_pre_h": ["MaxH", "BbMxH"],
    "best_pre_d": ["MaxD", "BbMxD"],
    "best_pre_a": ["MaxA", "BbMxA"],
    "best_pre_over": ["Max>2.5", "BbMx>2.5"],
    "best_pre_under": ["Max<2.5", "BbMx<2.5"],
    # Bet365 pre-closing (one real bookmaker: a realism check on the best price)
    "b365_pre_h": ["B365H"],
    "b365_pre_d": ["B365D"],
    "b365_pre_a": ["B365A"],
    "b365_pre_over": ["B365>2.5"],
    "b365_pre_under": ["B365<2.5"],
    # Market average closing
    "avg_close_h": ["AvgCH"],
    "avg_close_d": ["AvgCD"],
    "avg_close_a": ["AvgCA"],
    # Football-Data's own xG (2026/27 onward; a different model from Understat's)
    "fd_home_xg": ["HxG"],
    "fd_away_xg": ["AxG"],
}

XG_COLUMNS = ["home_xg", "away_xg", "home_npxg", "away_npxg", "xg_source", "understat_id"]


# --- Football-Data ------------------------------------------------------------------


def read_football_data(root: Path = FD_ROOT, as_of: str | None = None) -> pd.DataFrame:
    """Latest snapshot of every league-season (on or before `as_of`), all columns as text."""
    pattern = (Path(root) / "*" / "*" / "????-??-??.csv").as_posix()
    as_of_filter = f"where snapshot <= '{as_of}'" if as_of else ""
    return duckdb.sql(
        f"""
        with raw as (
            select *, regexp_extract(filename, '(\\d{{4}}-\\d{{2}}-\\d{{2}})\\.csv$', 1) as snapshot
            from read_csv('{pattern}', hive_partitioning = true, hive_types_autocast = false,
                          union_by_name = true, all_varchar = true, filename = true)
            where HomeTeam is not null
        ),
        eligible as (select * from raw {as_of_filter})
        select * exclude (filename) from eligible
        qualify snapshot = max(snapshot) over (partition by season, div)
        """
    ).df()


def parse_date(value: str) -> pd.Timestamp:
    """Football-Data dates are dd/mm/yy up to 2016/17 and dd/mm/yyyy after."""
    return pd.to_datetime(value, format="%d/%m/%y" if len(value) == 8 else "%d/%m/%Y")


def clean_football_data(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "div": raw["Div"],
            "season": raw["season"],
            "date": raw["Date"].map(parse_date),
            "time_uk": raw["Time"] if "Time" in raw else pd.NA,
            "home_team": raw["HomeTeam"].str.strip(),
            "away_team": raw["AwayTeam"].str.strip(),
            "result": raw["FTR"],
            "fd_snapshot": raw["snapshot"],
        }
    )
    for name, candidates in COLUMNS.items():
        values = pd.Series(float("nan"), index=raw.index)
        for col in candidates:
            if col in raw:
                values = values.fillna(pd.to_numeric(raw[col], errors="coerce"))
        out[name] = values
    for col in ["home_goals", "away_goals"]:
        out[col] = out[col].astype("int64")
    return out


# --- Team names ---------------------------------------------------------------------


def infer_team_names(fd: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    """Guess the Understat name for each Football-Data team by matching date and score.

    Picked season by season, so a club renamed in Understat (Parma -> Parma Calcio 1913
    after the 2015 refounding) gets one row per name. Used to write team_names.csv, which
    is then reviewed and committed.
    """
    xg = xg.assign(date=xg["kickoff"].dt.normalize())
    pairs = []
    for shift in (0, -1, 1):  # kick-off dates can differ by a day between sources
        m = fd.assign(date=fd["date"] + pd.Timedelta(days=shift)).merge(
            xg,
            on=["div", "season", "date", "home_goals", "away_goals"],
            suffixes=("", "_us"),
        )
        for side in ("home", "away"):
            pairs.append(
                m[["div", "season", f"{side}_team", f"{side}_team_us"]].set_axis(
                    ["div", "season", "fd_name", "understat_name"], axis=1
                )
            )
    counts = pd.concat(pairs).value_counts().rename("evidence").reset_index()
    best = counts.sort_values("evidence").groupby(["div", "season", "fd_name"]).tail(1)
    merged = best.groupby(["div", "fd_name", "understat_name"], as_index=False)["evidence"].sum()
    return merged.sort_values(["div", "fd_name", "understat_name"]).reset_index(drop=True)


def load_team_names(path: Path = TEAM_NAMES_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


# --- Build --------------------------------------------------------------------------


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def exclude_reason(df: pd.DataFrame) -> pd.Series:
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    no_crowd = df["season"].isin(NO_CROWD_SEASONS) & (df["date"] >= NO_CROWD_START)
    reason[no_crowd] = "no_crowd"
    awarded = [
        (d, s, h, a) in AWARDED
        for d, s, h, a in zip(
            df["div"], df["season"], df["home_team"], df["away_team"], strict=True
        )
    ]
    reason[awarded] = "awarded"
    return reason


def build_matches(fd: pd.DataFrame, xg: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Football-Data rows with Understat xG joined on (div, season, home, away)."""
    options = names.groupby(["div", "fd_name"])["understat_name"].agg(list).to_dict()
    in_season = set(zip(xg["div"], xg["season"], xg["home_team"], strict=True)) | set(
        zip(xg["div"], xg["season"], xg["away_team"], strict=True)
    )

    def to_us(div: str, season: str, team: str) -> str | None:
        """The Understat name used that season (a club can have several over the years)."""
        names_for_team = options.get((div, team))
        if not names_for_team:
            return None
        for name in names_for_team:
            if (div, season, name) in in_season:
                return name
        return names_for_team[0]

    keyed = fd.assign(
        home_us=[
            to_us(d, s, t) for d, s, t in zip(fd["div"], fd["season"], fd["home_team"], strict=True)
        ],
        away_us=[
            to_us(d, s, t) for d, s, t in zip(fd["div"], fd["season"], fd["away_team"], strict=True)
        ],
    )
    unmapped = keyed.loc[keyed["home_us"].isna() | keyed["away_us"].isna()]
    if len(unmapped):
        teams = sorted(set(unmapped["home_team"]) | set(unmapped["away_team"]))
        raise ValueError(f"team names missing from team_names.csv: {teams}")

    us_side = xg.rename(
        columns={
            "home_team": "home_us",
            "away_team": "away_us",
            "home_goals": "us_home_goals",
            "away_goals": "us_away_goals",
            "kickoff": "us_kickoff",
        }
    )[
        [
            "div",
            "season",
            "home_us",
            "away_us",
            "us_home_goals",
            "us_away_goals",
            "us_kickoff",
            *XG_COLUMNS,
        ]
    ]
    if us_side.duplicated(["div", "season", "home_us", "away_us"]).any():
        raise ValueError("Understat has the same fixture twice in one season")

    out = keyed.merge(
        us_side, on=["div", "season", "home_us", "away_us"], how="left", validate="one_to_one"
    )
    out.insert(
        0,
        "match_id",
        [
            f"{d}-{s}-{slug(h)}-{slug(a)}"
            for d, s, h, a in zip(
                out["div"], out["season"], out["home_team"], out["away_team"], strict=True
            )
        ],
    )
    out["exclude_reason"] = exclude_reason(out)
    return (
        out.drop(columns=["home_us", "away_us"])
        .sort_values(["date", "div", "home_team"])
        .reset_index(drop=True)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fd-root", type=Path, default=FD_ROOT)
    parser.add_argument("--understat-root", type=Path, default=understat.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--write-team-names",
        action="store_true",
        help="re-infer team_names.csv from the data (review the diff!)",
    )
    args = parser.parse_args(argv)

    fd = clean_football_data(read_football_data(args.fd_root))
    xg = understat.xg_matches(args.understat_root)
    if args.write_team_names:
        infer_team_names(fd, xg).to_csv(TEAM_NAMES_CSV, index=False)
        print(f"wrote {TEAM_NAMES_CSV}")

    matches = build_matches(fd, xg, load_team_names())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(args.out, index=False)
    joined = matches["understat_id"].notna().sum()
    excluded = matches["exclude_reason"].value_counts().to_dict()
    print(f"wrote {args.out}: {len(matches)} matches, {joined} with Understat, excluded {excluded}")


if __name__ == "__main__":
    main()
