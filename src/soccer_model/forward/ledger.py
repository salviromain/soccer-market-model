"""Parse upcoming fixtures and score recorded forecasts against the closing line."""

from io import BytesIO

import numpy as np
import pandas as pd

from soccer_model.evaluation import scoring
from soccer_model.evaluation.market_baseline import build
from soccer_model.ingest.football_data import LEAGUES
from soccer_model.ingest.matches import slug

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
P12 = ["p_home", "p_draw", "p_away"]
POU = ["p_over", "p_under"]
KEY = ["div", "season", "home_team", "away_team"]


def upcoming(content: bytes, season: str, now: pd.Timestamp) -> pd.DataFrame:
    raw = pd.read_csv(BytesIO(content), encoding="utf-8-sig", dtype=str)
    raw = raw.loc[raw["Div"].isin(LEAGUES)]
    kickoff = (
        pd.to_datetime(
            raw["Date"] + " " + raw["Time"], dayfirst=True, format="mixed", errors="coerce"
        )
        .dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
    )
    fixtures = raw.rename(columns={"Div": "div", "HomeTeam": "home_team", "AwayTeam": "away_team"})
    fixtures = fixtures.assign(kickoff_utc=kickoff, season=season)
    for col in ("home_team", "away_team"):
        fixtures[col] = fixtures[col].str.strip()
    fixtures = (
        fixtures.loc[
            (kickoff > now) & (kickoff <= now + pd.Timedelta(days=7)),
            [*KEY, "kickoff_utc"],
        ]
        .dropna()
        .drop_duplicates()
    )
    if fixtures.duplicated(KEY).any():
        raise ValueError("Fixture feed contains conflicting kickoff times")
    return fixtures.assign(
        match_id=[
            f"{div}-{year}-{slug(home)}-{slug(away)}"
            for div, year, home, away in fixtures[KEY].itertuples(index=False, name=None)
        ]
    )


def settled_matches(ledger: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    results = build(matches)
    results = results.merge(
        matches[["match_id", "time_uk", "home_goals", "away_goals"]],
        on="match_id",
        validate="one_to_one",
    )
    games = ledger.merge(
        results, on="match_id", suffixes=("_model", "_market"), validate="one_to_one"
    )
    # Midnight is a conservative bound when the results file lacks a kickoff time.
    actual = (
        pd.to_datetime(
            games["date"].dt.strftime("%Y-%m-%d") + " " + games["time_uk"].fillna("00:00"),
            format="%Y-%m-%d %H:%M",
            errors="coerce",
        )
        .dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
    )
    kickoff = pd.to_datetime(games["kickoff_utc"], utc=True, format="mixed")
    published = pd.to_datetime(games["recorded_utc"], utc=True, format="mixed")
    return games.loc[(published < actual) & (published < kickoff)]


def evaluate(ledger: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    return score_settled(settled_matches(ledger, matches))


def score_settled(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for market, columns, source in (
        ("1X2", P12, "source_1x2"),
        ("Over/Under 2.5", POU, "source_ou"),
    ):
        subset = games.loc[games[source].notna()]
        if subset.empty:
            continue
        y = (
            scoring.result_index(subset["result"])
            if market == "1X2"
            else np.where(subset["over_2_5"], 0, 1)
        )
        row = {"market": market, "matches": len(subset)}
        for side in ("model", "market"):
            p = subset[[f"{col}_{side}" for col in columns]].to_numpy()
            for metric in ("log_loss", "brier", "rps"):
                row[f"{metric}_{side}"] = float(getattr(scoring, metric)(p, y).mean())
        rows.append(row)
    columns = ["market", "matches"] + [
        f"{metric}_{side}"
        for side in ("model", "market")
        for metric in ("log_loss", "brier", "rps")
    ]
    return pd.DataFrame(rows, columns=columns)
