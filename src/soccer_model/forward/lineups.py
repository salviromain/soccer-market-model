"""Capture both EPL starting XIs before kickoff and settle paired shadow forecasts."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from soccer_model.evaluation import scoring
from soccer_model.forward.ledger import P12, POU
from soccer_model.ingest import snapshots
from soccer_model.models.dixon_coles import outcome_probabilities, score_grid
from soccer_model.replay.evaluate import block_interval

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"
FORWARD = Path("reports/forward/forecasts.csv")
OUT = Path("reports/lineups")
MODEL = "epl_xi_regulars_v1"
# Same regulars-missing feature and fit as the offline pilot, frozen on 2022/23–2023/24.
COEF = 0.004899547466293567
EARLIEST = pd.Timedelta(minutes=90)
CUTOFF = pd.Timedelta(minutes=15)
TEAMS = {
    "Arsenal": "359",
    "Aston Villa": "362",
    "Bournemouth": "349",
    "Brentford": "337",
    "Brighton": "331",
    "Chelsea": "363",
    "Coventry": "388",
    "Crystal Palace": "384",
    "Everton": "368",
    "Fulham": "370",
    "Hull": "306",
    "Ipswich": "373",
    "Leeds": "357",
    "Liverpool": "364",
    "Man City": "382",
    "Man United": "360",
    "Newcastle": "361",
    "Nott'm Forest": "393",
    "Sunderland": "366",
    "Tottenham": "367",
}
RATE = ["exp_home_goals", "exp_away_goals", "rho"]
SCORE_COLUMNS = [
    "experiment",
    "market",
    "matches",
    "log_loss_baseline",
    "log_loss_lineup",
    "gap_low",
    "gap_high",
]


def fetch(path: str) -> dict:
    response = requests.get(
        f"{BASE}/{path}", timeout=12, headers={"User-Agent": snapshots.USER_AGENT}
    )
    response.raise_for_status()
    return response.json()


@cache
def summary(event_id: str) -> dict:
    return fetch(f"summary?event={event_id}")


@cache
def schedule(team: str, start_year: int) -> list[dict]:
    data = fetch(f"teams/{team}/schedule?season={start_year}")
    if data["season"]["year"] != start_year:
        raise ValueError("ESPN returned an unexpected season")
    return data["events"]


def team_ids(competition: dict) -> dict[str, str]:
    return {row["homeAway"]: row["team"]["id"] for row in competition["competitors"]}


def starters(data: dict, teams: dict[str, str]) -> dict[str, list[str]] | None:
    named = {}
    for roster in data.get("rosters", []):
        side = roster["homeAway"]
        if teams.get(side) != roster["team"]["id"] or not roster.get("formation"):
            return None
        ids = [p["athlete"]["id"] for p in roster.get("roster", []) if p.get("starter") is True]
        if len(ids) != 11 or len(set(ids)) != 11 or side in named:
            return None
        named[side] = sorted(ids)
    if set(named) != set(teams) or set(named["home"]) & set(named["away"]):
        return None
    return named


def uk_date(kickoff: pd.Timestamp) -> pd.Timestamp:
    return kickoff.tz_convert("Europe/London").normalize()


def previous_xis(team: str, year: int, kickoff: pd.Timestamp) -> dict[str, list[str]]:
    prior = [e for e in schedule(team, year) if uk_date(pd.Timestamp(e["date"])) < uk_date(kickoff)]
    events = sorted(prior, key=lambda e: pd.Timestamp(e["date"]))[-5:]
    xis = {}
    for event in events:
        game = summary(event["id"])
        comp = game["header"]["competitions"][0]
        if (
            game["header"]["id"] != event["id"]
            or game["header"]["season"]["year"] != year
            or comp["status"]["type"]["name"] != "STATUS_FULL_TIME"
            or uk_date(pd.Timestamp(comp["date"])) >= uk_date(kickoff)
        ):
            continue
        ids = team_ids(comp)
        sheet = starters(game, ids)
        if sheet:
            side = next((side for side, key in ids.items() if key == team), None)
            if side is not None:
                xis[event["id"]] = sheet[side]
    return xis


def regulars_missing(xi: list[str], history: dict[str, list[str]]) -> float:
    return sum(len(set(prior) - set(xi)) for prior in history.values()) / len(history)


def probabilities(home: float, away: float, rho: float) -> dict[str, float]:
    grid = score_grid(home, away, rho)
    if not np.isfinite(grid).all() or (grid < 0).any():
        raise ValueError("Invalid lineup scoreline grid")
    p = outcome_probabilities(grid)
    return dict(zip(P12 + POU, p.values(), strict=True))


def make_shadow(row, xi: dict, history: dict) -> dict:
    if any(len(history[side]) != 5 for side in ("home", "away")):
        return {"state": "missing_previous_xis"}
    home, away, rho = (getattr(row, field, None) for field in RATE)
    if any(pd.isna(value) for value in (home, away, rho)):
        return {"state": "baseline_rates_unavailable"}
    base = {key: getattr(row, key) for key in P12 + POU}
    if not np.allclose(
        list(probabilities(home, away, rho).values()), list(base.values()), atol=1e-10
    ):
        raise ValueError("Saved baseline probabilities do not match their scoring rates")
    missing = {side: regulars_missing(xi[side], history[side]) for side in xi}
    try:
        adjusted = probabilities(
            home * np.exp(COEF * missing["home"]), away * np.exp(COEF * missing["away"]), rho
        )
    except ValueError:
        return {"state": "invalid_adjusted_grid"}
    return {"state": "forecast", "regulars_missing": missing, "baseline": base, "lineup": adjusted}


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def save_rows(path: Path, rows: list[dict]) -> None:
    data = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode()
    if rows and (not path.exists() or path.read_bytes() != data):
        snapshots.write_atomic(path, data)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def collect(forecasts: pd.DataFrame, existing: list[dict], revision: str) -> list[dict]:
    now = utc_now()
    upcoming = forecasts.loc[
        forecasts["div"].eq("E0") & forecasts["kickoff_utc"].between(now + CUTOFF, now + EARLIEST)
    ]
    latest = {(r["match_id"], r["kickoff_utc"], r["experiment"]): r for r in existing}
    rows = []
    for day, group in upcoming.groupby(upcoming["kickoff_utc"].dt.strftime("%Y%m%d")):
        try:
            board = fetch(f"scoreboard?dates={day}")
        except requests.RequestException:
            print(f"Could not read ESPN scoreboard for {day}")
            continue
        fixtures = {
            (
                pd.Timestamp(e["date"]),
                tuple(team_ids(e["competitions"][0]).get(side) for side in ("home", "away")),
            ): e["id"]
            for e in board["events"]
        }
        for row in group.itertuples(index=False):
            expected = {"home": TEAMS.get(row.home_team), "away": TEAMS.get(row.away_team)}
            event = fixtures.get((row.kickoff_utc, tuple(expected.values())))
            if not event or None in expected.values():
                continue
            try:
                data = summary(event)
            except requests.RequestException:
                print(f"Could not read the starting XIs for {event}")
                continue
            observed = utc_now()
            competition = data["header"]["competitions"][0]
            if (
                data["header"]["id"] != event
                or pd.Timestamp(competition["date"]) != row.kickoff_utc
                or team_ids(competition) != expected
                or competition["status"]["type"]["name"] != "STATUS_SCHEDULED"
                or not row.recorded_utc < observed <= row.kickoff_utc - CUTOFF
            ):
                continue
            xi = starters(data, expected)
            if xi is None:
                continue
            kickoff = row.kickoff_utc.isoformat()
            previous = latest.get((row.match_id, kickoff, MODEL))
            if previous and previous["xi"] == xi and previous["state"] == "forecast":
                continue
            year = data["header"]["season"]["year"]
            try:
                history = {
                    side: previous_xis(team, year, row.kickoff_utc)
                    for side, team in expected.items()
                }
            except requests.RequestException:
                history = {"home": {}, "away": {}}
            shadow = make_shadow(row, xi, history)
            recorded = utc_now()
            if recorded > row.kickoff_utc - CUTOFF:
                continue
            if previous and previous["xi"] == xi and previous["state"] == shadow["state"]:
                continue
            rows.append(
                {
                    "match_id": row.match_id,
                    "event_id": event,
                    "kickoff_utc": kickoff,
                    "observed_utc": observed.isoformat(),
                    "recorded_utc": recorded.isoformat(),
                    "base_recorded_utc": row.recorded_utc.isoformat(),
                    "base_revision": row.revision,
                    "revision": revision,
                    "teams": expected,
                    "xi": xi,
                    "history": history,
                    "experiment": MODEL,
                    "coefficient": COEF,
                    **shadow,
                }
            )
    return rows


def settle(observations: list[dict], existing: list[dict]) -> list[dict]:
    known = {r["event_id"] for r in existing}
    results = []
    now = utc_now()
    for row in observations:
        event = row["event_id"]
        kickoff = pd.Timestamp(row["kickoff_utc"])
        if event in known or kickoff + pd.Timedelta(hours=1, minutes=45) > now:
            continue
        try:
            game = summary(event)
        except requests.RequestException:
            print(f"Could not check settlement for ESPN match {event}")
            continue
        comp = game["header"]["competitions"][0]
        if (
            game["header"]["id"] != event
            or comp["status"]["type"]["name"] != "STATUS_FULL_TIME"
            or pd.Timestamp(comp["date"]) != kickoff
            or team_ids(comp) != row["teams"]
        ):
            continue
        goals = {c["homeAway"]: int(c["score"]) for c in comp["competitors"]}
        results.append({"event_id": event, "kickoff_utc": row["kickoff_utc"], **goals})
        known.add(event)
    return results


def score(observations: list[dict], results: list[dict]) -> pd.DataFrame:
    latest = {}
    for row in sorted(observations, key=lambda r: r["recorded_utc"]):
        ko = pd.Timestamp(row["kickoff_utc"])
        if (
            pd.Timestamp(row["base_recorded_utc"])
            < pd.Timestamp(row["observed_utc"])
            <= pd.Timestamp(row["recorded_utc"])
            <= ko - CUTOFF
        ):
            latest[row["event_id"], row["kickoff_utc"], row["experiment"]] = row
    finals = {(r["event_id"], r["kickoff_utc"]): r for r in results}
    groups = {}
    for (event, kickoff, model), row in latest.items():
        result = finals.get((event, kickoff))
        if result and row["state"] == "forecast":
            groups.setdefault(model, []).append((row, result))
    metrics = []
    for model, pairs in groups.items():
        dates = pd.to_datetime(pd.Series([row["kickoff_utc"] for row, _ in pairs]), utc=True)
        home = np.array([r["home"] for _, r in pairs])
        away = np.array([r["away"] for _, r in pairs])
        for market, cols, y in (
            ("1X2", P12, np.select([home > away, home == away], [0, 1], default=2)),
            ("Over/Under 2.5", POU, (home + away <= 2).astype(int)),
        ):
            base, adjusted = (
                scoring.log_loss(np.array([[row[variant][c] for c in cols] for row, _ in pairs]), y)
                for variant in ("baseline", "lineup")
            )
            low, high = block_interval(dates, adjusted - base, np.ones(len(pairs))) or (None, None)
            metrics.append(
                dict(
                    zip(
                        SCORE_COLUMNS,
                        (model, market, len(pairs), base.mean(), adjusted.mean(), low, high),
                        strict=True,
                    )
                )
            )
    return pd.DataFrame(metrics, columns=SCORE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    forecasts = pd.read_csv(FORWARD)
    for field in ("kickoff_utc", "recorded_utc"):
        forecasts[field] = pd.to_datetime(forecasts[field], utc=True, format="mixed")
    observations = load_rows(args.out / "observations.jsonl")
    new = collect(forecasts, observations, args.revision)
    if not args.dry_run:
        save_rows(args.out / "observations.jsonl", observations + new)
    results = load_rows(args.out / "results.jsonl")
    added = settle(observations + new, results)
    scores = score(observations + new, results + added)
    print(f"{len(new)} new pre-kickoff observations, {len(added)} newly settled results")
    print(scores.to_string(index=False) if not scores.empty else "No paired scores yet")
    if not args.dry_run:
        save_rows(args.out / "results.jsonl", results + added)
        path = args.out / "scores.csv"
        content = scores.to_csv(index=False).encode()
        if not path.exists() or path.read_bytes() != content:
            snapshots.write_atomic(path, content)


if __name__ == "__main__":
    main()
