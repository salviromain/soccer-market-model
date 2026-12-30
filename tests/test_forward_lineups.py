import pandas as pd
import pytest

from soccer_model.forward import lineups


def fake_feed(kickoff: pd.Timestamp):
    teams = {"home": "359", "away": "370"}
    competitors = [{"homeAway": side, "team": {"id": team}} for side, team in teams.items()]
    competition = {
        "date": kickoff.isoformat(),
        "competitors": competitors,
        "status": {"type": {"name": "STATUS_SCHEDULED"}},
    }
    board = {"events": [{"id": "7", "date": kickoff.isoformat(), "competitions": [competition]}]}
    data = {
        "header": {"id": "7", "season": {"year": 2026}, "competitions": [competition]},
        "rosters": [
            {
                **row,
                "formation": "4-3-3",
                "roster": [
                    {"starter": True, "athlete": {"id": str(player)}}
                    for player in range(offset, offset + 11)
                ],
            }
            for row, offset in zip(competitors, (0, 100), strict=True)
        ],
    }
    return board, data


def test_captures_only_in_time_and_scores_the_same_match(monkeypatch):
    kickoff = pd.Timestamp("2026-12-30T19:30Z")
    board, data = fake_feed(kickoff)
    monkeypatch.setattr(lineups, "fetch", lambda _: board)
    monkeypatch.setattr(lineups, "summary", lambda _: data)
    monkeypatch.setattr(
        lineups,
        "previous_xis",
        lambda *_: {str(i): [str(x) for x in range(20, 31)] for i in range(5)},
    )
    start = kickoff - pd.Timedelta(minutes=45)
    monkeypatch.setattr(lineups, "utc_now", lambda: start)
    fixtures = pd.DataFrame(
        [
            {
                "match_id": "ars-ful",
                "div": "E0",
                "home_team": "Arsenal",
                "away_team": "Fulham",
                "kickoff_utc": kickoff,
                "recorded_utc": kickoff - pd.Timedelta(days=2),
                "revision": "base",
                "exp_home_goals": 1.5,
                "exp_away_goals": 1.0,
                "rho": -0.05,
                **lineups.probabilities(1.5, 1.0, -0.05),
            }
        ]
    )
    rows = lineups.collect(fixtures, [], "collector")
    assert rows[0]["state"] == "forecast"
    assert rows[0]["regulars_missing"] == {"home": 11, "away": 11}
    assert not lineups.collect(fixtures, rows, "collector")
    result = [{"event_id": "7", "kickoff_utc": kickoff.isoformat(), "home": 2, "away": 1}]
    assert lineups.score(rows, result)["matches"].tolist() == [1, 1]
    assert (
        lineups.score(rows, result)["log_loss_lineup"].iloc[1]
        < (lineups.score(rows, result)["log_loss_baseline"].iloc[1])
    )
    # A response crossing the cutoff must produce no recorded observation.
    clock = iter([start, kickoff - pd.Timedelta(minutes=14)])
    monkeypatch.setattr(lineups, "utc_now", lambda: next(clock))
    assert not lineups.collect(fixtures, [], "collector")


def test_incomplete_or_non_starter_roster_is_skipped():
    _, sheet = fake_feed(pd.Timestamp("2026-12-30T19:30Z"))
    assert lineups.starters(sheet, {"home": "359", "away": "370"})
    sheet["rosters"][0]["roster"][0]["starter"] = False
    assert lineups.starters(sheet, {"home": "359", "away": "370"}) is None


def test_regulars_missing_matches_historical_definition():
    old = {"one": ["a", "b"], "two": ["a", "c"], "three": ["b", "d"]}
    assert lineups.regulars_missing(["a", "b"], old) == pytest.approx(2 / 3)
