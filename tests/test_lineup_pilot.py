import pandas as pd

from soccer_model.evaluation.lineup_pilot import announced_xis, lineup_features


def test_uses_latest_complete_prekickoff_announcement():
    team = pd.DataFrame([{"match_id": "a", "team": "A", "kickoff_time": "2024-05-01T19:00Z"}])
    versions = [
        ("2024-05-01T18:00Z", range(1, 12)),
        ("2024-05-01T18:40Z", range(2, 13)),
        ("2024-05-01T18:42Z", range(30, 39)),
        ("2024-05-01T18:59Z", range(3, 14)),
    ]
    items = pd.DataFrame(
        [
            {"match_id": "a", "team": "A", "element": p, "announced_at": time, "source": "sheet"}
            for time, xi in versions
            for p in xi
        ]
    )
    assert announced_xis(team, items)["element"].tolist() == list(range(2, 13))


def test_current_player_stats_do_not_change_lineup_features():
    dates = pd.date_range("2024-01-01", periods=6)
    games = pd.DataFrame([{"date": dates[-1], "match_id": "5", "home_team": "A", "away_team": "B"}])
    history = pd.DataFrame(
        [
            {
                "date": date,
                "match_id": str(i),
                "team": team,
                "element": offset + player,
                "starts": 1,
                "position": "MID",
                "xg": player / 20,
                "minutes": 90,
            }
            for i, date in enumerate(dates)
            for team, offset in (("A", 0), ("B", 100))
            for player in range(11)
        ]
    )
    xi = history.loc[history["match_id"].eq("5"), ["match_id", "team", "element"]].copy()
    xi.loc[xi["element"].eq(0), "element"] = 12
    original = lineup_features(games, history, xi)
    history.loc[history["date"].eq(dates[-1]), ["xg", "minutes"]] = 0
    pd.testing.assert_frame_equal(original, lineup_features(games, history, xi))
    assert original["regulars_missing"].tolist() == [1, 0]
