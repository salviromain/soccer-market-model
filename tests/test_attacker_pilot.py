import pandas as pd

from soccer_model.evaluation.attacker_pilot import FEATURES, pre_match_features


def test_attackers_use_earlier_dates_only_and_need_five_team_matches():
    dates = pd.date_range("2023-01-01", periods=7)
    games = pd.DataFrame(
        {
            "match_id": [str(i) for i in range(7)],
            "date": dates,
            "home_team": "A",
            "away_team": "B",
        }
    )
    players = pd.DataFrame(
        [
            {
                "match_id": str(i),
                "date": date,
                "team": team,
                "element": j,
                "position": "FWD",
                "minutes": 90,
                "xg": i / 10,
            }
            for i, date in enumerate(dates)
            for j, team in ((0, "A"), (1, "B"))
        ]
    )
    before = pre_match_features(games, players).set_index(["match_id", "team"])
    assert before.loc[("4", "A"), FEATURES].isna().all()
    assert before.loc[("5", "A"), FEATURES].notna().all()
    players.loc[players["date"].ge(dates[5]), "xg"] = 10
    after = pre_match_features(games, players).set_index(["match_id", "team"])
    pd.testing.assert_series_equal(before.loc[("5", "A")], after.loc[("5", "A")])
    assert before.loc[("6", "A"), "striker_form"] != after.loc[("6", "A"), "striker_form"]
