import numpy as np
import pandas as pd
import pytest

from soccer_model.forward import hot_streak
from soccer_model.forward.ledger import P12


def test_trigger_uses_only_earlier_matches_in_the_same_season(monkeypatch):
    dates = pd.date_range("2024-04-01", periods=3)
    form = pd.DataFrame(
        {"date": dates[:2], "season": "2324", "div": "E0", "team": "A", "hot_form": [0.1, 0.6]}
    )
    monkeypatch.setattr(hot_streak, "team_form", lambda _: form)
    fixtures = pd.DataFrame(
        {
            "date": [dates[1], dates[2], dates[2], dates[2]],
            "season": ["2324", "2324", "2425", "2324"],
            "div": "E0",
            "home_team": "A",
            "away_team": "B",
            "p_home": [0.65, 0.65, 0.65, 0.59],
            "p_away": 0.15,
        }
    )
    tagged = hot_streak.qualifying(pd.DataFrame(), fixtures)
    assert tagged["hot_streak_side"].tolist() == ["", "home", "", ""]


def test_adjust_preserves_the_ratio_between_other_outcomes():
    p = np.array([[0.65, 0.20, 0.15], [0.15, 0.20, 0.65]])
    adjusted = hot_streak.adjust(p, pd.Series(["home", "away"]), 1.15)
    np.testing.assert_allclose(adjusted.sum(axis=1), 1)
    assert adjusted[0, 0] == pytest.approx(0.65 * 1.15 / (0.65 * 1.15 + 0.35))
    assert adjusted[1, 2] == pytest.approx(adjusted[0, 0])
    assert adjusted[0, 1] / adjusted[0, 2] == pytest.approx(0.20 / 0.15)


def test_comparison_scores_only_settled_shadow_forecasts():
    games = pd.DataFrame(
        {
            "result": ["H", "A", None, "H"],
            "hot_streak_side": ["home", "away", "home", ""],
            "hot_streak_experiment": "test",
            "hot_streak_multiplier": 1.15,
        }
    )
    games[[f"{c}_model" for c in P12]] = [[0.65, 0.20, 0.15], [0.15, 0.20, 0.65]] * 2
    games[hot_streak.SHADOW] = [
        [0.68, 0.18, 0.14],
        [0.13, 0.17, 0.70],
        [0.68, 0.18, 0.14],
        [np.nan] * 3,
    ]
    rows = hot_streak.compare(games).set_index("favourite_side")
    assert rows["matches"].to_dict() == {"all": 2, "away": 1, "home": 1}
    assert rows.loc["home", "log_loss_baseline"] == pytest.approx(-np.log(0.65))
    assert rows.loc["home", "log_loss_adjusted"] == pytest.approx(-np.log(0.68))
    assert rows.loc["away", "log_loss_adjusted"] == pytest.approx(-np.log(0.70))
