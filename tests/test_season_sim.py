"""Season Monte Carlo: table arithmetic, fixtures, sanity of the simulation, no look-ahead."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.dixon_coles import DixonColes
from soccer_model.models.walk_forward import add_targets, team_seasons
from soccer_model.simulation import season as sim
from soccer_model.simulation.validate import checkpoint_dates

TEAMS = ["A", "B", "C", "D"]


def _played():
    return pd.DataFrame(
        {
            "home_team": ["A", "C"],
            "away_team": ["B", "D"],
            "home_goals": [2, 1],
            "away_goals": [0, 1],
        }
    )


def _state(attack, played=None):
    played = _played() if played is None else played
    model = DixonColes(
        teams=TEAMS,
        attack=np.asarray(attack, float),
        defence=-np.asarray(attack, float),
        home_advantage=0.25,
        rho=-0.05,
        log_likelihood=0.0,
        n_matches=0,
    )
    return sim.LeagueState(
        "E0", "2627", pd.Timestamp("2026-12-01"), TEAMS, model, played,
        sim.remaining_fixtures(TEAMS, played),
    )  # fmt: skip


def test_table_and_remaining_fixtures():
    t = sim.table(_played(), TEAMS)
    assert t.loc["A", "pts"] == 3 and t.loc["B", "pts"] == 0
    assert t.loc["C", "pts"] == 1 and t.loc["D", "pts"] == 1
    assert t.loc["A", "gf"] == 2 and t.loc["B", "ga"] == 2
    rest = sim.remaining_fixtures(TEAMS, _played())
    assert len(rest) == 4 * 3 - 2
    assert ("A", "B") not in set(zip(rest["home_team"], rest["away_team"], strict=True))
    assert ("B", "A") in set(zip(rest["home_team"], rest["away_team"], strict=True))


def test_simulation_points_add_up_and_strong_team_wins():
    state = _state([1.5, -0.5, -0.5, -0.5])
    sims = sim.simulate(state, n_sims=2000, rating_sd=0.1, seed=3)
    pts, pos = sims["points"], sims["position"]
    # each remaining match hands out 2 or 3 points; 2 already played gave 3 + 2
    total = pts.sum(axis=1) - 5
    assert ((total >= 2 * 10) & (total <= 3 * 10)).all()
    assert (np.sort(pos, axis=1) == np.arange(1, 5)).all()
    s = sim.summary(state, sims).set_index("team")
    assert s.loc["A", "p_title"] > 0.9
    assert s[["p_title"]].sum().item() == pytest.approx(1.0)
    assert s["p_top4"].sum() == pytest.approx(4.0)


def test_season_over_means_no_uncertainty():
    played = pd.DataFrame(
        [(h, a, 1, 0) for h in TEAMS for a in TEAMS if h != a],
        columns=["home_team", "away_team", "home_goals", "away_goals"],
    )
    state = _state([0, 0, 0, 0], played)
    assert state.remaining.empty
    sims = sim.simulate(state, n_sims=50)
    assert (sims["points"] == 9).all()  # every team won its three home games


def test_final_positions_tie_breaks_on_goal_difference():
    rows = pd.DataFrame(
        {
            "home_team": ["A", "B"],
            "away_team": ["C", "D"],
            "home_goals": [1, 3],
            "away_goals": [0, 0],
        }
    )
    pos = sim.final_positions(rows, TEAMS)
    assert pos["B"] == 1 and pos["A"] == 2


def test_checkpoint_dates_split_the_season():
    rows = pd.DataFrame({"date": pd.date_range("2025-08-01", periods=100, freq="D")})
    d = checkpoint_dates(rows)
    assert [(rows["date"] < x).sum() for x in d] == [25, 50, 75]


has_data = Path(MATCHES_PATH).exists()


@pytest.mark.skipif(not has_data, reason="match table not built")
def test_future_results_do_not_change_the_ratings():
    matches = pd.read_parquet(MATCHES_PATH)
    league = matches[(matches["div"] == "E0") & (matches["season"] <= "1617")]
    as_of = pd.Timestamp("2016-12-01")
    edited = league.copy()
    future = edited["date"] >= as_of
    edited.loc[future, "home_goals"] += 4

    def fit(df):
        return sim.league_state(add_targets(df, sim.SIM_CONFIG), team_seasons(df), "1617", as_of)

    a, b = fit(league), fit(edited)
    np.testing.assert_allclose(a.model.attack, b.model.attack)
    pd.testing.assert_frame_equal(a.remaining, b.remaining)
    assert len(a.played) == (league["season"].eq("1617") & ~future).sum()
