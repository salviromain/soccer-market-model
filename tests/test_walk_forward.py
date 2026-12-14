"""Walk-forward Dixon-Coles: promoted-team prior and no look-ahead."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models import dixon_coles as dc
from soccer_model.models import walk_forward as wf
from soccer_model.models.dixon_coles import DixonColes, TeamPrior


def ts_frame(rows):
    return pd.DataFrame(rows, columns=["div", "season", "team", "gf", "ga"])


def test_promoted_prior_falls_back_to_relegated_teams_without_history():
    ts = ts_frame(
        [
            ("E0", "1415", "A", 2.0, 1.0),
            ("E0", "1415", "B", 1.0, 1.0),
            ("E0", "1415", "Down", 0.5, 2.0),
            ("E0", "1516", "A", 2.0, 1.0),
            ("E0", "1516", "B", 1.0, 1.0),
            ("E0", "1516", "Up", 1.0, 1.5),
        ]
    )
    att, dfc, basis = wf.promoted_prior(ts, "1516")
    assert basis == "relegated"
    assert att == pytest.approx(np.log(0.5 / 1.5))  # Down scored 0.5 vs others' 1.5
    assert dfc == pytest.approx(np.log(2.0 / 1.0))


def test_promoted_prior_uses_only_earlier_seasons():
    ts = ts_frame(
        [
            ("E0", "1415", "A", 1.5, 1.0),
            ("E0", "1415", "B", 1.5, 1.0),
            ("E0", "1415", "C", 1.0, 1.0),
            ("E0", "1516", "A", 1.5, 1.0),
            ("E0", "1516", "B", 1.5, 1.0),
            ("E0", "1516", "Up", 0.75, 2.0),
            ("E0", "1617", "A", 1.5, 1.0),
            ("E0", "1617", "Up", 9.0, 0.0),
            ("E0", "1617", "New", 0.1, 9.0),
        ]
    )
    att, dfc, basis = wf.promoted_prior(ts, "1617")
    assert basis == "promoted"
    assert att == pytest.approx(np.log(0.75 / 1.5))  # 1516's promoted team only, not 1617
    assert dfc == pytest.approx(np.log(2.0 / 1.0))


def test_team_with_no_matches_sits_exactly_at_its_prior():
    rng = np.random.default_rng(0)
    teams = ["A", "B", "C", "D"]
    rows = [
        (h, a, rng.poisson(1.5), rng.poisson(1.1))
        for _ in range(30)
        for h in teams
        for a in teams
        if h != a
    ]
    df = pd.DataFrame(rows, columns=["home", "away", "hg", "ag"])
    prior = {"Up": TeamPrior(attack_offset=-0.3, defence_offset=0.2, strength=6.0)}
    m = DixonColes.fit(df.home, df.away, df.hg, df.ag, priors=prior, anchor=teams)
    r = m.ratings().set_index("team")
    assert r.loc["Up", "attack"] - r.loc[teams, "attack"].mean() == pytest.approx(-0.3, abs=1e-4)
    assert r.loc["Up", "defence"] - r.loc[teams, "defence"].mean() == pytest.approx(0.2, abs=1e-4)


def test_gradient_with_prior_and_shrinkage():
    rng = np.random.default_rng(3)
    n, k = 6, 80
    h, a = rng.integers(0, 5, k), rng.integers(0, 5, k)
    a = np.where(a == h, (a + 1) % 5, a)
    x, y = rng.poisson(1.4, k).astype(float), rng.poisson(1.1, k).astype(float)
    w = rng.uniform(0.1, 1, k)
    prior = (np.array([5]), np.array([-0.3]), np.array([0.2]), np.array([6.0]), np.arange(5))
    args = (h, a, x, y, w, n, prior, 0.5)
    theta = rng.normal(0, 0.2, 2 * n + 2)
    theta[-1] = -0.1
    _, analytic = dc.neg_log_lik(theta, *args)
    numeric = approx_fprime(theta, lambda t: dc.neg_log_lik(t, *args)[0], 1e-7)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-4)


has_data = Path(MATCHES_PATH).exists()


@pytest.mark.skipif(not has_data, reason="match table not built")
@pytest.mark.parametrize("xg_weight", [0.0, 0.5])
def test_editing_future_results_leaves_past_predictions_unchanged(xg_weight):
    matches = pd.read_parquet(MATCHES_PATH)
    league = matches[(matches["div"] == "E0") & (matches["season"] <= "1617")]
    cutoff = pd.Timestamp("2016-12-01")
    cfg = wf.Config(half_life_days=450, xg_weight=xg_weight)

    def run(df):
        return wf.walk_forward_league(df, wf.team_seasons(df), ["1516", "1617"], cfg)

    original = run(league)
    future = league["date"] >= cutoff
    edited = league.copy()
    edited.loc[future, ["home_goals", "away_goals"]] = edited.loc[
        future, ["away_goals", "home_goals"]
    ].to_numpy() + [5, 0]
    edited.loc[future, ["home_xg", "away_xg"]] = edited.loc[
        future, ["away_xg", "home_xg"]
    ].to_numpy()
    changed = run(edited)

    cols = ["match_id", "p_home", "p_draw", "p_away", "exp_home_goals", "exp_away_goals"]
    before = original[original["date"] < cutoff][cols].reset_index(drop=True)
    after = changed[changed["date"] < cutoff][cols].reset_index(drop=True)
    assert len(before) > 400
    pd.testing.assert_frame_equal(before, after)
    # sanity: the edit does change later predictions
    later = original[original["date"] >= cutoff + pd.Timedelta(days=7)]["p_home"].to_numpy()
    later_changed = changed[changed["date"] >= cutoff + pd.Timedelta(days=7)]["p_home"].to_numpy()
    assert not np.allclose(later, later_changed)


@pytest.mark.skipif(not has_data, reason="match table not built")
def test_locked_test_seasons_are_refused():
    with pytest.raises(SystemExit):
        wf.main(["--seasons", "2425"])
