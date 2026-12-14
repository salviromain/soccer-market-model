"""Dixon-Coles: gradient, recovery of known ratings, and agreement with penaltyblog."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from soccer_model.models import dixon_coles as dc
from soccer_model.models.dixon_coles import DixonColes, outcome_probabilities, score_grid

TRUE_HOME, TRUE_RHO = 0.25, -0.08


def simulate_league(n_teams=20, seasons=8, seed=0):
    """Double round-robin seasons with known ratings; low scores reweighted by tau."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    attack = rng.normal(0, 0.3, n_teams)
    attack -= attack.mean()
    defence = rng.normal(0, 0.25, n_teams)
    rows = []
    for _ in range(seasons):
        for i in range(n_teams):
            for j in range(n_teams):
                if i == j:
                    continue
                lam = np.exp(TRUE_HOME + attack[i] + defence[j])
                mu = np.exp(attack[j] + defence[i])
                grid = score_grid(lam, mu, TRUE_RHO)
                k = rng.choice(grid.size, p=grid.ravel())
                rows.append((teams[i], teams[j], *divmod(k, grid.shape[1])))
    df = pd.DataFrame(rows, columns=["home_team", "away_team", "home_goals", "away_goals"])
    return df, attack, defence


@pytest.fixture(scope="module")
def league():
    return simulate_league()


def fit(df, weights=None):
    return DixonColes.fit(df.home_team, df.away_team, df.home_goals, df.away_goals, weights)


def test_gradient_matches_finite_differences(league):
    df, _, _ = league
    df = df.head(300)
    teams = sorted(set(df.home_team) | set(df.away_team))
    idx = {t: i for i, t in enumerate(teams)}
    h, a = df.home_team.map(idx).to_numpy(), df.away_team.map(idx).to_numpy()
    x, y = df.home_goals.to_numpy(float), df.away_goals.to_numpy(float)
    w = np.linspace(0.2, 1.0, len(df))
    n = len(teams)
    theta = np.random.default_rng(1).normal(0, 0.2, 2 * n + 2)
    theta[-1] = -0.1
    args = (h, a, x, y, w, n)
    _, analytic = dc.neg_log_lik(theta, *args)
    numeric = approx_fprime(theta, lambda t: dc.neg_log_lik(t, *args)[0], 1e-7)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-4)


def test_recovers_known_ratings(league):
    df, attack, defence = league
    model = fit(df)
    order = [int(t[1:]) for t in model.teams]
    assert model.home_advantage == pytest.approx(TRUE_HOME, abs=0.04)
    assert model.rho == pytest.approx(TRUE_RHO, abs=0.04)
    assert np.corrcoef(model.attack, attack[order])[0, 1] > 0.9
    assert np.abs(model.attack - attack[order]).mean() < 0.1
    # defence matches up to the constant absorbed by attack's centring
    assert np.corrcoef(model.defence, defence[order])[0, 1] > 0.9
    shift = (model.defence - defence[order]).mean()
    assert np.abs(model.defence - shift - defence[order]).mean() < 0.1


def test_zero_weight_matches_are_ignored(league):
    df, _, _ = league
    df = df.head(760)
    w = np.r_[np.ones(380), np.zeros(380)]
    full = fit(df, w)
    first = fit(df.head(380))
    assert full.home_advantage == pytest.approx(first.home_advantage, abs=1e-5)
    assert full.rho == pytest.approx(first.rho, abs=1e-5)


def test_grid_and_outcomes_are_consistent():
    grid = score_grid(1.6, 1.1, -0.08)
    assert grid.sum() == pytest.approx(1.0)
    p = outcome_probabilities(grid)
    assert p["home"] + p["draw"] + p["away"] == pytest.approx(1.0)
    assert p["over_2_5"] + p["under_2_5"] == pytest.approx(1.0)
    assert p["home"] > p["away"]


def test_negative_rho_adds_draws():
    plain = outcome_probabilities(score_grid(1.4, 1.2, 0.0))["draw"]
    corrected = outcome_probabilities(score_grid(1.4, 1.2, -0.1))["draw"]
    assert corrected > plain


def test_matches_penaltyblog(league):
    """Same model, same data: penaltyblog (with its numerical gradient, which converges
    fully; its default analytic-gradient fit stops slightly short) must agree."""
    pb = pytest.importorskip("penaltyblog")
    df, _, _ = league
    df = df.head(380)
    ours = fit(df)
    theirs = pb.models.DixonColesGoalModel(df.home_goals, df.away_goals, df.home_team, df.away_team)
    theirs.fit(use_gradient=False, minimizer_options={"maxiter": 20000, "ftol": 1e-12})
    params = theirs.get_params()
    assert ours.home_advantage == pytest.approx(params["home_advantage"], abs=1e-3)
    assert ours.rho == pytest.approx(params["rho"], abs=1e-3)
    assert ours.log_likelihood == pytest.approx(theirs.loglikelihood, abs=1e-2)
    for h, a in df[["home_team", "away_team"]].head(40).itertuples(index=False):
        mine = outcome_probabilities(ours.score_grid(h, a))
        g = theirs.predict(h, a)
        np.testing.assert_allclose(
            [mine["home"], mine["draw"], mine["away"]], g.home_draw_away, atol=1e-3
        )


def test_gradient_with_separate_targets(league):
    df, _, _ = league
    df = df.head(300)
    teams = sorted(set(df.home_team) | set(df.away_team))
    idx = {t: i for i, t in enumerate(teams)}
    h, a = df.home_team.map(idx).to_numpy(), df.away_team.map(idx).to_numpy()
    x, y = df.home_goals.to_numpy(float), df.away_goals.to_numpy(float)
    rng = np.random.default_rng(2)
    xt, yt = x * 0.5 + rng.uniform(0, 2, len(x)), y * 0.5 + rng.uniform(0, 2, len(y))
    n = len(teams)
    theta = rng.normal(0, 0.2, 2 * n + 2)
    theta[-1] = -0.1
    args = (h, a, x, y, np.ones(len(x)), n, None, 0.0, xt, yt)
    _, analytic = dc.neg_log_lik(theta, *args)
    numeric = approx_fprime(theta, lambda t: dc.neg_log_lik(t, *args)[0], 1e-7)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-4)


def test_fitting_to_expected_goals_recovers_ratings_closely():
    """xG's promise in its purest form: a target with no finishing luck pins ratings down
    far better than goals do (same matches, same scores for the low-score correction)."""
    df, attack, defence = simulate_league(seasons=1, seed=3)
    idx = {f"T{i:02d}": i for i in range(len(attack))}
    hi, ai = df.home_team.map(idx), df.away_team.map(idx)
    lam = np.exp(TRUE_HOME + attack[hi] + defence[ai])
    mu = np.exp(attack[ai] + defence[hi])
    goals = fit(df)
    exp = DixonColes.fit(
        df.home_team,
        df.away_team,
        df.home_goals,
        df.away_goals,
        home_target=lam,
        away_target=mu,
    )
    order = [int(t[1:]) for t in goals.teams]
    err_goals = np.abs(goals.attack - attack[order]).mean()
    err_exp = np.abs(exp.attack - attack[order]).mean()
    assert err_exp < 0.01 < err_goals
    same = DixonColes.fit(
        df.home_team,
        df.away_team,
        df.home_goals,
        df.away_goals,
        home_target=df.home_goals,
        away_target=df.away_goals,
    )
    assert same.attack == pytest.approx(goals.attack)
