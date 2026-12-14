from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from soccer_model.models import xgb as x
from soccer_model.models.dixon_coles import outcome_probabilities, score_grid

FEATURES = Path("data/processed/features.parquet")


def test_outcome_probs_match_dixon_coles_grid():
    lam, mu, rho = np.array([1.6, 0.7]), np.array([1.1, 2.3]), -0.08
    got = x.outcome_probs(lam, mu, rho)
    for k in range(2):
        want = outcome_probabilities(score_grid(lam[k], mu[k], rho))
        assert got.loc[k, "p_home"] == pytest.approx(want["home"])
        assert got.loc[k, "p_draw"] == pytest.approx(want["draw"])
        assert got.loc[k, "p_over"] == pytest.approx(want["over_2_5"])


def test_fit_rho_recovers_simulated_value():
    rng = np.random.default_rng(0)
    n, rho = 20_000, -0.1
    lam, mu = rng.uniform(0.8, 2.0, n), rng.uniform(0.6, 1.6, n)
    # sample scores from the corrected grid
    g = np.arange(11)
    grid = poisson.pmf(g[None, :, None], lam[:, None, None]) * poisson.pmf(
        g[None, None, :], mu[:, None, None]
    )
    grid[:, 0, 0] *= 1 - lam * mu * rho
    grid[:, 0, 1] *= 1 + lam * rho
    grid[:, 1, 0] *= 1 + mu * rho
    grid[:, 1, 1] *= 1 - rho
    flat = grid.reshape(n, -1)
    flat /= flat.sum(axis=1, keepdims=True)
    k = (flat.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    hx, ay = np.divmod(k, 11)
    assert x.fit_rho(hx, ay, lam, mu) == pytest.approx(rho, abs=0.03)
    assert x.fit_rho(hx[:10], ay[:10], lam[:10], mu[:10]) == 0.0  # too few matches


def test_windows_restart_each_season():
    feats = pd.DataFrame(
        {
            "season": ["1516"] * 2 + ["1617"] * 2,
            "date": pd.to_datetime(["2015-08-08", "2016-05-15", "2016-08-13", "2016-09-01"]),
        }
    )
    w = x.refit_windows(feats, ["1516", "1617"], 28)
    assert w[0][0] == pd.Timestamp("2015-08-08")
    assert pd.Timestamp("2016-08-13") in [s for s, _ in w]


@pytest.mark.skipif(not FEATURES.exists(), reason="feature table not built")
def test_no_leakage_from_future_goals():
    """Change every goal from the cutoff on: predictions before it must not move."""
    f = pd.read_parquet(FEATURES)
    f = f[f["season"].isin(["1415", "1516", "1617"])]
    cfg = x.XgbConfig(n_estimators=50, n_jobs=4)
    cutoff = pd.Timestamp("2016-10-01")
    base = x.walk_forward(f, ["1617"], cfg, warmup=["1516"])
    g = f.copy()
    future = g["date"] >= cutoff
    g.loc[future, "goals_for"] = np.random.default_rng(0).integers(0, 7, future.sum())
    changed = x.walk_forward(g, ["1617"], cfg, warmup=["1516"])
    cols = ["match_id", "exp_home_goals", "exp_away_goals", "p_home", "p_draw", "p_away"]
    before = base[base["fit_date"] < cutoff][cols].reset_index(drop=True)
    after = changed[changed["fit_date"] < cutoff][cols].reset_index(drop=True)
    assert len(before) > 500
    pd.testing.assert_frame_equal(before, after)
    later = base["fit_date"] > cutoff
    assert not np.allclose(base.loc[later, "p_home"], changed.loc[later, "p_home"])
