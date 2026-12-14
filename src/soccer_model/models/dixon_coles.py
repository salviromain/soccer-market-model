"""Dixon-Coles (1997): a team-strength model for football scores.

Each team has an attack and a defence rating; the home side gets a home advantage:

    home goals ~ Poisson(lambda),  lambda = exp(home + attack[home] + defence[away])
    away goals ~ Poisson(mu),      mu     = exp(attack[away] + defence[home])

Higher attack = scores more; higher defence = concedes more (a bad defence). Attacks are
centred on zero, so ratings read as "relative to an average team in the data".

Independent Poisson goals get low scores slightly wrong (too few draws), so Dixon-Coles
reweights 0-0, 1-0, 0-1 and 1-1 by tau, controlled by rho (usually small and negative,
which adds 0-0s and 1-1s).

Fitted by maximum likelihood with an analytic gradient; each match can carry a weight
(used for time decay on Day 7).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

MAX_GOALS = 10
RHO_BOUNDS = (-0.3, 0.3)


@dataclass
class DixonColes:
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    home_advantage: float
    rho: float
    log_likelihood: float
    n_matches: int

    # --- Fitting --------------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        home_teams: pd.Series | np.ndarray,
        away_teams: pd.Series | np.ndarray,
        home_goals: pd.Series | np.ndarray,
        away_goals: pd.Series | np.ndarray,
        weights: pd.Series | np.ndarray | None = None,
    ) -> DixonColes:
        home_teams, away_teams = np.asarray(home_teams), np.asarray(away_teams)
        teams = sorted(set(home_teams) | set(away_teams))
        index = {t: i for i, t in enumerate(teams)}
        h = np.array([index[t] for t in home_teams])
        a = np.array([index[t] for t in away_teams])
        x = np.asarray(home_goals, dtype=float)
        y = np.asarray(away_goals, dtype=float)
        w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        n = len(teams)

        theta0 = np.concatenate([np.zeros(2 * n), [0.25, -0.05]])
        bounds = [(None, None)] * (2 * n + 1) + [RHO_BOUNDS]
        res = minimize(
            neg_log_lik,
            theta0,
            args=(h, a, x, y, w, n),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not res.success:
            raise RuntimeError(f"Dixon-Coles fit did not converge: {res.message}")
        att, dfc, home, rho = _unpack(res.x, n)
        # Full log-likelihood, including the goals' factorial terms the optimiser can skip.
        log_lik = -res.fun - (w * (gammaln(x + 1) + gammaln(y + 1))).sum()
        return cls(teams, att, dfc, float(home), float(rho), float(log_lik), len(x))

    # --- Predicting -----------------------------------------------------------------

    def expected_goals(self, home_team: str, away_team: str) -> tuple[float, float]:
        i, j = self.teams.index(home_team), self.teams.index(away_team)
        lam = np.exp(self.home_advantage + self.attack[i] + self.defence[j])
        mu = np.exp(self.attack[j] + self.defence[i])
        return float(lam), float(mu)

    def score_grid(self, home_team: str, away_team: str) -> np.ndarray:
        """P(home scores i, away scores j) for i, j = 0..MAX_GOALS; sums to 1."""
        lam, mu = self.expected_goals(home_team, away_team)
        return score_grid(lam, mu, self.rho)

    def ratings(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"team": self.teams, "attack": self.attack, "defence": self.defence}
        ).sort_values("attack", ascending=False, ignore_index=True)


def _unpack(theta: np.ndarray, n: int):
    att = theta[:n] - theta[:n].mean()  # centre attacks: ratings are relative
    return att, theta[n : 2 * n], theta[2 * n], theta[2 * n + 1]


def neg_log_lik(theta, h, a, x, y, w, n):
    """Weighted negative log-likelihood (without factorial constants) and its gradient.

    theta = [attack (n), defence (n), home advantage, rho]; h, a = team indices.
    """
    att, dfc, home, rho = _unpack(theta, n)
    eta_h = home + att[h] + dfc[a]
    eta_a = att[a] + dfc[h]
    lam, mu = np.exp(eta_h), np.exp(eta_a)
    tau, dtau = _tau_and_grads(x, y, lam, mu, rho)
    ll = w * (np.log(tau) + x * eta_h - lam + y * eta_a - mu)
    # d/d eta_h and d/d eta_a of each match's log-likelihood, then of rho
    g_h = w * (x - lam + dtau[0] / tau)
    g_a = w * (y - mu + dtau[1] / tau)
    g_rho = (w * dtau[2] / tau).sum()
    g_att = np.bincount(h, g_h, n) + np.bincount(a, g_a, n)
    g_att = g_att - g_att.mean()  # gradient through the centring
    g_dfc = np.bincount(a, g_h, n) + np.bincount(h, g_a, n)
    grad = np.concatenate([g_att, g_dfc, [g_h.sum(), g_rho]])
    return -ll.sum(), -grad


def _tau_and_grads(x, y, lam, mu, rho):
    """Low-score correction tau and its derivatives w.r.t. eta_h (log lam), eta_a, rho."""
    tau = np.ones_like(lam)
    d_eh, d_ea, d_rho = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
    s00 = (x == 0) & (y == 0)
    s01 = (x == 0) & (y == 1)
    s10 = (x == 1) & (y == 0)
    s11 = (x == 1) & (y == 1)
    tau[s00] = 1 - lam[s00] * mu[s00] * rho
    d_eh[s00] = d_ea[s00] = -lam[s00] * mu[s00] * rho
    d_rho[s00] = -lam[s00] * mu[s00]
    tau[s01] = 1 + lam[s01] * rho
    d_eh[s01] = lam[s01] * rho
    d_rho[s01] = lam[s01]
    tau[s10] = 1 + mu[s10] * rho
    d_ea[s10] = mu[s10] * rho
    d_rho[s10] = mu[s10]
    tau[s11] = 1 - rho
    d_rho[s11] = -1.0
    return np.clip(tau, 1e-10, None), (d_eh, d_ea, d_rho)


def score_grid(lam: float, mu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    goals = np.arange(max_goals + 1)
    grid = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
    grid[0, 0] *= 1 - lam * mu * rho
    grid[0, 1] *= 1 + lam * rho
    grid[1, 0] *= 1 + mu * rho
    grid[1, 1] *= 1 - rho
    return grid / grid.sum()


def outcome_probabilities(grid: np.ndarray) -> dict[str, float]:
    """Home/draw/away and Over/Under 2.5 from a score grid."""
    i, j = np.indices(grid.shape)
    return {
        "home": float(grid[i > j].sum()),
        "draw": float(grid[i == j].sum()),
        "away": float(grid[i < j].sum()),
        "over_2_5": float(grid[i + j > 2].sum()),
        "under_2_5": float(grid[i + j <= 2].sum()),
    }
