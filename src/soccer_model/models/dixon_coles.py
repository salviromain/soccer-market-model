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
ETA_CAP = 5.0
TAU_FLOOR = 0.01


@dataclass(frozen=True)
class TeamPrior:
    """Where to start a team with little or no data (e.g. just promoted).

    Both offsets are relative to the average of the anchor teams (by default every team
    without a prior; in practice this season's established teams), in log goals:
    attack_offset = log(goals scored / anchor average), defence_offset = log(goals conceded /
    anchor average). strength: roughly how many matches the prior is worth; the team's own
    results take over as they accumulate.
    """

    attack_offset: float
    defence_offset: float
    strength: float = 6.0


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
        priors: dict[str, TeamPrior] | None = None,
        anchor: list[str] | None = None,
        shrinkage: float = 0.0,
        home_target: pd.Series | np.ndarray | None = None,
        away_target: pd.Series | np.ndarray | None = None,
    ) -> DixonColes:
        """Fit by weighted maximum likelihood. Teams in `priors` are pulled towards their
        prior relative to the `anchor` teams (and can be rated with no matches at all).

        `shrinkage` > 0 pulls every rating lightly towards average (worth roughly that many
        matches per team). It keeps fits stable when old matches carry almost no weight;
        0 is plain maximum likelihood.

        `home_target` / `away_target` (optional) replace the goals in the scoring-rate part
        of the likelihood, e.g. a blend of goals and xG. The low-score correction still uses
        the real score, which is what it describes.
        """
        home_teams, away_teams = np.asarray(home_teams), np.asarray(away_teams)
        priors = priors or {}
        teams = sorted(set(home_teams) | set(away_teams) | set(priors))
        index = {t: i for i, t in enumerate(teams)}
        h = np.array([index[t] for t in home_teams])
        a = np.array([index[t] for t in away_teams])
        x = np.asarray(home_goals, dtype=float)
        y = np.asarray(away_goals, dtype=float)
        xt = x if home_target is None else np.asarray(home_target, dtype=float)
        yt = y if away_target is None else np.asarray(away_target, dtype=float)
        w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        n = len(teams)
        prior = _prior_arrays(priors, index, n, anchor)

        theta0 = np.concatenate([np.zeros(2 * n), [0.25, -0.05]])
        bounds = [(None, None)] * (2 * n + 1) + [RHO_BOUNDS]
        res = minimize(
            neg_log_lik,
            theta0,
            args=(h, a, x, y, w, n, prior, shrinkage, xt, yt),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not res.success:
            raise RuntimeError(f"Dixon-Coles fit did not converge: {res.message}")
        att, dfc, home, rho = _unpack(res.x, n)
        # Full log-likelihood (without the prior penalty), including factorial terms.
        data_nll, _ = neg_log_lik(res.x, h, a, x, y, w, n, xt=xt, yt=yt)
        log_lik = -data_nll - (w * (gammaln(xt + 1) + gammaln(yt + 1))).sum()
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


def _prior_arrays(priors, index, n, anchor):
    if not priors:
        return None
    idx = np.array([index[t] for t in priors])
    if anchor is None:
        others = np.setdiff1d(np.arange(n), idx)
    else:
        others = np.array([index[t] for t in anchor if t in index and t not in priors])
    if len(others) == 0:
        raise ValueError("no anchor teams: nothing to measure the prior offsets against")
    return (
        idx,
        np.array([p.attack_offset for p in priors.values()]),
        np.array([p.defence_offset for p in priors.values()]),
        np.array([p.strength for p in priors.values()]),
        others,
    )


def neg_log_lik(theta, h, a, x, y, w, n, prior=None, shrinkage=0.0, xt=None, yt=None):
    """Weighted negative log-likelihood (without factorial constants) and its gradient,
    plus a quadratic penalty pulling teams with a prior towards it.

    theta = [attack (n), defence (n), home advantage, rho]; h, a = team indices.
    x, y = goals (used by the low-score correction); xt, yt = what the scoring rates are
    fitted to (default: the goals themselves).
    """
    xt = x if xt is None else xt
    yt = y if yt is None else yt
    att, dfc, home, rho = _unpack(theta, n)
    raw_h = home + att[h] + dfc[a]
    raw_a = att[a] + dfc[h]
    # Cap log-rates far outside football (exp(5) = 148 goals) so a wild trial step in the
    # line search returns a finite value; real fits never get near the cap.
    eta_h, eta_a = np.clip(raw_h, -ETA_CAP, ETA_CAP), np.clip(raw_a, -ETA_CAP, ETA_CAP)
    lam, mu = np.exp(eta_h), np.exp(eta_a)
    tau, dtau = _tau_and_grads(x, y, lam, mu, rho)
    ll = w * (np.log(tau) + xt * eta_h - lam + yt * eta_a - mu)
    # d/d eta_h and d/d eta_a of each match's log-likelihood, then of rho
    g_h = w * (xt - lam + dtau[0] / tau) * (np.abs(raw_h) < ETA_CAP)
    g_a = w * (yt - mu + dtau[1] / tau) * (np.abs(raw_a) < ETA_CAP)
    g_rho = (w * dtau[2] / tau).sum()
    g_att = np.bincount(h, g_h, n) + np.bincount(a, g_a, n)
    g_dfc = np.bincount(a, g_h, n) + np.bincount(h, g_a, n)
    value = ll.sum()
    if prior is not None:
        idx, att_off, def_off, k, others = prior
        r_att = att[idx] - att[others].mean() - att_off
        r_def = dfc[idx] - dfc[others].mean() - def_off
        value -= 0.5 * (k * (r_att**2 + r_def**2)).sum()
        g_att[idx] -= k * r_att
        np.add.at(g_att, others, (k * r_att).sum() / len(others))
        g_dfc[idx] -= k * r_def
        np.add.at(g_dfc, others, (k * r_def).sum() / len(others))
    if shrinkage:
        d_dev = dfc - dfc.mean()
        value -= 0.5 * shrinkage * ((att**2).sum() + (d_dev**2).sum())
        g_att -= shrinkage * att
        g_dfc -= shrinkage * d_dev
    g_att = g_att - g_att.mean()  # gradient through the centring
    grad = np.concatenate([g_att, g_dfc, [g_h.sum(), g_rho]])
    return -value, -grad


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
    # tau must stay positive (rho's valid range depends on lam and mu). Below TAU_FLOOR,
    # continue it smoothly as TAU_FLOOR * exp(tau / TAU_FLOOR - 1): same value and slope at
    # the floor, never zero. Invalid rho is then heavily penalised but the likelihood has
    # no cliff for the optimiser to fall off.
    low = tau < TAU_FLOOR
    if low.any():
        slope = np.exp(tau[low] / TAU_FLOOR - 1)
        tau[low] = TAU_FLOOR * slope
        for d in (d_eh, d_ea, d_rho):
            d[low] *= slope
    return tau, (d_eh, d_ea, d_rho)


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
