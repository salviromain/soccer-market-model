"""Season Monte Carlo (Day 15): title, top-4 and bottom-3 chances from the rest of the fixtures.

At a given date, the xG Dixon-Coles is fitted on the matches played before it (exactly as in
the walk-forward). Each remaining fixture is then played thousands of times by drawing a
scoreline from the model's grid, and the final table is ranked by points, then goal
difference, then goals scored (head-to-head rules and point deductions are ignored).

Ratings are not perfectly known, so each simulated season can also draw its own small shock
to every team's attack and defence (`rating_sd`, in log goals). Without it, the long-range
chances come out too sure of themselves.

Run: uv run python -m soccer_model.simulation.validate  (history)
     uv run python -m soccer_model.simulation.live      (the current season)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

from soccer_model.models.dixon_coles import MAX_GOALS, DixonColes, TeamPrior
from soccer_model.models.walk_forward import (
    Config,
    fit_as_of,
    promoted_prior,
    promoted_teams,
)

SIM_CONFIG = Config(xg_weight=0.5, xg_column="xg")  # the xG Dixon-Coles (Day 10)
RATING_SD = 0.1  # chosen on development seasons (docs/season_simulation.md)
GOALS = np.arange(MAX_GOALS + 1)


@dataclass
class LeagueState:
    """Everything needed to simulate the rest of one league-season from a date."""

    div: str
    season: str
    as_of: pd.Timestamp
    teams: list[str]
    model: DixonColes
    played: pd.DataFrame  # home_team, away_team, home_goals, away_goals
    remaining: pd.DataFrame  # home_team, away_team


def table(played: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """League table (played, points, goals for and against) from results."""
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        gf, ga = played[f"{side}_goals"], played[f"{other}_goals"]
        rows.append(
            pd.DataFrame(
                {
                    "team": played[f"{side}_team"].to_numpy(),
                    "played": 1,
                    "pts": np.select([gf > ga, gf == ga], [3, 1], 0),
                    "gf": gf.to_numpy(),
                    "ga": ga.to_numpy(),
                }
            )
        )
    t = pd.concat(rows).groupby("team").sum().reindex(teams, fill_value=0)
    return t.astype(int)


def remaining_fixtures(teams: list[str], played: pd.DataFrame) -> pd.DataFrame:
    """Double round robin: every ordered pair once, minus the pairs already played."""
    done = set(zip(played["home_team"], played["away_team"], strict=True))
    pairs = [(h, a) for h in teams for a in teams if h != a and (h, a) not in done]
    return pd.DataFrame(pairs, columns=["home_team", "away_team"])


def league_state(
    league: pd.DataFrame, ts: pd.DataFrame, season: str, as_of: pd.Timestamp, cfg=SIM_CONFIG
) -> LeagueState:
    """Fit on matches before `as_of`; `league` = one league's matches with targets added.

    Every result before `as_of` counts in the table; only usable matches fit the model."""
    div = league["div"].iloc[0]
    rows = league[league["season"] == season]
    teams = sorted(set(rows["home_team"]) | set(rows["away_team"]))
    up = promoted_teams(ts, div, season)
    att_off, def_off, _ = promoted_prior(ts, season)
    priors = {t: TeamPrior(att_off, def_off, cfg.prior_strength) for t in up}
    established = sorted(set(teams) - up)
    usable = league[league["exclude_reason"].isna()]
    model, _ = fit_as_of(usable, as_of, rows["date"].min(), up, priors, established, cfg)
    played = rows[rows["date"] < as_of]
    return LeagueState(div, season, as_of, teams, model, played, remaining_fixtures(teams, played))


def _grid(lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles score grids for many (lam, mu) pairs at once: shape (n, G, G)."""
    g = (
        poisson.pmf(GOALS[None, :], lam[:, None])[:, :, None]
        * poisson.pmf(GOALS[None, :], mu[:, None])[:, None, :]
    )
    g[:, 0, 0] *= 1 - lam * mu * rho
    g[:, 0, 1] *= 1 + lam * rho
    g[:, 1, 0] *= 1 + mu * rho
    g[:, 1, 1] *= 1 - rho
    return g / g.sum(axis=(1, 2), keepdims=True)


def simulate(
    state: LeagueState,
    n_sims: int = 10_000,
    rating_sd: float = 0.0,
    seed: int = 0,
    flat: bool = False,
) -> dict[str, np.ndarray]:
    """Final points and positions per simulated season: arrays of shape (n_sims, teams).

    flat=True gives every team the same ratings (only the table so far and home advantage
    matter): the no-model baseline."""
    rng = np.random.default_rng(seed)
    m, teams = state.model, state.teams
    idx = {t: i for i, t in enumerate(teams)}
    att = np.array([m.attack[m.teams.index(t)] for t in teams])
    dfc = np.array([m.defence[m.teams.index(t)] for t in teams])
    if flat:
        att, dfc = np.full_like(att, att.mean()), np.full_like(dfc, dfc.mean())
    n = len(teams)
    att = np.broadcast_to(att, (n_sims, n)) + rng.normal(0, rating_sd, (n_sims, n))
    dfc = np.broadcast_to(dfc, (n_sims, n)) + rng.normal(0, rating_sd, (n_sims, n))

    base = table(state.played, teams)
    pts = np.tile(base["pts"].to_numpy(float), (n_sims, 1))
    gf = np.tile(base["gf"].to_numpy(float), (n_sims, 1))
    ga = np.tile(base["ga"].to_numpy(float), (n_sims, 1))
    size = len(GOALS)
    for home, away in state.remaining.itertuples(index=False):
        h, a = idx[home], idx[away]
        lam = np.exp(m.home_advantage + att[:, h] + dfc[:, a])
        mu = np.exp(att[:, a] + dfc[:, h])
        if rating_sd == 0:  # same grid in every simulation: compute it once
            cdf = np.cumsum(_grid(lam[:1], mu[:1], m.rho).reshape(-1))
            cell = np.searchsorted(cdf, rng.random(n_sims) * cdf[-1], side="right")
        else:
            cdf = np.cumsum(_grid(lam, mu, m.rho).reshape(n_sims, -1), axis=1)
            u = rng.random((n_sims, 1)) * cdf[:, -1:]
            cell = (cdf <= u).sum(axis=1)
        cell = np.minimum(cell, size * size - 1)
        hg, ag = cell // size, cell % size
        pts[:, h] += np.select([hg > ag, hg == ag], [3, 1], 0)
        pts[:, a] += np.select([ag > hg, hg == ag], [3, 1], 0)
        gf[:, h] += hg
        ga[:, h] += ag
        gf[:, a] += ag
        ga[:, a] += hg

    key = pts * 1e6 + (gf - ga + 500) * 1e3 + gf + rng.random((n_sims, n))  # random last
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(n_sims)[:, None], order] = np.arange(1, n + 1)
    return {"points": pts, "position": pos}


def summary(state: LeagueState, sims: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per team: table now, expected final points, and title / top-4 / bottom-3 chances."""
    n = len(state.teams)
    now = table(state.played, state.teams)
    pos = sims["position"]
    out = pd.DataFrame(
        {
            "team": state.teams,
            "played": now["played"].to_numpy(),
            "pts": now["pts"].to_numpy(),
            "gd": (now["gf"] - now["ga"]).to_numpy(),
            "exp_pts": sims["points"].mean(axis=0),
            "exp_pos": pos.mean(axis=0),
            "p_title": (pos == 1).mean(axis=0),
            "p_top4": (pos <= 4).mean(axis=0),
            "p_bottom3": (pos >= n - 2).mean(axis=0),
        }
    )
    return out.sort_values("exp_pts", ascending=False, ignore_index=True)


def final_positions(rows: pd.DataFrame, teams: list[str]) -> pd.Series:
    """Actual final position with the same tie-breaks (points, goal difference, goals)."""
    t = table(rows, teams)
    t = t.assign(gd=t["gf"] - t["ga"]).sort_values(["pts", "gd", "gf"], ascending=False)
    return pd.Series(np.arange(1, len(t) + 1), index=t.index)
