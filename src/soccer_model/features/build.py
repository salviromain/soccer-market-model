"""As-of match features: everything known before kick-off, nothing after.

One row per team per match (the team's attack against the opponent's defence), with the
opponent's features alongside (prefix opp_). This is the input to the XGBoost goals model.

Features (docs/decisions.md):
- Elo rating before the match (per league, goal-difference weighted)
- Recent form: exponentially weighted per-match averages of goals, xG, npxG, shots and shots
  on target, for and against, with half-lives of 5 and 20 matches
- Rest: days since the last league match and since the last match in any competition
  (league or European), and whether a European match came in between
- Home or away; promoted this season; matches played so far this season

Promoted teams start from a typical promoted team (past seasons only, all leagues pooled),
like the Dixon-Coles prior. Missing xG is estimated from shots and shots on target.

Run: uv run python -m soccer_model.features.build
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.ingest.european import DEFAULT_OUT as EUROPEAN_PATH
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.walk_forward import promoted_teams, team_seasons

DEFAULT_OUT = Path("data/processed/features.parquet")
STATS = ("goals", "xg", "npxg", "shots", "sot")
PROXY_SEASONS = ("1415",)  # burn-in season only: the formula uses nothing later


@dataclass(frozen=True)
class Config:
    half_lives: tuple[int, ...] = (5, 20)  # in matches (user's call: short + long)
    prior_matches: float = 6.0  # weight of the promoted-team prior, in matches
    elo_k: float = 12.0  # tuned on development seasons (flat optimum 12-15)
    elo_home: float = 60.0  # home advantage in rating points
    elo_carry: float = 0.9  # share of a rating kept over the summer (rest -> league mean)
    rest_cap: int = 21  # days; longer breaks count as fully rested


# --- Team-match table ------------------------------------------------------------------


def team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Usable matches, two rows each: the team's numbers 'for' and the opponent's 'against'."""
    m = matches[matches["exclude_reason"].isna()]
    sides = []
    for side, other, is_home in (("home", "away", 1), ("away", "home", 0)):
        sides.append(
            pd.DataFrame(
                {
                    "match_id": m["match_id"],
                    "div": m["div"],
                    "season": m["season"],
                    "date": m["date"],
                    "team": m[f"{side}_team"],
                    "opp": m[f"{other}_team"],
                    "is_home": is_home,
                    "goals_for": m[f"{side}_goals"],
                    "goals_against": m[f"{other}_goals"],
                    "xg_for": m[f"{side}_xg"],
                    "xg_against": m[f"{other}_xg"],
                    "npxg_for": m[f"{side}_npxg"],
                    "npxg_against": m[f"{other}_npxg"],
                    "shots_for": m[f"{side}_shots"],
                    "shots_against": m[f"{other}_shots"],
                    "sot_for": m[f"{side}_sot"],
                    "sot_against": m[f"{other}_sot"],
                }
            )
        )
    tm = pd.concat(sides, ignore_index=True)
    return tm.sort_values(["date", "match_id", "is_home"], ascending=[True, True, False])


def fit_xg_proxy(tm: pd.DataFrame, seasons=PROXY_SEASONS) -> dict[str, np.ndarray]:
    """Least squares xG ~ 1 + shots + shots on target (and the same for npxG)."""
    fit = tm[tm["season"].isin(seasons)].dropna(subset=["xg_for", "shots_for", "sot_for"])
    x = np.c_[np.ones(len(fit)), fit["shots_for"], fit["sot_for"]]
    return {
        stat: np.linalg.lstsq(x, fit[f"{stat}_for"].to_numpy(), rcond=None)[0]
        for stat in ("xg", "npxg")
    }


def fill_xg(tm: pd.DataFrame, proxy: dict[str, np.ndarray]) -> pd.DataFrame:
    """Where xG is missing, use the shots-based estimate; flag it per team-match."""
    tm = tm.copy()
    tm["xg_is_proxy"] = tm["xg_for"].isna().astype(float)
    for stat, beta in proxy.items():
        for side in ("for", "against"):
            est = beta[0] + beta[1] * tm[f"shots_{side}"] + beta[2] * tm[f"sot_{side}"]
            tm[f"{stat}_{side}"] = tm[f"{stat}_{side}"].fillna(est.clip(lower=0.05))
    return tm


# --- Promoted teams --------------------------------------------------------------------


def promoted_table(matches: pd.DataFrame) -> pd.DataFrame:
    """(div, season, team) of every team in its first season after promotion."""
    ts = team_seasons(matches)
    rows = [
        {"div": d, "season": s, "team": t}
        for (d, s) in ts[["div", "season"]].drop_duplicates().itertuples(index=False)
        for t in promoted_teams(ts, d, s)
    ]
    return pd.DataFrame(rows, columns=["div", "season", "team"])


def _seasons(tm: pd.DataFrame) -> list[str]:
    return sorted(tm["season"].unique())


def promoted_ratios(
    per_season: pd.DataFrame, promoted: pd.DataFrame, season: str, cols: list[str]
) -> tuple[pd.Series, str]:
    """Typical promoted team, as ratios to the other teams' averages that season, from
    seasons before `season` only. Fallback (no past promoted team): the teams relegated
    the season before, in their last season."""
    past = per_season[per_season["season"] < season]
    flag = past.merge(promoted.assign(up=True), how="left", on=["div", "season", "team"])
    flag["up"] = flag["up"].fillna(False).astype(bool)
    ratios = []
    for _, g in flag.groupby(["div", "season"]):
        if g["up"].any():
            ratios.append(g.loc[g["up"], cols] / g.loc[~g["up"], cols].mean())
    if ratios:
        return pd.concat(ratios).mean(), "promoted"

    prev = max(past["season"])
    now = per_season[per_season["season"] == season]
    for div, g in past[past["season"] == prev].groupby("div"):
        down = set(g["team"]) - set(now.loc[now["div"] == div, "team"])
        ratios.append(g.loc[g["team"].isin(down), cols] / g.loc[~g["team"].isin(down), cols].mean())
    return pd.concat(ratios).mean(), "relegated"


# --- Elo -------------------------------------------------------------------------------


def goal_multiplier(gd: np.ndarray) -> np.ndarray:
    """World Football Elo margin weight: 1 for a one-goal game, 1.5 for two, more beyond."""
    gd = np.abs(gd)
    return np.where(gd <= 1, 1.0, np.where(gd == 2, 1.5, (11 + gd) / 8))


def elo_expected(diff: np.ndarray | float) -> np.ndarray | float:
    return 1 / (1 + 10 ** (-np.asarray(diff) / 400))


def elo_features(tm: pd.DataFrame, promoted: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Pre-match Elo per team-match. Each season starts from last season's ratings pulled
    towards the mean; promoted teams start at the typical promoted team's level (earlier
    seasons only). Ratings are per league and centred on 1500 at every season start."""
    home = tm[tm["is_home"] == 1].set_index("match_id")
    away = tm[tm["is_home"] == 0].set_index("match_id")
    games = home[["div", "season", "date", "team", "goals_for"]].merge(
        away[["team", "goals_for"]], left_index=True, right_index=True, suffixes=("", "_away")
    )
    games = games.sort_values(["date"], kind="stable")
    up = set(map(tuple, promoted[["div", "season", "team"]].to_numpy()))

    ratings: dict[str, dict[str, float]] = {}
    first_season_ends: list[float] = []  # promoted teams' end-of-first-season rating - 1500
    pre: dict[tuple[str, str], float] = {}
    for season in _seasons(tm):
        sg = games[games["season"] == season]
        if first_season_ends:
            offset = float(np.mean(first_season_ends))
        else:  # no past promoted team: start from the teams relegated last season
            offset = _relegated_offset(ratings, sg)
        for div, g in sg.groupby("div"):
            teams = set(g["team"]) | set(g["team_away"])
            old = ratings.get(div, {})
            new = {}
            for t in teams:
                if t in old and (div, season, t) not in up:
                    new[t] = 1500 + cfg.elo_carry * (old[t] - 1500)
                elif old:
                    new[t] = 1500 + offset
                else:
                    new[t] = 1500.0  # the first season: everyone level
            shift = 1500 - np.mean(list(new.values()))
            r = {t: v + shift for t, v in new.items()}
            for mid, h, a, gh, ga in zip(
                g.index, g["team"], g["team_away"], g["goals_for"], g["goals_for_away"], strict=True
            ):
                pre[(mid, h)], pre[(mid, a)] = r[h], r[a]
                e = elo_expected(r[h] + cfg.elo_home - r[a])
                s = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
                delta = cfg.elo_k * goal_multiplier(gh - ga) * (s - e)
                r[h] += delta
                r[a] -= delta
            ratings[div] = r
            first_season_ends += [r[t] - 1500 for t in teams if (div, season, t) in up]
    elo = np.array([pre[(m, t)] for m, t in zip(tm["match_id"], tm["team"], strict=True)])
    return pd.DataFrame({"elo": elo}, index=tm.index)


def _relegated_offset(ratings: dict[str, dict[str, float]], season_games: pd.DataFrame) -> float:
    gaps = []
    for div, old in ratings.items():
        g = season_games[season_games["div"] == div]
        now = set(g["team"]) | set(g["team_away"])
        gaps += [v - 1500 for t, v in old.items() if t not in now]
    return float(np.mean(gaps)) if gaps else 0.0


# --- Form ------------------------------------------------------------------------------


def form_columns(half_lives: tuple[int, ...]) -> list[str]:
    stats = [f"{s}_{side}" for s in STATS for side in ("for", "against")]
    return [f"{c}_hl{h}" for h in half_lives for c in stats + ["xg_is_proxy"]]


def form_features(tm: pd.DataFrame, promoted: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Exponentially weighted per-match averages before each match.

    A team's history runs across seasons while it stays up. A promoted team starts a new
    history from a prior: the typical promoted team, as a ratio to the league's averages
    last season, worth `prior_matches` matches. Teams in the first season start empty.
    """
    stats = [f"{s}_{side}" for s in STATS for side in ("for", "against")]
    cols = stats + ["xg_is_proxy"]
    per_season = tm.groupby(["div", "season", "team"], as_index=False)[stats].mean()
    league_avg = tm.groupby(["div", "season"])[stats].mean()
    seasons = _seasons(tm)
    up = set(map(tuple, promoted[["div", "season", "team"]].to_numpy()))

    priors: dict[tuple[str, str], np.ndarray] = {}
    for i, season in enumerate(seasons[1:], start=1):
        ratio, _ = promoted_ratios(per_season, promoted, season, stats)
        for div in tm.loc[tm["season"] == season, "div"].unique():
            prev = [s for s in seasons[:i] if (div, s) in league_avg.index]
            if prev:
                base = league_avg.loc[(div, prev[-1]), stats] * ratio[stats]
                priors[(div, season)] = np.r_[base.to_numpy(float), 0.0]

    lams = {h: 0.5 ** (1 / h) for h in cfg.half_lives}
    values = tm[cols].to_numpy(float)
    out = {h: np.full((len(tm), len(cols)), np.nan) for h in cfg.half_lives}
    state: dict[tuple[str, str], dict] = {}
    for i, (div, season, team) in enumerate(zip(tm["div"], tm["season"], tm["team"], strict=True)):
        key = (div, team)
        st = state.get(key)
        if st is None or ((div, season, team) in up and st["season"] != season):
            prior = priors.get((div, season))
            st = {"season": season}
            for h in cfg.half_lives:
                if prior is None:
                    st[h] = (np.zeros(len(cols)), np.zeros(len(cols)))
                else:
                    w = np.full(len(cols), cfg.prior_matches)
                    st[h] = (prior * w, w)
            state[key] = st
        st["season"] = season
        x = values[i]
        ok = ~np.isnan(x)
        for h, lam in lams.items():
            s, w = st[h]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[h][i] = np.where(w > 0, s / w, np.nan)
            s = lam * s
            w = lam * w
            s[ok] += x[ok]
            w[ok] += 1.0
            st[h] = (s, w)
    frames = [
        pd.DataFrame(out[h], columns=[f"{c}_hl{h}" for c in cols], index=tm.index)
        for h in cfg.half_lives
    ]
    return pd.concat(frames, axis=1)


# --- Rest ------------------------------------------------------------------------------


def rest_features(
    tm: pd.DataFrame, all_matches: pd.DataFrame, european: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """Days since the last league match and since the last match of any kind.

    League dates include matches we drop from modelling (no crowd): they were still played.
    """
    league = pd.concat(
        [
            all_matches[["div", "home_team", "date"]].rename(columns={"home_team": "team"}),
            all_matches[["div", "away_team", "date"]].rename(columns={"away_team": "team"}),
        ]
    ).assign(kind="league")
    euro = european[["div", "team", "date"]].assign(kind="europe")
    games = pd.concat([league, euro], ignore_index=True)
    games["date"] = games["date"].astype("datetime64[us]")
    games = games.sort_values("date")

    def last_before(kind: str | None) -> pd.Series:
        g = games if kind is None else games[games["kind"] == kind]
        g = g.rename(columns={"date": "prev"})[["div", "team", "prev"]]
        g = g.astype({"div": "str", "team": "str"})
        left = tm[["div", "team", "date"]].reset_index().sort_values("date")
        left = left.astype({"div": "str", "team": "str"})
        left["date"] = left["date"].astype("datetime64[us]")
        joined = pd.merge_asof(
            left,
            g,
            left_on="date",
            right_on="prev",
            by=["div", "team"],
            allow_exact_matches=False,
        )
        return joined.set_index("index")["prev"].reindex(tm.index)

    last_league, last_euro = last_before("league"), last_before("europe")
    last_any = last_league.where(last_euro.isna() | (last_league >= last_euro), last_euro)
    days = lambda prev: (tm["date"] - prev).dt.days.clip(upper=cfg.rest_cap)  # noqa: E731
    return pd.DataFrame(
        {
            "rest_league_days": days(last_league),
            "rest_days": days(last_any),
            "europe_since_last": (last_euro > last_league).astype(float),
        },
        index=tm.index,
    )


# --- Stakes (end-of-season motivation) --------------------------------------------------

STAKES = ["games_left", "d_title", "d_top4", "d_top6", "d_safety", "live_cuts"]


def stakes_features(tm: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Where a team stands in the league table before kick-off, and what is still at stake.

    For four cuts in the table (title: 1st; Champions League: top 4; Europe: top 6; safety:
    above the relegation and play-off places, i.e. the bottom 3), the signed distance in
    points to the cut (positive = above it, measured to the midpoint between the last team
    in and the first team out), games left, and how many cuts are still within reach
    (|distance| <= 3 x games left). A team with no live cut has nothing left to play for.

    Uses only matches on earlier dates. Every league result counts, including no-crowd
    matches, which were real results.
    """
    res = []
    for side, other in (("home", "away"), ("away", "home")):
        pts = np.select(
            [
                matches[f"{side}_goals"] > matches[f"{other}_goals"],
                matches[f"{side}_goals"] == matches[f"{other}_goals"],
            ],
            [3, 1],
            0,
        )
        res.append(
            pd.DataFrame(
                {
                    "div": matches["div"],
                    "season": matches["season"],
                    "date": matches["date"],
                    "team": matches[f"{side}_team"],
                    "pts": pts,
                }
            )
        )
    res = pd.concat(res, ignore_index=True)
    out = pd.DataFrame(np.nan, index=tm.index, columns=STAKES)
    for (div, season), g in res.groupby(["div", "season"]):
        rows = tm[(tm["div"] == div) & (tm["season"] == season)]
        if rows.empty:
            continue
        n = g["team"].nunique()
        games = 2 * (n - 1)
        daily = g.pivot_table(index="date", columns="team", values="pts", aggfunc="sum")
        counts = g.pivot_table(index="date", columns="team", values="pts", aggfunc="size")
        before = daily.fillna(0).cumsum().shift(1).fillna(0)  # points before each date
        played = counts.fillna(0).cumsum().shift(1).fillna(0)
        table = np.sort(before.to_numpy(), axis=1)[:, ::-1]  # points by position, per date
        cuts = {"d_title": 1, "d_top4": 4, "d_top6": 6, "d_safety": n - 3}
        date_pos = before.index.get_indexer(rows["date"])
        team_pos = before.columns.get_indexer(rows["team"])
        pts = before.to_numpy()[date_pos, team_pos]
        left = games - played.to_numpy()[date_pos, team_pos]
        live = np.zeros(len(rows))
        for name, k in cuts.items():
            line = (table[date_pos, k - 1] + table[date_pos, k]) / 2
            d = pts - line
            out.loc[rows.index, name] = d
            live += np.abs(d) <= 3 * left
        out.loc[rows.index, "games_left"] = left
        out.loc[rows.index, "live_cuts"] = live
    return out


# --- Assembly --------------------------------------------------------------------------


def build(
    matches: pd.DataFrame,
    european: pd.DataFrame,
    cfg: Config = Config(),
    proxy: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    tm = team_matches(matches)
    proxy = fit_xg_proxy(tm) if proxy is None else proxy
    tm = fill_xg(tm, proxy).reset_index(drop=True)
    promoted = promoted_table(matches)

    up = promoted.assign(promoted=1.0)
    tm = tm.merge(up, how="left", on=["div", "season", "team"])
    tm["promoted"] = tm["promoted"].fillna(0.0)
    tm["matches_played"] = tm.groupby(["div", "season", "team"]).cumcount()

    own = pd.concat(
        [
            tm,
            elo_features(tm, promoted, cfg),
            form_features(tm, promoted, cfg),
            rest_features(tm, matches, european, cfg),
            stakes_features(tm, matches),
        ],
        axis=1,
    )
    feature_cols = (
        ["elo", "promoted", "matches_played"]
        + form_columns(cfg.half_lives)
        + ["rest_league_days", "rest_days", "europe_since_last"]
        + STAKES
    )
    opp = own[["match_id", "team", *feature_cols]].rename(
        columns={"team": "opp", **{c: f"opp_{c}" for c in feature_cols}}
    )
    out = own[
        ["match_id", "div", "season", "date", "team", "opp", "is_home", *feature_cols]
        + ["goals_for", "goals_against"]
    ].merge(opp, on=["match_id", "opp"], validate="one_to_one")
    out["elo_expected"] = elo_expected(
        out["elo"] - out["opp_elo"] + cfg.elo_home * (2 * out["is_home"] - 1)
    )
    return out.sort_values(["date", "match_id", "is_home"], ascending=[True, True, False])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    matches = pd.read_parquet(MATCHES_PATH)
    european = pd.read_parquet(EUROPEAN_PATH)
    feats = build(matches, european)
    feats.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(feats):,} team-matches, {feats.shape[1]} columns")


if __name__ == "__main__":
    main()
