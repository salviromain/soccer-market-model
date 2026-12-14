"""Walk-forward Dixon-Coles: refit every week on past matches only, predict the next week.

For each league, a season is cut into 7-day windows. Before each window the model is refit
on every earlier match in that league (never anything on or after the window's first day),
each weighted by its age: weight = 0.5 ** (age in days / half-life). The fitted model then
predicts every match in the window.

Promoted teams (in the league this season but not last) start from a "typical promoted
team" prior, worked out only from earlier seasons (docs/decisions.md). A promoted club's
earlier top-flight spell is kept under a separate name, so it helps rate its old opponents
but not the club itself.

Excluded matches (no crowd, awarded) are neither used to fit nor predicted.

Run: uv run python -m soccer_model.models.walk_forward  (add --half-lives 180 365 730 to compare)
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation import scoring
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.dixon_coles import DixonColes, TeamPrior, outcome_probabilities

DEV_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2122"]  # 2020/21 has no crowd
SELECTION_SEASONS = ["2223", "2324"]
TEST_SEASONS = ["2425", "2526"]  # locked: opened once, on Day 14
DEFAULT_OUT = Path("data/processed/predictions_dc.parquet")


@dataclass(frozen=True)
class Config:
    half_life_days: float = 450.0  # tuned on development seasons (docs/decisions.md)
    prior_strength: float = 6.0
    min_weight: float = 0.01  # older matches are dropped from the fit
    shrinkage: float = 0.5  # light pull to average, keeps thin-data fits stable
    window_days: int = 7


# --- Promoted-team prior -------------------------------------------------------------


def team_seasons(matches: pd.DataFrame) -> pd.DataFrame:
    """Goals for and against per match for every team-season, from usable matches only.

    Promotion is judged against the last season we use: 2020/21 is dropped (no crowds), so
    a club that came up during it (e.g. Stuttgart) counts as promoted in 2021/22.
    """
    matches = matches[matches["exclude_reason"].isna()]
    home = matches.assign(
        team=matches["home_team"], gf=matches["home_goals"], ga=matches["away_goals"]
    )
    away = matches.assign(
        team=matches["away_team"], gf=matches["away_goals"], ga=matches["home_goals"]
    )
    both = pd.concat([home, away])[["div", "season", "team", "gf", "ga"]]
    return both.groupby(["div", "season", "team"], as_index=False)[["gf", "ga"]].mean()


def promoted_teams(ts: pd.DataFrame, div: str, season: str) -> set[str]:
    seasons = sorted(ts.loc[ts["div"] == div, "season"].unique())
    if season not in seasons or seasons.index(season) == 0:
        return set()
    prev = seasons[seasons.index(season) - 1]
    now = set(ts.loc[(ts["div"] == div) & (ts["season"] == season), "team"])
    before = set(ts.loc[(ts["div"] == div) & (ts["season"] == prev), "team"])
    return now - before


def promoted_prior(ts: pd.DataFrame, season: str) -> tuple[float, float, str]:
    """(attack offset, defence offset, basis) for promoted teams in `season`, in log goals
    relative to that season's other teams, using only seasons before `season`.

    Basis "promoted": average first season of past promoted teams, all leagues pooled.
    Basis "relegated" (fallback when no past promoted team exists yet): last season of the
    teams relegated the season before.
    """
    ratios = []
    for (div, s), g in ts[ts["season"] < season].groupby(["div", "season"]):
        up = promoted_teams(ts, div, s)
        if not up:
            continue
        rest = g[~g["team"].isin(up)]
        for _, r in g[g["team"].isin(up)].iterrows():
            ratios.append((r["gf"] / rest["gf"].mean(), r["ga"] / rest["ga"].mean()))
    if ratios:
        gf, ga = np.mean(ratios, axis=0)
        return float(np.log(gf)), float(np.log(ga)), "promoted"

    prev = max(s for s in ts["season"].unique() if s < season)
    for div in ts["div"].unique():
        down = set(ts.loc[(ts["div"] == div) & (ts["season"] == prev), "team"]) - set(
            ts.loc[(ts["div"] == div) & (ts["season"] == season), "team"]
        )
        g = ts[(ts["div"] == div) & (ts["season"] == prev)]
        rest = g[~g["team"].isin(down)]
        for _, r in g[g["team"].isin(down)].iterrows():
            ratios.append((r["gf"] / rest["gf"].mean(), r["ga"] / rest["ga"].mean()))
    gf, ga = np.mean(ratios, axis=0)
    return float(np.log(gf)), float(np.log(ga)), "relegated"


# --- Walk-forward --------------------------------------------------------------------


def _windows(dates: pd.Series, width: int) -> list[pd.Timestamp]:
    start, end = dates.min().normalize(), dates.max().normalize()
    return list(pd.date_range(start, end, freq=f"{width}D"))


def walk_forward_league(
    league: pd.DataFrame, ts: pd.DataFrame, seasons: Iterable[str], cfg: Config
) -> pd.DataFrame:
    """Predictions for one league's `seasons`. `ts` = team_seasons over all leagues."""
    league = league.sort_values("date")
    div = league["div"].iloc[0]
    usable = league[league["exclude_reason"].isna()]
    out = []
    for season in seasons:
        season_rows = usable[usable["season"] == season]
        if season_rows.empty:
            continue
        season_start = league.loc[league["season"] == season, "date"].min()
        up = promoted_teams(ts, div, season)
        established = sorted(set(league.loc[league["season"] == season, "home_team"]) - up)
        att_off, def_off, basis = promoted_prior(ts, season)
        priors = {t: TeamPrior(att_off, def_off, cfg.prior_strength) for t in up}

        for t in _windows(season_rows["date"], cfg.window_days):
            target = season_rows[
                (season_rows["date"] >= t)
                & (season_rows["date"] < t + pd.Timedelta(days=cfg.window_days))
            ]
            if target.empty:
                continue
            train = usable[usable["date"] < t]
            age = (t - train["date"]).dt.days.to_numpy()
            weight = 0.5 ** (age / cfg.half_life_days)
            keep = weight >= cfg.min_weight
            train, weight = train[keep], weight[keep]
            # A promoted club's earlier spell gets its own name: it rates old opponents only.
            before = train["date"] < season_start
            home = train["home_team"].where(
                ~(before & train["home_team"].isin(up)), train["home_team"] + " [earlier spell]"
            )
            away = train["away_team"].where(
                ~(before & train["away_team"].isin(up)), train["away_team"] + " [earlier spell]"
            )
            model = DixonColes.fit(
                home,
                away,
                train["home_goals"],
                train["away_goals"],
                weight,
                priors=priors,
                anchor=established,
                shrinkage=cfg.shrinkage,
            )
            for r in target.itertuples():
                missing = {r.home_team, r.away_team} - set(model.teams)
                if missing:
                    raise ValueError(f"{div} {season}: no data or prior for {missing}")
                lam, mu = model.expected_goals(r.home_team, r.away_team)
                p = outcome_probabilities(model.score_grid(r.home_team, r.away_team))
                out.append(
                    {
                        "match_id": r.match_id,
                        "div": div,
                        "season": season,
                        "date": r.date,
                        "fit_date": t,
                        "n_train": len(train),
                        "promoted_basis": basis,
                        "home_promoted": r.home_team in up,
                        "away_promoted": r.away_team in up,
                        "exp_home_goals": lam,
                        "exp_away_goals": mu,
                        "rho": model.rho,
                        "home_advantage": model.home_advantage,
                        "p_home": p["home"],
                        "p_draw": p["draw"],
                        "p_away": p["away"],
                        "p_over": p["over_2_5"],
                        "p_under": p["under_2_5"],
                    }
                )
    return pd.DataFrame(out)


def _run_league(args):
    league, ts, seasons, cfg = args
    return walk_forward_league(league, ts, seasons, cfg)


def walk_forward(
    matches: pd.DataFrame, seasons: Iterable[str], cfg: Config, parallel: bool = True
) -> pd.DataFrame:
    ts = team_seasons(matches)
    jobs = [(g, ts, list(seasons), cfg) for _, g in matches.groupby("div")]
    if parallel:
        with ProcessPoolExecutor() as pool:
            parts = list(pool.map(_run_league, jobs))
    else:
        parts = [_run_league(j) for j in jobs]
    preds = pd.concat(parts, ignore_index=True)
    preds["half_life_days"] = cfg.half_life_days
    return preds


def score(preds: pd.DataFrame, matches: pd.DataFrame) -> dict[str, float]:
    m = preds.merge(matches[["match_id", "result"]], on="match_id")
    y = scoring.result_index(m["result"])
    p = m[["p_home", "p_draw", "p_away"]].to_numpy()
    return {
        "matches": len(m),
        "log_loss": scoring.log_loss(p, y).mean(),
        "rps": scoring.rps(p, y).mean(),
        "brier": scoring.brier(p, y).mean(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matches", type=Path, default=MATCHES_PATH)
    parser.add_argument("--half-lives", type=float, nargs="+", default=[Config.half_life_days])
    parser.add_argument("--seasons", nargs="+", default=DEV_SEASONS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    matches = pd.read_parquet(args.matches)
    if set(args.seasons) & set(TEST_SEASONS):
        parser.error("the test seasons are locked until Day 14")
    results, all_preds = [], []
    for h in args.half_lives:
        preds = walk_forward(matches, args.seasons, Config(half_life_days=h))
        all_preds.append(preds)
        results.append({"half_life_days": h, **score(preds, matches)})
        print(results[-1])
    pd.concat(all_preds, ignore_index=True).to_parquet(args.out, index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
