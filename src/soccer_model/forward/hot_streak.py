"""A prospective favourite-win adjustment based on recent xG above expectation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation.report import paired_bootstrap
from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.forward.ledger import P12
from soccer_model.models.walk_forward import SELECTION_SEASONS

CONFIG = Path(__file__).with_name("hot_streak.json")
VERSION = "dc_hot_streak_v1"
GRID = np.arange(100, 126, 5) / 100
KEYS = ["div", "team"]
MATCHES_REQUIRED = 5
MIN_FAVOURITE = 0.60
MIN_RESIDUAL = 0.50
SHADOW = [f"{column}_hot_streak_shadow" for column in P12]
SUMMARY = [
    "experiment",
    "multiplier",
    "favourite_side",
    "matches",
    "log_loss_baseline",
    "log_loss_adjusted",
    "gap_low",
    "gap_high",
]


def team_form(history: pd.DataFrame) -> pd.DataFrame:
    """Post-match form, using ratings from before each match to compute its residual."""
    history = history.loc[history["exclude_reason"].isna()]
    diff = history["home_xg"] - history["away_xg"]
    rows = []
    for side, sign in (("home", 1), ("away", -1)):
        rows.append(
            history[["match_id", "div", "season", "date"]].assign(
                team=history[f"{side}_team"], is_home=sign == 1, xg_diff=sign * diff
            )
        )
    teams = pd.concat(rows, ignore_index=True).sort_values(["date", "match_id"])
    # Fit venue-neutral trailing strength. Missing xG leaves the long rating intact.
    neutral = teams["xg_diff"] - np.where(teams["is_home"], 0.25, -0.25)
    teams["strength"] = neutral.groupby([teams["div"], teams["team"]]).transform(
        lambda s: s.shift().ewm(halflife=20, min_periods=5, ignore_na=True).mean()
    )
    opponents = (
        teams[["match_id", "is_home", "strength"]]
        .assign(is_home=lambda d: ~d["is_home"])
        .rename(columns={"strength": "opponent_strength"})
    )
    teams = teams.merge(opponents, on=["match_id", "is_home"], validate="one_to_one")
    expected = (
        teams["strength"] - teams["opponent_strength"] + np.where(teams["is_home"], 0.25, -0.25)
    )
    residual = teams["xg_diff"] - expected
    teams["hot_form"] = residual.groupby([teams[k] for k in (*KEYS, "season")]).transform(
        lambda s: s.rolling(MATCHES_REQUIRED, min_periods=MATCHES_REQUIRED).mean()
    )
    return teams[["date", "season", *KEYS, "hot_form"]]


def qualifying(history: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Select a single strong favourite whose last five games exceeded its xG expectation."""
    games = fixtures.reset_index(drop=True).copy()
    form = team_form(history).sort_values("date")
    for side in ("home", "away"):
        left = (
            games[["date", "season", "div", f"{side}_team"]]
            .rename(columns={f"{side}_team": "team"})
            .reset_index()
            .sort_values("date")
        )
        for key in ["season", *KEYS]:
            left[key] = left[key].astype("str")
            form[key] = form[key].astype("str")
        left["date"] = left["date"].astype("datetime64[ns]")
        form["date"] = form["date"].astype("datetime64[ns]")
        joined = pd.merge_asof(
            left, form, on="date", by=["season", *KEYS], allow_exact_matches=False
        )
        games[f"{side}_hot_form"] = joined.set_index("index")["hot_form"]
    return games.assign(
        hot_streak_side=np.select(
            [
                games["p_home"].ge(MIN_FAVOURITE) & games["home_hot_form"].ge(MIN_RESIDUAL),
                games["p_away"].ge(MIN_FAVOURITE) & games["away_hot_form"].ge(MIN_RESIDUAL),
            ],
            ["home", "away"],
            default="",
        )
    )


def adjust(p: np.ndarray, sides: pd.Series, weight: float) -> np.ndarray:
    adjusted = p.copy()
    adjusted[sides.eq("home").to_numpy(), 0] *= weight
    adjusted[sides.eq("away").to_numpy(), 2] *= weight
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def record(history: pd.DataFrame, forecasts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Record the trigger and any experimental probabilities at forecast time."""
    if forecasts.empty:
        return forecasts
    dates = pd.to_datetime(forecasts["kickoff_utc"], utc=True, format="mixed")
    dates = dates.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    tagged = qualifying(history, forecasts.assign(date=dates)).drop(columns="date")
    sides = tagged["hot_streak_side"]
    probabilities = adjust(tagged[P12].to_numpy(), sides, config["multiplier"])
    probabilities[sides.eq("").to_numpy()] = np.nan
    tagged[SHADOW] = probabilities
    return tagged.assign(
        hot_streak_experiment=config["experiment"], hot_streak_multiplier=config["multiplier"]
    )


def compare(games: pd.DataFrame) -> pd.DataFrame:
    keys = ["hot_streak_experiment", "hot_streak_multiplier"]
    rows = []
    side = "hot_streak_side"
    if set(keys + [side] + SHADOW).issubset(games.columns):
        eligible = games.loc[games[side].isin(["home", "away"])].dropna(
            subset=["result", *keys, *SHADOW]
        )
        pooled = eligible.assign(hot_streak_side="all")
        by_side = pd.concat([pooled, eligible]).groupby([*keys, side])
        for (experiment, multiplier, favourite_side), group in by_side:
            actual = result_index(group["result"])
            base = log_loss(group[[f"{c}_model" for c in P12]].to_numpy(), actual)
            adj = log_loss(group[SHADOW].to_numpy(), actual)
            low, high = paired_bootstrap(adj - base)[1:] if len(group) > 1 else (np.nan, np.nan)
            rows.append(
                {
                    "experiment": experiment,
                    "multiplier": multiplier,
                    "favourite_side": favourite_side,
                    "matches": len(group),
                    "log_loss_baseline": base.mean(),
                    "log_loss_adjusted": adj.mean(),
                    "gap_low": low,
                    "gap_high": high,
                }
            )
    return pd.DataFrame(rows, columns=SUMMARY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    matches = pd.read_parquet("data/processed/matches.parquet")
    preds = pd.read_parquet("data/processed/predictions_dcxg.parquet")
    fixtures = preds.loc[preds["season"].isin(SELECTION_SEASONS), ["match_id", *P12]].merge(
        matches[["match_id", "div", "season", "date", "home_team", "away_team", "result"]],
        on="match_id",
        validate="one_to_one",
    )
    matches = matches.loc[matches["date"].le(fixtures["date"].max())]
    diagnostics = qualifying(matches, fixtures)
    selected = diagnostics.loc[diagnostics["hot_streak_side"].ne("")]
    if selected.empty:
        raise ValueError("No qualifying matches in the fitting sample")
    p, y = selected[P12].to_numpy(), result_index(selected["result"])
    sides = selected["hot_streak_side"]
    losses = [float(log_loss(adjust(p, sides, weight), y).mean()) for weight in GRID]
    best = int(np.argmin(losses))
    args.out.write_text(
        json.dumps(
            {
                "experiment": VERSION,
                "seasons": SELECTION_SEASONS,
                "multiplier": float(GRID[best]),
                "matches": len(selected),
                "available_matches": len(diagnostics),
                "home_favourites": int(sides.eq("home").sum()),
                "away_favourites": int(sides.eq("away").sum()),
                "baseline_favourite_win_rate": float(
                    np.where(sides.eq("home"), p[:, 0], p[:, 2]).mean()
                ),
                "observed_favourite_win_rate": float(
                    (y == np.where(sides.eq("home"), 0, 2)).mean()
                ),
                "log_loss_grid": dict(zip((f"{w:.2f}" for w in GRID), losses, strict=True)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
