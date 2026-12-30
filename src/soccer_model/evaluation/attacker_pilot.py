"""EPL player-aware scoring-rate pilot using archived, walk-forward Dixon–Coles forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.forward.ledger import P12, POU
from soccer_model.models.xgb import outcome_probs
from soccer_model.replay.evaluate import block_interval

SEASONS = ("2223", "2324")
TEAM_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United"}
POSITIONS = {"MID": 0.20, "FWD": 0.35}
FEATURES = ["expected_attack", "striker_form"]
RATES = ["exp_home_goals", "exp_away_goals"]
GOALS = ["home_goals", "away_goals"]
VARIANTS = {
    "Expected attackers": ["expected_attack"],
    "Striker form": ["striker_form"],
    "Both": FEATURES,
}
# Known zero-filled segment of the archived player xG data.
XG_START = pd.Timestamp("2022-11-12")
RIDGE = 0.02


def fpl_season(
    root: Path, season: str, matches: pd.DataFrame, *, with_starts: bool = False
) -> pd.DataFrame:
    folder = root / f"20{season[:2]}-{season[2:]}"
    teams = pd.read_csv(folder / "teams.csv").set_index("id")["name"].replace(TEAM_NAMES)
    fixtures = pd.read_csv(folder / "fixtures.csv")
    fixtures = fixtures.assign(
        date=pd.to_datetime(fixtures["kickoff_time"], utc=True)
        .dt.tz_convert("Europe/London")
        .dt.tz_localize(None)
        .dt.normalize(),
        home_team=fixtures["team_h"].map(teams),
        away_team=fixtures["team_a"].map(teams),
    )
    fixtures = matches.merge(
        fixtures[
            [
                "id",
                "date",
                "home_team",
                "away_team",
                "team_h",
                "team_a",
                "team_h_score",
                "team_a_score",
                "kickoff_time",
            ]
        ],
        on=["home_team", "away_team"],
        suffixes=("", "_fpl"),
        validate="one_to_one",
    )
    if (
        len(fixtures) != len(matches)
        or not (
            fixtures["date"].eq(fixtures["date_fpl"])
            & fixtures["home_goals"].eq(fixtures["team_h_score"])
            & fixtures["away_goals"].eq(fixtures["team_a_score"])
        ).all()
    ):
        raise ValueError(f"FPL fixture date or result does not match Football-Data for {season}")
    columns = [
        "fixture",
        "element",
        "position",
        "was_home",
        "opponent_team",
        "minutes",
        "expected_goals",
    ]
    if with_starts:
        columns.append("starts")
    players = pd.read_csv(folder / "gws/merged_gw.csv", usecols=columns)
    joined = players.merge(
        fixtures[
            ["id", "match_id", "date", "home_team", "away_team", "team_h", "team_a", "kickoff_time"]
        ],
        left_on="fixture",
        right_on="id",
        validate="many_to_one",
    )
    expected_opp = np.where(joined["was_home"], joined["team_a"], joined["team_h"])
    if (
        joined.duplicated(["match_id", "element"]).any()
        or not joined["opponent_team"].eq(expected_opp).all()
        or joined["match_id"].nunique() != len(matches)
    ):
        raise ValueError(f"Ambiguous or incomplete FPL player rows for {season}")
    output = ["match_id", "date", "team", "element", "position", "minutes", "xg"]
    if with_starts:
        output += ["starts", "kickoff_time"]
    return joined.assign(
        team=np.where(joined["was_home"], joined["home_team"], joined["away_team"]),
        xg=joined["expected_goals"].where(joined["date"].ge(XG_START)),
    )[output]


def pre_match_features(games: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Rebuild every team's player estimates with matches strictly before that UK date."""
    history = players.sort_values("date")
    records = []
    for date, batch in games.groupby("date", sort=True):
        past = history.loc[history["date"].lt(date)]
        last_team = past.loc[past["minutes"].gt(0)].drop_duplicates("element", keep="last")
        for game in batch.itertuples(index=False):
            for team in (game.home_team, game.away_team):
                pool = past.loc[past["team"].eq(team)]
                team_matches = pool["match_id"].drop_duplicates()
                if len(team_matches) < 5:
                    records.append((game.match_id, team, np.nan, np.nan))
                    continue
                long_ids, short_ids = team_matches.tail(15), team_matches.tail(5)
                active = last_team.loc[
                    last_team["team"].eq(team) & last_team["position"].isin(POSITIONS)
                ].set_index("element")
                club = pool.loc[
                    pool["match_id"].isin(long_ids) & pool["element"].isin(active.index)
                ]
                recent = club.loc[club["match_id"].isin(short_ids)]
                if not club["xg"].notna().any() or not recent["xg"].notna().any():
                    records.append((game.match_id, team, np.nan, np.nan))
                    continue
                # A player not seen in a given club fixture contributes zero expected minutes.
                long_min = club.groupby("element")["minutes"].sum() / (90 * len(long_ids))
                short_min = (
                    recent.groupby("element")["minutes"].sum().reindex(long_min.index, fill_value=0)
                )
                short_min /= 90 * len(short_ids)
                active = active.loc[long_min.index]
                prior = active["position"].map(POSITIONS)
                xg_rows = club.dropna(subset=["xg"])
                long_stats = (
                    xg_rows.groupby("element")[["xg", "minutes"]]
                    .sum()
                    .reindex(prior.index, fill_value=0)
                )
                long_rate = (long_stats["xg"] + 5 * prior) / (long_stats["minutes"] / 90 + 5)
                short_stats = (
                    recent.dropna(subset=["xg"])
                    .groupby("element")[["xg", "minutes"]]
                    .sum()
                    .reindex(prior.index, fill_value=0)
                )
                short_rate = (short_stats["xg"] + 5 * long_rate) / (short_stats["minutes"] / 90 + 5)
                attack = ((short_min - long_min) * long_rate).sum()
                form = (short_min * (short_rate - long_rate)).where(active["position"].eq("FWD"), 0)
                records.append((game.match_id, team, attack, form.sum()))
    return pd.DataFrame(records, columns=["match_id", "team", *FEATURES])


def design(games: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.stack(
        [
            games[[f"{side}_{feature}" for feature in features]].fillna(0).to_numpy()
            for side in ("home", "away")
        ],
        axis=1,
    )


def fit(train: pd.DataFrame, features: list[str]) -> np.ndarray:
    data = design(train, features)
    rates = train[RATES].to_numpy()
    goals = train[GOALS].to_numpy()

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        shift = data @ coef
        expected = rates * np.exp(shift)
        loss = (expected - goals * shift).mean() + RIDGE * np.dot(coef, coef)
        grad = (data * (expected - goals)[:, :, None]).mean(axis=(0, 1)) + 2 * RIDGE * coef
        return loss, grad

    result = minimize(objective, np.zeros(len(features)), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def walk_forward(games: pd.DataFrame, variants: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    baseline = games.loc[games["season"].eq(SEASONS[1])]
    reports = {"Baseline": baseline[P12 + POU]}
    adjusted = {variant: [] for variant in variants}
    for _, scoring in baseline.groupby(baseline["date"].dt.to_period("M"), sort=True):
        train = games.loc[games["date"].lt(scoring["date"].min())]
        for variant, features in variants.items():
            coef = fit(train, features)
            rates = scoring[RATES].to_numpy() * np.exp(design(scoring, features) @ coef)
            probs = outcome_probs(rates[:, 0], rates[:, 1], scoring["rho"].to_numpy())
            probs.index = scoring.index
            adjusted[variant].append(probs)
    for variant, frames in adjusted.items():
        reports[variant] = pd.concat(frames).reindex(baseline.index)
    return reports


def pilot_games() -> pd.DataFrame:
    matches = pd.read_parquet("data/processed/matches.parquet")
    forecast = pd.read_parquet("data/processed/predictions_dcxg.parquet")
    mask = forecast["div"].eq("E0") & forecast["season"].isin(SEASONS)
    if not forecast.loc[mask, "fit_date"].le(forecast.loc[mask, "date"]).all():
        raise ValueError("Baseline must be fitted before fixture kickoff")
    games = (
        forecast.loc[mask]
        .merge(
            matches[["match_id", "home_team", "away_team", "result", *GOALS]],
            on="match_id",
            validate="one_to_one",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    zero_replay = outcome_probs(
        games[RATES[0]].to_numpy(), games[RATES[1]].to_numpy(), games["rho"].to_numpy()
    )
    np.testing.assert_allclose(zero_replay[P12 + POU], games[P12 + POU], atol=1e-10)
    return games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fpl-root", type=Path, default=Path("data/raw/fpl_pilot"))
    args = parser.parse_args()
    games = pilot_games()
    fpl = []
    for season, fixtures in games.groupby("season"):
        fpl.append(pre_match_features(fixtures, fpl_season(args.fpl_root, season, fixtures)))
    features = pd.concat(fpl).set_index(["match_id", "team"])
    for side in ("home", "away"):
        games = games.join(features.add_prefix(f"{side}_"), on=["match_id", f"{side}_team"])
    reports = walk_forward(games, VARIANTS)
    score = games.loc[reports["Baseline"].index]
    cols = [f"{side}_{FEATURES[0]}" for side in ("home", "away")]
    print(
        f"Scored {len(score)} fixtures; both clubs had player features on "
        f"{score[cols].notna().all(axis=1).sum()}."
    )
    for market, columns, actual in [
        ("1X2", P12, result_index(score["result"])),
        ("O/U 2.5", POU, np.where(score[GOALS].sum(axis=1).gt(2), 0, 1)),
    ]:
        losses = {name: log_loss(p[columns].to_numpy(), actual) for name, p in reports.items()}
        print(market, {name: round(values.mean(), 6) for name, values in losses.items()})
        for name in VARIANTS:
            delta = losses[name] - losses["Baseline"]
            dates = pd.to_datetime(score["date"], utc=True)
            print(
                name,
                round(delta.mean(), 6),
                *(block_interval(dates, delta, np.ones(len(delta)), weeks) for weeks in (1, 2)),
            )


if __name__ == "__main__":
    main()
