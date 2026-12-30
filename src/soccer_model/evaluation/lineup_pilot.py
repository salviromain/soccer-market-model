"""Evaluate lineup changes on archived EPL forecasts with an explicit timing mode."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.evaluation.attacker_pilot import (
    GOALS,
    POSITIONS,
    SEASONS,
    fpl_season,
    pilot_games,
    walk_forward,
)
from soccer_model.evaluation.scoring import log_loss, result_index
from soccer_model.forward.ledger import P12, POU
from soccer_model.replay.engine import utc
from soccer_model.replay.evaluate import block_interval

FEATURES = ["attacking_change", "regulars_missing"]
VARIANTS = {
    "Attacking change": ["attacking_change"],
    "Regulars missing": ["regulars_missing"],
    "Both": FEATURES,
}
CUTOFF_MINUTES = 15


def archived_xis(players: pd.DataFrame) -> pd.DataFrame:
    """Extract actual starters. Archive fields do not establish announcement time."""
    if not players["starts"].isin([0, 1]).all():
        raise ValueError("Expected binary starter flags")
    starts = players.loc[players["starts"].eq(1), ["match_id", "team", "element"]]
    if not starts.groupby(["match_id", "team"]).size().eq(11).all():
        raise ValueError("Incomplete or ambiguous archived lineup")
    return starts


def announced_xis(players: pd.DataFrame, announcements: pd.DataFrame) -> pd.DataFrame:
    """Take the latest complete version observed by T−15 for each team."""
    keys = ["match_id", "team", "announced_at"]
    cols = [*keys, "element", "source"]
    announced = announcements[cols].copy()
    if announced[cols].isna().any().any():
        raise ValueError("Every announcement needs a player ID, timestamp and source")
    announced["announced_at"] = utc(announced["announced_at"])
    ko = players[["match_id", "team", "kickoff_time"]].drop_duplicates()
    ko["kickoff_time"] = utc(ko["kickoff_time"])
    announced = announced.merge(ko, on=["match_id", "team"], how="left", validate="many_to_one")
    if announced["kickoff_time"].isna().any():
        raise ValueError("Unknown fixture/team or missing kickoff")
    if announced.duplicated([*keys, "element"]).any():
        raise ValueError("Duplicate player in an announcement")
    size = announced.groupby(keys)["element"].transform("size")
    cutoff = announced["kickoff_time"] - pd.Timedelta(minutes=CUTOFF_MINUTES)
    eligible = announced.loc[size.eq(11) & announced["announced_at"].le(cutoff)]
    latest = eligible.groupby(["match_id", "team"])["announced_at"].transform("max")
    named = eligible.loc[eligible["announced_at"].eq(latest), ["match_id", "team", "element"]]
    if named.duplicated(["match_id", "element"]).any():
        raise ValueError("Same player named for both teams")
    return named


def lineup_features(games: pd.DataFrame, history: pd.DataFrame, xis: pd.DataFrame) -> pd.DataFrame:
    """Past player form is strictly date-lagged; current lineup contributes only identities."""
    history = history.sort_values("date")
    named = xis.groupby(["match_id", "team"])["element"].agg(list).to_dict()
    prior_starts = archived_xis(history)
    records = []
    for date, batch in games.groupby("date", sort=True):
        past = history.loc[history["date"].lt(date)]
        past_starts = prior_starts.loc[prior_starts["match_id"].isin(past["match_id"])]
        for game in batch.itertuples(index=False):
            for team in (game.home_team, game.away_team):
                xi = named.get((game.match_id, team))
                starter_rows = past_starts.loc[past_starts["team"].eq(team)]
                previous = past.loc[
                    past["team"].eq(team) & past["match_id"].isin(starter_rows["match_id"])
                ]
                previous_ids = previous["match_id"].drop_duplicates()
                if xi is None or len(previous_ids) < 5:
                    records.append((game.match_id, team, np.nan, np.nan))
                    continue
                last_five = starter_rows.loc[starter_rows["match_id"].isin(previous_ids.tail(5))]
                chance_to_start = last_five.groupby("element").size() / 5
                long = previous.loc[previous["match_id"].isin(previous_ids.tail(15))]
                last_role = long.drop_duplicates("element", keep="last").set_index("element")[
                    "position"
                ]
                rates = long.dropna(subset=["xg"]).groupby("element")[["xg", "minutes"]].sum()
                rates = rates.reindex(last_role.index, fill_value=0)
                prior = last_role.map(POSITIONS | {"DEF": 0.06, "GK": 0.0}).fillna(0.0)
                strength = (rates["xg"] + 5 * prior) / (rates["minutes"] / 90 + 5)
                expected = float(strength.reindex(chance_to_start.index) @ chance_to_start)
                # An unknown arrival gets the typical starter's attacking contribution.
                confirmed = strength.reindex(xi).fillna(expected / 11).sum()
                missing = chance_to_start.loc[~chance_to_start.index.isin(xi)].sum()
                records.append((game.match_id, team, confirmed - expected, missing))
    return pd.DataFrame(records, columns=["match_id", "team", *FEATURES])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fpl-root", type=Path, default=Path("data/raw/fpl_pilot"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reconstructed", action="store_true")
    mode.add_argument("--announcements", type=Path, help="Timestamped full XI snapshots in CSV")
    args = parser.parse_args()
    games = pilot_games()
    players = pd.concat(
        [
            fpl_season(args.fpl_root, season, fixtures, with_starts=True)
            for season, fixtures in games.groupby("season")
        ],
        ignore_index=True,
    )
    if args.announcements:
        xis = announced_xis(players, pd.read_csv(args.announcements))
        print("Observed mode: both lineups must be complete by T−15")
    else:
        xis = archived_xis(players)
        print("Reconstructed starting XIs: match-specific announcement times are unverified")
    parts = []
    for _, batch in games.groupby("season"):
        history = players.loc[players["match_id"].isin(batch["match_id"])]
        parts.append(lineup_features(batch, history, xis))
    features = pd.concat(parts).set_index(["match_id", "team"])
    for side in ("home", "away"):
        games = games.join(features.add_prefix(f"{side}_"), on=["match_id", f"{side}_team"])
    ready = games[["home_attacking_change", "away_attacking_change"]].notna().all(axis=1)
    if args.announcements:
        games = games.loc[ready]
        ready = ready.loc[games.index]
    counts = games.loc[ready].groupby("season").size()
    print("Fixtures with usable features on both sides:", counts.to_dict())
    if counts.get(SEASONS[0], 0) < 100 or counts.get(SEASONS[1], 0) < 1:
        parser.exit(1, "Insufficient coverage for a timing-verified walk-forward run.\n")
    reports = walk_forward(games, VARIANTS)
    score = games.loc[reports["Baseline"].index]
    print(f"Scored {len(score)} fixtures on the same sample for every variant")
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
