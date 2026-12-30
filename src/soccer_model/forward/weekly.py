"""Record future match probabilities and update the weekly evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.forward import calibration, hot_streak
from soccer_model.forward.ledger import (
    FIXTURES_URL,
    P12,
    POU,
    score_settled,
    settled_matches,
    upcoming,
)
from soccer_model.ingest import matches, snapshots, understat
from soccer_model.models.dixon_coles import outcome_probabilities, score_grid
from soccer_model.models.walk_forward import add_targets, team_seasons
from soccer_model.simulation.season import SIM_CONFIG, league_state

SEASON = "2627"
OUT = Path("reports/forward")
COLUMNS = [
    "match_id",
    "div",
    "season",
    "home_team",
    "away_team",
    "kickoff_utc",
    "recorded_utc",
    "model",
    "revision",
    "fixture_sha256",
    *P12,
    *POU,
    "exp_home_goals",
    "exp_away_goals",
    "rho",
]


def rescale_xg(history: pd.DataFrame) -> tuple[pd.DataFrame, float, int]:
    """Match the two providers' pooled mean on the archived overlap available at fit time."""
    current = history["season"].eq(SEASON)
    cols = ["home_xg", "away_xg", "fd_home_xg", "fd_away_xg"]
    overlap = history.loc[current & history["exclude_reason"].isna(), cols].dropna()
    archived = overlap[cols[:2]].to_numpy().sum()
    native = overlap[cols[2:]].to_numpy().sum()
    if not len(overlap) or not (native > 0 and archived > 0):
        raise ValueError("No valid Football-Data / Understat xG overlap")
    scale = float(archived / native)
    history = history.copy()
    for side in ("home", "away"):
        col = f"{side}_xg"
        fill = current & history[col].isna()
        history.loc[fill, col] = history.loc[fill, f"fd_{side}_xg"] * scale
    return history, scale, len(overlap)


def predict(history: pd.DataFrame, fixtures: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame(columns=COLUMNS)
    targeted = add_targets(history, SIM_CONFIG)
    seasons = team_seasons(history)
    rows = []
    for div, games in fixtures.groupby("div"):
        state = league_state(targeted.loc[targeted["div"].eq(div)], seasons, SEASON, cutoff)
        for game in games.to_dict("records"):
            home_rate, away_rate = state.model.expected_goals(game["home_team"], game["away_team"])
            grid = score_grid(home_rate, away_rate, state.model.rho)
            if not np.isfinite(grid).all() or (grid < 0).any():
                raise ValueError(f"Invalid score grid for {game['match_id']}")
            p = outcome_probabilities(grid)
            rows.append(
                game
                | {"exp_home_goals": home_rate, "exp_away_goals": away_rate, "rho": state.model.rho}
                | dict(
                    zip(
                        P12 + POU,
                        (
                            p["home"],
                            p["draw"],
                            p["away"],
                            p["over_2_5"],
                            p["under_2_5"],
                        ),
                        strict=True,
                    )
                )
            )
    return pd.DataFrame(rows)


def run(fixture_path: Path | None, revision: str, dry_run: bool) -> None:
    content = (
        fixture_path.read_bytes()
        if fixture_path
        else snapshots.fetch(FIXTURES_URL, snapshots.make_session())
    )
    now = pd.Timestamp.now(tz="UTC")
    cutoff = now.tz_convert("Europe/London").tz_localize(None).normalize()
    raw = matches.read_football_data()
    raw = raw.loc[raw["season"].le(SEASON)]
    xg = understat.xg_matches(understat.DEFAULT_ROOT)
    finished = matches.build_matches(
        matches.clean_football_data(raw), xg, matches.load_team_names()
    )
    file = OUT / "forecasts.csv"
    ledger = (
        pd.read_csv(file, dtype={"season": str}, float_precision="round_trip")
        if file.exists()
        else pd.DataFrame(columns=COLUMNS)
    )
    fixtures = upcoming(content, SEASON, now)
    seen = set(ledger["match_id"]) | set(finished["match_id"])
    fixtures = fixtures.loc[~fixtures["match_id"].isin(seen)]
    training, scale, overlap = rescale_xg(finished.loc[finished["date"].lt(cutoff)])
    print(f"Football-Data xG multiplier {scale:.4f} from {overlap} overlapping matches")
    print(f"Training cutoff {cutoff.date()} (UK date, exclusive)")
    forecasts = predict(training, fixtures, cutoff)
    if not forecasts.empty:
        recorded = pd.Timestamp.now(tz="UTC")
        forecasts = forecasts.loc[
            forecasts["kickoff_utc"].gt(recorded + pd.Timedelta(minutes=30))
        ].assign(
            recorded_utc=recorded.isoformat(),
            model="dc_xg_v1",
            revision=revision,
            fixture_sha256=snapshots.sha256(content),
        )[COLUMNS]
        forecasts["kickoff_utc"] = forecasts["kickoff_utc"].map(pd.Timestamp.isoformat)
        config = json.loads(calibration.CONFIG.read_text())
        forecasts = calibration.record(forecasts, config)
        forecasts = hot_streak.record(
            training, forecasts, json.loads(hot_streak.CONFIG.read_text())
        )
        ledger = forecasts if ledger.empty else pd.concat([ledger, forecasts], ignore_index=True)
    current = finished.loc[finished["season"].eq(SEASON)]
    settled = settled_matches(ledger, current)
    scores = score_settled(settled)
    shadow_scores, shadow_bins = calibration.compare(settled)
    hot_streak_scores = hot_streak.compare(settled)
    results = settled[["match_id", "home_goals", "away_goals", "source_1x2", "source_ou"]]
    print(f"{len(forecasts)} new forecasts, {len(ledger)} total")
    print(scores.to_string(index=False) if not scores.empty else "No scored forecasts yet")
    if dry_run:
        return
    snapshots.write_atomic(file, ledger.to_csv(index=False).encode())
    snapshots.write_atomic(OUT / "scores.csv", scores.to_csv(index=False).encode())
    snapshots.write_atomic(OUT / "results.csv", results.to_csv(index=False).encode())
    form_results = current.loc[
        current["exclude_reason"].isna() & current["result"].isin(["H", "D", "A"]),
        ["div", "date", "home_team", "away_team", "result"],
    ].sort_values(["date", "div", "home_team"])
    snapshots.write_atomic(OUT / "form_results.csv", form_results.to_csv(index=False).encode())
    snapshots.write_atomic(
        OUT / "hot_streak_scores.csv", hot_streak_scores.to_csv(index=False).encode()
    )
    snapshots.write_atomic(
        OUT / "calibration_scores.csv", shadow_scores.to_csv(index=False).encode()
    )
    snapshots.write_atomic(
        OUT / "calibration_reliability.csv", shadow_bins.to_csv(index=False).encode()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, help="Saved fixture CSV for a dry run")
    parser.add_argument("--revision", required=True, help="Git revision that produced the forecast")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.fixtures and not args.dry_run:
        parser.error("--fixtures requires --dry-run")
    run(args.fixtures, args.revision, args.dry_run)


if __name__ == "__main__":
    main()
