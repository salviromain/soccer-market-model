"""Does the season simulator tell the truth? Checked on past seasons.

Each league-season is stopped after a quarter, half and three quarters of its matches. The
model is fitted on what came before, the rest is simulated, and the chances of winning the
title, finishing top 4 and finishing bottom 3 are scored against what really happened
(Brier score and log loss per team and event), with:

- a no-model baseline: every team equally strong (only the table so far counts);
- rating uncertainty `rating_sd` from 0 to 0.2, chosen on the development seasons only.

2019/20 and 2020/21 are left out (no-crowd matches in the run-in).

Writes docs/season_simulation.md, docs/figures/season_sim_reliability.png and
data/processed/season_sim_validation.parquet.
Run: uv run python -m soccer_model.simulation.validate
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH
from soccer_model.models.walk_forward import (
    DEV_SEASONS,
    SELECTION_SEASONS,
    TEST_SEASONS,
    add_targets,
    team_seasons,
)
from soccer_model.simulation.season import (
    SIM_CONFIG,
    final_positions,
    league_state,
    simulate,
)

OUT = Path("data/processed/season_sim_validation.parquet")
SHARES = (0.25, 0.5, 0.75)
SDS = (0.0, 0.05, 0.10, 0.15, 0.20)
N_SIMS = 4000
SEASONS = {
    "Development": [s for s in DEV_SEASONS if s != "1920"],
    "Selection": SELECTION_SEASONS,
    "Test": TEST_SEASONS,
}
EVENTS = ("title", "top4", "bottom3")


def checkpoint_dates(rows: pd.DataFrame, shares=SHARES) -> list[pd.Timestamp]:
    """First date by which `share` of the season's matches have been played."""
    dates = rows["date"].sort_values().to_numpy()
    return [pd.Timestamp(dates[int(round(s * len(dates)))]) for s in shares]


def _events(pos: np.ndarray, n: int) -> dict[str, np.ndarray]:
    return {"title": pos == 1, "top4": pos <= 4, "bottom3": pos >= n - 2}


def validate_league(args) -> pd.DataFrame:
    league, ts, seasons = args
    out = []
    for season in seasons:
        rows = league[league["season"] == season]
        if rows.empty:
            continue
        for share, as_of in zip(SHARES, checkpoint_dates(rows), strict=True):
            state = league_state(league, ts, season, as_of)
            n = len(state.teams)
            actual = final_positions(rows, state.teams).reindex(state.teams).to_numpy()
            happened = _events(actual, n)
            variants = [("flat", 0.0, True)] + [(f"sd={sd:g}", sd, False) for sd in SDS]
            for name, sd, flat in variants:
                sims = simulate(state, N_SIMS, rating_sd=sd, seed=1, flat=flat)
                chance = _events(sims["position"], n)
                for event in EVENTS:
                    out.append(
                        pd.DataFrame(
                            {
                                "div": state.div,
                                "season": season,
                                "share": share,
                                "variant": name,
                                "rating_sd": sd,
                                "team": state.teams,
                                "event": event,
                                "p": chance[event].mean(axis=0),
                                "happened": happened[event],
                                "exp_pts": sims["points"].mean(axis=0),
                                "final_pts": _final_points(rows, state.teams),
                            }
                        )
                    )
    return pd.concat(out, ignore_index=True)


def _final_points(rows: pd.DataFrame, teams: list[str]) -> np.ndarray:
    from soccer_model.simulation.season import table

    return table(rows, teams)["pts"].to_numpy()


def run(matches: pd.DataFrame) -> pd.DataFrame:
    ts = team_seasons(matches)
    seasons = [s for group in SEASONS.values() for s in group]
    jobs = []
    for div in sorted(matches["div"].unique()):
        league = add_targets(matches[matches["div"] == div], SIM_CONFIG)
        jobs.append((league, ts, seasons))
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        parts = list(pool.map(validate_league, jobs))
    df = pd.concat(parts, ignore_index=True)
    group = {s: g for g, ss in SEASONS.items() for s in ss}
    return df.assign(group=df["season"].map(group))


def scores(df: pd.DataFrame) -> pd.DataFrame:
    """Brier and log loss per variant, group and event (mean over team-checkpoints)."""
    p = df["p"].clip(1e-4, 1 - 1e-4)
    y = df["happened"].astype(float)
    d = df.assign(brier=(p - y) ** 2, log_loss=-(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return d.groupby(["group", "variant", "event"], sort=False)[["brier", "log_loss"]].mean()


def main() -> None:
    matches = pd.read_parquet(MATCHES_PATH)
    df = run(matches)
    df.to_parquet(OUT, index=False)
    s = scores(df).reset_index()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(
            s.pivot_table(
                index=["group", "variant"], columns="event", values="log_loss", sort=False
            )
            .assign(total=lambda t: t.sum(axis=1))
            .round(4)
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
