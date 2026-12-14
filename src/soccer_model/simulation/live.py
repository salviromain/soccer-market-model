"""Season simulation for the current season, and the Day 15 report.

Fits the xG Dixon-Coles on every result up to the latest date in the data, simulates the
rest of each league's season 20,000 times and writes title / top-4 / bottom-3 chances.
The report also shows how the simulator did on past seasons (simulation.validate).

Writes data/processed/season_sim_<season>.parquet, docs/season_simulation.md and
docs/figures/season_sim_reliability.png, docs/figures/season_sim_title.png.
Run: uv run python -m soccer_model.simulation.live [--season 2627]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from soccer_model.evaluation.market_baseline import LEAGUE_NAMES  # noqa: E402
from soccer_model.evaluation.report import (  # noqa: E402
    DIAGONAL,
    TEXT,
    TEXT_2,
    _style,
    calibration_bins,
)
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH  # noqa: E402
from soccer_model.models.walk_forward import add_targets, team_seasons  # noqa: E402
from soccer_model.simulation import validate  # noqa: E402
from soccer_model.simulation.season import (  # noqa: E402
    RATING_SD,
    SIM_CONFIG,
    league_state,
    simulate,
    summary,
)

REPORT = Path("docs/season_simulation.md")
FIG_RELIABILITY = Path("docs/figures/season_sim_reliability.png")
FIG_TITLE = Path("docs/figures/season_sim_title.png")
N_SIMS = 20_000
EVENT_NAMES = {"title": "Title", "top4": "Top 4", "bottom3": "Bottom 3"}
DIVS = ["E0", "SP1", "D1", "I1", "F1"]
BAR = "#257de0"


def live(matches: pd.DataFrame, season: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    ts = team_seasons(matches)
    rows = matches[matches["season"] == season]
    as_of = rows["date"].max() + pd.Timedelta(days=1)
    out = []
    for div in DIVS:
        league = add_targets(matches[matches["div"] == div], SIM_CONFIG)
        state = league_state(league, ts, season, as_of)
        sims = simulate(state, N_SIMS, rating_sd=RATING_SD, seed=2026)
        out.append(summary(state, sims).assign(div=div, season=season, as_of=as_of))
    return pd.concat(out, ignore_index=True), as_of


# ---------------------------------------------------------------- figures


def reliability_figure(v: pd.DataFrame, path: Path = FIG_RELIABILITY) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), facecolor="white")
    for ax, (event, name) in zip(axes, EVENT_NAMES.items(), strict=True):
        g = v[v["event"] == event]
        g = g[g["p"].between(0.01, 0.99)]  # sure things say nothing about calibration
        b = calibration_bins(g["p"].to_numpy(), g["happened"].to_numpy(bool), n_bins=8)
        _style(ax)
        ax.plot((0, 1), (0, 1), color=DIAGONAL, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(
            b["forecast"],
            b["observed"],
            color=BAR,
            linewidth=1.5,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=3,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{name}  (n={len(g):,})", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Simulated chance", color=TEXT_2, fontsize=9)
    axes[0].set_ylabel("How often it happened", color=TEXT_2, fontsize=9)
    fig.text(
        0.01,
        0.985,
        "Season simulator on past seasons (stopped at 1/4, 1/2 and 3/4 of the season). "
        "Each dot: one eighth of the team-checkpoints with a chance between 1% and 99%.",
        ha="left",
        va="top",
        fontsize=8.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def title_figure(t: pd.DataFrame, as_of: pd.Timestamp, path: Path = FIG_TITLE) -> None:
    """Title chances per league: every team at 1% or more."""
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), facecolor="white")
    rows = max(int((t[t["div"] == d]["p_title"] >= 0.01).sum()) for d in DIVS)
    for ax, div in zip(axes, DIVS, strict=True):
        g = t[(t["div"] == div) & (t["p_title"] >= 0.01)].sort_values("p_title")
        _style(ax)
        ax.grid(False, axis="y")
        y = np.arange(len(g))
        ax.barh(y, g["p_title"], color=BAR, height=0.6, zorder=3)
        for yi, p in zip(y, g["p_title"], strict=True):
            ax.text(p + 0.02, yi, f"{p:.0%}", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(y, g["team"], fontsize=9, color=TEXT)
        ax.set_ylim(len(g) - rows - 0.5, len(g) - 0.5)  # same bar size in every panel
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(LEAGUE_NAMES[div], color=TEXT, fontsize=10, loc="left")
    fig.text(
        0.01,
        0.99,
        f"Chance of winning the league, results up to {as_of - pd.Timedelta(days=1):%d %b %Y}"
        f" ({N_SIMS:,} simulated seasons)",
        ha="left",
        va="top",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- report


def _season_name(code: str) -> str:
    return f"20{code[:2]}/{code[2:]}"


def render(t: pd.DataFrame, as_of: pd.Timestamp, v: pd.DataFrame, season: str) -> str:
    s = validate.scores(v).reset_index()
    ll = s.pivot_table(
        index=["group", "variant"], columns="event", values="log_loss", sort=False
    ).assign(total=lambda x: x.sum(axis=1))
    title = v[v["event"] == "title"]
    rmse = (
        title.assign(err=(title["exp_pts"] - title["final_pts"]) ** 2)
        .groupby(["variant", "share"])["err"]
        .mean()
        .pow(0.5)
        .unstack()
    )
    last = as_of - pd.Timedelta(days=1)
    md = [
        f"# Season simulation: {_season_name(season)} as it stands",
        "",
        "Generated by `soccer_model.simulation.live` (history check: "
        "`soccer_model.simulation.validate`).",
        "",
        "## How it works",
        "",
        "- The xG Dixon-Coles (Day 10) is fitted on every match before the date, exactly as in "
        "the walk-forward forecasts.",
        "- Every remaining fixture is played by drawing a scoreline from the model's score "
        "grid, and the final table is ranked on points, then goal difference, then goals "
        "scored. Head-to-head tie-breaks and point deductions are ignored.",
        f"- Team ratings are not known exactly: each simulated season gives every team a small "
        f"random shift in attack and defence (standard deviation {RATING_SD:g} in log goals, "
        "about ±10% scoring rate), chosen on the development seasons.",
        "- Bottom 3 means the last three places; in Germany and France the third-last place "
        "goes to a play-off rather than straight down.",
        "",
        f"## {_season_name(season)}: results up to {last:%d %B %Y}",
        "",
        "![Title chances](figures/season_sim_title.png)",
        "",
        "In 2026/27 most matches have no Understat xG (the site is offline), so their xG comes "
        "from shots and shots on target (the agreed fallback).",
        "",
    ]
    for div in DIVS:
        g = t[t["div"] == div].sort_values(["exp_pts", "pts"], ascending=False)
        md += [
            f"### {LEAGUE_NAMES[div]}",
            "",
            "| Team | Played | Points | GD | Expected points | Title | Top 4 | Bottom 3 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in g.iterrows():
            md.append(
                f"| {r['team']} | {r['played']} | {r['pts']} | {r['gd']:+d} | "
                f"{r['exp_pts']:.0f} | {_pct(r['p_title'])} | {_pct(r['p_top4'])} | "
                f"{_pct(r['p_bottom3'])} |"
            )
        md.append("")
    md += [
        "## Does it tell the truth? Past seasons",
        "",
        "Every league-season from 2015/16 to 2025/26 (without 2019/20 and 2020/21, which "
        "ended without crowds) was stopped after a quarter, half and three quarters of its "
        "matches, the model fitted on what came before, and the rest simulated 4,000 times. "
        "The chances were then scored against the real final tables. *Flat* is a no-model "
        "baseline: every team equally strong, only the table so far counts.",
        "",
        "Log loss per team and event (lower is better):",
        "",
        "| Seasons | Version | Title | Top 4 | Bottom 3 | Total |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (group, variant), r in ll.iterrows():
        name = "flat (no model)" if variant == "flat" else variant.replace("sd=", "rating sd ")
        md.append(
            f"| {group} | {name} | {r['title']:.4f} | {r['top4']:.4f} | "
            f"{r['bottom3']:.4f} | {r['total']:.4f} |"
        )
    md += [
        "",
        "Final points, average miss (root mean square, points), all seasons:",
        "",
        "| Version | After 1/4 | After 1/2 | After 3/4 |",
        "|---|---:|---:|---:|",
    ]
    for variant in ("flat", "sd=0", f"sd={RATING_SD:g}"):
        r = rmse.loc[variant]
        md.append(f"| {variant} | {r[0.25]:.1f} | {r[0.5]:.1f} | {r[0.75]:.1f} |")
    md += [
        "",
        "![Season simulator reliability](figures/season_sim_reliability.png)",
        "",
        "**Reading it.** The model cuts the baseline's log loss by about a fifth in every "
        "group of seasons, including the test seasons, and at the halfway point it misses "
        "final points by about 6 against 9 for the baseline. Its chances are honest: when it "
        "says 30 to 50%, the event happened about a third of the time. Rating uncertainty "
        "barely matters (development: 0.3797 without, 0.3790 at 0.1); it was kept at the "
        "development optimum.",
        "",
    ]
    return "\n".join(md)


def _pct(p: float) -> str:
    if p == 0:
        return "-"
    if p < 0.005:
        return "<1%"
    if p > 0.995:
        return ">99%"
    return f"{p:.0%}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", default="2627")
    args = parser.parse_args(argv)
    matches = pd.read_parquet(MATCHES_PATH)
    t, as_of = live(matches, args.season)
    out = Path(f"data/processed/season_sim_{args.season}.parquet")
    t.to_parquet(out, index=False)
    v = pd.read_parquet(validate.OUT)
    reliability_figure(v[v["variant"] == f"sd={RATING_SD:g}"])
    title_figure(t, as_of)
    REPORT.write_text(render(t, as_of, v, args.season))
    with pd.option_context("display.width", 200):
        for div in DIVS:
            print(t[t["div"] == div].drop(columns="as_of").head(4).round(3).to_string(index=False))
    print(f"wrote {out}, {REPORT}, {FIG_RELIABILITY}, {FIG_TITLE}")


if __name__ == "__main__":
    main()
