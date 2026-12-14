"""Evaluation harness: one model's predictions against the closing line, by league.

Works for any predictions file with match_id, p_home/p_draw/p_away and p_over/p_under.
Joins it to data/processed/market.parquet and writes:

- docs/evaluation_<name>.md: scores, the model-minus-market gap with paired bootstrap
  95% intervals, calibration (ECE) tables
- docs/figures/<name>_reliability.png, docs/figures/<name>_gap_by_league.png

Run: uv run python -m soccer_model.evaluation.report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from soccer_model.evaluation import scoring  # noqa: E402
from soccer_model.evaluation.market_baseline import DEFAULT_OUT as MARKET_PATH  # noqa: E402
from soccer_model.evaluation.market_baseline import LEAGUE_NAMES  # noqa: E402

DEFAULT_PREDICTIONS = Path("data/processed/predictions_dc.parquet")
DOCS = Path("docs")
FIGURES = DOCS / "figures"
OU_FROM = "1920"  # O/U benchmark only from 2019/20 (docs/decisions.md)
N_BOOT = 2000
SEED = 20260814
N_BINS = 10

X12 = ("home", "draw", "away")
OU = ("over", "under")
METRICS = {"log_loss": scoring.log_loss, "brier": scoring.brier, "rps": scoring.rps}

# Chart styling (dataviz reference palette; validated for colour-blind separation).
MODEL_COLOR = "#257de0"
MARKET_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
DIAGONAL = "#9c9c9c"


# ---------------------------------------------------------------- data


def load(predictions: Path, market: Path = MARKET_PATH) -> pd.DataFrame:
    """Matches with both a model prediction and a closing-line benchmark (1X2)."""
    pred = pd.read_parquet(predictions)
    mkt = pd.read_parquet(market)
    probs = [f"p_{o}" for o in X12 + OU]
    df = pred[["match_id", "div", "season", "date", *probs]].merge(
        mkt[["match_id", "result", "over_2_5", "source_1x2", "source_ou", *probs]],
        on="match_id",
        suffixes=("_model", "_market"),
        validate="one_to_one",
    )
    return df[df["source_1x2"].notna() & df["result"].notna()].reset_index(drop=True)


def probs(df: pd.DataFrame, who: str, outcomes: tuple[str, ...]) -> np.ndarray:
    return df[[f"p_{o}_{who}" for o in outcomes]].to_numpy(dtype=float)


def ou_subset(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["source_ou"].notna() & (df["season"] >= OU_FROM)].reset_index(drop=True)


def per_match(df: pd.DataFrame, who: str, market: str = "1x2") -> dict[str, np.ndarray]:
    """Per-match scores for one forecaster on one market."""
    if market == "1x2":
        p, y = probs(df, who, X12), scoring.result_index(df["result"])
    else:
        p, y = probs(df, who, OU), np.where(df["over_2_5"].to_numpy(dtype=bool), 0, 1)
    return {name: f(p, y) for name, f in METRICS.items()}


# ---------------------------------------------------------------- statistics


def paired_bootstrap(
    diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean of a per-match difference and its percentile bootstrap interval.

    Paired: each resample keeps a match's model score and market score together, so the
    interval reflects how much the *gap* varies, not each score on its own.
    """
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    chunk = 250
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(k, n))
        means[start : start + k] = diff[idx].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(diff.mean()), float(lo), float(hi)


def calibration_bins(p: np.ndarray, hit: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-count bins of forecast probability: mean forecast vs how often it happened.

    Equal-count, not equal-width: draw forecasts sit between ~15% and ~35%, so equal-width
    bins would put nearly every match in two bins.
    """
    order = np.argsort(p, kind="stable")
    bins = np.empty(len(p), dtype=int)
    bins[order] = np.arange(len(p)) * n_bins // len(p)
    out = (
        pd.DataFrame({"bin": bins, "p": p, "hit": hit.astype(float)})
        .groupby("bin")
        .agg(n=("p", "size"), forecast=("p", "mean"), observed=("hit", "mean"))
        .reset_index(drop=True)
    )
    return out


def ece(p: np.ndarray, hit: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error: match-weighted mean |forecast - observed| over bins."""
    b = calibration_bins(p, hit, n_bins)
    return float((b["n"] * (b["forecast"] - b["observed"]).abs()).sum() / b["n"].sum())


def ece_noise(p: np.ndarray, n_bins: int = N_BINS, n_sims: int = 200, seed: int = SEED) -> float:
    """ECE a perfectly calibrated forecaster would still show, from luck alone: outcomes
    drawn from the forecasts themselves. The yardstick for reading an ECE."""
    rng = np.random.default_rng(seed)
    return float(np.mean([ece(p, rng.random(len(p)) < p, n_bins) for _ in range(n_sims)]))


def outcome_hits(df: pd.DataFrame) -> dict[str, np.ndarray]:
    r = df["result"].to_numpy()
    return {"home": r == "H", "draw": r == "D", "away": r == "A"}


# ---------------------------------------------------------------- tables


def gap_table(df: pd.DataFrame, by: str | None, market: str = "1x2") -> pd.DataFrame:
    """Model and market mean scores plus the gap (model - market) with 95% CI, per group."""
    groups = [("All", df)] if by is None else list(df.groupby(by, sort=True))
    rows = []
    for key, g in groups:
        model, mkt = per_match(g, "model", market), per_match(g, "market", market)
        row = {"group": key, "n": len(g)}
        for name in METRICS:
            mean, lo, hi = paired_bootstrap(model[name] - mkt[name])
            row |= {
                f"{name}_model": model[name].mean(),
                f"{name}_market": mkt[name].mean(),
                f"{name}_gap": mean,
                f"{name}_lo": lo,
                f"{name}_hi": hi,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def ece_table(df: pd.DataFrame, df_ou: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome, hit in outcome_hits(df).items():
        rows.append(
            {
                "outcome": outcome,
                "n": len(df),
                "model": ece(df[f"p_{outcome}_model"].to_numpy(), hit),
                "market": ece(df[f"p_{outcome}_market"].to_numpy(), hit),
                "noise": ece_noise(df[f"p_{outcome}_market"].to_numpy()),
            }
        )
    over = df_ou["over_2_5"].to_numpy(dtype=bool)
    rows.append(
        {
            "outcome": "over 2.5",
            "n": len(df_ou),
            "model": ece(df_ou["p_over_model"].to_numpy(), over),
            "market": ece(df_ou["p_over_market"].to_numpy(), over),
            "noise": ece_noise(df_ou["p_over_market"].to_numpy()),
        }
    )
    return pd.DataFrame(rows)


def promoted_table(df: pd.DataFrame, predictions: Path) -> pd.DataFrame | None:
    pred = pd.read_parquet(predictions)
    if not {"home_promoted", "away_promoted"} <= set(pred.columns):
        return None
    flag = pred.set_index("match_id")[["home_promoted", "away_promoted"]].any(axis=1)
    tagged = df.assign(
        promoted=df["match_id"].map(flag).map({True: "With a promoted team", False: "Neither"})
    )
    return gap_table(tagged, "promoted")


# ---------------------------------------------------------------- figures


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def reliability_figure(df: pd.DataFrame, df_ou: pd.DataFrame, model_name: str, path: Path) -> None:
    """Four panels (home, draw, away, over 2.5): forecast vs observed, model and market."""
    panels = [(o.capitalize() + " win" if o != "draw" else "Draw", o, df) for o in X12]
    panels.append(("Over 2.5 goals", "over", df_ou))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), facecolor="white")
    for ax, (title, outcome, data) in zip(axes, panels, strict=True):
        hit = data["over_2_5"].to_numpy(bool) if outcome == "over" else outcome_hits(data)[outcome]
        curves = {
            who: calibration_bins(data[f"p_{outcome}_{who}"].to_numpy(), hit)
            for who in ("model", "market")
        }
        lo = min(min(c["forecast"].min(), c["observed"].min()) for c in curves.values())
        hi = max(max(c["forecast"].max(), c["observed"].max()) for c in curves.values())
        pad = 0.04
        lim = (max(0.0, lo - pad), min(1.0, hi + pad))
        _style(ax)
        ax.plot(lim, lim, color=DIAGONAL, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        for who, color, label in (
            ("market", MARKET_COLOR, "Closing line"),
            ("model", MODEL_COLOR, model_name),
        ):
            c = curves[who]
            ax.plot(
                c["forecast"],
                c["observed"],
                color=color,
                linewidth=1.5,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=label,
                zorder=3,
            )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  (n={len(data):,})", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Forecast probability", color=TEXT_2, fontsize=9)
    axes[0].set_ylabel("How often it happened", color=TEXT_2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        bbox_to_anchor=(0.01, 1.0),
    )
    fig.text(
        0.99,
        0.985,
        "Each dot: one tenth of matches, sorted by forecast. On the dashed line = calibrated.",
        ha="right",
        va="top",
        fontsize=8.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def gap_figure(by_league: pd.DataFrame, overall: pd.DataFrame, path: Path) -> None:
    """Log-loss gap to the market with 95% CI, one row per league plus all leagues."""
    t = pd.concat([by_league, overall], ignore_index=True)
    labels = [LEAGUE_NAMES.get(g, g) if g != "All" else "All leagues" for g in t["group"]]
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor="white")
    _style(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    ax.axvline(0, color=DIAGONAL, linewidth=1)
    ax.hlines(y, t["log_loss_lo"], t["log_loss_hi"], color=MODEL_COLOR, linewidth=2)
    ax.plot(
        t["log_loss_gap"],
        y,
        "o",
        color=MODEL_COLOR,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    for yi, (_, r) in zip(y, t.iterrows(), strict=True):
        ax.text(
            r["log_loss_hi"] + 0.0012,
            yi,
            f"{r['log_loss_gap']:+.4f}",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    ax.set_yticks(y, labels, color=TEXT, fontsize=9)
    ax.set_xlim(min(-0.004, t["log_loss_lo"].min() - 0.003), t["log_loss_hi"].max() + 0.009)
    ax.set_xlabel(
        "Log loss: model minus closing line (right of 0 = market better)",
        color=TEXT_2,
        fontsize=9,
    )
    ax.set_title(
        "Gap to the closing line, with 95% bootstrap interval",
        color=TEXT,
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- markdown


def _gap_md(t: pd.DataFrame, label: str, metrics: tuple[str, ...] = ("log_loss", "rps")) -> str:
    head = f"| {label} | Matches |"
    sep = "|---|---:|"
    for m in metrics:
        name = m.replace("_", " ").replace("rps", "RPS").replace("brier", "Brier")
        head += f" {name}: model | {name}: market | {name}: gap [95% CI] |"
        sep += "---:|---:|---|"
    lines = [head, sep]
    for _, r in t.iterrows():
        g = LEAGUE_NAMES.get(r["group"], r["group"]) if label == "League" else r["group"]
        if label == "Season":
            g = f"20{g[:2]}/{g[2:]}"
        line = f"| {g} | {r['n']:,} |"
        for m in metrics:
            line += (
                f" {r[f'{m}_model']:.4f} | {r[f'{m}_market']:.4f} |"
                f" {r[f'{m}_gap']:+.4f} [{r[f'{m}_lo']:+.4f}, {r[f'{m}_hi']:+.4f}] |"
            )
        lines.append(line)
    return "\n".join(lines)


def _league_order(t: pd.DataFrame) -> pd.DataFrame:
    order = {d: i for i, d in enumerate(LEAGUE_NAMES)}
    return t.sort_values("group", key=lambda g: g.map(order)).reset_index(drop=True)


def render(
    df: pd.DataFrame,
    df_ou: pd.DataFrame,
    model_name: str,
    slug: str,
    predictions: Path,
    figures: Path = FIGURES,
) -> str:
    overall = gap_table(df, None)
    by_league = _league_order(gap_table(df, "div"))
    by_season = gap_table(df, "season")
    ou_overall = gap_table(df_ou, None, "ou")
    ou_league = _league_order(gap_table(df_ou, "div", "ou"))
    eces = ece_table(df, df_ou)
    promoted = promoted_table(df, predictions)

    rel_png = figures / f"{slug}_reliability.png"
    gap_png = figures / f"{slug}_gap_by_league.png"
    reliability_figure(df, df_ou, model_name, rel_png)
    gap_figure(by_league, overall, gap_png)

    o = overall.iloc[0]
    seasons = sorted(df["season"].unique())
    rel = lambda p: p.relative_to(DOCS).as_posix() if p.is_relative_to(DOCS) else p.as_posix()  # noqa: E731

    md = [
        f"# {model_name} vs the closing line",
        "",
        f"Generated by `soccer_model.evaluation.report` from `{predictions.as_posix()}`. "
        f"Seasons: {', '.join(seasons)}. Every forecast was made from past matches only "
        "(walk-forward). Benchmark: de-vigged closing odds (Pinnacle, else Betfair; power "
        "method). Lower scores are better; **gap = model minus market**, so a positive gap "
        "means the market was better.",
        "",
        "## Headline",
        "",
        f"Over {o['n']:,} matches, {model_name} log loss is **{o['log_loss_model']:.4f}** "
        f"against the closing line's **{o['log_loss_market']:.4f}**: a gap of "
        f"**{o['log_loss_gap']:+.4f}** (95% CI {o['log_loss_lo']:+.4f} to "
        f"{o['log_loss_hi']:+.4f}).",
        "",
        "For scale: guessing a third each scores 1.0986; the gap from uniform guessing to the "
        f"market is {1.0986 - o['log_loss_market']:.4f}, so the model covers "
        f"{(1.0986 - o['log_loss_model']) / (1.0986 - o['log_loss_market']):.0%} of the way "
        "from knowing nothing to the market.",
        "",
        f"![Gap to the closing line by league]({rel(gap_png)})",
        "",
        "## 1X2 by league",
        "",
        _gap_md(pd.concat([by_league, overall], ignore_index=True), "League"),
        "",
        "Brier score (same matches):",
        "",
        _gap_md(pd.concat([by_league, overall], ignore_index=True), "League", ("brier",)),
        "",
        "## 1X2 by season",
        "",
        _gap_md(by_season, "Season", ("log_loss",)),
        "",
    ]
    if promoted is not None:
        md += [
            "## Matches with a promoted team",
            "",
            _gap_md(promoted, "Which matches", ("log_loss",)),
            "",
        ]
    md += [
        "## Over/Under 2.5",
        "",
        f"From 2019/20 only (Pinnacle O/U odds start there). {len(df_ou):,} "
        "matches. Log loss here is for a two-way market, so it is not comparable to 1X2.",
        "",
        _gap_md(pd.concat([ou_league, ou_overall], ignore_index=True), "League", ("log_loss",)),
        "",
        "## Calibration",
        "",
        "Does a 30% forecast happen 30% of the time? Matches are sorted by forecast and split "
        f"into {N_BINS} equal-sized groups; ECE (expected calibration error) is the average "
        "distance between forecast and outcome rate across groups, weighted by matches. "
        "Lower is better. Even a perfect forecaster shows some ECE from luck; the last column "
        "is that luck level (outcomes simulated from the market's own forecasts). An ECE near "
        "it means no detectable miscalibration.",
        "",
        f"![Reliability diagrams]({rel(rel_png)})",
        "",
        "| Outcome | Matches | ECE: model | ECE: market | Luck level |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {r['outcome']} | {r['n']:,} | {r['model']:.2%} | {r['market']:.2%} |"
            f" {r['noise']:.2%} |"
            for _, r in eces.iterrows()
        ),
        "",
        "## Method notes",
        "",
        f"- Intervals: paired bootstrap, {N_BOOT:,} resamples of matches (fixed seed). Each "
        "resample keeps a match's model and market scores together.",
        "- Matches are treated as independent. Forecasts made in the same weekly refit share "
        "a fitted model, so the true intervals are a little wider.",
        "- Calibration bins have equal match counts. The figure's table view is the ECE table "
        "above and the bin values below.",
        "",
        "<details><summary>Reliability bin values</summary>",
        "",
        "| Outcome | Forecaster | Forecast | Happened | Matches |",
        "|---|---|---:|---:|---:|",
    ]
    for outcome, data in (("home", df), ("draw", df), ("away", df), ("over", df_ou)):
        hit = data["over_2_5"].to_numpy(bool) if outcome == "over" else outcome_hits(data)[outcome]
        for who, label in (("model", model_name), ("market", "Closing line")):
            b = calibration_bins(data[f"p_{outcome}_{who}"].to_numpy(), hit)
            md += [
                f"| {outcome} | {label} | {r.forecast:.1%} | {r.observed:.1%} | {r.n:,} |"
                for r in b.itertuples()
            ]
    md += ["", "</details>", ""]
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    ap.add_argument("--market", type=Path, default=MARKET_PATH)
    ap.add_argument("--name", default="Dixon-Coles")
    ap.add_argument("--slug", default="dc")
    args = ap.parse_args()

    df = load(args.predictions, args.market)
    md = render(df, ou_subset(df), args.name, args.slug, args.predictions)
    out = DOCS / f"evaluation_{args.slug}.md"
    out.write_text(md)
    print(f"wrote {out} ({len(df):,} matches)")


if __name__ == "__main__":
    main()
