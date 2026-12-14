"""Model comparison (Day 12): every model against the pre-closing and closing lines, 1X2 and
Over/Under 2.5, development and selection seasons; draw reliability; does the model know
anything the market does not; where the gap to the market comes from.

Final model: 50/50 blend of XGBoost (with stakes features) and the xG Dixon-Coles
(weight chosen on the development seasons), saved to data/processed/predictions_blend.parquet.

Writes docs/model_comparison.md and docs/figures/draw_reliability.png.
Run: uv run python -m soccer_model.evaluation.compare
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from soccer_model.evaluation import devig, scoring  # noqa: E402
from soccer_model.evaluation.market_baseline import (  # noqa: E402
    DEFAULT_OUT as MARKET_PATH,
)
from soccer_model.evaluation.market_baseline import has_all, odds  # noqa: E402
from soccer_model.evaluation.report import (  # noqa: E402
    DIAGONAL,
    _style,
    calibration_bins,
    ece,
    paired_bootstrap,
)
from soccer_model.ingest.matches import DEFAULT_OUT as MATCHES_PATH  # noqa: E402
from soccer_model.models.walk_forward import DEV_SEASONS, SELECTION_SEASONS  # noqa: E402

PROCESSED = Path("data/processed")
BLEND_PATH = PROCESSED / "predictions_blend.parquet"
BLEND_WEIGHT_XGB = 0.5  # chosen on development seasons (0.25: 0.9757, 0.5: 0.9746, 0.75: 0.9747)
REPORT = Path("docs/model_comparison.md")
FIGURE = Path("docs/figures/draw_reliability.png")
P12 = ["p_home", "p_draw", "p_away"]
POU = ["p_over", "p_under"]
NAMES = {
    "dc_goals": "Dixon-Coles (goals)",
    "dc_xg": "Dixon-Coles (xG blend)",
    "xgb": "XGBoost",
    "blend": "Blend (final model)",
    "pre": "Market, pre-closing",
    "close": "Market, closing",
}
# Plot order = categorical slot order (validated palette); the final model takes slot 1.
PLOT = [
    ("blend", "#257de0"),
    ("close", "#f47230"),
    ("xgb", "#00b894"),
    ("dc_xg", "#f2a600"),
]
GROUPS = {"Development": DEV_SEASONS, "Selection": SELECTION_SEASONS}


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / name).set_index("match_id")


def pre_closing(matches: pd.DataFrame) -> pd.DataFrame:
    """De-vigged pre-closing line (power): Pinnacle where complete, else Betfair Exchange."""
    out = pd.DataFrame(index=matches.index, columns=P12 + POU, dtype=float)
    for cols, outcomes in ((P12, ("h", "d", "a")), (POU, ("over", "under"))):
        pin = has_all(matches, "pin_pre", outcomes)
        bfe = has_all(matches, "bfe_pre", outcomes)
        o = np.where(
            pin.to_numpy()[:, None],
            odds(matches, "pin_pre", outcomes),
            odds(matches, "bfe_pre", outcomes),
        )
        p = devig.power(o)
        p[~(pin | bfe).to_numpy()] = np.nan
        out[cols] = p
    return out


def forecasters(matches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dc_goals = pd.concat(
        [_load("predictions_dc.parquet"), _load("predictions_dc_selection.parquet")]
    )
    dc_xg = _load("predictions_dcxg.parquet")
    xgb = _load("predictions_xgb.parquet")
    ids = dc_xg.index.intersection(xgb.index)
    w = BLEND_WEIGHT_XGB
    blend = w * xgb.loc[ids, P12 + POU] + (1 - w) * dc_xg.loc[ids, P12 + POU]
    market = _load(MARKET_PATH.name)
    close = market.loc[market["source_1x2"].notna(), P12].join(
        market.loc[market["source_ou"].notna(), POU], how="left"
    )
    return {
        "dc_goals": dc_goals[P12 + POU],
        "dc_xg": dc_xg[P12 + POU],
        "xgb": xgb[P12 + POU],
        "blend": blend,
        "pre": pre_closing(matches),
        "close": close,
    }


def save_blend(f: dict[str, pd.DataFrame], matches: pd.DataFrame) -> None:
    b = f["blend"].join(matches[["div", "season", "date"]])
    b.reset_index().to_parquet(BLEND_PATH, index=False)


# --- Scores --------------------------------------------------------------------------------


def common_ids(f: dict[str, pd.DataFrame], cols: list[str]) -> pd.Index:
    ids = None
    for df in f.values():
        ok = df.index[df[cols].notna().all(axis=1)]
        ids = ok if ids is None else ids.intersection(ok)
    return ids


def per_match(p: pd.DataFrame, y: np.ndarray, cols: list[str]) -> np.ndarray:
    return scoring.log_loss(p[cols].to_numpy(), y)


def score_table(f, matches, cols, label, groups=None) -> pd.DataFrame:
    """Mean scores per forecaster and season group on the matches every forecaster priced."""
    ids = common_ids(f, cols)
    rows = []
    for group, seasons in (groups or GROUPS).items():
        g = ids[matches.loc[ids, "season"].isin(seasons)]
        if cols == P12:
            y = scoring.result_index(matches.loc[g, "result"])
            draw = (matches.loc[g, "result"] == "D").to_numpy()
        else:
            y = np.where(matches.loc[g, "home_goals"] + matches.loc[g, "away_goals"] > 2, 0, 1)
        base = {k: per_match(df.loc[g], y, cols) for k, df in f.items()}
        for k, df in f.items():
            p = df.loc[g, cols].to_numpy()
            row = {"market": label, "group": group, "forecaster": NAMES[k], "matches": len(g)}
            row["log_loss"] = base[k].mean()
            if cols == P12:
                row["rps"] = scoring.rps(p, y).mean()
                row["draw_ece"] = ece(p[:, 1], draw)
            for ref in ("pre", "close"):
                if k in ("pre", "close"):
                    row[f"vs_{ref}"] = None
                else:
                    row[f"vs_{ref}"] = paired_bootstrap(base[k] - base[ref])
            rows.append(row)
    return pd.DataFrame(rows)


# --- Does the model know something the market does not? -----------------------------------


def pool(params, market: np.ndarray, model: np.ndarray) -> np.ndarray:
    """Logarithmic opinion pool: p proportional to market^a x model^b."""
    a, b = params
    z = a * np.log(np.clip(market, 1e-12, 1)) + b * np.log(np.clip(model, 1e-12, 1))
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def information_test(
    f, matches, model="blend", fit_seasons=DEV_SEASONS, score_seasons=SELECTION_SEASONS
) -> pd.DataFrame:
    """Fit the pool on development seasons; on the selection seasons, does market + model
    beat the market alone? If the model's weight b is not positive, it adds nothing."""
    ids = common_ids(f, P12)
    dev = ids[matches.loc[ids, "season"].isin(fit_seasons)]
    sel = ids[matches.loc[ids, "season"].isin(score_seasons)]
    yd = scoring.result_index(matches.loc[dev, "result"])
    ys = scoring.result_index(matches.loc[sel, "result"])
    rows = []
    for ref in ("pre", "close"):
        md, xd = f[ref].loc[dev, P12].to_numpy(), f[model].loc[dev, P12].to_numpy()
        res = minimize(
            lambda q: scoring.log_loss(pool(q, md, xd), yd).mean(),  # noqa: B023
            [1.0, 0.0],
            method="Nelder-Mead",
        )
        ms, xs = f[ref].loc[sel, P12].to_numpy(), f[model].loc[sel, P12].to_numpy()
        diff = scoring.log_loss(pool(res.x, ms, xs), ys) - scoring.log_loss(ms, ys)
        rows.append(
            {"market": NAMES[ref], "a": res.x[0], "b": res.x[1], "gain": paired_bootstrap(diff)}
        )
    return pd.DataFrame(rows)


# --- Where does the gap come from? ---------------------------------------------------------


def gap_breakdown(f, matches, feats) -> dict[str, pd.DataFrame]:
    """Final model minus closing line, per match, split by soccer situations."""
    ids = common_ids(f, P12)
    y = scoring.result_index(matches.loc[ids, "result"])
    gap = pd.Series(
        per_match(f["blend"].loc[ids], y, P12) - per_match(f["close"].loc[ids], y, P12), index=ids
    )
    month = matches.loc[ids, "date"].dt.month
    phase = np.select(
        [month.isin([8, 9]), month.isin([4, 5, 6])],
        ["August-September", "April-May"],
        "October-March",
    )
    nothing = feats.groupby("match_id")["live_cuts"].apply(lambda s: (s == 0).sum())
    stakes = (
        nothing.reindex(ids)
        .map({0: "Both teams have something to play for"})
        .fillna("At least one team has nothing to play for")
    )
    move = (f["close"].loc[ids, P12] - f["pre"].loc[ids, P12]).abs().max(axis=1)
    moved = pd.cut(
        move,
        [-1, 0.02, 0.04, 0.06, 1],
        labels=["under 2 points", "2 to 4 points", "4 to 6 points", "over 6 points"],
    )
    fav = pd.cut(
        f["close"].loc[ids, P12].max(axis=1),
        [0, 0.45, 0.6, 0.75, 1],
        labels=["no clear favourite (under 45%)", "45% to 60%", "60% to 75%", "over 75%"],
    )
    out = {}
    for name, key in (
        ("Time of season", pd.Series(phase, index=ids)),
        ("Stakes", stakes),
        ("Line movement, pre-closing to closing (largest outcome)", moved),
        ("Strength of the favourite (closing line)", fav),
    ):
        t = gap.groupby(key, observed=True).agg(["mean", "sem", "size"])
        out[name] = t
    return out


# --- Figure --------------------------------------------------------------------------------


def draw_figure(f, matches, path: Path = FIGURE) -> pd.DataFrame:
    ids = common_ids(f, P12)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor="white")
    bins = []
    for ax, (group, seasons) in zip(axes, GROUPS.items(), strict=True):
        g = ids[matches.loc[ids, "season"].isin(seasons)]
        draw = (matches.loc[g, "result"] == "D").to_numpy()
        _style(ax)
        lim = (0.12, 0.36)
        ax.plot(lim, lim, color=DIAGONAL, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        for key, color in PLOT:
            b = calibration_bins(f[key].loc[g, "p_draw"].to_numpy(), draw)
            bins.append(b.assign(group=group, forecaster=NAMES[key]))
            ax.plot(
                b["forecast"],
                b["observed"],
                color=color,
                linewidth=1.5,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=NAMES[key],
                zorder=3,
            )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(f"{group} seasons (n={len(g):,})", color="#191919", fontsize=10, loc="left")
        ax.set_xlabel("Forecast draw probability", color="#666666", fontsize=9)
    axes[0].set_ylabel("How often it was a draw", color="#666666", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        ncol=4,
        frameon=False,
        fontsize=9,
        labelcolor="#191919",
        bbox_to_anchor=(0.01, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return pd.concat(bins, ignore_index=True)


# --- Report --------------------------------------------------------------------------------


def _ci(t) -> str:
    return "" if t is None else f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def _table(t: pd.DataFrame, extra: list[str]) -> list[str]:
    head = (
        "| Forecaster | Matches | Log loss |"
        + "".join(f" {c} |" for c in extra)
        + " vs pre-closing | vs closing |"
    )
    sep = "|---|---:|---:|" + "---:|" * len(extra) + "---|---|"
    lines = [head, sep]
    for _, r in t.iterrows():
        cells = "".join(f" {r[c]:.2%} |" if c == "draw_ece" else f" {r[c]:.4f} |" for c in extra)
        lines.append(
            f"| {r['forecaster']} | {r['matches']:,} | {r['log_loss']:.4f} |"
            + cells
            + f" {_ci(r['vs_pre'])} | {_ci(r['vs_close'])} |"
        )
    return lines


def render(t12, tou, info, gaps, bins) -> str:
    md = [
        "# Model comparison: every model against the market",
        "",
        "Generated by `soccer_model.evaluation.compare`. All forecasts are walk-forward (past "
        "matches only). Market lines are de-vigged with the power method: pre-closing = the "
        "price a day or two before the match (when a bet would be placed), closing = the last "
        "price. Each table uses only matches every forecaster priced. Gaps are model minus "
        "market with paired bootstrap 95% intervals; positive = the market was better.",
        "",
        "Caveat: XGBoost's settings were tuned on the selection seasons, which flatters it "
        "there. The development seasons are the fair comparison for XGBoost and the blend.",
        "",
        "## 1X2",
        "",
    ]
    for group in GROUPS:
        md += [f"### {group} seasons", ""]
        md += _table(t12[t12["group"] == group], ["rps", "draw_ece"])
        md += [""]
    md += [
        "Draw ECE: average distance between forecast and actual draw rate over 10 equal-sized "
        "groups of matches (lower is better; about 1% is the luck level).",
        "",
        "## Over/Under 2.5",
        "",
        "Seasons with market O/U prices only (2019/20 onwards).",
        "",
    ]
    for group in GROUPS:
        md += [f"### {group} seasons", ""]
        md += _table(tou[tou["group"] == group], [])
        md += [""]
    md += [
        "## Draw reliability",
        "",
        "![Draw reliability](figures/draw_reliability.png)",
        "",
        "## Does the model know anything the market does not?",
        "",
        "Combine the two as p proportional to market^a x model^b, fitted on the development "
        "seasons, scored on the selection seasons. If the model held information the price "
        "lacks, b would be positive and the combination would beat the market alone.",
        "",
        "| Market line | a (market) | b (model) | Combination minus market, selection [95% CI] |",
        "|---|---:|---:|---|",
        *(
            f"| {r['market']} | {r['a']:.3f} | {r['b']:.3f} | {_ci(r['gain'])} |"
            for _, r in info.iterrows()
        ),
        "",
        "## Where the gap to the closing line comes from (final model, all seasons above)",
        "",
    ]
    for name, t in gaps.items():
        md += [f"**{name}**", "", "| Situation | Matches | Gap to closing line |", "|---|---:|---|"]
        md += [
            f"| {k} | {int(r['size']):,} | {r['mean']:+.4f} (± {1.96 * r['sem']:.4f}) |"
            for k, r in t.iterrows()
        ]
        md += [""]
    md += [
        "<details><summary>Draw reliability bin values</summary>",
        "",
        "| Seasons | Forecaster | Forecast | Draw rate | Matches |",
        "|---|---|---:|---:|---:|",
        *(
            f"| {r.group} | {r.forecaster} | {r.forecast:.1%} | {r.observed:.1%} | {r.n:,} |"
            for r in bins.itertuples()
        ),
        "",
        "</details>",
        "",
    ]
    return "\n".join(md)


def main() -> None:
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches[matches["exclude_reason"].isna()].set_index("match_id")
    feats = pd.read_parquet(PROCESSED / "features.parquet")
    f = forecasters(matches)
    save_blend(f, matches)
    t12 = score_table(f, matches, P12, "1X2")
    tou = score_table(f, matches, POU, "O/U")
    info = information_test(f, matches)
    gaps = gap_breakdown(f, matches, feats)
    bins = draw_figure(f, matches)
    REPORT.write_text(render(t12, tou, info, gaps, bins))
    print(t12[["group", "forecaster", "matches", "log_loss", "draw_ece"]].to_string(index=False))
    print(tou[["group", "forecaster", "matches", "log_loss"]].to_string(index=False))
    print(info.to_string(index=False))
    for k, t in gaps.items():
        print(k)
        print(t.round(4).to_string())
    print(f"wrote {REPORT}, {FIGURE}, {BLEND_PATH}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
