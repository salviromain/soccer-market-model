"""Tune the XGBoost goals model on the selection seasons, time-ordered.

Each candidate (random draw from SPACE) runs a full walk-forward over 2022/23-2023/24:
refit on everything before each 28-day window, predict that window. 2021/22 is predicted
first only to estimate the low-score correction. Score = 1X2 log loss. Every candidate is
logged to MLflow (local: mlruns/).

Then: the best settings as one pooled model vs one model per league; the better one is
saved to src/soccer_model/models/xgb_config.json and run over the development and
selection seasons (data/processed/predictions_xgb.parquet). Report: docs/xgb_tuning.md.

Run: uv run python -m soccer_model.models.xgb_tune
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # before importing mlflow
import mlflow  # noqa: E402
import numpy as np
import pandas as pd

from soccer_model.models.walk_forward import DEV_SEASONS, SELECTION_SEASONS
from soccer_model.models.xgb import (
    FEATURES_PATH,
    XgbConfig,
    feature_columns,
    fit,
    log_loss_1x2,
    walk_forward,
)

SPACE = {
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "n_estimators": [200, 400, 800],
    "min_child_weight": [1.0, 5.0, 20.0, 50.0],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.8, 1.0],
    "reg_lambda": [1.0, 5.0, 20.0],
    "half_life_days": [None, 730.0, 1460.0],
}
N_CANDIDATES = 60
SEED = 20261214
WARMUP = ["2122"]
CONFIG_PATH = Path(__file__).with_name("xgb_config.json")
PREDICTIONS = Path("data/processed/predictions_xgb.parquet")
REPORT = Path("docs/xgb_tuning.md")
TRACKING_URI = "sqlite:///mlruns/mlflow.db"


def candidates(n: int = N_CANDIDATES, seed: int = SEED) -> list[XgbConfig]:
    """The default settings first, then random draws (no repeats)."""
    rng = np.random.default_rng(seed)
    out, seen = [XgbConfig()], {tuple(asdict(XgbConfig()).items())}
    while len(out) < n:
        draw = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        cfg = replace(XgbConfig(), **draw)
        key = tuple(asdict(cfg).items())
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out


def _evaluate(args) -> dict:
    feats, cfg = args
    preds = walk_forward(feats, SELECTION_SEASONS, cfg, warmup=WARMUP)
    scored = preds[~preds["warmup"]]
    ou = scored.assign(over=(scored["home_goals"] + scored["away_goals"]) > 2.5)
    p_ou = np.where(ou["over"], ou["p_over"], ou["p_under"])
    return {
        **cfg.params(),
        "log_loss_1x2": log_loss_1x2(scored),
        "log_loss_ou": float(-np.log(np.clip(p_ou, 1e-15, 1)).mean()),
        "matches": len(scored),
    }


def run_all(feats: pd.DataFrame, cfgs: list[XgbConfig], workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_evaluate, [(feats, c) for c in cfgs]))
    return pd.DataFrame(rows)


def log_mlflow(results: pd.DataFrame, experiment: str) -> None:
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    for i, r in results.iterrows():
        with mlflow.start_run(run_name=f"candidate-{i:03d}"):
            params = {k: r[k] for k in XgbConfig().params()}
            clean = {k: ("none" if v is None or v != v else v) for k, v in params.items()}
            mlflow.log_params(clean)
            mlflow.log_metrics({"log_loss_1x2": r["log_loss_1x2"], "log_loss_ou": r["log_loss_ou"]})
            mlflow.set_tags({"seasons": ",".join(SELECTION_SEASONS), "stage": "tuning"})


def to_config(row: pd.Series) -> XgbConfig:
    params = {k: row[k] for k in XgbConfig().params()}
    hl = params["half_life_days"]
    params["half_life_days"] = None if hl is None or hl != hl else float(hl)
    for k in ("n_estimators", "max_depth", "refit_days", "seed"):
        params[k] = int(params[k])
    for k in ("learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda"):
        params[k] = float(params[k])
    params["pooled"] = bool(params["pooled"])
    return XgbConfig(**params)


def importance(feats: pd.DataFrame, cfg: XgbConfig) -> pd.Series:
    """Gain importance of a model fitted on everything before the selection seasons."""
    cols = feature_columns(feats)
    start = feats.loc[feats["season"] == SELECTION_SEASONS[0], "date"].min()
    model = fit(feats[feats["date"] < start], cols, replace(cfg, n_jobs=8), start)
    gain = model.get_booster().get_score(importance_type="total_gain")
    return (pd.Series(gain) / sum(gain.values())).sort_values(ascending=False)


def render(results, best, pooled_vs, imp, dev_score) -> str:
    r = results.sort_values("log_loss_1x2").reset_index(drop=True)
    cols = list(SPACE)
    head = "| Rank | 1X2 log loss | O/U log loss | " + " | ".join(cols) + " |"
    sep = "|---:|---:|---:|" + "---|" * len(cols)
    rows = [
        f"| {i + 1} | {x['log_loss_1x2']:.4f} | {x['log_loss_ou']:.4f} | "
        + " | ".join("none" if x[c] is None or x[c] != x[c] else f"{x[c]:g}" for c in cols)
        + " |"
        for i, x in r.head(10).iterrows()
    ]
    q = r["log_loss_1x2"].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
    return "\n".join(
        [
            "# XGBoost goals model: tuning",
            "",
            "Generated by `soccer_model.models.xgb_tune`. One XGBoost model (Poisson objective) "
            "predicts each team's goals from the as-of features; the two rates feed a scoreline "
            "grid with the Dixon-Coles low-score correction. Each candidate is a full "
            f"walk-forward over the selection seasons ({', '.join(SELECTION_SEASONS)}, "
            f"{int(r['matches'].iloc[0]):,} matches), refitted every 28 days on past matches "
            f"only. Score: 1X2 log loss. {len(r)} candidates: the default settings plus "
            "random draws. Every run is logged to MLflow.",
            "",
            "## Spread of the candidates",
            "",
            f"Best {q[0]:.4f}, quartiles {q[1]:.4f} / {q[2]:.4f} / {q[3]:.4f}, worst "
            f"{q[4]:.4f}. The xG Dixon-Coles scores 0.9821 on the same matches.",
            "",
            "## Top 10",
            "",
            head,
            sep,
            *rows,
            "",
            "## One pooled model or one per league (best settings)",
            "",
            "| Setup | 1X2 log loss | O/U log loss |",
            "|---|---:|---:|",
            *(
                f"| {name} | {x['log_loss_1x2']:.4f} | {x['log_loss_ou']:.4f} |"
                for name, x in pooled_vs.items()
            ),
            "",
            f"Kept: **{'pooled' if best.pooled else 'per league'}**. Settings saved to "
            "`src/soccer_model/models/xgb_config.json`.",
            "",
            "## Development seasons with the chosen settings",
            "",
            f"Walk-forward over {', '.join(DEV_SEASONS)}: 1X2 log loss {dev_score:.4f} "
            "(xG Dixon-Coles 0.9778, goals-only Dixon-Coles 0.9806). These seasons were not "
            "used to tune XGBoost, but they were used to tune the features (Elo, form windows).",
            "",
            "## What the model leans on (share of total gain, top 15)",
            "",
            "| Feature | Share |",
            "|---|---:|",
            *(f"| {k} | {v:.1%} |" for k, v in imp.head(15).items()),
            "",
            "Caveat: the winner was picked on these same selection seasons, so its score here "
            "is a little optimistic. The locked test seasons (Day 14) give the honest number.",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=N_CANDIDATES)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)

    feats = pd.read_parquet(FEATURES_PATH)
    results = run_all(feats, candidates(args.n), args.workers)
    log_mlflow(results, "xgb-tuning")
    best_row = results.loc[results["log_loss_1x2"].idxmin()]
    best = to_config(best_row)
    print(results.sort_values("log_loss_1x2").head(10).to_string())

    per_league = run_all(feats, [replace(best, pooled=False)], 1).iloc[0]
    pooled_vs = {"One pooled model": best_row, "One model per league": per_league}
    log_mlflow(per_league.to_frame().T, "xgb-tuning")
    if per_league["log_loss_1x2"] < best_row["log_loss_1x2"]:
        best = replace(best, pooled=False)
    CONFIG_PATH.write_text(json.dumps(best.params(), indent=2) + "\n")

    final = replace(best, n_jobs=1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        dev_job = pool.submit(walk_forward, feats, DEV_SEASONS, final)
        sel_job = pool.submit(walk_forward, feats, SELECTION_SEASONS, final, WARMUP)
        dev, sel = dev_job.result(), sel_job.result()
    sel = sel[~sel["warmup"]]
    preds = pd.concat([dev, sel], ignore_index=True)
    preds.to_parquet(PREDICTIONS, index=False)
    dev_score = log_loss_1x2(dev)

    REPORT.write_text(render(results, best, pooled_vs, importance(feats, best), dev_score))
    print(f"chosen: {best}")
    print(f"selection {log_loss_1x2(sel):.4f}  development {dev_score:.4f}")
    print(f"wrote {REPORT}, {CONFIG_PATH}, {PREDICTIONS}")


if __name__ == "__main__":
    main()
