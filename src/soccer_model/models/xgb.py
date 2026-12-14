"""XGBoost goals model: expected goals per team from the as-of features, fed into a scoreline
grid (two Poisson distributions plus the Dixon-Coles low-score correction).

Walk-forward: every `refit_days` the model is refitted on all team-matches played before
the refit date, then predicts the matches up to the next refit. Features are as of kick-off,
so a model fitted a few weeks earlier still sees each team's latest form.

The low-score correction rho is estimated by maximum likelihood on this walk-forward's own
earlier out-of-sample predictions (0 until 500 of them exist).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from soccer_model.models.dixon_coles import MAX_GOALS, RHO_BOUNDS

FEATURES_PATH = Path("data/processed/features.parquet")
LEAGUES = ["E0", "SP1", "D1", "I1", "F1"]
NOT_FEATURES = {
    "match_id",
    "div",
    "season",
    "date",
    "team",
    "opp",
    "goals_for",
    "goals_against",
}
RHO_MIN_MATCHES = 500


@dataclass(frozen=True)
class XgbConfig:
    n_estimators: int = 400
    max_depth: int = 3
    learning_rate: float = 0.03
    min_child_weight: float = 5.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0
    half_life_days: float | None = None  # weight older matches down; None = all equal
    refit_days: int = 28
    pooled: bool = True  # one model for all leagues (with a league marker) or one per league
    n_jobs: int = 1
    seed: int = 0

    def params(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "n_jobs"}


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in NOT_FEATURES]


def matrix(feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = feats[cols].copy()
    x["league"] = pd.Categorical(feats["div"], categories=LEAGUES)
    return x


def fit(train: pd.DataFrame, cols: list[str], cfg: XgbConfig, t: pd.Timestamp):
    weights = None
    if cfg.half_life_days:
        age = (t - train["date"]).dt.days.to_numpy()
        weights = 0.5 ** (age / cfg.half_life_days)
    model = xgb.XGBRegressor(
        objective="count:poisson",
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        min_child_weight=cfg.min_child_weight,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=8,
        n_jobs=cfg.n_jobs,
        random_state=cfg.seed,
    )
    model.fit(matrix(train, cols), train["goals_for"], sample_weight=weights)
    return model


# --- Scoreline grid ----------------------------------------------------------------------


def tau(x, y, lam, mu, rho):
    """Dixon-Coles low-score correction for observed scores x, y (vectorised)."""
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    return np.where((x == 1) & (y == 1), 1 - rho, t)


def fit_rho(x, y, lam, mu) -> float:
    """Maximum-likelihood rho given fixed rates (only tau depends on rho)."""
    if len(x) < RHO_MIN_MATCHES:
        return 0.0

    def nll(rho):
        return -np.log(np.clip(tau(x, y, lam, mu, rho), 1e-10, None)).sum()

    return float(minimize_scalar(nll, bounds=RHO_BOUNDS, method="bounded").x)


def outcome_probs(lam: np.ndarray, mu: np.ndarray, rho: float) -> pd.DataFrame:
    """1X2 and Over/Under 2.5 from a Poisson x Poisson grid with the low-score correction."""
    g = np.arange(MAX_GOALS + 1)
    grid = poisson.pmf(g[None, :, None], lam[:, None, None]) * poisson.pmf(
        g[None, None, :], mu[:, None, None]
    )
    grid[:, 0, 0] *= 1 - lam * mu * rho
    grid[:, 0, 1] *= 1 + lam * rho
    grid[:, 1, 0] *= 1 + mu * rho
    grid[:, 1, 1] *= 1 - rho
    grid = np.clip(grid, 0, None)
    grid /= grid.sum(axis=(1, 2), keepdims=True)
    i, j = np.meshgrid(g, g, indexing="ij")
    under = (grid * ((i + j) <= 2)).sum(axis=(1, 2))
    return pd.DataFrame(
        {
            "p_home": (grid * (i > j)).sum(axis=(1, 2)),
            "p_draw": (grid * (i == j)).sum(axis=(1, 2)),
            "p_away": (grid * (i < j)).sum(axis=(1, 2)),
            "p_over": 1 - under,
            "p_under": under,
        }
    )


# --- Walk-forward ------------------------------------------------------------------------


def refit_windows(feats: pd.DataFrame, seasons: list[str], every: int) -> list[tuple]:
    """(start, end) windows: each season starts a new window at its first match."""
    out = []
    for season in seasons:
        dates = feats.loc[feats["season"] == season, "date"]
        if dates.empty:
            continue
        start, last = dates.min().normalize(), dates.max()
        while start <= last:
            out.append((start, start + pd.Timedelta(days=every)))
            start += pd.Timedelta(days=every)
    return out


def walk_forward(
    feats: pd.DataFrame, seasons: list[str], cfg: XgbConfig, warmup: list[str] | None = None
) -> pd.DataFrame:
    """Match-level predictions for `seasons` (plus `warmup` seasons, flagged, which only
    serve to estimate rho). Each window's model sees only matches before the window."""
    cols = feature_columns(feats)
    order = list(warmup or []) + list(seasons)
    preds: list[pd.DataFrame] = []
    for start, end in refit_windows(feats, order, cfg.refit_days):
        target = feats[(feats["date"] >= start) & (feats["date"] < end)]
        target = target[target["season"].isin(order)]
        if target.empty:
            continue
        train = feats[feats["date"] < start]
        rates = pd.Series(np.nan, index=target.index)
        groups = (
            [(None, train, target)]
            if cfg.pooled
            else [
                (d, train[train["div"] == d], target[target["div"] == d])
                for d in target["div"].unique()
            ]
        )
        for _, tr, tg in groups:
            model = fit(tr, cols, cfg, start)
            rates.loc[tg.index] = model.predict(matrix(tg, cols))
        target = target.assign(rate=rates)
        home = target[target["is_home"] == 1].set_index("match_id")
        away = target[target["is_home"] == 0].set_index("match_id")
        m = home[["div", "season", "date", "rate", "goals_for", "goals_against"]].merge(
            away[["rate"]].rename(columns={"rate": "rate_away"}),
            left_index=True,
            right_index=True,
        )
        past = pd.concat(preds) if preds else None
        rho = (
            0.0
            if past is None
            else fit_rho(
                past["home_goals"].to_numpy(),
                past["away_goals"].to_numpy(),
                past["exp_home_goals"].to_numpy(),
                past["exp_away_goals"].to_numpy(),
            )
        )
        probs = outcome_probs(m["rate"].to_numpy(), m["rate_away"].to_numpy(), rho)
        preds.append(
            pd.DataFrame(
                {
                    "match_id": m.index,
                    "div": m["div"].to_numpy(),
                    "season": m["season"].to_numpy(),
                    "date": m["date"].to_numpy(),
                    "fit_date": start,
                    "n_train": len(train),
                    "exp_home_goals": m["rate"].to_numpy(),
                    "exp_away_goals": m["rate_away"].to_numpy(),
                    "rho": rho,
                    "home_goals": m["goals_for"].to_numpy(),
                    "away_goals": m["goals_against"].to_numpy(),
                    **{c: probs[c].to_numpy() for c in probs},
                }
            )
        )
    out = pd.concat(preds, ignore_index=True)
    out["warmup"] = ~out["season"].isin(seasons)
    return out


def log_loss_1x2(preds: pd.DataFrame) -> float:
    y = np.select(
        [preds["home_goals"] > preds["away_goals"], preds["home_goals"] == preds["away_goals"]],
        [0, 1],
        2,
    )
    p = preds[["p_home", "p_draw", "p_away"]].to_numpy()
    return float(-np.log(np.clip(p[np.arange(len(p)), y], 1e-15, 1)).mean())


CONFIG_PATH = Path(__file__).with_name("xgb_config.json")
PREDICTIONS = Path("data/processed/predictions_xgb.parquet")


def load_config(path: Path = CONFIG_PATH, **overrides) -> XgbConfig:
    import json

    params = json.loads(path.read_text())
    return XgbConfig(**{**params, **overrides})


def main() -> None:
    """Rerun the walk-forward with the saved settings over development + selection seasons."""
    from concurrent.futures import ProcessPoolExecutor

    from soccer_model.models.walk_forward import DEV_SEASONS, SELECTION_SEASONS

    feats = pd.read_parquet(FEATURES_PATH)
    cfg = load_config(n_jobs=4)
    with ProcessPoolExecutor(max_workers=2) as pool:
        dev = pool.submit(walk_forward, feats, DEV_SEASONS, cfg)
        sel = pool.submit(walk_forward, feats, SELECTION_SEASONS, cfg, ["2122"])
        dev, sel = dev.result(), sel.result()
    sel = sel[~sel["warmup"]]
    pd.concat([dev, sel], ignore_index=True).to_parquet(PREDICTIONS, index=False)
    print(f"development {log_loss_1x2(dev):.4f}  selection {log_loss_1x2(sel):.4f}")
    print(f"wrote {PREDICTIONS}")


if __name__ == "__main__":
    main()
