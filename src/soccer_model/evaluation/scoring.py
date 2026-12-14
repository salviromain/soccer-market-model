"""Proper scoring rules, per match, so results can be averaged or bootstrapped later.

Lower is better for all three. Outcome columns are ordered (home, draw, away) for 1X2,
(over, under) for totals; `y` holds the index of the outcome that happened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RESULT_INDEX = {"H": 0, "D": 1, "A": 2}
EPS = 1e-15


def result_index(results: pd.Series) -> np.ndarray:
    """'H', 'D', 'A' -> 0, 1, 2."""
    return results.map(RESULT_INDEX).to_numpy(dtype=int)


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    return np.eye(k)[np.asarray(y, dtype=int)]


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-log of the probability given to what happened."""
    p = np.asarray(p, dtype=float)
    return -np.log(np.clip(p[np.arange(len(p)), y], EPS, 1.0))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sum of squared errors across outcomes (0 to 2)."""
    p = np.asarray(p, dtype=float)
    return ((p - _one_hot(y, p.shape[1])) ** 2).sum(axis=1)


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score: like Brier on cumulative probabilities, so for 1X2 a home
    win forecast is punished less when the draw (next door) happened than when an away win did.
    """
    p = np.asarray(p, dtype=float)
    k = p.shape[1]
    diff = np.cumsum(p, axis=1) - np.cumsum(_one_hot(y, k), axis=1)
    return (diff[:, :-1] ** 2).sum(axis=1) / (k - 1)
