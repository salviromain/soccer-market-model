"""Turn bookmaker odds into fair probabilities (remove the margin, or "vig").

Input: decimal odds, one row per match, one column per outcome (e.g. home, draw, away).
Implied probabilities q = 1 / odds sum to more than 1; the excess is the bookmaker margin.

- multiplicative: scale q down evenly. Simple, but leaves the favourite-longshot bias in:
  bookmakers put more margin on longshots, so longshots stay overpriced.
- power: p = q ** k, with k chosen so p sums to 1. Takes more off longshots.
- shin: Shin's model, which assumes part of the money comes from insiders (share z) and
  sets prices to protect against them. Also takes more off longshots.

Power and Shin are solved by bisection on every row at once.
"""

from __future__ import annotations

import numpy as np

_ITERATIONS = 100


def implied(odds: np.ndarray) -> np.ndarray:
    """1 / odds; a row with any missing or invalid price (<= 1) becomes all NaN."""
    odds = np.asarray(odds, dtype=float)
    bad = ~(odds > 1).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 1.0 / odds
    q[bad] = np.nan
    return q


def overround(odds: np.ndarray) -> np.ndarray:
    """Booksum minus 1: 0.03 means a 3% margin. Negative is possible with best prices."""
    return implied(odds).sum(axis=1) - 1.0


def multiplicative(odds: np.ndarray) -> np.ndarray:
    q = implied(odds)
    return q / q.sum(axis=1, keepdims=True)


def power(odds: np.ndarray) -> np.ndarray:
    """p_i = q_i ** k with sum p_i = 1. k > 1 when there is a margin, k < 1 when booksum < 1."""
    q = implied(odds)
    booksum = q.sum(axis=1)
    # sum(q ** k) falls as k rises (every q < 1), so bisect k in a bracket around 1.
    lo = np.where(booksum >= 1, 1.0, 1e-6)
    hi = np.where(booksum >= 1, 50.0, 1.0)
    for _ in range(_ITERATIONS):
        k = (lo + hi) / 2
        too_big = (q ** k[:, None]).sum(axis=1) > 1
        lo = np.where(too_big, k, lo)
        hi = np.where(too_big, hi, k)
    return q ** ((lo + hi) / 2)[:, None]


def shin_probabilities(odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shin probabilities and the insider share z per row.

    p_i(z) = (sqrt(z^2 + 4 (1 - z) q_i^2 / S) - z) / (2 (1 - z)), with z set so sum p_i = 1.
    Rows with no margin (S <= 1) have no Shin solution; they fall back to multiplicative, z = 0.
    """
    q = implied(odds)
    booksum = q.sum(axis=1, keepdims=True)

    def probs(z: np.ndarray) -> np.ndarray:
        z = z[:, None]
        return (np.sqrt(z**2 + 4 * (1 - z) * q**2 / booksum) - z) / (2 * (1 - z))

    lo = np.zeros(len(q))
    hi = np.full(len(q), 0.99)
    for _ in range(_ITERATIONS):
        z = (lo + hi) / 2
        too_big = probs(z).sum(axis=1) > 1
        lo = np.where(too_big, z, lo)
        hi = np.where(too_big, hi, z)
    z = (lo + hi) / 2
    no_margin = booksum[:, 0] <= 1
    z = np.where(no_margin, 0.0, z)
    p = np.where(no_margin[:, None], q / booksum, probs(z))
    return p, z


def shin(odds: np.ndarray) -> np.ndarray:
    return shin_probabilities(odds)[0]


METHODS = {"multiplicative": multiplicative, "power": power, "shin": shin}
