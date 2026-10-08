"""Multi-criteria aggregation: SAW, TOPSIS and PROMETHEE II.

PROMETHEE II net flows are computed exactly in O(q n log n) for the linear
preference function with indifference threshold q_j and preference threshold
p_j (which includes the usual and V-shape criteria as special cases), using
sorting and prefix sums in the spirit of Calders and Van Assche (2018).  This
is what makes cell-level PROMETHEE feasible for 10^5-10^6 grid cells.  A
naive O(q n^2) reference implementation is kept for testing.

Conventions
-----------
X : (n, m) array of raw criterion values (n alternatives, m criteria)
directions : sequence of "benefit" | "cost" (higher value = more susceptible
             for benefit criteria)
w : (m,) non-negative weights summing to one
All aggregate scores are oriented so that larger = higher priority.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import rankdata


def _signs(directions: Sequence[str]) -> np.ndarray:
    s = []
    for d in directions:
        if d not in ("benefit", "cost"):
            raise ValueError(f"direction must be 'benefit' or 'cost', got {d!r}")
        s.append(1.0 if d == "benefit" else -1.0)
    return np.asarray(s)


def check_weights(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("weights must be finite and non-negative")
    s = w.sum()
    if s <= 0:
        raise ValueError("weights must not all be zero")
    return w / s


def robust_range(X: np.ndarray, lo: float = 1.0, hi: float = 99.0):
    a = np.nanpercentile(X, lo, axis=0)
    b = np.nanpercentile(X, hi, axis=0)
    return a, b


# --------------------------------------------------------------------- SAW
def minmax_normalise(X, directions, lo: float = 1.0, hi: float = 99.0, bounds=None):
    """Clip to robust percentiles and rescale to [0, 1] (1 = most susceptible)."""
    X = np.asarray(X, dtype=float)
    a, b = bounds if bounds is not None else robust_range(X, lo, hi)
    span = np.where(b > a, b - a, 1.0)
    R = (np.clip(X, a, b) - a) / span
    s = _signs(directions)
    R[:, s < 0] = 1.0 - R[:, s < 0]
    return R


def saw(R: np.ndarray, w) -> np.ndarray:
    return np.asarray(R, float) @ check_weights(w)


# ------------------------------------------------------------------ TOPSIS
class Topsis:
    """TOPSIS; cheap re-evaluation for many weights.

    ``normalise="vector"`` is the classical TOPSIS normalisation.  Because it keeps
    each criterion's offset, interval-scale criteria with a large mean relative to
    their spread (e.g. rainfall in mm) receive almost no effective weight, which
    confounds method comparisons.  ``normalise="none"`` takes values that are
    already rescaled (e.g. the robust min-max values used by SAW), so that all
    aggregation methods see identical inputs.
    """

    def __init__(self, X, directions, normalise: str = "vector"):
        X = np.asarray(X, dtype=float)
        if normalise == "vector":
            if np.any(X < 0):
                # vector normalisation assumes non-negative data; shift per column
                X = X - np.minimum(X.min(axis=0), 0.0)
            norm = np.sqrt((X**2).sum(axis=0))
            norm[norm == 0] = 1.0
            r = X / norm
        elif normalise == "none":
            r = X
        else:
            raise ValueError(f"unknown TOPSIS normalisation {normalise!r}")
        s = _signs(directions)
        r_plus = np.where(s > 0, r.max(axis=0), r.min(axis=0))
        r_minus = np.where(s > 0, r.min(axis=0), r.max(axis=0))
        self.A = (r - r_plus) ** 2
        self.B = (r - r_minus) ** 2

    def closeness(self, w) -> np.ndarray:
        w2 = check_weights(w) ** 2
        dp = np.sqrt(self.A @ w2)
        dm = np.sqrt(self.B @ w2)
        den = dp + dm
        return np.where(den > 0, dm / np.where(den > 0, den, 1.0), 0.5)


def topsis(X, w, directions, normalise: str = "vector") -> np.ndarray:
    return Topsis(X, directions, normalise).closeness(w)


# -------------------------------------------------------------- PROMETHEE
def unicriterion_net_flow(x, q: float, p: float, direction: str = "benefit") -> np.ndarray:
    """Exact PROMETHEE net flow of one criterion, O(n log n).

    Linear preference function on the oriented difference d:
        P(d) = 0                 if d <= q
             = (d - q) / (p - q) if q < d <= p
             = 1                 if d > p
    With p == q this is the usual (step) criterion.
    """
    x = np.asarray(x, dtype=float)
    if direction == "cost":
        x = -x
    elif direction != "benefit":
        raise ValueError(direction)
    n = x.size
    if n < 2:
        return np.zeros(n)
    if q < 0 or p < q:
        raise ValueError("require 0 <= q <= p")
    # centre to reduce cancellation in prefix sums
    xc = x - np.mean(x)
    s = np.sort(xc)
    cs = np.concatenate([[0.0], np.cumsum(s)])
    v = xc
    if p == q:
        # usual criterion: count strictly smaller / strictly larger values
        n_less = np.searchsorted(s, v - q, side="left")
        n_more = n - np.searchsorted(s, v + q, side="right")
        plus, minus = n_less.astype(float), n_more.astype(float)
    else:
        span = p - q
        # positive flow: sum_b P(v - x_b)
        i_p = np.searchsorted(s, v - p, side="left")   # x_b < v - p  -> 1
        i_q = np.searchsorted(s, v - q, side="left")   # x_b < v - q  -> partial
        cnt = i_q - i_p
        part = ((v - q) * cnt - (cs[i_q] - cs[i_p])) / span
        plus = i_p + part
        # negative flow: sum_b P(x_b - v)
        j_q = np.searchsorted(s, v + q, side="right")  # x_b > v + q
        j_p = np.searchsorted(s, v + p, side="right")  # x_b > v + p -> 1
        cnt2 = j_p - j_q
        part2 = ((cs[j_p] - cs[j_q]) - (v + q) * cnt2) / span
        minus = (n - j_p) + part2
    return (plus - minus) / (n - 1)


def unicriterion_net_flow_naive(x, q, p, direction="benefit") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if direction == "cost":
        x = -x
    n = x.size
    d = x[:, None] - x[None, :]

    def pref(dd):
        if p == q:
            return (dd > q).astype(float)
        return np.clip((dd - q) / (p - q), 0.0, 1.0) * (dd > q)

    P = pref(d)
    return (P.sum(axis=1) - P.sum(axis=0)) / (n - 1)


def unicriterion_net_flow_chunked(x, q, p, direction="benefit", chunk: int = 2048) -> np.ndarray:
    """Pairwise PROMETHEE net flow in row blocks: O(n^2) time but O(n * chunk) memory.

    A fair, vectorised pairwise baseline for benchmarks (no n x n matrix)."""
    x = np.asarray(x, dtype=float)
    if direction == "cost":
        x = -x
    n = x.size
    plus = np.empty(n)
    minus = np.empty(n)
    span = (p - q) if p > q else None
    for i0 in range(0, n, chunk):
        d = x[i0:i0 + chunk, None] - x[None, :]
        if span is None:
            P = (d > q).astype(float)
            M = (-d > q).astype(float)
        else:
            P = np.clip((d - q) / span, 0.0, 1.0)
            M = np.clip((-d - q) / span, 0.0, 1.0)
        plus[i0:i0 + chunk] = P.sum(axis=1)
        minus[i0:i0 + chunk] = M.sum(axis=1)
    return (plus - minus) / (n - 1)


class Promethee:
    """PROMETHEE II with per-criterion flows precomputed (weights are linear)."""

    def __init__(self, X, directions, q, p, naive: bool = False):
        X = np.asarray(X, dtype=float)
        f = unicriterion_net_flow_naive if naive else unicriterion_net_flow
        self.Phi = np.column_stack([f(X[:, j], float(q[j]), float(p[j]), directions[j])
                                    for j in range(X.shape[1])])

    def net_flow(self, w) -> np.ndarray:
        return self.Phi @ check_weights(w)


def promethee_thresholds(X, q_frac: float, p_frac: float, lo=1.0, hi=99.0):
    a, b = robust_range(np.asarray(X, float), lo, hi)
    rng = np.where(b > a, b - a, 0.0)
    return q_frac * rng, p_frac * rng


def promethee2(X, w, directions, q, p, naive=False) -> np.ndarray:
    return Promethee(X, directions, q, p, naive=naive).net_flow(w)


# ------------------------------------------------------------------ helpers
def weighted_percentile_rank(scores, weights) -> np.ndarray:
    """Weighted mid-rank percentile: P(score of a weighted random cell < s) + half the tie mass.

    With equal weights this equals :func:`percentile_rank`.  With weights proportional
    to reporting effort (e.g. population) the mean value at event cells is the
    target-group AUC (events against a background drawn where events get reported).
    """
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    u, inv = np.unique(s, return_inverse=True)
    W = np.bincount(inv.ravel(), weights=w, minlength=u.size)
    below = np.cumsum(W) - W
    return ((below + 0.5 * W) / W.sum())[inv.ravel()]


def percentile_rank(scores) -> np.ndarray:
    """Mid-rank percentile in (0, 1); ties share the average rank."""
    s = np.asarray(scores, dtype=float)
    return (rankdata(s, method="average") - 0.5) / s.size
