"""Independent implementation of Smooth Partial Lotteries (arXiv:2605.20069).

Implements:
- Clipped Linear Lottery (Algorithm 1, Proposition 4.2, Theorem 4.1)
- Madow (1949) Systematic Sampling for exact size-k draws
- Top-k Softmax / Gumbel-top-k (Section 5.3, Theorem 5.3)
- Swiss NSF leave-one-out interval lottery & Randomized Threshold baselines (Section 7.1)
- Dataset loaders for ICLR 2025, NeurIPS 2024, Swiss NSF, and Beta(2,2) synthetic benchmarks
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


REVIEW_SCALES: Dict[str, Tuple[float, float]] = {
    "neurips2024": (1.0, 10.0),
    "iclr2025": (1.0, 10.0),
    "swissnsf": (1.0, 6.0),
    "synthetic": (0.0, 1.0),
}


def reviews_per_item(X: np.ndarray) -> np.ndarray:
    return np.sum(~np.isnan(X), axis=1).astype(int)


def r_min(X: np.ndarray) -> int:
    counts = reviews_per_item(X)
    return int(np.min(counts[counts > 0]))


def r_med(X: np.ndarray) -> int:
    counts = reviews_per_item(X)
    return int(np.median(counts[counts > 0]))


def compute_regret(v: np.ndarray, p: np.ndarray, k: int) -> float:
    top_k_sum = float(np.sort(v)[-k:].sum())
    return float(top_k_sum - float(np.dot(v, p)))


def systematic_sampling(k: int, p: np.ndarray, rng: Optional[np.random.Generator] = None) -> List[int]:
    """Madow (1949) systematic sampling of size k with exact marginals p."""
    if rng is None:
        rng = np.random.default_rng()
    n = len(p)
    perm = rng.permutation(n)
    p_perm = p[perm]
    cdf = np.concatenate([[0.0], np.cumsum(p_perm)])
    u = float(rng.uniform(0.0, 1.0))
    selected: List[int] = []
    j = 0
    for m in range(k):
        pt = u + m
        while j < n and cdf[j] <= pt:
            j += 1
        selected.append(int(perm[min(j - 1, n - 1)]))
    return selected


def clipped_linear_lottery(
    v: np.ndarray,
    k: int,
    L: float,
    D_u: float,
    return_params: bool = False,
) -> np.ndarray | Tuple[np.ndarray, float, float]:
    """Algorithm 1: exact Euclidean projection of w * v onto capped simplex C_{n,k}.

    Slope w = L / (2 * D_u) guarantees L-smoothness (Theorem 4.1).
    """
    if L <= 0 or D_u <= 0:
        raise ValueError("L and D_u must be positive")
    n = len(v)
    if not (0 < k < n):
        raise ValueError(f"k must satisfy 0 < k < n, got k={k}, n={n}")

    w = L / (2.0 * D_u)
    z = w * np.asarray(v, dtype=np.float64)

    # Exact piecewise-linear breakpoint scan (identical to Algorithm 2 / Appendix B.1)
    breakpoints = np.sort(np.concatenate([-z, 1.0 - z]))

    # Binary search on breakpoints for O(n log n) speed even at n=4,034
    lo_idx = 0
    hi_idx = len(breakpoints) - 1
    while hi_idx - lo_idx > 1:
        mid_idx = (lo_idx + hi_idx) // 2
        s_mid = float(np.clip(z + breakpoints[mid_idx], 0.0, 1.0).sum())
        if s_mid < k:
            lo_idx = mid_idx
        else:
            hi_idx = mid_idx

    b_lo = float(breakpoints[lo_idx])
    b_hi = float(breakpoints[hi_idx])
    s_lo = float(np.clip(z + b_lo, 0.0, 1.0).sum())
    s_hi = float(np.clip(z + b_hi, 0.0, 1.0).sum())
    if s_hi == s_lo:
        b = b_lo
    else:
        b = b_lo + (b_hi - b_lo) * (k - s_lo) / (s_hi - s_lo)

    p = np.clip(z + b, 0.0, 1.0)
    total = float(p.sum())
    if total > 0:
        p = p * (k / total)
    if return_params:
        return p, w, b
    return p


def softmax_topk_smooth(
    v: np.ndarray,
    k: int,
    L: float,
    D_u: float,
    n_samples: int = 10_000,
    rng: Optional[np.random.Generator] = None,
    batch_size: int = 2_500,
) -> np.ndarray:
    """Theorem 5.3 Top-k Softmax (Gumbel-top-k without replacement).

    Temperature tau = D_u / (2 * L) for k=1, and tau = 2 * D_u / (e * L) for k >= 2.
    Uses chunked vectorized draws to keep memory bounded for n=4,034.
    """
    if L <= 0 or D_u <= 0:
        raise ValueError("L and D_u must be positive")
    n = len(v)
    if not (0 < k < n):
        raise ValueError(f"k must satisfy 0 < k < n, got k={k}, n={n}")
    if rng is None:
        rng = np.random.default_rng()

    v = np.asarray(v, dtype=np.float64)
    if k == 1:
        tau = D_u / (2.0 * L)
        logits = v / tau
        logits -= np.max(logits)
        ex = np.exp(logits)
        return ex / ex.sum()

    tau = 2.0 * D_u / (math.e * L)
    counts = np.zeros(n, dtype=np.float64)
    remaining = int(n_samples)
    while remaining > 0:
        bs = min(batch_size, remaining)
        U = rng.uniform(1e-10, 1.0 - 1e-10, size=(bs, n))
        gumbel = -tau * np.log(-np.log(U))
        topk = np.argpartition(v[np.newaxis, :] + gumbel, -k, axis=1)[:, -k:]
        counts += np.bincount(topk.ravel(), minlength=n)
        remaining -= bs

    p = counts / float(n_samples)
    p = p * (k / float(p.sum()))
    return p


def leave_one_out_intervals(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (lo, hi, mean) leave-one-out review intervals for every candidate."""
    n = X.shape[0]
    lo = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)
    means = np.nanmean(X, axis=1)
    for i in range(n):
        row = X[i, ~np.isnan(X[i])]
        c = len(row)
        if c <= 1:
            lo[i] = hi[i] = float(row[0])
        else:
            s = float(row.sum())
            # Leave-one-out mean dropping max gives lo; dropping min gives hi
            lo[i] = (s - float(row.max())) / (c - 1)
            hi[i] = (s - float(row.min())) / (c - 1)
    return lo, hi, means


def swiss_nsf_lottery(X: np.ndarray, k: int) -> np.ndarray:
    """Swiss NSF partial lottery with leave-one-out intervals (Section 7.1)."""
    lo, hi, means = leave_one_out_intervals(X)
    line = float(np.sort(means)[::-1][k - 1])
    above = lo > line
    overlap = (lo <= line) & (hi >= line)
    p = np.zeros(len(means), dtype=np.float64)
    p[above] = 1.0
    k_rem = k - int(np.sum(above))
    n_ov = int(np.sum(overlap))
    if n_ov > 0:
        p[overlap] = float(k_rem) / float(n_ov)
    return p


def randomized_threshold_lottery(X: np.ndarray, k: int, band_frac: float = 0.05) -> np.ndarray:
    """Rank-based 3-tier randomized threshold lottery (Section 7.1 baseline)."""
    v = np.nanmean(X, axis=1)
    n = len(v)
    m = max(1, int(round(band_frac * n)))
    m = min(m, k, n - k)
    ranking = np.argsort(-v, kind="mergesort")
    p = np.zeros(n, dtype=np.float64)
    p[ranking[: k - m]] = 1.0
    pool = ranking[k - m : k + m]
    if len(pool) > 0:
        p[pool] = float(m) / float(len(pool))
    return p


# ---------------------------------------------------------------------------
# Dataset loaders (matching upstream/experiments/data_utils.py & regret.py)
# ---------------------------------------------------------------------------

def _drop_low_review_outliers(X: np.ndarray) -> Tuple[np.ndarray, dict]:
    counts = reviews_per_item(X)
    med = int(np.median(counts[counts > 0]))
    min_keep = max(2, med - 1)
    keep = counts >= min_keep
    meta = {
        "n_before": int(X.shape[0]),
        "n_after": int(np.sum(keep)),
        "r_med": med,
        "min_keep": int(min_keep),
        "dropped": int(np.sum(~keep)),
    }
    return X[keep], meta


def load_conference_dataset(csv_path: str, dataset_key: str) -> Tuple[np.ndarray, dict]:
    df = pd.read_csv(csv_path)
    df = df[~df["decision"].isin(["Reject", "Withdrawn"])].reset_index(drop=True)
    pivot = df.pivot_table(index="paper_id", columns="review_number", values="rating", aggfunc="first")
    pivot = pivot.dropna(thresh=2)
    X_raw = pivot.values.astype(np.float64)
    X_filt, meta = _drop_low_review_outliers(X_raw)
    lo, hi = REVIEW_SCALES[dataset_key]
    X_norm = np.where(np.isnan(X_filt), np.nan, np.clip((X_filt - lo) / (hi - lo), 0.0, 1.0))
    meta.update({"r_min": r_min(X_norm), "r_med": r_med(X_norm), "tick": 1.0 / (hi - lo)})
    return X_norm, meta


def load_swiss_nsf_dataset(csv_path: str) -> Tuple[np.ndarray, dict]:
    df = pd.read_csv(csv_path)
    grouped = df.groupby("proposal", sort=True)["num_grade"].apply(list).reset_index()
    max_r = int(grouped["num_grade"].apply(len).max())
    n = len(grouped)
    X_raw = np.full((n, max_r), np.nan, dtype=np.float64)
    for i, vals in enumerate(grouped["num_grade"]):
        arr = np.asarray(vals, dtype=np.float64)
        X_raw[i, : len(arr)] = arr
    lo, hi = REVIEW_SCALES["swissnsf"]
    X_norm = np.where(np.isnan(X_raw), np.nan, np.clip((X_raw - lo) / (hi - lo), 0.0, 1.0))
    meta = {
        "n_before": n,
        "n_after": n,
        "dropped": 0,
        "r_min": r_min(X_norm),
        "r_med": r_med(X_norm),
        "tick": 1.0 / (hi - lo),
    }
    return X_norm, meta


def generate_beta_hierarchical(
    n: int = 200,
    r: int = 5,
    alpha: float = 2.0,
    beta: float = 2.0,
    kappa: float = 100.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact upstream Beta(2,2) hierarchical latent-quality model (data_utils.py)."""
    if rng is None:
        rng = np.random.default_rng()
    theta = rng.beta(alpha, beta, size=n)
    a = np.clip(theta * kappa, 1e-6, None)
    b = np.clip((1.0 - theta) * kappa, 1e-6, None)
    X = rng.beta(a[:, None], b[:, None], size=(n, r))
    return X, theta


def generate_beta_iid_discretized(
    n: int = 200,
    r: int = 5,
    alpha: float = 2.0,
    beta: float = 2.0,
    n_levels: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Literal paper-text sensitivity model: i.i.d. Beta(2,2) reviews discretized to 10 levels."""
    if rng is None:
        rng = np.random.default_rng()
    raw = rng.beta(alpha, beta, size=(n, r))
    levels = np.linspace(0.0, 1.0, n_levels)
    idx = np.clip(np.round(raw * (n_levels - 1)).astype(int), 0, n_levels - 1)
    X = levels[idx]
    return X, np.mean(X, axis=1)
