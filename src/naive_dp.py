"""Programmation dynamique naïve : référence pour valider R-FPOP.

Chaque coût de segment est minimisé directement
"""
import math

import numpy as np

from .losses import gamma, loss_params


def segment_cost(x, K, s, lo, hi):
    """min_theta sum_i gamma(x_i; theta), theta dans [lo, hi]."""
    x = np.asarray(x, dtype=float)
    if math.isinf(K):
        pts = [lo, hi]
    else:
        pts = sorted({lo, hi} | {v for xi in x for v in (xi - K, xi + K) if lo < v < hi})

    best = math.inf
    for u, v in zip(pts[:-1], pts[1:]):
        candidates = [u, v]
        mid = (u + v) / 2.0
        d = x - mid
        inside = np.abs(d) <= K
        n_in = inside.sum()
        if n_in > 0:
            # f'(theta) = 2 (n_in theta - sum x_in) + s (n_sous - n_dessus) = 0
            n_above = np.sum(~inside & (d > 0))
            n_below = np.sum(~inside & (d < 0))
            vertex = (x[inside].sum() - s * (n_below - n_above) / 2.0) / n_in
            if u < vertex < v:
                candidates.append(vertex)
        for th in candidates:
            best = min(best, float(gamma(x, th, K, s).sum()))
    return best


def naive_dp(y, beta, loss="biweight", K=3.0):
    """Même interface et même convention de coût que rfpop (beta par segment)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    thr, slope = loss_params(loss, K)
    lo, hi = float(y.min()), float(y.max())
    if hi == lo:
        hi = lo + 1.0

    F = np.full(n + 1, np.inf)
    F[0] = 0.0
    last = np.zeros(n + 1, dtype=int)
    for t in range(1, n + 1):
        for s in range(t):
            val = F[s] + segment_cost(y[s:t], thr, slope, lo, hi) + beta
            if val < F[t]:
                F[t], last[t] = val, s

    ends = []
    t = n
    while t > 0:
        ends.append(t)
        t = last[t]
    return {"changepoints": ends[::-1][:-1], "cost": F[n]}


def segmentation_cost(y, changepoints, beta, loss="biweight", K=3.0):
    """Coût pénalisé d'une segmentation donnée."""
    y = np.asarray(y, dtype=float)
    thr, slope = loss_params(loss, K)
    lo, hi = float(y.min()), float(y.max())
    if hi == lo:
        hi = lo + 1.0
    bounds = [0] + list(changepoints) + [len(y)]
    return sum(segment_cost(y[a:b], thr, slope, lo, hi) + beta
               for a, b in zip(bounds[:-1], bounds[1:]))
