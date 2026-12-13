"""R-FPOP : minimisation exacte du coût pénalisé pour une perte robuste.

On stocke G_t(theta) = Q_t(theta) - beta, ce qui donne la récurrence
    G_t(theta) = min{ G_{t-1}(theta), Q_{t-1} } + gamma(y_t; theta)
    Q_t        = min_theta G_t(theta) + beta
Le coût total compte beta pour chacun des k + 1 segments.
"""
import numpy as np

from .losses import loss_params, loss_pieces
from .piecewise import Piece, add_loss, min_with_constant


def backtrack(last, n):
    """Fins de segments (indices 1..n) à partir des dernières ruptures."""
    ends = []
    t = n
    while t > 0:
        ends.append(t)
        t = last[t]
    return ends[::-1]


def rfpop(y, beta, loss="biweight", K=3.0):
    """Segmente y en minimisant sum_segments [ min_theta sum gamma + beta ].

    Renvoie un dictionnaire :
        changepoints : ruptures tau_1 < ... < tau_k (fin du segment, indexée de 1 à n)
        signal       : niveau estimé de chaque point
        cost         : coût pénalisé optimal Q_n
        last         : last[t] = dernière rupture estimée avec y_1..y_t (sortie en ligne)
        n_pieces     : nombre de morceaux stockés à chaque t
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    thr, slope = loss_params(loss, K)

    # Comme dans le code des auteurs, theta reste dans [min y, max y]
    lo, hi = float(y.min()), float(y.max())
    if hi == lo:
        hi = lo + 1.0

    pieces = [Piece(lo, hi, 0.0, 0.0, 0.0, 0)]
    cost = np.zeros(n + 1)
    last = np.zeros(n + 1, dtype=int)
    level = np.zeros(n + 1)
    n_pieces = np.zeros(n + 1, dtype=int)

    for t in range(1, n + 1):
        if t > 1:
            pieces = min_with_constant(pieces, cost[t - 1], t - 1)
        pieces = add_loss(pieces, loss_pieces(y[t - 1], thr, slope))

        best_val, best_theta, best_tau = np.inf, 0.0, 0
        for p in pieces:
            val, theta = p.minimum()
            if val < best_val:
                best_val, best_theta, best_tau = val, theta, p.tau

        cost[t] = best_val + beta
        last[t] = best_tau
        level[t] = best_theta
        n_pieces[t] = len(pieces)

    ends = backtrack(last, n)
    signal = np.empty(n)
    start = 0
    for end in ends:
        signal[start:end] = level[end]
        start = end

    return {
        "changepoints": ends[:-1],
        "signal": signal,
        "cost": cost[n],
        "last": last,
        "n_pieces": n_pieces,
    }
