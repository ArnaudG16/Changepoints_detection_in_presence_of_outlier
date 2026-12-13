"""Pertes robustes sous une forme générique (seuil K, pente s).

gamma(y; theta) = (y - theta)^2                 si |y - theta| <= K
                = K^2 + s * (|y - theta| - K)   sinon

    biweight : seuil K, pente 0     (perte bornée par K^2)
    Huber    : seuil K, pente 2K
    L1       : seuil 0, pente 1     (|y - theta|)
    L2       : seuil infini
"""
import math

import numpy as np


def loss_params(loss, K=3.0):
    """Renvoie (seuil, pente) de la perte demandée."""
    if loss == "L2":
        return math.inf, 0.0
    if loss == "L1":
        return 0.0, 1.0
    if loss == "huber":
        return K, 2.0 * K
    if loss == "biweight":
        return K, 0.0
    raise ValueError(f"perte inconnue : {loss}")


def gamma(y, theta, K, s):
    """Perte d'une ou plusieurs observations y pour le niveau theta."""
    d = np.abs(np.asarray(y, dtype=float) - theta)
    if math.isinf(K):
        return d * d
    return np.where(d <= K, d * d, K * K + s * (d - K))


def loss_pieces(y, K, s):
    """Morceaux (a, b, A, B, C) de theta -> gamma(y; theta) = A theta^2 + B theta + C."""
    if math.isinf(K):
        return [(-math.inf, math.inf, 1.0, -2.0 * y, y * y)]
    return [
        (-math.inf, y - K, 0.0, -s, K * K + s * (y - K)),   # theta loin à gauche de y
        (y - K, y + K, 1.0, -2.0 * y, y * y),               # zone quadratique
        (y + K, math.inf, 0.0, s, K * K - s * (y + K)),     # theta loin à droite de y
    ]
