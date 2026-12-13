"""Outils communs du notebook : bruit, réglages de l'article, score F1, tracé."""
import matplotlib.pyplot as plt
import numpy as np

from .rfpop import rfpop

# Seuils K de l'article (§5.2), en nombre d'écarts-types du bruit (K est ignoré pour L2)
K_ARTICLE = {"L2": None, "huber": 1.345, "biweight": 3.0}


def estimate_sigma(y):
    """Écart-type du bruit : MAD des différences successives, divisée par racine de 2."""
    d = np.diff(y) / np.sqrt(2)
    return 1.4826 * np.median(np.abs(d - np.median(d)))


# Pénalités du code des auteurs, en multiples de log(n), pour une série divisée par sigma
PENALTY_FACTOR = {"L2": 2.0, "huber": 1.4, "biweight": 2.0}


def article_penalty(n, loss, K=None):
    """Pénalité de l'article pour une série de n points divisée par sigma."""
    return PENALTY_FACTOR[loss] * np.log(n)


def segment(y, loss="biweight", K=None, beta=None):
    """R-FPOP avec les réglages de l'article, appliqué à y / sigma.

    Renvoie le résultat de rfpop, avec le signal estimé remis en unités de y.
    """
    K = K_ARTICLE[loss] if K is None else K
    sigma = estimate_sigma(y)
    beta = article_penalty(len(y), loss, K) if beta is None else beta
    res = rfpop(y / sigma, beta, loss=loss, K=K)
    res["signal"] = res["signal"] * sigma
    res["beta"], res["K"], res["sigma"] = beta, K, sigma
    return res


def f1_score(true_cps, est_cps, tol=5):
    """Précision, rappel et F1 : une vraie rupture est trouvée si une estimée tombe à moins de tol points."""
    used, tp = set(), 0
    for t in true_cps:
        close = [(abs(e - t), j) for j, e in enumerate(est_cps) if j not in used and abs(e - t) <= tol]
        if close:
            used.add(min(close)[1])
            tp += 1
    precision = tp / len(est_cps) if len(est_cps) else 1.0
    recall = tp / len(true_cps) if len(true_cps) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def plot_segmentation(y, true_cps=(), res=None, title="", ax=None):
    """Données en gris, ruptures annotées en vert, segmentation estimée en rouge."""
    ax = ax or plt.subplots()[1]
    ax.plot(y, ".-", ms=2, lw=0.3, color="0.4")
    for t in true_cps:
        ax.axvline(t, color="tab:green", lw=1, alpha=0.6)
    if res is not None:
        ax.plot(res["signal"], color="tab:red", lw=1.5)
        for t in res["changepoints"]:
            ax.axvline(t, color="tab:red", ls="--", lw=0.8)
    ax.set_title(title)
    return ax
