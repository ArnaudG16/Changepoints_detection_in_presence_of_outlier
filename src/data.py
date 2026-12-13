"""Chargement et nettoyage des séries RTT.

Chaque série est renvoyée sous la forme d'un dictionnaire :
    name         : identifiant (nom du fichier sans .csv)
    time         : dates des points gardés (pandas.DatetimeIndex)
    y            : RTT en ms des points gardés (numpy array)
    changepoints : ruptures annotées, dans la convention de rfpop
                   (tau = nombre de points avant le nouveau segment)
    n_missing    : nombre de points retirés (codes d'erreur)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "rtt"

# Codes d'erreur de localutils/error.py du dépôt d'origine (-3 timeout, -4 erreur de mesure, ...)
ERROR_CODES = {-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0}


def read_csv(path):
    """Lit un fichier brut : colonnes epoch, rtt, cp (séparateur ';')."""
    df = pd.read_csv(path, sep=";", dtype=str)
    rtt = df["rtt"].str.replace(",", ".", regex=False).astype(float)
    fmt = "%d/%m/%Y %H:%M" if "/" in df["epoch"].iloc[0] else "%Y-%m-%d %H:%M:%S"
    time = pd.to_datetime(df["epoch"], format=fmt)
    cp = df["cp"].astype(int).to_numpy()
    return time, rtt.to_numpy(), cp


def load_trace(path):
    """Charge une série, retire les codes d'erreur et recale les ruptures annotées."""
    path = Path(path)
    time, rtt, cp = read_csv(path)

    keep = ~np.isin(rtt, list(ERROR_CODES))
    # nombre de points gardés avant chaque ligne d'origine
    kept_before = np.concatenate([[0], np.cumsum(keep)[:-1]])
    tau = np.unique(kept_before[cp == 1])
    n = int(keep.sum())
    tau = tau[(tau > 0) & (tau < n)]

    return {
        "name": path.stem,
        "time": pd.DatetimeIndex(time[keep]),
        "y": rtt[keep],
        "changepoints": [int(t) for t in tau],
        "n_missing": int((~keep).sum()),
    }


def load_dataset(kind="real", data_dir=DATA_DIR):
    """Charge toutes les séries d'un dossier : 'real', 'synthetic' ou 'synthetic_labelled'."""
    folder = Path(data_dir) / kind
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"aucun fichier dans {folder} : lancer scripts/download_data.py")
    return [load_trace(f) for f in files]
