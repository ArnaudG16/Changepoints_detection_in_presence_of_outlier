"""Télécharge le jeu RTT (github.com/WenqinSHAO/rtt) dans data/raw/rtt/.
"""
import json
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/WenqinSHAO/rtt/contents/dataset/"
RAW = "https://raw.githubusercontent.com/WenqinSHAO/rtt/master/dataset/"
FOLDERS = {
    "real_trace_labelled": "real",
    "artificial_trace_ground_fact": "synthetic",
    "artificial_trace_labelled": "synthetic_labelled",
}
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "rtt"


def list_csv(folder):
    with urllib.request.urlopen(API + folder) as r:
        return [f["name"] for f in json.load(r) if f["name"].endswith(".csv")]


def main():
    for remote, local in FOLDERS.items():
        dest = OUT / local
        dest.mkdir(parents=True, exist_ok=True)
        names = list_csv(remote)
        for name in names:
            if not (dest / name).exists():
                urllib.request.urlretrieve(RAW + remote + "/" + name, dest / name)
        print(f"{local:20s} {len(names)} fichiers -> {dest}")


if __name__ == "__main__":
    main()
