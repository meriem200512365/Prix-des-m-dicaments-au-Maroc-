"""Simulateur de flux : dépose progressivement des fichiers CSV dans un dossier surveillé par Spark.

Chaque fichier = un "lot" de nouveaux médicaments (comme des mises à jour reçues du régulateur).
Spark Structured Streaming détecte chaque nouveau fichier et le traite.
"""
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW_CSV  # noqa: E402


def simulate(out_dir: Path, n_batches: int = 12, delay: float = 3.0, seed: int = 42, csv_path: Path = RAW_CSV):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    df = pd.read_csv(csv_path).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    bounds = np.linspace(0, len(df), n_batches + 1).astype(int)
    for i in range(1, n_batches + 1):
        part = df.iloc[bounds[i - 1]:bounds[i]]
        tmp = out_dir / f".tmp_batch_{i:03d}.csv"          # Spark ignore les fichiers cachés
        part.to_csv(tmp, index=False)
        os.replace(tmp, out_dir / f"batch_{i:03d}.csv")    # renommage atomique => fichier complet
        print(f"[simulateur] lot {i}/{n_batches} déposé ({len(part)} lignes)", flush=True)
        if i < n_batches:
            time.sleep(delay)


if __name__ == "__main__":
    import argparse
    from src.config import MODES
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="build", choices=MODES)
    ap.add_argument("--batches", type=int, default=12)
    ap.add_argument("--delay", type=float, default=3.0)
    a = ap.parse_args()
    simulate(MODES[a.mode]["stream_in"], a.batches, a.delay)
