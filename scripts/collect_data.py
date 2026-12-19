"""Collecte : télécharge le Référentiel des médicaments depuis data.gov.ma et le convertit en CSV.

Fiche du jeu de données : https://data.gov.ma/data/fr/dataset/referentiel-des-medicaments
Usage :
    python scripts/collect_data.py                    # télécharge depuis data.gov.ma
    python scripts/collect_data.py --xlsx mon.xlsx    # utilise un fichier déjà téléchargé
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATASET_URL, DOWNLOAD_URL, RAW_CSV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", help="fichier xlsx local (sinon téléchargement)")
    args = ap.parse_args()

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    xlsx = Path(args.xlsx) if args.xlsx else RAW_CSV.parent / "ref-des-medicaments-cnops-2014.xlsx"
    if not args.xlsx:
        print(f"Téléchargement depuis {DATASET_URL}")
        try:
            req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(xlsx, "wb") as f:
                f.write(r.read())
        except Exception as e:  # lien changé ou réseau coupé
            sys.exit(f"Téléchargement impossible ({e}).\nTélécharge le fichier à la main depuis {DATASET_URL} "
                     f"puis relance avec --xlsx <fichier>.")
    df = pd.read_excel(xlsx)
    df.to_csv(RAW_CSV, index=False)
    print(f"{len(df)} lignes, {df.shape[1]} colonnes -> {RAW_CSV}")


if __name__ == "__main__":
    main()
