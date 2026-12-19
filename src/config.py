"""Configuration centrale : chemins du projet et création de la SparkSession.

Les chemins peuvent être déplacés avec la variable d'environnement PROJECT_ROOT
(utile sur Databricks ou Colab, par exemple PROJECT_ROOT=/content/projet_medicaments).
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()

DATA = ROOT / "data"
RAW_CSV = DATA / "raw" / "ref-des-medicaments-cnops-2014.csv"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

# Dossiers du pipeline streaming. Deux modes :
#  - "build" : ingestion complète qui construit le data lake principal
#  - "demo"  : démonstration en direct avec scoring ML de chaque micro-lot
MODES = {
    "build": {
        "stream_in": DATA / "stream_input",
        "checkpoint": DATA / "checkpoint",
        "lake": DATA / "lake" / "clean",
        "scored": None,
        "log": OUT / "stream_log_build.jsonl",
    },
    "demo": {
        "stream_in": DATA / "stream_input_demo",
        "checkpoint": DATA / "checkpoint_demo",
        "lake": DATA / "lake" / "clean_demo",
        "scored": DATA / "lake" / "scored_demo",
        "log": OUT / "stream_log_demo.jsonl",
    },
}

LAKE_CLEAN = MODES["build"]["lake"]
MODEL_DIR = MODELS / "best_model"
META_JSON = MODELS / "model_meta.json"
DCI_STATS = OUT / "dci_stats.parquet"

DATASET_URL = "https://data.gov.ma/data/fr/dataset/referentiel-des-medicaments"
DOWNLOAD_URL = (
    "https://data.gov.ma/data/fr/dataset/2cdfd9f4-289d-4e9a-8998-50bd03f8e874/"
    "resource/094733f5-5434-4163-b837-df0e7b665127/download/ref-des-medicaments-cnops-2014.xlsx"
)


def sp(path) -> str:
    """Chemin -> URI file:// pour Spark (fonctionne en local, Colab et Databricks)."""
    return Path(path).resolve().as_uri()


def _setup_windows_hadoop():
    """Windows : Spark a besoin de winutils.exe et hadoop.dll (dossier C:\\hadoop\\bin par défaut).

    On les déclare ici automatiquement (HADOOP_HOME + PATH), pour ne pas dépendre de la fenêtre
    PowerShell dans laquelle on lance l'application. Retourne le dossier bin trouvé, sinon None.
    """
    if os.name != "nt":
        return None
    for home in (os.environ.get("HADOOP_HOME"), r"C:\hadoop"):
        if home and (Path(home) / "bin" / "winutils.exe").exists() and (Path(home) / "bin" / "hadoop.dll").exists():
            os.environ["HADOOP_HOME"] = home
            os.environ["PATH"] = str(Path(home) / "bin") + os.pathsep + os.environ.get("PATH", "")
            return str(Path(home) / "bin")
    print("[config] ATTENTION : winutils.exe / hadoop.dll introuvables (attendus dans C:\\hadoop\\bin). "
          "Spark ne pourra pas lire les fichiers sous Windows.", file=sys.stderr)
    return None


def get_spark(app_name: str = "MedicamentsCNOPS", shuffle_partitions: int = 8):
    """Crée (ou récupère) la SparkSession. Sur Databricks, la session existante est réutilisée."""
    from pyspark.sql import SparkSession

    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return SparkSession.builder.getOrCreate()

    hadoop_bin = _setup_windows_hadoop()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.default.parallelism", str(shuffle_partitions))
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.session.timeZone", "UTC")
    )
    if hadoop_bin:   # la DLL native de Hadoop doit être visible par la JVM
        # Barres obliques "/" : avec "\\" Spark supprime les séparateurs (C:\\hadoop\\bin devient C:hadoopbin)
        lib_dir = hadoop_bin.replace("\\", "/")
        builder = builder.config("spark.driver.extraJavaOptions", f"-Djava.library.path={lib_dir}")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark