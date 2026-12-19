"""Diagnostic : vérifie pas à pas Java, Hadoop (Windows), Spark, la lecture Parquet et le modèle.

Lancement :  python -m src.diagnose
Copie le résultat complet si une étape affiche ECHEC.
"""
import os
import platform
import subprocess
import sys
import traceback

from .config import DCI_STATS, MODEL_DIR, OUT, ROOT, get_spark, sp


def step(name, fn):
    try:
        res = fn()
        print(f"[OK]    {name}" + (f" : {res}" if res is not None else ""), flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        msg = "".join(traceback.format_exception_only(type(e), e)).strip()
        print(f"[ECHEC] {name}\n        {msg[:900]}", flush=True)
        return False


def java_version():
    out = subprocess.run(["java", "-version"], capture_output=True, text=True)
    return (out.stderr or out.stdout).splitlines()[0]


def hadoop_files():
    if os.name != "nt":
        return "non Windows : sans objet"
    home = os.environ.get("HADOOP_HOME", r"C:\hadoop")
    files = [os.path.join(home, "bin", f) for f in ("winutils.exe", "hadoop.dll")]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError("Fichiers manquants : " + ", ".join(missing))
    sizes = {os.path.basename(f): os.path.getsize(f) for f in files}
    if min(sizes.values()) < 20_000:
        raise RuntimeError(f"Fichiers trop petits (page web téléchargée à la place ?) : {sizes}")
    return f"{home} (octets : {sizes})"


def hadoop_dll(spark):
    """Demande à la JVM de charger hadoop.dll et affiche la raison exacte en cas d'échec (Windows)."""
    if os.name != "nt":
        return "non Windows : sans objet"
    jvm = spark._jvm
    path = jvm.java.lang.System.getProperty("java.library.path") or ""
    try:
        jvm.java.lang.System.loadLibrary("hadoop")
        return "hadoop.dll chargée"
    except Exception as e:  # noqa: BLE001
        jex = getattr(e, "java_exception", None)
        reason = str(jex.getMessage()) if jex is not None else str(e).strip().splitlines()[0]
        raise RuntimeError(f"hadoop.dll n'a pas pu être chargée.\n        java.library.path = {path[:160]}\n"
                           f"        Raison : {reason[:400]}") from None


def main():
    print(f"Python {sys.version.split()[0]} | {platform.platform()} | racine : {ROOT}")
    print(f"JAVA_HOME={os.environ.get('JAVA_HOME')} | HADOOP_HOME={os.environ.get('HADOOP_HOME')}\n")
    step("Java", java_version)
    step("winutils.exe et hadoop.dll", hadoop_files)
    for p in ("outputs/anomalies.parquet", "outputs/agg_type.parquet", "models/best_model", "data/lake/clean"):
        step(f"Dossier présent : {p}", lambda p=p: None if (ROOT / p).exists() else (_ for _ in ()).throw(FileNotFoundError(p)))
    holder = {}
    if not step("Démarrage de Spark", lambda: holder.setdefault("s", get_spark("Diagnostic")).version):
        return
    s = holder["s"]
    step("Calcul Spark simple", lambda: s.range(10).count())
    step("Chargement de hadoop.dll par la JVM", lambda: hadoop_dll(s))
    step("Lecture Parquet (outputs/agg_type)", lambda: s.read.parquet(sp(OUT / "agg_type.parquet")).count())
    step("Parquet vers pandas (outputs/anomalies)", lambda: len(s.read.parquet(sp(OUT / "anomalies.parquet")).toPandas()))
    step("Lecture du data lake", lambda: s.read.parquet(sp(ROOT / "data" / "lake" / "clean")).count())

    def load_model():
        from .modeling import load_pipeline_model
        return type(load_pipeline_model(sp(MODEL_DIR))).__name__
    step("Chargement du modèle MLlib", load_model)
    print("\nFin du diagnostic.")
    s.stop()


if __name__ == "__main__":
    main()