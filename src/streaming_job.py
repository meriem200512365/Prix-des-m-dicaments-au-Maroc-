"""Ingestion en temps réel avec Spark Structured Streaming.

Chaîne : fichiers CSV qui arrivent -> readStream -> foreachBatch (nettoyage Spark SQL,
écriture Parquet, journal de suivi, et scoring ML optionnel de chaque micro-lot).
"""
import json
import shutil
import threading
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F

from .config import DCI_STATS, META_JSON, MODEL_DIR, MODES, sp
from .features import add_features, load_meta
from .preprocessing import RAW_SCHEMA, clean_batch

Z_THRESHOLD_DEFAULT = 2.5


def _load_scoring_assets(spark):
    """Charge modèle + métadonnées si le modèle a déjà été entraîné (sinon pas de scoring)."""
    from .modeling import load_pipeline_model
    if not (MODEL_DIR.exists() and META_JSON.exists() and DCI_STATS.exists()):
        return None
    meta = load_meta(META_JSON)
    return {"model": load_pipeline_model(sp(MODEL_DIR)), "meta": meta,
            "dci_stats": spark.read.parquet(sp(DCI_STATS)).cache()}


def reset_dirs(mode: str):
    cfg = MODES[mode]
    for key in ("checkpoint", "lake", "scored"):
        if cfg[key] is not None and cfg[key].exists():
            shutil.rmtree(cfg[key])
    cfg["log"].parent.mkdir(parents=True, exist_ok=True)
    if cfg["log"].exists():
        cfg["log"].unlink()


def run_stream(spark, mode: str = "build", n_files: int = 12, trigger_seconds: int = 2,
               score: bool = False, timeout: float = 600.0):
    """Lance la requête de streaming et la laisse tourner jusqu'à ce que n_files lots soient traités."""
    cfg = MODES[mode]
    cfg["lake"].parent.mkdir(parents=True, exist_ok=True)
    assets = _load_scoring_assets(spark) if (score and cfg["scored"] is not None) else None
    if score and assets is None:
        print("[streaming] modèle absent : scoring désactivé (lance d'abord train_model.py)", flush=True)

    state = {"done": 0, "total": 0}
    lock = threading.Lock()

    def process_batch(batch_df, batch_id: int):
        t0 = time.time()
        rows_in = batch_df.count()
        if rows_in == 0:
            return
        cleaned = clean_batch(batch_df).cache()
        rows_ok = cleaned.count()
        cleaned.write.mode("append").parquet(sp(cfg["lake"]))

        stats = cleaned.groupBy("type_med").agg(F.avg("ppv").alias("m"), F.count("*").alias("n")).collect()
        by_type = {r["type_med"]: (r["m"], r["n"]) for r in stats}
        record = {
            "batch_id": int(batch_id),
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows_in": rows_in, "rows_ok": rows_ok, "rows_rejected": rows_in - rows_ok,
            "mean_ppv_princeps": by_type.get("PRINCEPS", (None, 0))[0],
            "mean_ppv_generique": by_type.get("GENERIQUE", (None, 0))[0],
            "n_anomalies": None,
        }

        if assets is not None:
            feats = add_features(cleaned, assets["meta"], assets["dci_stats"])
            pred = assets["model"].transform(feats)
            sigma = assets["meta"]["sigma"]
            thr = assets["meta"].get("z_threshold", Z_THRESHOLD_DEFAULT)
            scored = (pred.withColumn("ppv_predit", F.exp("prediction"))
                      .withColumn("z_score", (F.col("log_ppv") - F.col("prediction")) / F.lit(sigma))
                      .withColumn("anomalie", F.abs("z_score") > thr)
                      .select("code", "nom", "dci", "forme", "type_med", "ppv", "ppv_predit", "z_score", "anomalie")
                      .withColumn("batch_id", F.lit(int(batch_id))))
            scored.write.mode("append").parquet(sp(cfg["scored"]))
            record["n_anomalies"] = scored.where("anomalie").count()

        record["seconds"] = round(time.time() - t0, 2)
        with lock:
            state["done"] += 1
            state["total"] += rows_ok
            record["total_ok"] = state["total"]
            with open(cfg["log"], "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        print(f"[streaming] lot {batch_id}: {rows_in} lignes reçues, {rows_ok} retenues "
              f"(cumul {state['total']})", flush=True)
        cleaned.unpersist()

    stream = (spark.readStream.format("csv").option("header", True).schema(RAW_SCHEMA)
              .option("maxFilesPerTrigger", 1)           # 1 fichier = 1 micro-lot
              .load(sp(cfg["stream_in"])))
    query = (stream.writeStream.foreachBatch(process_batch)
             .option("checkpointLocation", sp(cfg["checkpoint"]))
             .trigger(processingTime=f"{trigger_seconds} seconds").start())

    start = time.time()
    while query.isActive and state["done"] < n_files and time.time() - start < timeout:
        time.sleep(0.5)
    query.stop()
    return state