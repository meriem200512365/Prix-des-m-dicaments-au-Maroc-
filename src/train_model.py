"""Entraînement MLlib : comparaison de modèles de régression du prix (PPV) + score d'anomalie.

Étapes : lecture du data lake -> variables -> split train/test -> baseline, régression linéaire,
Random Forest (validation croisée), GBT -> choix du meilleur -> prédictions "out-of-fold" (5 plis)
pour le score d'anomalie -> sauvegarde du modèle et des résultats.

Lancement :  python -m src.train_model            (ajouter --quick pour un test rapide)
"""
import argparse
import json
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, functions as F

from .config import DCI_STATS, LAKE_CLEAN, META_JSON, MODEL_DIR, OUT, RAW_CSV, get_spark, sp
from .features import LABEL, add_features, compute_dci_stats, compute_meta, save_meta
from .modeling import build_pipeline
from .preprocessing import clean_batch, read_raw_csv

SEED = 42
Z_THRESHOLD = 2.5


def evaluate(pred: DataFrame, name: str, fit_seconds: float = 0.0) -> dict:
    out = {"modele": name}
    for metric in ("rmse", "mae", "r2"):
        out[metric] = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=metric).evaluate(pred)
    # Erreur relative médiane sur le prix réel en dirhams (plus parlante que le RMSE en log)
    ape = pred.select((F.abs(F.exp("prediction") - F.exp(LABEL)) / F.exp(LABEL)).alias("ape"))
    out["mdape"] = ape.selectExpr("percentile_approx(ape, 0.5)").first()[0]
    out["fit_seconds"] = round(fit_seconds, 1)
    return out


def write_parquet(df: DataFrame, path) -> None:
    df.coalesce(1).write.mode("overwrite").parquet(sp(path))


def main(quick: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    spark = get_spark("TrainModel")

    # 1) Données : data lake issu du streaming (sinon, reconstruction directe depuis le CSV brut)
    try:
        clean = spark.read.parquet(sp(LAKE_CLEAN))
        clean.count()
    except Exception:
        print("Data lake absent : nettoyage direct du CSV brut.")
        clean = clean_batch(read_raw_csv(spark, sp(RAW_CSV)))
    clean = clean.cache()
    n = clean.count()
    print(f"{n} médicaments propres", flush=True)

    # 2) Variables
    dci_stats = compute_dci_stats(clean).cache()
    write_parquet(dci_stats, DCI_STATS)
    dci_stats = spark.read.parquet(sp(DCI_STATS))
    meta = compute_meta(clean)
    feats = add_features(clean, meta, dci_stats).cache()
    train, test = feats.randomSplit([0.8, 0.2], seed=SEED)
    train, test = train.cache(), test.cache()
    n_train, n_test = train.count(), test.count()
    print(f"train={n_train} test={n_test}", flush=True)

    results, models = [], {}

    # 3a) Baseline : prix moyen (en log) de la forme galénique
    t0 = time.time()
    base = train.groupBy("forme_grp").agg(F.avg(LABEL).alias("prediction"))
    g_mean = train.agg(F.avg(LABEL)).first()[0]
    pb = test.join(base, "forme_grp", "left").withColumn("prediction", F.coalesce("prediction", F.lit(g_mean)))
    results.append(evaluate(pb, "Baseline (moyenne par forme)", time.time() - t0))

    # 3b) Régression linéaire (Ridge)
    t0 = time.time()
    lin = build_pipeline("linear").fit(train)
    results.append(evaluate(lin.transform(test), "Régression linéaire (Ridge)", time.time() - t0))
    print(results[-1], flush=True)

    # 3c) Random Forest + validation croisée
    t0 = time.time()
    rf_pipe = build_pipeline("rf")
    rf_stage = rf_pipe.getStages()[-1]
    grid = (ParamGridBuilder().addGrid(rf_stage.numTrees, [40] if quick else [60])
            .addGrid(rf_stage.maxDepth, [8] if quick else [8, 12]).build())
    cv = CrossValidator(estimator=rf_pipe, estimatorParamMaps=grid, numFolds=3, seed=SEED, parallelism=1,
                        evaluator=RegressionEvaluator(labelCol=LABEL, metricName="rmse"))
    cv_model = cv.fit(train)
    rf_best = cv_model.bestModel
    rf_params = {"numTrees": rf_best.stages[-1].getNumTrees, "maxDepth": rf_best.stages[-1].getOrDefault("maxDepth")}
    models["rf"] = (rf_best, rf_params)
    results.append(evaluate(rf_best.transform(test), "Random Forest (CV 3 plis)", time.time() - t0))
    results[-1]["params"] = rf_params
    print(results[-1], flush=True)

    # 3d) Gradient-Boosted Trees
    t0 = time.time()
    gbt_params = {"maxIter": 30 if quick else 60, "maxDepth": 5}
    gbt = build_pipeline("gbt", **gbt_params).fit(train)
    models["gbt"] = (gbt, gbt_params)
    results.append(evaluate(gbt.transform(test), "Gradient-Boosted Trees", time.time() - t0))
    results[-1]["params"] = gbt_params
    print(results[-1], flush=True)

    # 4) Meilleur modèle (RMSE test le plus bas parmi les modèles à base d'arbres/linéaire)
    cand = [r for r in results if not r["modele"].startswith("Baseline")]
    best = min(cand, key=lambda r: r["rmse"])
    best_kind = "rf" if best["modele"].startswith("Random") else "gbt" if best["modele"].startswith("Gradient") else "linear"
    best_params = best.get("params", {})
    print("Meilleur modèle :", best["modele"], flush=True)

    # 5) Importance des variables (arbres)
    if best_kind in ("rf", "gbt"):
        from .features import CAT_COLS, NUM_COLS
        model_obj = models[best_kind][0]
        imp = model_obj.stages[-1].featureImportances.toArray().tolist()
        names = CAT_COLS + NUM_COLS
        imp_df = spark.createDataFrame(sorted(zip(names, imp), key=lambda x: -x[1]), ["variable", "importance"])
        write_parquet(imp_df, OUT / "feature_importance.parquet")

    # 6) Prédictions test (nuage de points prédit vs réel)
    best_model_test = {"rf": models.get("rf", (None,))[0], "gbt": models.get("gbt", (None,))[0], "linear": lin}[best_kind]
    tp = (best_model_test.transform(test)
          .select("nom", "type_med", F.col("ppv"), F.exp("prediction").alias("ppv_predit"), LABEL, "prediction"))
    write_parquet(tp, OUT / "test_predictions.parquet")

    # 7) Prédictions out-of-fold (5 plis) => score d'anomalie sans fuite
    k = 5
    folded = feats.withColumn("fold", F.floor(F.rand(SEED) * k).cast("int")).cache()
    oof_parts = []
    for i in range(k):
        m = build_pipeline(best_kind, **best_params).fit(folded.where(F.col("fold") != i))
        oof_parts.append(m.transform(folded.where(F.col("fold") == i)))
        print(f"OOF pli {i + 1}/{k}", flush=True)
    oof = oof_parts[0]
    for p in oof_parts[1:]:
        oof = oof.unionByName(p)
    oof = oof.cache()
    resid = oof.select((F.col(LABEL) - F.col("prediction")).alias("r"))
    sigma = resid.agg(F.stddev("r")).first()[0]
    oof_metrics = evaluate(oof, "OOF (5 plis)")
    anomalies = (oof.withColumn("ppv_predit", F.exp("prediction"))
                 .withColumn("residu_log", F.col(LABEL) - F.col("prediction"))
                 .withColumn("z_score", F.col("residu_log") / F.lit(sigma))
                 .withColumn("ratio_prix", F.col("ppv") / F.col("ppv_predit"))
                 .withColumn("anomalie", F.abs("z_score") > Z_THRESHOLD)
                 .select("code", "nom", "dci", "forme", "presentation", "type_med", "ppv", "ppv_predit",
                         "ratio_prix", "residu_log", "z_score", "anomalie"))
    write_parquet(anomalies, OUT / "anomalies.parquet")
    n_anom = anomalies.where("anomalie").count()

    # 8) Modèle final : réentraîné sur 100 % des données, sauvegardé pour l'application et le streaming
    final = build_pipeline(best_kind, **best_params).fit(feats)
    final.write().overwrite().save(sp(MODEL_DIR))
    meta.update({"sigma": sigma, "z_threshold": Z_THRESHOLD, "best_kind": best_kind,
                 "best_params": best_params, "best_name": best["modele"]})
    save_meta(meta, META_JSON)

    metrics = {"n_clean": n, "n_train": n_train, "n_test": n_test, "models": results, "best": best["modele"],
               "oof": oof_metrics, "sigma": sigma, "z_threshold": Z_THRESHOLD,
               "n_anomalies": n_anom, "share_anomalies": n_anom / n}
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    spark.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
