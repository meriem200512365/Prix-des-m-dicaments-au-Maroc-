"""Agrégations Spark SQL : indicateurs, statistiques par catégorie, économies de substitution.

Lancement :  python -m src.analytics
Résultats écrits dans outputs/ (parquet + kpis.json) et consultés par l'application Streamlit.
"""
import json

from pyspark.sql import DataFrame, SparkSession

from .config import LAKE_CLEAN, OUT, RAW_CSV, get_spark, sp
from .preprocessing import clean_batch, read_raw_csv

# Groupe "équivalent" = même molécule, même dosage, même forme, même conditionnement.
GROUP_KEY = "dci, dosage_txt, forme, presentation"

SQL_QUERIES = {
    "agg_type": """
        SELECT type_med, COUNT(*) AS nb, ROUND(AVG(ppv), 2) AS ppv_moyen,
               ROUND(percentile_approx(ppv, 0.5), 2) AS ppv_median, MIN(ppv) AS ppv_min, MAX(ppv) AS ppv_max,
               ROUND(100 * AVG(CASE WHEN taux_remb = 70 THEN 1.0 ELSE 0.0 END), 1) AS pct_rembourse
        FROM clean GROUP BY type_med ORDER BY type_med""",
    "agg_forme": """
        SELECT forme, COUNT(*) AS nb, ROUND(AVG(ppv), 2) AS ppv_moyen,
               ROUND(percentile_approx(ppv, 0.5), 2) AS ppv_median,
               ROUND(100 * AVG(CASE WHEN type_med = 'GENERIQUE' THEN 1.0 ELSE 0.0 END), 1) AS pct_generique
        FROM clean GROUP BY forme HAVING COUNT(*) >= 30 ORDER BY nb DESC""",
    "agg_dci": """
        SELECT dci, COUNT(*) AS nb, SUM(CASE WHEN type_med = 'GENERIQUE' THEN 1 ELSE 0 END) AS nb_generiques,
               ROUND(AVG(ppv), 2) AS ppv_moyen, ROUND(percentile_approx(ppv, 0.5), 2) AS ppv_median
        FROM clean GROUP BY dci HAVING COUNT(*) >= 10 ORDER BY nb DESC""",
    "price_bands": """
        SELECT CASE WHEN ppv < 20 THEN '1. < 20 DH' WHEN ppv < 50 THEN '2. 20-50 DH'
                    WHEN ppv < 100 THEN '3. 50-100 DH' WHEN ppv < 300 THEN '4. 100-300 DH'
                    WHEN ppv < 1000 THEN '5. 300-1000 DH' ELSE '6. > 1000 DH' END AS tranche,
               type_med, COUNT(*) AS nb
        FROM clean GROUP BY 1, 2 ORDER BY 1, 2""",
    "savings_groups": f"""
        SELECT {GROUP_KEY},
               COUNT(CASE WHEN type_med = 'PRINCEPS' THEN 1 END)  AS n_princeps,
               COUNT(CASE WHEN type_med = 'GENERIQUE' THEN 1 END) AS n_generiques,
               ROUND(AVG(CASE WHEN type_med = 'PRINCEPS' THEN ppv END), 2) AS ppv_princeps,
               ROUND(MIN(CASE WHEN type_med = 'GENERIQUE' THEN ppv END), 2) AS ppv_generique_min,
               ROUND(percentile_approx(CASE WHEN type_med = 'GENERIQUE' THEN ppv END, 0.5), 2) AS ppv_generique_med
        FROM clean GROUP BY {GROUP_KEY}
        HAVING COUNT(CASE WHEN type_med = 'PRINCEPS' THEN 1 END) > 0
           AND COUNT(CASE WHEN type_med = 'GENERIQUE' THEN 1 END) > 0""",
    "gap_group": f"""
        SELECT code, nom, dci, forme, presentation, type_med, ppv, grp_median, grp_n,
               ROUND(100 * (ppv / grp_median - 1), 1) AS ecart_pct
        FROM (SELECT *, percentile_approx(ppv, 0.5) OVER (PARTITION BY {GROUP_KEY.replace(', ', ', ')}) AS grp_median,
                     COUNT(*) OVER (PARTITION BY {GROUP_KEY}) AS grp_n
              FROM clean) t
        WHERE grp_n >= 3""",
}


def load_clean(spark: SparkSession) -> DataFrame:
    try:
        df = spark.read.parquet(sp(LAKE_CLEAN))
        df.count()
        return df
    except Exception:
        return clean_batch(read_raw_csv(spark, sp(RAW_CSV)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spark = get_spark("Analytics")
    clean = load_clean(spark).cache()
    clean.createOrReplaceTempView("clean")
    n_raw = read_raw_csv(spark, sp(RAW_CSV)).count()

    for name, q in SQL_QUERIES.items():
        spark.sql(q).coalesce(1).write.mode("overwrite").parquet(sp(OUT / f"{name}.parquet"))
        print("écrit :", name, flush=True)

    # Économies unitaires de substitution (par conditionnement équivalent) : agrégées en SQL
    sav = spark.read.parquet(sp(OUT / "savings_groups.parquet"))
    sav.createOrReplaceTempView("savings_groups")
    spark.sql("""
        SELECT *, ROUND(ppv_princeps - ppv_generique_med, 2) AS economie_dh,
               ROUND(100 * (ppv_princeps - ppv_generique_med) / ppv_princeps, 1) AS economie_pct
        FROM savings_groups""").coalesce(1).write.mode("overwrite").parquet(sp(OUT / "savings_detail.parquet"))
    sd = spark.read.parquet(sp(OUT / "savings_detail.parquet"))
    sd.createOrReplaceTempView("savings_detail")
    spark.sql("""
        SELECT dci, COUNT(*) AS nb_groupes, SUM(n_generiques) AS nb_generiques,
               ROUND(AVG(economie_pct), 1) AS economie_moy_pct, ROUND(SUM(economie_dh), 2) AS economie_totale_dh
        FROM savings_detail GROUP BY dci ORDER BY economie_totale_dh DESC
    """).coalesce(1).write.mode("overwrite").parquet(sp(OUT / "savings_by_dci.parquet"))

    k = spark.sql("""
        SELECT COUNT(*) AS n, COUNT(DISTINCT dci) AS n_dci, COUNT(DISTINCT forme) AS n_formes,
               ROUND(100 * AVG(CASE WHEN type_med = 'GENERIQUE' THEN 1.0 ELSE 0.0 END), 1) AS pct_generiques,
               ROUND(100 * AVG(CASE WHEN taux_remb = 70 THEN 1.0 ELSE 0.0 END), 1) AS pct_rembourses,
               ROUND(percentile_approx(ppv, 0.5), 2) AS ppv_median, ROUND(AVG(ppv), 2) AS ppv_moyen
        FROM clean""").first().asDict()
    s = spark.sql("""SELECT COUNT(*) AS n_groupes, ROUND(AVG(economie_pct), 1) AS econ_moy_pct,
                            ROUND(SUM(economie_dh), 0) AS econ_totale_dh,
                            SUM(CASE WHEN economie_dh > 0 THEN 1 ELSE 0 END) AS n_groupes_econ
                     FROM savings_detail""").first().asDict()
    k.update({"n_brut": n_raw, "n_rejetes": n_raw - k["n"], "savings": s})
    (OUT / "kpis.json").write_text(json.dumps(k, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(k, ensure_ascii=False, indent=2, default=float))
    spark.stop()


if __name__ == "__main__":
    main()
