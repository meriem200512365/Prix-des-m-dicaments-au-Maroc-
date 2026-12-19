"""Construction des variables du modèle (feature engineering avec Spark SQL / DataFrame).

Principe anti-fuite (data leakage) : on ne donne JAMAIS au modèle les colonnes PH
(prix hôpital) et PRIX_BR (base de remboursement). Elles sont presque calculées à partir
du PPV : les utiliser reviendrait à "prédire le prix avec le prix".
"""
import json
from pyspark.sql import DataFrame, SparkSession, functions as F

CAT_COLS = ["dci_grp", "forme_grp", "contenant", "unite_grp", "type_med"]
NUM_COLS = ["log_dosage", "dosage_manquant", "nb_composants", "pres_nb_unites",
            "log_contenu", "taux_remb", "dci_nb_produits", "dci_part_generique"]
LABEL = "log_ppv"
MAX_BINS = 256   # >= nombre max de modalités d'une variable catégorielle (arbres MLlib)


def compute_dci_stats(clean: DataFrame) -> DataFrame:
    """Statistiques par molécule (DCI) sans utiliser le prix : nombre de produits, part de génériques."""
    spark: SparkSession = clean.sparkSession
    clean.createOrReplaceTempView("clean_all")
    return spark.sql("""
        SELECT dci,
               COUNT(*)                                                  AS dci_nb_produits,
               AVG(CASE WHEN type_med = 'GENERIQUE' THEN 1.0 ELSE 0.0 END) AS dci_part_generique
        FROM clean_all GROUP BY dci
    """)


def compute_meta(clean: DataFrame, k_dci: int = 200, k_forme: int = 100, k_unite: int = 20) -> dict:
    """Listes des modalités les plus fréquentes (les autres sont regroupées dans 'AUTRE')."""
    def top(col, k):
        rows = (clean.groupBy(col).count().where(F.col(col).isNotNull())
                .orderBy(F.desc("count"), F.asc(col)).limit(k).collect())
        return [r[col] for r in rows]
    return {"top_dci": top("dci", k_dci), "top_forme": top("forme", k_forme),
            "top_unite": top("unite", k_unite)}


def add_features(clean: DataFrame, meta: dict, dci_stats: DataFrame) -> DataFrame:
    df = clean.join(F.broadcast(dci_stats), "dci", "left")
    df = (df
          .withColumn("dci_grp", F.when(F.col("dci").isin(meta["top_dci"]), F.col("dci")).otherwise("AUTRE"))
          .withColumn("forme_grp", F.when(F.col("forme").isin(meta["top_forme"]), F.col("forme")).otherwise("AUTRE"))
          .withColumn("unite_grp", F.when(F.col("unite").isin(meta["top_unite"]), F.col("unite")).otherwise("AUTRE"))
          .withColumn("contenant", F.coalesce(F.col("contenant"), F.lit("AUTRE")))
          .withColumn("log_dosage", F.log1p(F.coalesce(F.col("dosage_num"), F.lit(0.0))))
          .withColumn("dosage_manquant", F.when(F.col("dosage_num").isNull(), 1.0).otherwise(0.0))
          .withColumn("log_contenu", F.log1p(F.col("pres_contenu")))
          .withColumn("taux_remb", F.coalesce(F.col("taux_remb"), F.lit(0)).cast("double"))
          .withColumn("nb_composants", F.col("nb_composants").cast("double"))
          .withColumn("pres_nb_unites", F.col("pres_nb_unites").cast("double"))
          .withColumn("dci_nb_produits", F.coalesce(F.col("dci_nb_produits"), F.lit(0)).cast("double"))
          .withColumn("dci_part_generique", F.coalesce(F.col("dci_part_generique"), F.lit(0.0)))
          .withColumn(LABEL, F.log(F.col("ppv"))))
    return df


def save_meta(meta: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_meta(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
