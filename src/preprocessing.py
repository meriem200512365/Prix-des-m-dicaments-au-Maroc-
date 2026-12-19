"""Prétraitement Spark SQL : nettoyage + variables dérivées.

Tout le nettoyage est écrit en SQL (vue temporaire `raw_batch`), comme demandé
dans l'énoncé. La même fonction sert au flux (micro-lots) et au traitement batch.

Note : on utilise TRY_CAST (et non CAST) pour que le code reste valable si le mode
ANSI de Spark est activé (c'est le cas par défaut avec Spark 4 / Databricks récent).
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

# Schéma explicite du fichier brut (obligatoire pour Structured Streaming).
RAW_SCHEMA = T.StructType([
    T.StructField("CODE", T.LongType()),
    T.StructField("NOM", T.StringType()),
    T.StructField("DCI1", T.StringType()),
    T.StructField("DOSAGE1", T.StringType()),          # texte : "1 / 125", "500"...
    T.StructField("UNITE_DOSAGE1", T.StringType()),
    T.StructField("FORME", T.StringType()),
    T.StructField("PRESENTATION", T.StringType()),
    T.StructField("PPV", T.DoubleType()),
    T.StructField("PH", T.DoubleType()),
    T.StructField("PRIX_BR", T.DoubleType()),
    T.StructField("PRINCEPS_GENERIQUE", T.StringType()),
    T.StructField("TAUX_REMBOURSEMENT", T.StringType()),
])

# Étape 1 : typage, normalisation du texte, règles de qualité.
CLEAN_SQL = """
SELECT
    CAST(CODE AS STRING)                                   AS code,
    UPPER(TRIM(NOM))                                       AS nom,
    UPPER(TRIM(DCI1))                                      AS dci,
    UPPER(TRIM(FORME))                                     AS forme,
    UPPER(TRIM(PRESENTATION))                              AS presentation,
    UPPER(TRIM(CAST(DOSAGE1 AS STRING)))                   AS dosage_txt,
    UPPER(TRIM(UNITE_DOSAGE1))                             AS unite,
    CAST(PPV AS DOUBLE)                                    AS ppv,
    CAST(PH AS DOUBLE)                                     AS ph,
    CAST(PRIX_BR AS DOUBLE)                                AS prix_br,
    CASE UPPER(TRIM(PRINCEPS_GENERIQUE))
         WHEN 'P' THEN 'PRINCEPS' WHEN 'G' THEN 'GENERIQUE' END AS type_med,
    TRY_CAST(REGEXP_REPLACE(TAUX_REMBOURSEMENT, '[^0-9]', '') AS INT) AS taux_remb
FROM raw_batch
WHERE CODE IS NOT NULL
  AND PPV IS NOT NULL AND PPV > 0          -- prix public de vente valide
  AND DCI1 IS NOT NULL AND FORME IS NOT NULL
  AND UPPER(TRIM(PRINCEPS_GENERIQUE)) IN ('P', 'G')
"""

# Étape 2 : variables extraites des champs texte (dosage, présentation, composition).
DERIVED_SQL = """
SELECT
    *,
    TRY_CAST(NULLIF(REGEXP_EXTRACT(dosage_txt, '^([0-9]+([.][0-9]+)?)', 1), '') AS DOUBLE)  AS dosage_num,
    SIZE(SPLIT(dci, ' / '))                                                                 AS nb_composants,
    NULLIF(REGEXP_EXTRACT(presentation, '^[0-9]+[ ]+([A-Z]+)', 1), '')                      AS contenant,
    COALESCE(TRY_CAST(NULLIF(REGEXP_EXTRACT(presentation,
        '([0-9]+)[ ]+(COMPRIME|GELULE|CAPSULE|AMPOULE|SACHET|SERINGUE|SUPPOSITOIRE|OVULE|DOSE|STYLO|FLACON|CARTOUCHE|PATCH|COMPRESSE|PASTILLE|STICK|TUBE|POCHE|PLAQUETTE|UNITE)', 1), '') AS INT), 1)
                                                                                            AS pres_nb_unites,
    COALESCE(
        TRY_CAST(NULLIF(REGEXP_EXTRACT(presentation, '([0-9]+([.][0-9]+)?)[ ]*(ML|KG|L|G)([ ]|$)', 1), '') AS DOUBLE)
        * CASE REGEXP_EXTRACT(presentation, '([0-9]+([.][0-9]+)?)[ ]*(ML|KG|L|G)([ ]|$)', 3)
              WHEN 'L' THEN 1000.0 WHEN 'KG' THEN 1000.0 ELSE 1.0 END,
        0.0)                                                                                AS pres_contenu
FROM cleaned_base
"""


def clean_batch(df: DataFrame) -> DataFrame:
    """Nettoie un DataFrame brut (batch ou micro-lot de streaming) avec Spark SQL."""
    spark: SparkSession = df.sparkSession
    df.createOrReplaceTempView("raw_batch")
    spark.sql(CLEAN_SQL).createOrReplaceTempView("cleaned_base")
    out = spark.sql(DERIVED_SQL)
    return out.dropDuplicates(["code"])


def read_raw_csv(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.option("header", True).schema(RAW_SCHEMA).csv(path)
