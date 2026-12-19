"""Pipelines MLlib : encodage des variables + modèles de régression."""
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor

from .features import CAT_COLS, LABEL, MAX_BINS, NUM_COLS


def _indexers():
    return [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CAT_COLS]


def build_pipeline(kind: str, **params) -> Pipeline:
    """kind : 'linear' | 'rf' | 'gbt'."""
    idx = _indexers()
    if kind == "linear":
        ohe = OneHotEncoder(inputCols=[f"{c}_idx" for c in CAT_COLS],
                            outputCols=[f"{c}_ohe" for c in CAT_COLS], handleInvalid="keep")
        asm = VectorAssembler(inputCols=[f"{c}_ohe" for c in CAT_COLS] + NUM_COLS,
                              outputCol="features_raw", handleInvalid="keep")
        scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True)
        model = LinearRegression(featuresCol="features", labelCol=LABEL, regParam=params.get("regParam", 0.01),
                                 elasticNetParam=params.get("elasticNetParam", 0.0), maxIter=100)
        return Pipeline(stages=idx + [ohe, asm, scaler, model])

    # Arbres : les indices du StringIndexer portent des métadonnées => traités comme catégoriels.
    asm = VectorAssembler(inputCols=[f"{c}_idx" for c in CAT_COLS] + NUM_COLS,
                          outputCol="features", handleInvalid="keep")
    if kind == "rf":
        model = RandomForestRegressor(featuresCol="features", labelCol=LABEL, seed=42, maxBins=MAX_BINS,
                                      numTrees=params.get("numTrees", 80), maxDepth=params.get("maxDepth", 12),
                                      subsamplingRate=0.8)
    elif kind == "gbt":
        model = GBTRegressor(featuresCol="features", labelCol=LABEL, seed=42, maxBins=MAX_BINS,
                             maxIter=params.get("maxIter", 80), maxDepth=params.get("maxDepth", 6),
                             stepSize=params.get("stepSize", 0.1), subsamplingRate=0.8)
    else:
        raise ValueError(kind)
    return Pipeline(stages=idx + [asm, model])


def feature_names(pipeline_model, kind: str):
    """Noms des variables dans l'ordre du vecteur (pour l'importance des variables)."""
    if kind == "linear":
        return None
    return [f"{c}" for c in CAT_COLS] + NUM_COLS


def load_pipeline_model(path):
    """Charge un PipelineModel via la JVM, sans lancer de worker Python.

    PipelineModel.load() lit d'abord les métadonnées avec un RDD Python, ce qui exige un worker Python :
    sous Windows ce worker plante ("Python worker exited unexpectedly"). Ici, la lecture est faite côté Java.
    """
    from pyspark.ml import PipelineModel
    from pyspark.ml.util import JavaMLReader
    return JavaMLReader(PipelineModel).load(path)