# Processus décisionnel Big Data : prix des médicaments au Maroc

Mini-projet 5ᵉ année IA & Data. Pipeline **Spark Structured Streaming → Spark SQL → Spark MLlib**, exposé dans une
application **Streamlit** dont le backend est Apache Spark.

- **Jeu de données** : Référentiel des médicaments (CNOPS), data.gov.ma
  https://data.gov.ma/data/fr/dataset/referentiel-des-medicaments (licence ODbL)
- **Problématique** : détecter les prix atypiques et estimer l'économie possible par substitution princeps → générique.

## Structure

```
data/raw/                 CSV brut (issu du fichier xlsx de data.gov.ma)
scripts/collect_data.py   collecte (téléchargement + conversion CSV)
scripts/stream_simulator.py  simulateur de flux (dépose des lots CSV)
scripts/run_streaming.py  lance simulateur + job Structured Streaming
src/preprocessing.py      nettoyage Spark SQL
src/features.py           variables du modèle
src/modeling.py           pipelines MLlib (Ridge, Random Forest, GBT)
src/train_model.py        entraînement, évaluation, score d'anomalie
src/analytics.py          agrégations Spark SQL, économies de substitution
src/streaming_job.py      job Structured Streaming (foreachBatch)
app/streamlit_app.py      application
notebooks/projet_medicaments_spark.ipynb   notebook commenté et exécutable
```

## Installation

Prérequis : **Python 3.10+** et **Java 17 ou 21** (Spark en a besoin ; vérifier avec `java -version`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement (dans cet ordre)

```bash
# 0) Données : le CSV est déjà fourni dans data/raw. Pour le re-télécharger depuis data.gov.ma :
python scripts/collect_data.py                    # ou : --xlsx chemin/vers/le_fichier.xlsx

# 1) Ingestion en temps réel (flux simulé) -> construit le data lake (Parquet)
python scripts/run_streaming.py --mode build --batches 12

# 2) Spark SQL : agrégations et économies de substitution
python -m src.analytics

# 3) Spark MLlib : entraînement, évaluation, anomalies (compter 10 à 20 minutes sur un portable)
python -m src.train_model            # ajouter --quick pour un essai rapide

# 4) Application
streamlit run app/streamlit_app.py
```

La page **« Flux temps réel »** de l'application lance une démo : des lots arrivent, Spark les nettoie et les
score avec le modèle (nécessite l'étape 3).

> Sous Windows, si Spark signale une erreur liée à `winutils`/`HADOOP_HOME`, utiliser WSL ou Google Colab.

## Notebook

`notebooks/projet_medicaments_spark.ipynb` déroule tout le pipeline avec des explications (réglages allégés).
Il s'exécute en local (Jupyter) ou sur Google Colab.

### Google Colab
1. Téléverser le dossier du projet (ou le zip) dans Colab et le décompresser.
2. `%cd projet_medicaments/notebooks` puis ouvrir le notebook. La première cellule installe `pyspark`.
3. Pour l'application Streamlit, utiliser un tunnel (`pip install pyngrok`) : en soutenance, préférer le lancement local.

### Databricks (bonus)
1. Importer le dossier dans un Repo/Workspace, puis importer le notebook.
2. Définir `PROJECT_ROOT` vers un dossier accessible en écriture (par exemple `/Workspace/Users/<vous>/projet_medicaments`
   ou un volume Unity Catalog) avant d'exécuter : `import os; os.environ["PROJECT_ROOT"] = "..."`.
3. La session Spark de Databricks est réutilisée automatiquement (`src/config.py`). Le code utilise `TRY_CAST`, compatible
   avec le mode ANSI des versions récentes.
4. L'application Streamlit n'est pas lancée dans Databricks : la démo de l'app se fait en local.

## Choix techniques en bref

| Étape | Choix | Raison |
|---|---|---|
| Streaming | Structured Streaming, `maxFilesPerTrigger=1`, `foreachBatch` | 1 fichier = 1 micro-lot ; flux simulé accepté |
| Prétraitement | Spark SQL (`TRY_CAST`, `REGEXP_EXTRACT`) | nettoyage lisible et portable |
| Cible | `log(PPV)` | prix très asymétrique ; erreurs relatives |
| Anti-fuite | `PH` et `PRIX_BR` exclus | quasi dérivés du PPV |
| Modèles | baseline, Ridge, Random Forest (CV 3 plis), GBT | comparaison honnête |
| Anomalies | prédictions out-of-fold (5 plis), score z | un médicament n'est pas jugé par un modèle qui l'a vu |

## Limites
Données de 2014 ; fichier de petite taille ; pas de volumes de vente ni de classe thérapeutique ; flux simulé.
Les résultats illustrent une méthode et ne constituent pas un avis officiel sur les prix.
