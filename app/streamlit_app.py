"""Application Streamlit : consultation des traitements exécutés par Spark.

Lancement :  streamlit run app/streamlit_app.py
Le backend est une SparkSession locale : chaque tableau/graphique provient d'une requête Spark SQL,
et la page "Prédire un prix" appelle le modèle MLlib sauvegardé.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DCI_STATS, LAKE_CLEAN, META_JSON, MODEL_DIR, MODES, OUT, get_spark, sp  # noqa: E402

st.set_page_config(page_title="Médicaments CNOPS - Aide à la décision", page_icon="💊", layout="wide")


@st.cache_resource(show_spinner="Démarrage de Spark…")
def spark():
    return get_spark("StreamlitApp", shuffle_partitions=4)


def have(*names) -> bool:
    return all((OUT / n).exists() for n in names)


SPARK_ERRORS = []   # erreurs Spark rencontrées (affichées dans la barre latérale)


def _note_error(e: Exception):
    msg = str(e).strip().splitlines()[0][:300] if str(e).strip() else type(e).__name__
    if msg not in SPARK_ERRORS:
        SPARK_ERRORS.append(msg)


@st.cache_data(show_spinner=False)
def read_out(name: str) -> pd.DataFrame:
    """Lit un résultat Parquet avec Spark ; si Spark échoue, lecture directe avec pandas."""
    try:
        return spark().read.parquet(sp(OUT / name)).toPandas()
    except Exception as e:  # noqa: BLE001
        _note_error(e)
        return pd.read_parquet(OUT / name)


@st.cache_data(show_spinner=False)
def clean_pd() -> pd.DataFrame:
    return pd.read_parquet(LAKE_CLEAN)


def lookup_names(dci: str) -> pd.DataFrame:
    try:
        return sql_clean("SELECT DISTINCT nom FROM clean WHERE type_med = 'PRINCEPS' AND dci = :d ORDER BY nom", (("d", dci),))
    except Exception as e:  # noqa: BLE001
        _note_error(e)
        c = clean_pd()
        return c[(c.type_med == "PRINCEPS") & (c.dci == dci)][["nom"]].drop_duplicates().sort_values("nom")


EQUIV_SQL = """
    SELECT g.nom AS generique, g.ppv AS prix_generique, p.ppv AS prix_princeps,
           ROUND(p.ppv - g.ppv, 2) AS economie_dh, ROUND(100 * (p.ppv - g.ppv) / p.ppv, 1) AS economie_pct,
           g.presentation
    FROM clean p JOIN clean g
      ON p.dci = g.dci AND p.dosage_txt <=> g.dosage_txt AND p.forme = g.forme AND p.presentation = g.presentation
    WHERE p.type_med = 'PRINCEPS' AND g.type_med = 'GENERIQUE' AND p.nom = :n
    ORDER BY g.ppv"""


def lookup_equiv(nom: str) -> pd.DataFrame:
    try:
        return sql_clean(EQUIV_SQL, (("n", nom),))
    except Exception as e:  # noqa: BLE001
        _note_error(e)
        c = clean_pd()
        m = c[(c.type_med == "PRINCEPS") & (c.nom == nom)].merge(
            c[c.type_med == "GENERIQUE"], on=["dci", "forme", "presentation"], suffixes=("_p", "_g"))
        m = m[m.dosage_txt_p.fillna("") == m.dosage_txt_g.fillna("")]
        return pd.DataFrame({"generique": m.nom_g, "prix_generique": m.ppv_g, "prix_princeps": m.ppv_p,
                             "economie_dh": (m.ppv_p - m.ppv_g).round(2),
                             "economie_pct": (100 * (m.ppv_p - m.ppv_g) / m.ppv_p).round(1),
                             "presentation": m.presentation}).sort_values("prix_generique")


def lookup_choices() -> pd.DataFrame:
    try:
        return sql_clean("SELECT dci, forme, unite, contenant FROM clean")
    except Exception as e:  # noqa: BLE001
        _note_error(e)
        return clean_pd()[["dci", "forme", "unite", "contenant"]]


@st.cache_data(show_spinner=False)
def sql_clean(query: str, params: tuple = ()) -> pd.DataFrame:
    s = spark()
    s.read.parquet(sp(LAKE_CLEAN)).createOrReplaceTempView("clean")
    return s.sql(query, args=dict(params)).toPandas()


def need(msg_cmd: str):
    st.warning(f"Résultats introuvables. Lance d'abord : `{msg_cmd}`")
    st.stop()


# ----------------------------------------------------------------------------------------------
st.sidebar.title("💊 Médicaments CNOPS")
st.sidebar.caption("Pipeline Spark : Streaming → Spark SQL → MLlib")
page = st.sidebar.radio("Navigation", [
    "1. Tableau de bord", "2. Substitution et économies", "3. Modèle de prix (MLlib)",
    "4. Anomalies de prix", "5. Prédire un prix", "6. Flux temps réel"])
st.sidebar.markdown("---")
if SPARK_ERRORS:
    st.sidebar.warning("Spark a échoué : lecture directe des fichiers Parquet utilisée. Lance `python -m src.diagnose`.")
    st.sidebar.code(SPARK_ERRORS[0][:250])
st.sidebar.caption("Source : data.gov.ma, Référentiel des médicaments (CNOPS), licence ODbL.")

if not LAKE_CLEAN.exists():
    need("python scripts/run_streaming.py")

# ---------------------------------------------------------------- 1. Tableau de bord
if page.startswith("1"):
    st.title("Tableau de bord du référentiel")
    if not have("kpis.json"):
        need("python -m src.analytics")
    k = json.loads((OUT / "kpis.json").read_text(encoding="utf-8"))
    c = st.columns(5)
    c[0].metric("Médicaments valides", f"{k['n']:,}".replace(",", " "), f"{k['n_rejetes']} rejetés (PPV = 0)", delta_color="off")
    c[1].metric("Molécules (DCI)", k["n_dci"])
    c[2].metric("Part de génériques", f"{k['pct_generiques']} %")
    c[3].metric("Médicaments remboursés (70 %)", f"{k['pct_rembourses']} %")
    c[4].metric("Prix médian (PPV)", f"{k['ppv_median']} DH")

    st.subheader("Princeps vs génériques")
    t = read_out("agg_type.parquet")
    st.dataframe(t, width="stretch", hide_index=True)
    bands = read_out("price_bands.parquet")
    st.plotly_chart(px.bar(bands, x="tranche", y="nb", color="type_med", barmode="group",
                           title="Répartition par tranche de prix public (PPV)"), width="stretch")
    st.subheader("Formes galéniques les plus fréquentes")
    f = read_out("agg_forme.parquet").head(15)
    st.plotly_chart(px.bar(f, x="nb", y="forme", orientation="h", color="ppv_median",
                           title="Nombre de produits (couleur : prix médian en DH)").update_yaxes(autorange="reversed"),
                    width="stretch")

# ---------------------------------------------------------------- 2. Substitution
elif page.startswith("2"):
    st.title("Substitution princeps → générique")
    st.caption("Un groupe équivalent = même molécule, même dosage, même forme, même conditionnement. "
               "Économie = prix du princeps − prix médian des génériques du groupe (par boîte). "
               "Le fichier ne contient pas les volumes vendus : ce sont des économies unitaires, pas un budget total.")
    if not have("savings_detail.parquet"):
        need("python -m src.analytics")
    kp = json.loads((OUT / "kpis.json").read_text(encoding="utf-8"))["savings"]
    c = st.columns(3)
    c[0].metric("Groupes équivalents princeps/générique", kp["n_groupes"])
    c[1].metric("Économie moyenne par boîte", f"{kp['econ_moy_pct']} %")
    c[2].metric("Groupes où le générique est moins cher", kp["n_groupes_econ"])

    by = read_out("savings_by_dci.parquet")
    st.plotly_chart(px.bar(by.head(15), x="economie_totale_dh", y="dci", orientation="h",
                           title="Top 15 molécules : économie cumulée (DH par jeu de boîtes équivalentes)")
                    .update_yaxes(autorange="reversed"), width="stretch")

    st.subheader("Simulateur")
    det = read_out("savings_detail.parquet")
    dci = st.selectbox("Molécule", sorted(det["dci"].unique()))
    d = det[det["dci"] == dci].sort_values("economie_dh", ascending=False)
    st.dataframe(d[["dosage_txt", "forme", "presentation", "n_princeps", "n_generiques", "ppv_princeps",
                    "ppv_generique_min", "ppv_generique_med", "economie_dh", "economie_pct"]],
                 width="stretch", hide_index=True)
    names = lookup_names(dci)
    if len(names):
        nom = st.selectbox("Princeps à substituer", names["nom"])
        eq = lookup_equiv(nom)
        if eq.empty:
            st.info("Aucun générique de même dosage, forme et conditionnement pour ce princeps.")
        else:
            st.success(f"{len(eq)} génériques équivalents. Économie maximale : {eq['economie_dh'].max()} DH par boîte.")
            st.dataframe(eq, width="stretch", hide_index=True)

# ---------------------------------------------------------------- 3. Modèle
elif page.startswith("3"):
    st.title("Modèle de prédiction du prix (Spark MLlib)")
    if not have("metrics.json"):
        need("python -m src.train_model")
    m = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    st.caption(f"Cible : log(PPV). Entraînement sur {m['n_train']} médicaments, test sur {m['n_test']}. "
               "PH et PRIX_BR sont exclus du modèle (fuite de données).")
    tab = pd.DataFrame(m["models"])[["modele", "rmse", "mae", "r2", "mdape", "fit_seconds"]]
    tab = tab.rename(columns={"modele": "Modèle", "rmse": "RMSE (log)", "mae": "MAE (log)", "r2": "R²",
                              "mdape": "Erreur relative médiane", "fit_seconds": "Temps (s)"})
    st.dataframe(tab.style.format({"RMSE (log)": "{:.3f}", "MAE (log)": "{:.3f}", "R²": "{:.3f}",
                                   "Erreur relative médiane": "{:.1%}"}), width="stretch", hide_index=True)
    st.success(f"Meilleur modèle : **{m['best']}** (R² validation croisée 5 plis : {m['oof']['r2']:.3f}).")
    c1, c2 = st.columns(2)
    if have("feature_importance.parquet"):
        fi = read_out("feature_importance.parquet")
        c1.plotly_chart(px.bar(fi, x="importance", y="variable", orientation="h",
                               title="Importance des variables").update_yaxes(autorange="reversed"), width="stretch")
    tp = read_out("test_predictions.parquet").sample(min(600, 1132), random_state=1)
    fig = px.scatter(tp, x="ppv", y="ppv_predit", color="type_med", hover_name="nom", log_x=True, log_y=True,
                     title="Prix prédit vs prix réel (jeu de test, échelle log)")
    lo, hi = tp["ppv"].min(), tp["ppv"].max()
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash"))
    c2.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 4. Anomalies
elif page.startswith("4"):
    st.title("Détection d'anomalies de prix")
    if not have("anomalies.parquet"):
        need("python -m src.train_model")
    a = read_out("anomalies.parquet")
    st.caption("Score z = (log prix réel − log prix prédit) / écart-type des résidus (prédictions out-of-fold, "
               "donc le modèle n'a pas vu le médicament qu'il juge). z > 0 : plus cher que prévu. z < 0 : moins cher.")
    c = st.columns(4)
    seuil = c[0].slider("Seuil |z|", 1.0, 4.0, 2.5, 0.1)
    typ = c[1].selectbox("Type", ["Tous", "PRINCEPS", "GENERIQUE"])
    sens = c[2].selectbox("Sens", ["Les deux", "Plus cher que prévu", "Moins cher que prévu"])
    q = c[3].text_input("Molécule contient")
    f = a[a["z_score"].abs() > seuil]
    if typ != "Tous":
        f = f[f["type_med"] == typ]
    if sens.startswith("Plus"):
        f = f[f["z_score"] > 0]
    elif sens.startswith("Moins"):
        f = f[f["z_score"] < 0]
    if q:
        f = f[f["dci"].str.contains(q.upper(), na=False)]
    st.metric("Médicaments signalés", len(f), f"{len(f) / len(a):.1%} du référentiel", delta_color="off")
    st.dataframe(f.sort_values("z_score", key=abs, ascending=False)
                 [["nom", "dci", "forme", "type_med", "ppv", "ppv_predit", "ratio_prix", "z_score"]].head(200),
                 width="stretch", hide_index=True)
    a["signalé"] = a["z_score"].abs() > seuil
    st.plotly_chart(px.scatter(a, x="ppv_predit", y="ppv", color="signalé", hover_name="nom", log_x=True, log_y=True,
                               title="Prix réel vs prix attendu"), width="stretch")

# ---------------------------------------------------------------- 5. Prédiction
elif page.startswith("5"):
    st.title("Prédire le prix d'un médicament")
    if not (MODEL_DIR.exists() and META_JSON.exists()):
        need("python -m src.train_model")
    from src.modeling import load_pipeline_model
    from src.features import add_features, load_meta

    @st.cache_resource
    def load_assets():
        s = spark()
        return load_pipeline_model(sp(MODEL_DIR)), load_meta(META_JSON), s.read.parquet(sp(DCI_STATS)).cache()
    try:
        model, meta, dstats = load_assets()
    except Exception as e:  # noqa: BLE001
        st.error("Impossible de charger le modèle avec Spark. Lance `python -m src.diagnose` et regarde l'étape en échec.")
        st.code(str(e)[:1500])
        st.stop()
    clean = lookup_choices()
    c = st.columns(3)
    dci = c[0].selectbox("Molécule (DCI)", sorted(clean["dci"].unique()))
    forme = c[1].selectbox("Forme", sorted(clean["forme"].unique()))
    typ = c[2].selectbox("Type", ["GENERIQUE", "PRINCEPS"])
    c = st.columns(4)
    dosage = c[0].number_input("Dosage (valeur)", 0.0, 1e6, 500.0)
    unite = c[1].selectbox("Unité", sorted(clean["unite"].dropna().unique()), index=0)
    ncomp = c[2].number_input("Nb de composants", 1, 6, 1)
    contenant = c[3].selectbox("Contenant", sorted(clean["contenant"].dropna().unique()))
    c = st.columns(3)
    nunit = c[0].number_input("Unités par boîte", 1, 500, 30)
    contenu = c[1].number_input("Contenu (ml ou g, 0 si sans objet)", 0.0, 5000.0, 0.0)
    taux = c[2].selectbox("Taux de remboursement", [70, 0])
    if st.button("Estimer le prix", type="primary"):
        # Ligne construite par SQL paramétré (100 % JVM) : createDataFrame() sur données locales
        # demande un worker Python, qui plante sous Windows.
        sql = """SELECT CAST(:dci AS STRING) AS dci, CAST(:forme AS STRING) AS forme, CAST(:unite AS STRING) AS unite,
                 CAST(:contenant AS STRING) AS contenant, CAST(:typ AS STRING) AS type_med,
                 CAST(:dosage AS DOUBLE) AS dosage_num, CAST(:ncomp AS DOUBLE) AS nb_composants,
                 CAST(:nunit AS DOUBLE) AS pres_nb_unites, CAST(:contenu AS DOUBLE) AS pres_contenu,
                 CAST(:taux AS DOUBLE) AS taux_remb, CAST(1.0 AS DOUBLE) AS ppv"""
        args = dict(dci=dci, forme=forme, unite=unite, contenant=contenant, typ=typ, dosage=float(dosage),
                    ncomp=float(ncomp), nunit=float(nunit), contenu=float(contenu), taux=float(taux))
        try:
            df = spark().sql(sql, args=args)
            pred = model.transform(add_features(df, meta, dstats)).first()["prediction"]
        except Exception as e:  # noqa: BLE001
            st.error("Le calcul Spark a échoué.")
            st.code(str(e)[:1500])
            st.stop()
        import math
        s = meta["sigma"]
        st.metric("Prix public estimé (PPV)", f"{math.exp(pred):.1f} DH",
                  f"fourchette ≈ {math.exp(pred - s):.0f} à {math.exp(pred + s):.0f} DH (±1 écart-type)", delta_color="off")
        st.caption("Estimation statistique à partir du référentiel 2014 : ce n'est pas un prix officiel.")

# ---------------------------------------------------------------- 6. Temps réel
else:
    st.title("Flux temps réel (Spark Structured Streaming)")
    st.caption("La démo dépose des lots de médicaments dans un dossier ; Spark les nettoie, les enregistre et "
               "les score avec le modèle (si entraîné). Un second processus Spark est lancé en arrière-plan.")
    cfg = MODES["demo"]
    proc = st.session_state.get("proc")
    running = proc is not None and proc.poll() is None
    c = st.columns(3)
    nb = c[0].slider("Nombre de lots", 4, 20, 10)
    delay = c[1].slider("Délai entre lots (s)", 1, 10, 3)
    if c[2].button("▶ Lancer la démo", disabled=running, type="primary"):
        OUT.mkdir(parents=True, exist_ok=True)
        logf = open(OUT / "demo_process.log", "w", encoding="utf-8")
        st.session_state["proc"] = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "run_streaming.py"), "--mode", "demo",
             "--batches", str(nb), "--delay", str(delay)], cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
        time.sleep(1)
        st.rerun()
    log = pd.read_json(cfg["log"], lines=True) if cfg["log"].exists() else pd.DataFrame()
    if running:
        st.info("Démo en cours…")
    elif proc is not None and proc.returncode not in (0, None):
        st.error("Le processus de démo s'est arrêté avec une erreur. Fin de son journal :")
        try:
            st.code("\n".join((OUT / "demo_process.log").read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
        except OSError:
            pass
    if not log.empty:
        c = st.columns(3)
        c[0].metric("Lots traités", len(log))
        c[1].metric("Médicaments ingérés", int(log["total_ok"].max()))
        if log["n_anomalies"].notna().any():
            c[2].metric("Anomalies détectées", int(log["n_anomalies"].fillna(0).sum()))
        st.plotly_chart(px.line(log, x="batch_id", y="total_ok", markers=True,
                                title="Médicaments cumulés dans le data lake"), width="stretch")
        st.dataframe(log.drop(columns=["ts"]), width="stretch", hide_index=True)
        if cfg["scored"] is not None and cfg["scored"].exists():
            sc = spark().read.parquet(sp(cfg["scored"])).where("anomalie").orderBy("batch_id").toPandas()
            st.subheader("Anomalies repérées pendant le flux")
            st.dataframe(sc, width="stretch", hide_index=True)
    else:
        st.write("Aucun lot pour l'instant. Clique sur « Lancer la démo ».")
    if running:
        time.sleep(2)
        st.rerun()