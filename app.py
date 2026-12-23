"""Aplicación educativa de estimación de notas IMDb para películas Mflix."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from expert_system import evaluate_movie

MODEL_PATH = Path(__file__).resolve().with_name("modelo.joblib")
FEATURE_LABELS = {
    "year": "Año",
    "runtime": "Duración (minutos)",
    "imdb_votes": "Votos IMDb",
    "awards_wins": "Premios ganados",
    "awards_nominations": "Nominaciones",
}
AMARILLO = "#f5c518"
COLOR_MODELO = {"Árbol de Decisión": "#8ab4f8", "Random Forest": AMARILLO, "Red neuronal": "#c58af9"}

st.set_page_config(page_title="Predicción IMDb Mflix", page_icon="🎬", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, .stApp, button, input, textarea, [class*="css"] {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 85% -10%, #2b2410 0%, transparent 60%), #0e0f12; color: #e9eaee; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
h1, h2, h3, h4, p, label, span, li {{ color: #e9eaee; }}
[data-testid="stCaptionContainer"] {{ opacity: 1; }}
[data-testid="stCaptionContainer"] p {{ color: #a9afba !important; }}
.hero {{ display: flex; align-items: center; gap: 22px; margin-bottom: 18px; }}
.logo {{ background: {AMARILLO}; color: #000; font-weight: 900; font-size: 1.6rem; letter-spacing: -.04em;
        padding: 12px 14px; border-radius: 12px; line-height: 1; }}
.hero h1 {{ font-size: 2.3rem; font-weight: 900; letter-spacing: -.03em; margin: 0; padding: 0; }}
.hero p {{ color: #9aa0ab; margin: 4px 0 0; font-size: 1rem; }}
.strip {{ height: 14px; margin: 4px 0 24px; border-radius: 3px;
         background: repeating-linear-gradient(90deg, #22252c 0 22px, transparent 22px 30px), #16181d;
         border-top: 3px solid #16181d; border-bottom: 3px solid #16181d; }}
.panel {{ background: #16181d; border: 1px solid #262a33; border-radius: 18px; padding: 22px 24px; }}
.panel h3 {{ font-size: 1.05rem; margin: 0 0 14px; font-weight: 700; }}
.score {{ display: flex; align-items: center; gap: 18px; }}
.star {{ font-size: 3.6rem; line-height: 1; color: {AMARILLO}; }}
.score .n {{ font-size: 4rem; font-weight: 900; letter-spacing: -.04em; line-height: 1; }}
.score .n small {{ font-size: 1.4rem; color: #9aa0ab; font-weight: 600; }}
.verdict {{ display: inline-block; margin-top: 10px; padding: 5px 12px; border-radius: 999px; font-weight: 700; font-size: .85rem; }}
.mrow {{ display: grid; grid-template-columns: 150px 1fr 56px; align-items: center; gap: 12px; margin: 10px 0; font-size: .92rem; }}
.mrow .tr {{ height: 10px; background: #262a33; border-radius: 99px; overflow: hidden; }}
.mrow .tr i {{ display: block; height: 100%; border-radius: 99px; }}
.mrow b {{ text-align: right; }}
.kpis {{ margin-bottom: 12px; display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; }}
.kpi {{ background: #16181d; border: 1px solid #262a33; border-radius: 14px; padding: 14px 16px; }}
.kpi .v {{ font-size: 1.6rem; font-weight: 800; color: {AMARILLO}; }}
.kpi .l {{ color: #9aa0ab; font-size: .82rem; }}
.rule {{ background: #1d2027; border-left: 3px solid {AMARILLO}; border-radius: 8px; padding: 9px 12px; margin: 7px 0;
        font-size: .9rem; color: #d7d9de; }}
.rule code {{ background: transparent; color: {AMARILLO}; font-weight: 700; padding: 0 4px 0 0; }}
[data-testid="stSidebar"] {{ background: #16181d; border-right: 1px solid #262a33; }}
[data-testid="stSidebar"] [role="group"], [data-testid="stSidebar"] input {{ background: #0e0f12 !important; color: #e9eaee !important; -webkit-text-fill-color: #e9eaee; }}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {{ background: #0e0f12; border-color: #2c313b; }}
[data-testid="stSidebar"] button {{ color: #e9eaee; }}
[data-testid="stExpander"] {{ background: #16181d; border: 1px solid #262a33; border-radius: 14px; }}
@media (max-width: 800px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} .mrow {{ grid-template-columns: 110px 1fr 48px; }} }}
</style>
""", unsafe_allow_html=True)


def miles(numero: float) -> str:
    """Formatea un entero con puntos de millar: 20563 → 20.563."""
    return f"{numero:,.0f}".replace(",", ".")


@st.cache_resource(show_spinner="Cargando modelos…")
def load_artifact(model_path: Path) -> dict[str, Any]:
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or artifact.get("artifact_version") not in (2, 3):
        raise ValueError(
            "El artefacto no corresponde al modelo Mflix. Vuelve a generarlo con `python train.py`."
        )
    required_keys = {"decision_tree", "random_forest", "metadata"}
    if artifact["artifact_version"] == 3:
        required_keys.add("neural_network")
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        raise KeyError(f"Faltan claves requeridas en el modelo: {sorted(missing_keys)}")
    # La app predice una sola película cada vez: repartir 160 árboles entre hilos
    # cuesta más que recorrerlos seguidos.
    artifact["random_forest"].named_steps["regressor"].set_params(n_jobs=1)
    return artifact


def bounded_default(metadata: dict[str, Any], feature: str) -> int:
    limits = metadata["feature_ranges"][feature]
    default = metadata["feature_defaults"][feature]
    return max(int(limits["min"]), min(int(round(default)), int(limits["max"])))


def make_feature_input(metadata: dict[str, Any], feature: str, label: str) -> int:
    limits = metadata["feature_ranges"][feature]
    minimum = int(limits["min"])
    maximum = int(limits["max"])
    if minimum == maximum:
        return minimum
    return int(
        st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=bounded_default(metadata, feature),
            step=1,
        )
    )


def color_nota(nota: float) -> tuple[str, str]:
    if nota >= 7.0:
        return "#1f3d2b", "#6fdc8c"
    if nota >= 5.5:
        return "#3a3214", AMARILLO
    return "#3d1f1f", "#ff8a80"


if not MODEL_PATH.is_file():
    st.error(
        "No se encontró `modelo.joblib`. Entrénalo con "
        "`python train.py --dataset-zip \"C:\\ruta\\archive (1).zip\"`."
    )
    st.stop()

try:
    artifact = load_artifact(MODEL_PATH)
except Exception as error:  # un joblib de otra versión de scikit-learn puede fallar de muchas formas
    st.error(f"No se pudo cargar el modelo: {error}")
    st.info("Comprueba que tienes las versiones de `requirements.txt` o vuelve a entrenar con `python train.py`.")
    st.stop()

metadata = artifact["metadata"]
metrics = metadata["metrics"]
tiene_red = "neural_network" in artifact

st.markdown(f"""
<div class="hero"><div class="logo">🎬</div>
<div><h1>¿Qué nota tendrá en IMDb?</h1>
<p>{"Tres" if tiene_red else "Dos"} modelos de machine learning, creados con {miles(metadata["row_count"])} películas de Mflix,
estiman la nota a partir de sus datos.</p></div></div>
<div class="strip"></div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ datos de la película
with st.sidebar:
    st.markdown("### 🎞️ Datos de la película")
    genre = st.selectbox(
        "Género principal",
        options=metadata["genres"],
        index=metadata["genres"].index(metadata["default_genre"]),
    )
    year = make_feature_input(metadata, "year", FEATURE_LABELS["year"])
    runtime = make_feature_input(metadata, "runtime", FEATURE_LABELS["runtime"])
    imdb_votes = make_feature_input(metadata, "imdb_votes", FEATURE_LABELS["imdb_votes"])
    award_wins = make_feature_input(metadata, "awards_wins", FEATURE_LABELS["awards_wins"])
    award_nominations = make_feature_input(metadata, "awards_nominations", FEATURE_LABELS["awards_nominations"])
    st.caption("La estimación se actualiza al cambiar cualquier dato.")

feature_input = {
    "year": year,
    "runtime": runtime,
    "imdb_votes": imdb_votes,
    "awards_wins": award_wins,
    "awards_nominations": award_nominations,
    "genre": genre,
}
tree_model = artifact["decision_tree"]
forest_model = artifact["random_forest"]
predictions: dict[str, float] = {
    "Árbol de Decisión": float(tree_model.predict([feature_input])[0]),
    "Random Forest": float(forest_model.predict([feature_input])[0]),
}
if tiene_red:
    predictions["Red neuronal"] = float(np.clip(artifact["neural_network"].predict([feature_input])[0], 0, 10))

chosen_prediction = predictions["Random Forest"]
expert_result = evaluate_movie(
    predicted_rating=chosen_prediction,
    award_wins=award_wins,
    award_nominations=award_nominations,
)

# ------------------------------------------------------------------ resultado
izq, der = st.columns([1.1, 1], gap="medium")
with izq:
    fondo, texto = color_nota(chosen_prediction)
    st.markdown(f"""
    <div class="panel"><h3>Nota estimada · Random Forest</h3>
      <div class="score"><span class="star">★</span><span class="n">{chosen_prediction:.1f}<small> / 10</small></span></div>
      <span class="verdict" style="background:{fondo};color:{texto}">{html.escape(expert_result['recommendation'])}</span>
      <p style="color:#9aa0ab;font-size:.9rem;margin:14px 0 0">{html.escape(genre)} · {year} · {runtime} min ·
      {miles(imdb_votes)} votos · {award_wins} premios · {award_nominations} nominaciones</p>
    </div>""", unsafe_allow_html=True)
with der:
    filas = "".join(
        f'<div class="mrow"><span>{m}</span><span class="tr"><i style="width:{p * 10:.1f}%;background:{COLOR_MODELO[m]}"></i></span><b>{p:.2f}</b></div>'
        for m, p in predictions.items())
    st.markdown(f'<div class="panel"><h3>Lo que dice cada modelo</h3>{filas}'
                '<p style="color:#9aa0ab;font-size:.85rem;margin:12px 0 0">Si los modelos coinciden, la estimación es más fiable.</p></div>',
                unsafe_allow_html=True)

st.write("")
c1, c2 = st.columns([1.1, 1], gap="medium")
with c1:
    vectorizer = forest_model.named_steps["vectorizer"]
    forest = forest_model.named_steps["regressor"]
    encoded_input = vectorizer.transform([feature_input])
    tree_estimates = np.asarray([e.predict(encoded_input)[0] for e in forest.estimators_], dtype=np.float64)
    with st.container(border=True):
        st.markdown("#### 🌲 Cómo vota el bosque")
        st.caption(f"Cada barra cuenta cuántos de los {len(tree_estimates)} árboles dan esa nota. "
                   f"El bosque hace la media: {tree_estimates.mean():.2f}. "
                   f"Van de {tree_estimates.min():.1f} a {tree_estimates.max():.1f}.")
        df_arboles = pd.DataFrame({"nota": tree_estimates})
        hist = (alt.Chart(df_arboles).mark_bar(color=AMARILLO, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(x=alt.X("nota:Q", bin=alt.Bin(maxbins=14), title="Nota del árbol"),
                        y=alt.Y("count():Q", title="Árboles"))
                .properties(height=220)
                .configure(background="transparent")
                .configure_axis(labelColor="#9aa0ab", titleColor="#9aa0ab", gridColor="#262a33", domainColor="#262a33")
                .configure_view(strokeWidth=0))
        st.altair_chart(hist, width="stretch")
with c2:
    reglas = "".join(f'<div class="rule"><code>{html.escape(r.split(":")[0])}</code>{html.escape(r.split(":", 1)[1])}</div>'
                     for r in expert_result["fired_rules"])
    st.markdown(f"""<div class="panel"><h3>🧠 Sistema experto (reglas IF/THEN)</h3>
      <p style="margin:0 0 8px"><b>{html.escape(expert_result['recommendation'])}.</b> {html.escape(expert_result['conclusion'])}</p>
      {reglas}
      <p style="color:#9aa0ab;font-size:.8rem;margin:10px 0 0">Interpreta la nota y los premios; no cambia la estimación.</p>
    </div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ rendimiento
st.markdown("#### Cómo de bien funciona")
kpis = [
    (f"{metrics['random_forest_mae']:.2f}", "MAE Random Forest (puntos)"),
    (f"{metrics['decision_tree_mae']:.2f}", "MAE Árbol de Decisión"),
    (f"{metrics['neural_network_mae']:.2f}" if tiene_red else "–", "MAE Red neuronal"),
    (f"{metrics['random_forest_oob_r2']:.3f}", "R² OOB del bosque"),
]
st.markdown('<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in kpis) + "</div>",
            unsafe_allow_html=True)
referencia = metrics.get("baseline_mae")
st.caption(f"Medido con {miles(metrics['test_rows'])} películas que los modelos no vieron al entrenar. "
           "MAE = error medio en puntos de nota (más bajo es mejor)."
           + (f" Responder siempre la nota media daría un MAE de {referencia:.2f}." if referencia is not None else ""))

if tiene_red:
    with st.expander("Prueba de robustez: películas con pocos votos"):
        low = metrics["neural_network_low_votes_mae"]
        st.markdown(
            f"Las películas con **≤ {miles(metrics['low_votes_threshold'])} votos** (cuartil inferior del entrenamiento) "
            f"son el caso difícil. En las **{metrics['low_votes_test_rows']}** de prueba, la red neuronal tiene un MAE de "
            f"**{'sin casos' if low is None else f'{low:.2f}'}**, frente a **{metrics['neural_network_mae']:.2f}** en general.")

with st.expander("📘 Qué hace el proyecto"):
    st.markdown(
        """
        - **Objetivo:** estimar la nota IMDb (escala 0–10), no clasificar géneros.
        - **Entradas:** año, duración, votos IMDb, premios, nominaciones y género principal.
        - **Árbol de Decisión:** una secuencia de divisiones; limita la profundidad para reducir sobreajuste.
        - **Random Forest:** árboles entrenados con bootstrap y subconjuntos de variables; promedia sus estimaciones.
        - **Red neuronal MLP:** capas densas con ReLU y Adam; estandariza las entradas y usa parada temprana.
        - **OOB:** R² calculado con observaciones fuera de bolsa, como comprobación interna del bosque.
        - **Sistema experto:** reglas IF/THEN legibles que interpretan la nota y las señales de premios.

        El sistema experto es una demostración de clase, no una valoración oficial de películas.
        """
    )

with st.expander("📊 Métricas completas y procedencia"):
    st.json(
        {
            "dataset": metadata["dataset_file"],
            "películas utilizadas": metadata["row_count"],
            "filas incompletas omitidas": metadata["skipped_missing"],
            "series omitidas": metadata["skipped_non_movies"],
            "MAE de referencia (nota media)": metrics.get("baseline_mae"),
            "MAE Árbol": metrics["decision_tree_mae"],
            "R² Árbol": metrics["decision_tree_r2"],
            "MAE Random Forest": metrics["random_forest_mae"],
            "R² Random Forest": metrics["random_forest_r2"],
            "R² OOB Random Forest": metrics["random_forest_oob_r2"],
            "MAE Red neuronal": metrics.get("neural_network_mae"),
            "R² Red neuronal": metrics.get("neural_network_r2"),
            "Umbral de pocos votos": metrics.get("low_votes_threshold"),
            "MAE red en películas con pocos votos": metrics.get("neural_network_low_votes_mae"),
            "Películas con pocos votos en prueba": metrics.get("low_votes_test_rows"),
        }
    )
