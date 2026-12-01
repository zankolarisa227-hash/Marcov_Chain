import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import json

# ==================== СОВРЕМЕННЫЙ ДИЗАЙН ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    h1 {
        background: linear-gradient(90deg, #1e3a8a, #4f46e5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.1rem;
        margin-bottom: 0.2rem;
    }

    h2, h3 {
        color: #1e40af;
        font-weight: 600;
    }

    .stMetric {
        background: white;
        padding: 18px 14px;
        border-radius: 16px;
        border: 1px solid #e0e7ff;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.08);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .stMetric:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.12);
    }

    .stMetric label {
        color: #64748b !important;
        font-size: 0.82rem;
        font-weight: 500;
    }

    .stMetric [data-testid="stMetricValue"] {
        color: #1e293b;
        font-size: 1.75rem;
        font-weight: 700;
    }

    div[data-testid="stSidebar"] {
        background: white;
        border-right: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 46px;
        border-radius: 10px 10px 0 0;
        padding: 0 22px;
        font-weight: 500;
        color: #64748b;
        background: #f1f5f9;
    }

    .stTabs [aria-selected="true"] {
        background: white !important;
        color: #4f46e5 !important;
        border-bottom: 2px solid #4f46e5;
    }

    .dataframe {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
    }

    .stSlider > div {
        padding-top: 6px;
    }

    hr {
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== ПУТИ ====================
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
META = ROOT / "meta"

MODEL_PATH = MODELS / "dynamic_model.joblib"
P_PATH = MODELS / "P_matrix.npy"
META_JSON = MODELS / "meta.json"
P_CI_PATH = MODELS / "P_ci.json"

PSI_PATH = REPORTS / "monitoring" / "psi_report.json"
STABILITY = REPORTS / "research" / "stability"
SHAP_DIR = REPORTS / "shap"
EDA_DIR = REPORTS / "eda"
BUILD_MANIFEST = META / "build_manifest.json"

st.set_page_config(
    page_title="Markov Credit Risk",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Markov Credit Risk")
st.caption("Динамическая оценка вероятности дефолта · однородная и ковариатно-зависимая модели")

st.markdown("---")

# ==================== ЗАГРУЗКА ====================
@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    P_static = np.load(P_PATH) if P_PATH.exists() else None
    return model, P_static

@st.cache_data
def load_all():
    data = {}
    if META_JSON.exists():
        with open(META_JSON, encoding="utf-8") as f:
            data["meta"] = json.load(f)
    if P_CI_PATH.exists():
        with open(P_CI_PATH, encoding="utf-8") as f:
            data["P_ci"] = json.load(f)
    if BUILD_MANIFEST.exists():
        with open(BUILD_MANIFEST, encoding="utf-8") as f:
            data["manifest"] = json.load(f)
    if PSI_PATH.exists():
        with open(PSI_PATH, encoding="utf-8") as f:
            data["psi"] = json.load(f)
    if STABILITY.exists():
        data["stability"] = {}
        for name in [
            "monthly_oot_stability.csv",
            "psi_features.csv",
            "stability_summary.csv",
            "P_train.csv",
            "P_oot.csv",
        ]:
            p = STABILITY / name
            if p.exists():
                data["stability"][name.replace(".csv", "")] = pd.read_csv(p)
    if SHAP_DIR.exists():
        data["shap"] = {}
        for name in [
            "shap_importance_all.csv",
            "shap_importance_state_0.csv",
            "shap_importance_state_1.csv",
            "metrics_oot.json",
            "monitoring_report.json",
            "sensitivity_limits.csv",
        ]:
            p = SHAP_DIR / name
            if p.exists():
                if name.endswith(".csv"):
                    data["shap"][name.replace(".csv", "")] = pd.read_csv(p)
                else:
                    with open(p, encoding="utf-8") as f:
                        data["shap"][name.replace(".json", "")] = json.load(f)
    return data

model, P_static = load_models()
data = load_all()

# ==================== ВКЛАДКИ ====================
tab_model, tab_eda, tab_stab, tab_shap, tab_meta = st.tabs(
    ["Модель", "EDA", "Stability", "SHAP", "Meta"]
)

# ---------- МОДЕЛЬ ----------
with tab_model:
    st.sidebar.header("Параметры кредита")
    st.sidebar.markdown("---")

    current_state = st.sidebar.selectbox(
        "Текущее состояние",
        [0, 1],
        format_func=lambda x: "Current" if x == 0 else "Delinquent",
    )
    utilization = st.sidebar.slider("Utilization", 0.0, 1.0, 0.35)
    macro_stress = st.sidebar.slider("Macro stress", 0.0, 1.0, 0.25)
    util_mean = st.sidebar.slider("util_mean", 0.0, 1.0, 0.40)
    util_trend = st.sidebar.slider("util_trend", -0.2, 0.2, 0.0)
    ever_delinquent = st.sidebar.checkbox("Ever delinquent")
    high_util_ratio = st.sidebar.slider("high_util_ratio", 0.0, 1.0, 0.2)

    feature_dict = {
        "utilization": utilization,
        "macro_stress": macro_stress,
        "util_mean": util_mean,
        "util_trend": util_trend,
        "ever_delinquent": int(ever_delinquent),
        "high_util_ratio": high_util_ratio,
    }

    if model is not None and hasattr(model, "feature_cols"):
        x = np.array([feature_dict.get(c, 0.0) for c in model.feature_cols], dtype=float)
    else:
        x = np.array(list(feature_dict.values()), dtype=float)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dynamic P(x)")
        if model is not None:
            try:
                if hasattr(model, "transition_matrix_at"):
                    P_dyn = model.transition_matrix_at(x)
                else:
                    proba = model.predict_proba(np.array([current_state]), x.reshape(1, -1))
                    P_dyn = np.eye(3)
                    P_dyn[current_state] = proba[0]

                st.dataframe(
                    pd.DataFrame(
                        P_dyn,
                        index=["Current", "Delinquent", "Default"],
                        columns=["→ Current", "→ Delinquent", "→ Default"],
                    ).round(4),
                    use_container_width=True
                )
                st.metric("PD 1 мес. (dynamic)", f"{P_dyn[current_state, 2]:.2%}")
            except Exception as e:
                st.warning(str(e))

    with col2:
        st.subheader("Static P")
        if P_static is not None:
            st.dataframe(
                pd.DataFrame(
                    P_static,
                    index=["Current", "Delinquent", "Default"],
                    columns=["→ Current", "→ Delinquent", "→ Default"],
                ).round(4),
                use_container_width=True
            )
            st.metric("PD 1 мес. (static)", f"{P_static[current_state, 2]:.2%}")
        else:
            st.error("P_matrix.npy не загрузился")

    if "P_ci" in data:
        st.markdown("---")
        st.subheader("Bootstrap 95% CI для матрицы P")
        ci = data["P_ci"]
        point = np.array(ci["point"])
        lower = np.array(ci["lower"])
        upper = np.array(ci["upper"])

        rows = []
        states = ["Current", "Delinquent", "Default"]
        for i, s_from in enumerate(states):
            for j, s_to in enumerate(states):
                rows.append({
                    "From": s_from,
                    "To": s_to,
                    "Point": point[i, j],
                    "Lower": lower[i, j],
                    "Upper": upper[i, j],
                })
        st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True)

# Остальные вкладки оставь без изменений — стили применяются ко всему приложению   
# ---------- EDA ----------
with tab_eda:
    st.header("EDA")
    for img in ["02_state_mix_lines.png", "02_state_share.png", "03_corr_bars.png",
                "03_feature_corr_heatmap.png", "04_P_heatmap.png", "04_default_by_util.png"]:
        p = EDA_DIR / img
        if p.exists():
            st.image(str(p))
    for csv in ["01_overview.csv", "03_corr_default.csv", "04_transition_P.csv"]:
        p = EDA_DIR / csv
        if p.exists():
            st.subheader(csv)
            st.dataframe(pd.read_csv(p))

# ---------- STABILITY ----------
with tab_stab:
    st.header("Stability")

    # ===== PSI Report (красиво) =====
    if "psi" in data:
        st.subheader("PSI Report")
        psi = data["psi"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("PSI", f"{psi['psi']['value']:.4f}")
            st.caption(psi["psi"]["interpretation"])
        with col2:
            st.metric("KS", f"{psi['ks']['value']:.4f}")
        with col3:
            st.metric("Action", psi["action"])

        boot = psi["psi"]["bootstrap"]
        st.write("**Bootstrap 95% CI**")
        st.write(f"Point: {boot['point']:.4f} | Lower: {boot['lower']:.4f} | Upper: {boot['upper']:.4f}")

        drift = psi["matrix_drift"]
        st.write("**Matrix drift (JS)**")
        st.write(
            f"Max JS: {drift['max_js']:.6f} | "
            f"Worst state: {drift['worst_state']} | "
            f"Alert: {drift['alert']}"
        )

        st.write("**PSI по количеству бинов**")
        sens = psi["psi"]["sensitivity_bins"]
        st.dataframe(pd.DataFrame([sens]).T.rename(columns={0: "PSI"}))

    # ===== Остальная Stability =====
    if "stability" in data:
        st.subheader("Feature PSI")
        if "psi_features" in data["stability"]:
            st.dataframe(data["stability"]["psi_features"])

        st.subheader("Monthly OOT")
        if "monthly_oot_stability" in data["stability"]:
            st.dataframe(data["stability"]["monthly_oot_stability"])

        st.subheader("Summary")
        if "stability_summary" in data["stability"]:
            st.dataframe(data["stability"]["stability_summary"])

        col1, col2 = st.columns(2)
        with col1:
            if "P_train" in data["stability"]:
                st.subheader("P train")
                st.dataframe(data["stability"]["P_train"])
        with col2:
            if "P_oot" in data["stability"]:
                st.subheader("P OOT")
                st.dataframe(data["stability"]["P_oot"])
# ---------- SHAP ----------
with tab_shap:
    st.header("SHAP")
    if "shap" in data:
        if "shap_importance_all" in data["shap"]:
            st.subheader("Importance (all)")
            st.dataframe(data["shap"]["shap_importance_all"].head(20))
        if "shap_importance_state_0" in data["shap"]:
            st.subheader("Importance (state 0)")
            st.dataframe(data["shap"]["shap_importance_state_0"].head(15))
        if "shap_importance_state_1" in data["shap"]:
            st.subheader("Importance (state 1)")
            st.dataframe(data["shap"]["shap_importance_state_1"].head(15))
        if "metrics_oot" in data["shap"]:
            st.subheader("Metrics OOT")
            st.json(data["shap"]["metrics_oot"])
        if "monitoring_report" in data["shap"]:
            st.subheader("Monitoring Report")
            st.json(data["shap"]["monitoring_report"])
        if "sensitivity_limits" in data["shap"]:
            st.subheader("Sensitivity Limits")
            st.dataframe(data["shap"]["sensitivity_limits"])

    for img in ["shap_summary_state_0.png", "shap_summary_state_1.png"]:
        p = SHAP_DIR / img
        if p.exists():
            st.image(str(p))

# ---------- META ----------
with tab_meta:
    st.header("Meta")

    if "meta" in data:
        st.subheader("Model meta")
        meta = data["meta"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Split month", meta.get("split_month", "—"))
            st.metric("Embargo", meta.get("embargo_months", "—"))
        with col2:
            st.metric("Train rows", f"{meta.get('n_train_rows', 0):,}")
            st.metric("OOT rows", f"{meta.get('n_oot_rows', 0):,}")
        with col3:
            st.metric("Backend", meta.get("backend", "—"))
            st.metric("Default state", meta.get("default_state", "—"))

        st.subheader("Anti-leakage")
        al = meta.get("anti_leakage", {})
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Purged split", "Yes" if al.get("purged_split") else "No")
        with c2:
            st.metric("Train-only scaler", "Yes" if al.get("train_only_scaler") else "No")
        with c3:
            st.metric("Causal features", "Yes" if al.get("causal_features") else "No")

        st.subheader("Feature columns")
        feats = meta.get("feature_cols", [])
        # Выводим в 3 колонки
        cols = st.columns(3)
        for i, feat in enumerate(feats):
            with cols[i % 3]:
                st.write(f"• {feat}")
    if "manifest" in data:
        st.subheader("Build manifest")
        st.dataframe(pd.DataFrame(data["manifest"]))
