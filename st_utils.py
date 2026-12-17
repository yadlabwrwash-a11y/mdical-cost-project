# st_utils.py
# Shared helpers for the streamlit pages: theme, data loading, cached models, export buttons.

import inspect
import io
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import ml

PALETTE = ["#2DD4BF", "#38BDF8", "#F87171", "#A7F3D0", "#FBBF24", "#818CF8", "#34D399", "#FB923C"]
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = PALETTE
px.defaults.color_continuous_scale = "Teal"

DEFAULT_CLEAN = dict(drop_duplicates=True, impute=True, outlier_method="none",
                     outlier_cols=("bmi",), iqr_k=1.5, z_thresh=3.0)
DEFAULT_PREP = dict(scaler="standard", test_size=0.2, seed=ml.RANDOM_STATE)
EXPORT_DIR = Path(__file__).parent / "powerbi_exports"

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0B3A3F 0%, #07161B 100%);}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #0F766E 0%, #0369A1 100%);
    border-radius: 14px; padding: 14px 18px; box-shadow: 0 4px 14px rgba(0,0,0,.35);
}
[data-testid="stMetricLabel"] p {color: #CCFBF1; font-size: 0.85rem;}
[data-testid="stMetricValue"] {color: #FFFFFF;}
.banner {
    background: linear-gradient(90deg, #0F766E 0%, #0891B2 55%, #38BDF8 100%);
    border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;
    box-shadow: 0 6px 18px rgba(20,184,166,.28);
}
.banner h1 {margin: 0; padding: 0; color: #fff; font-size: 2rem;}
.banner p {margin: 6px 0 0 0; color: #E0F7FA; font-size: 1rem;}
div[data-baseweb="tab-list"] {gap: 6px;}
button[data-baseweb="tab"] {border-radius: 10px 10px 0 0; background: rgba(45,212,191,.10);}
[data-testid="stExpander"] {border: 1px solid rgba(45,212,191,.45); border-radius: 12px;}
.stDataFrame {border-radius: 10px;}
</style>
"""


# ------------------------------------------------------------------ layout
def setup(title, subtitle=""):
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="banner"><h1>{title}</h1>{sub}</div>', unsafe_allow_html=True)
    _sidebar_data()


def _sidebar_data():
    with st.sidebar:
        st.header("Data source")
        up = st.file_uploader("Upload insurance.csv (optional)", type="csv", key="uploader")
        if up is not None:
            st.session_state["_csv_bytes"] = up.getvalue()
        if st.session_state.get("_csv_bytes"):
            st.success("Using the uploaded file")
            if st.button("Use default file again"):
                st.session_state.pop("_csv_bytes", None)
                st.rerun()
        else:
            st.caption("Default file: data/insurance.csv")


_NEW_STYLE = "width" in inspect.signature(st.plotly_chart).parameters


def plot(fig, key=None):
    fig.update_layout(template="plotly_dark", colorway=PALETTE, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    if _NEW_STYLE:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def notes(title, body):
    with st.expander(title):
        st.markdown(body)


def metric_row(items, fmt="{:,.3f}", deltas=None):
    cols = st.columns(len(items))
    for col, (k, v) in zip(cols, items.items()):
        delta = deltas.get(k) if deltas else None
        col.metric(k, fmt.format(v) if isinstance(v, (int, float)) else v, delta)


# ------------------------------------------------------------------ data access
@st.cache_data(show_spinner=False)
def _load(csv_bytes):
    return ml.load_data(io.BytesIO(csv_bytes)) if csv_bytes else ml.load_data()


def get_raw():
    try:
        return _load(st.session_state.get("_csv_bytes"))
    except (FileNotFoundError, ValueError) as e:
        st.error(str(e))
        st.stop()


@st.cache_data(show_spinner=False)
def _clean(raw, cfg_items):
    return ml.clean_data(raw, **dict(cfg_items))


def clean_cfg():
    cfg = dict(DEFAULT_CLEAN)
    cfg.update(st.session_state.get("clean_cfg", {}))
    cfg["outlier_cols"] = tuple(cfg["outlier_cols"])
    return cfg


def get_clean():
    """Returns (clean dataframe, cleaning log) using the settings from the Data Cleaning page."""
    return _clean(get_raw(), tuple(sorted(clean_cfg().items())))


def prep_cfg():
    cfg = dict(DEFAULT_PREP)
    cfg.update(st.session_state.get("prep_cfg", {}))
    return cfg


# ------------------------------------------------------------------ cached models
@st.cache_resource(show_spinner="Searching for the best linear model (grid search + cross-validation)...")
def cached_linear(df, test_size, seed, scaler):
    return ml.train_linear(df, test_size=test_size, seed=seed, scaler=scaler)


@st.cache_resource(show_spinner="Tuning the logistic regression...")
def cached_logistic(df, target, pct, use_charges, test_size, seed, scaler, objective):
    return ml.train_logistic(df, target=target, pct=pct, use_charges=use_charges, test_size=test_size,
                             seed=seed, scaler=scaler, objective=objective)


@st.cache_resource(show_spinner="Running k-means...")
def cached_kmeans(df, features, k, kmin, kmax, scaler, n_init, seed, n_boot):
    return ml.run_kmeans(df, features=features, k=k, kmin=kmin, kmax=kmax, scaler=scaler,
                         n_init=n_init, seed=seed, n_boot=n_boot)


# ------------------------------------------------------------------ export + forms
def _csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def export_section(exports, prefix):
    st.subheader("Export for Power BI")
    st.caption("Download these files and load them in Power BI Desktop with Get Data > Text/CSV.")
    cols = st.columns(3)
    for i, (name, df) in enumerate(exports.items()):
        cols[i % 3].download_button(name, _csv(df), file_name=name, mime="text/csv", key=f"{prefix}_dl_{name}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in exports.items():
            z.writestr(name, _csv(df))
    c1, c2 = st.columns(2)
    c1.download_button("Download all as zip", buf.getvalue(), file_name=f"{prefix}_powerbi.zip",
                       mime="application/zip", key=f"{prefix}_zip")
    if c2.button("Save to powerbi_exports folder", key=f"{prefix}_save"):
        EXPORT_DIR.mkdir(exist_ok=True)
        for name, df in exports.items():
            df.to_csv(EXPORT_DIR / name, index=False, encoding="utf-8-sig")
        st.success(f"Saved {len(exports)} files to {EXPORT_DIR}")


def patient_form(key, with_charges=False):
    """Input form for one new customer. Keys are prefixed so they never clash with chart keys."""
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age", 18, 100, 40, key=f"form_{key}_age")
    bmi = c2.number_input("BMI", 10.0, 70.0, 30.0, 0.1, key=f"form_{key}_bmi")
    children = c3.number_input("Children", 0, 10, 1, key=f"form_{key}_children")
    sex = c4.selectbox("Sex", ["male", "female"], key=f"form_{key}_sex")
    c5, c6, c7 = st.columns(3)
    smoker = c5.selectbox("Smoker", ["no", "yes"], key=f"form_{key}_smoker")
    region = c6.selectbox("Region", ml.REGIONS, key=f"form_{key}_region")
    row = dict(age=age, sex=sex, bmi=bmi, children=children, smoker=smoker, region=region)
    if with_charges:
        row["charges"] = c7.number_input("Charges", 1000.0, 200000.0, 12000.0, 500.0, key=f"form_{key}_charges")
    return row
