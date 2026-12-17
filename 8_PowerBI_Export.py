import io
import zipfile

import pandas as pd
import streamlit as st

import ml
import st_utils as U

U.setup("Power BI Export", "All tables for the three dashboards")
df, _ = U.get_clean()
p = U.prep_cfg()

st.markdown("""
This page trains the three models with the current settings and builds every table the Power BI dashboards need.
After downloading, open Power BI Desktop, use **Get Data > Folder** (or Text/CSV) and follow `powerbi_guide.md`.
""")

if st.button("Generate all files", type="primary"):
    with st.spinner("Training the three models..."):
        lin = U.cached_linear(df, p["test_size"], p["seed"], p["scaler"])
        log = U.cached_logistic(df, "high_cost", 50, True, p["test_size"], p["seed"], p["scaler"], "f1")
        km = U.cached_kmeans(df, tuple(ml.DEFAULT_CLUSTER_FEATURES), None, 2, 10, p["scaler"], 50, p["seed"], 0)
        tables = {"cleaned_data.csv": ml.add_descriptive_columns(df)}
        for r in (lin, log, km):
            tables.update(r["exports"])
        st.session_state["pbi_tables"] = tables

tables = st.session_state.get("pbi_tables")
if tables:
    st.success(f"{len(tables)} files are ready")
    st.dataframe(pd.DataFrame({"file": list(tables), "rows": [len(t) for t in tables.values()],
                               "columns": [t.shape[1] for t in tables.values()]}))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, t in tables.items():
            z.writestr(name, t.to_csv(index=False).encode("utf-8-sig"))
    st.download_button("Download all tables (zip)", buf.getvalue(), "powerbi_exports.zip", "application/zip")
    pick = st.selectbox("Preview a table", list(tables))
    st.dataframe(tables[pick].head(50))
    if st.button("Save to powerbi_exports folder"):
        U.EXPORT_DIR.mkdir(exist_ok=True)
        for name, t in tables.items():
            t.to_csv(U.EXPORT_DIR / name, index=False, encoding="utf-8-sig")
        st.success(f"Saved in {U.EXPORT_DIR}")
