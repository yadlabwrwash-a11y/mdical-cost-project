import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

import ml
import st_utils as U

U.setup("Data Cleaning", "Missing values, duplicates, invalid values and outliers")
raw = U.get_raw()
cfg = U.clean_cfg()

METHODS = {"none": "None (keep everything)", "iqr_cap": "IQR capping (winsorize)",
           "iqr_remove": "IQR remove", "zscore_remove": "Z-score remove"}

with st.sidebar:
    st.header("Cleaning settings")
    drop_dup = st.checkbox("Drop duplicates", cfg["drop_duplicates"])
    impute = st.checkbox("Impute missing values (median / mode)", cfg["impute"],
                         help="If unchecked, rows with missing values are dropped instead.")
    method = st.selectbox("Outlier method", list(METHODS), index=list(METHODS).index(cfg["outlier_method"]),
                          format_func=METHODS.get)
    ocols = st.multiselect("Apply on columns", ml.NUM_COLS, default=list(cfg["outlier_cols"]))
    iqr_k = st.slider("IQR multiplier", 1.0, 3.0, float(cfg["iqr_k"]), .25)
    z_th = st.slider("Z-score threshold", 2.0, 4.0, float(cfg["z_thresh"]), .25)

st.session_state["clean_cfg"] = dict(drop_duplicates=drop_dup, impute=impute, outlier_method=method,
                                     outlier_cols=tuple(ocols), iqr_k=iqr_k, z_thresh=z_th)
df, log = U.get_clean()

st.info("Default choice: remove duplicates, fill missing values and keep the outliers. The very high charges are "
        "real (mostly smokers with a high BMI), so removing them would make the model worse exactly where it matters.")

tabs = st.tabs(["Steps", "Outliers", "Before vs after", "Compare methods"])

with tabs[0]:
    q = ml.quality_report(raw)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", len(raw))
    c2.metric("Clean rows", len(df), len(df) - len(raw))
    c3.metric("Duplicates found", q["duplicates"])
    c4.metric("Missing cells", int(q["missing"].sum()))
    flow = pd.DataFrame(log, columns=["Step", "Rows after", "Details"])
    st.dataframe(flow)
    U.plot(px.bar(flow, x="Step", y="Rows after", text="Rows after", title="Rows after each step"), "cl_flow")
    st.download_button("Download cleaned_data.csv", df.to_csv(index=False).encode("utf-8-sig"),
                       "cleaned_data.csv", "text/csv")

with tabs[1]:
    base_clean, _ = ml.clean_data(raw, drop_duplicates=drop_dup, impute=impute, outlier_method="none")
    summ = ml.outlier_summary(base_clean, iqr_k=iqr_k, z_thresh=z_th)
    st.dataframe(summ.round(2))
    col = st.selectbox("Column to plot", ml.NUM_COLS, index=3)
    r = summ[summ["column"] == col].iloc[0]
    fig = px.box(base_clean, y=col, points="outliers", title=f"{col}: boxplot with IQR fences")
    fig.add_hline(y=r["upper_bound"], line_dash="dash", line_color="#FB7185", annotation_text="upper fence")
    fig.add_hline(y=r["lower_bound"], line_dash="dash", line_color="#FB7185", annotation_text="lower fence")
    U.plot(fig, "cl_box")
    out_rows = base_clean[(base_clean[col] < r["lower_bound"]) | (base_clean[col] > r["upper_bound"])]
    st.write(f"Values outside the fences: **{len(out_rows)}**")
    if len(out_rows):
        st.dataframe(out_rows.head(100))
        if col in ("charges", "bmi"):
            st.write(f"Smokers among these rows: **{(out_rows.smoker == 'yes').mean():.1%}** "
                     f"(overall: {(base_clean.smoker == 'yes').mean():.1%})")

with tabs[2]:
    col = st.selectbox("Column", ml.NUM_COLS, index=3, key="ba_col")
    c1, c2 = st.columns(2)
    with c1:
        U.plot(px.histogram(raw, x=col, nbins=40, marginal="box", title=f"Before: {col}"), "ba_before")
    with c2:
        U.plot(px.histogram(df, x=col, nbins=40, marginal="box", title=f"After: {col}"), "ba_after")
    both = pd.concat({"before": raw[ml.NUM_COLS].describe().T, "after": df[ml.NUM_COLS].describe().T}, axis=1)
    st.dataframe(both.round(2))

with tabs[3]:
    st.caption("Quick comparison of the outlier methods using the cross-validated R2 of a simple linear regression. "
               "When rows are removed the sample changes, so the R2 values are not perfectly comparable.")
    rows = []
    for m in METHODS:
        dm, _ = ml.clean_data(raw, drop_duplicates=drop_dup, impute=impute, outlier_method=m,
                              outlier_cols=tuple(ocols) or ("bmi",), iqr_k=iqr_k, z_thresh=z_th)
        r2 = cross_val_score(LinearRegression(), ml.make_features(dm, True), dm.charges,
                             cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean()
        rows.append({"method": METHODS[m], "rows": len(dm), "mean_charges": dm.charges.mean(),
                     "std_charges": dm.charges.std(), "skew_charges": dm.charges.skew(), "cv_R2": r2})
    res = pd.DataFrame(rows)
    st.dataframe(res.round(3))
    U.plot(px.bar(res, x="method", y="cv_R2", text=res["cv_R2"].round(3), title="CV R2 by outlier method"), "cl_compare")
