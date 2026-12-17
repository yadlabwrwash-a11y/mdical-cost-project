import pandas as pd
import plotly.express as px
import streamlit as st

import ml
import st_utils as U

U.setup("Data Overview", "Exploratory data analysis")
raw = U.get_raw()
df, _ = U.get_clean()
d = ml.add_descriptive_columns(df)

tabs = st.tabs(["Structure", "Quality", "Univariate", "Bivariate", "Correlation", "Group analysis"])

# ---------------------------------------------------------------- structure
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Columns", raw.shape[1])
    c3.metric("Memory", f"{raw.memory_usage(deep=True).sum() / 1024:.1f} KB")
    n = st.slider("Rows to show", 5, 50, 10)
    a, b, c = st.tabs(["Head", "Tail", "Random sample"])
    a.dataframe(raw.head(n))
    b.dataframe(raw.tail(n))
    c.dataframe(raw.sample(n, random_state=1))

    st.subheader("Data types")
    st.dataframe(pd.DataFrame({"dtype": raw.dtypes.astype(str), "unique values": raw.nunique(),
                               "first value": raw.iloc[0].astype(str)}))
    st.subheader("Numeric summary")
    summary = raw[ml.NUM_COLS].describe(percentiles=[.05, .25, .5, .75, .95]).T
    summary["skew"] = raw[ml.NUM_COLS].skew()
    summary["kurtosis"] = raw[ml.NUM_COLS].kurt()
    st.dataframe(summary)
    st.subheader("Categorical summary")
    st.dataframe(raw[ml.CAT_COLS].astype(str).describe().T)
    for c in ml.CAT_COLS:
        vc = raw[c].value_counts(dropna=False).to_frame("count")
        vc["percent"] = (vc["count"] / vc["count"].sum() * 100).round(2)
        st.write(f"Value counts for `{c}`")
        st.dataframe(vc.T)

# ---------------------------------------------------------------- quality
with tabs[1]:
    q = ml.quality_report(raw)
    c1, c2, c3 = st.columns(3)
    c1.metric("Missing cells", int(q["missing"].sum()))
    c2.metric("Duplicate rows", q["duplicates"])
    c3.metric("Invalid values", sum(q["invalid"].values()))
    mv = q["missing"].to_frame("missing")
    mv["percent"] = mv["missing"] / q["rows"] * 100
    st.write("Missing values per column")
    st.dataframe(mv)
    U.plot(px.bar(mv.rename_axis("column").reset_index(), x="column", y="missing",
                  title="Missing values per column"), "ov_missing")
    st.write("Invalid or impossible values")
    st.dataframe(pd.Series(q["invalid"], name="count").to_frame())
    if q["duplicates"]:
        st.write("Duplicated rows")
        st.dataframe(raw[raw.duplicated(keep=False)])
    st.caption("These issues are handled on the Data Cleaning page.")

# ---------------------------------------------------------------- univariate
with tabs[2]:
    st.subheader("Numeric distributions")
    col = st.selectbox("Column", ml.NUM_COLS + ["log_charges"], index=3)
    bins = st.slider("Bins", 10, 100, 40)
    U.plot(px.histogram(d, x=col, nbins=bins, marginal="box",
                        title=f"Distribution of {col} (skew = {d[col].skew():.2f})"), "uni_hist")
    st.subheader("Categorical counts")
    cols = st.columns(3)
    for i, c in enumerate(ml.CAT_COLS + ["children", "bmi_category", "age_group"]):
        vc = d[c].astype(str).value_counts().reset_index()
        vc.columns = [c, "count"]
        with cols[i % 3]:
            U.plot(px.bar(vc, x=c, y="count", text="count", title=c), f"uni_{c}")
    st.subheader("Charges for smokers and non-smokers")
    U.plot(px.histogram(d, x="charges", color="smoker", nbins=50, barmode="overlay", opacity=.65,
                        marginal="violin"), "uni_charges_smoker")

# ---------------------------------------------------------------- bivariate
with tabs[3]:
    st.subheader("Charges against a categorical variable")
    cat = st.selectbox("Variable", ["smoker", "sex", "region", "children", "bmi_category", "age_group"])
    kind = st.radio("Plot", ["box", "violin"], horizontal=True)
    dd = d.assign(**{cat: d[cat].astype(str)})
    if kind == "box":
        fig = px.box(dd, x=cat, y="charges", color=cat, points="outliers")
    else:
        fig = px.violin(dd, x=cat, y="charges", color=cat, box=True)
    U.plot(fig, "bi_cat")

    st.subheader("Scatter plots")
    x = st.selectbox("X axis", ["age", "bmi", "children"], key="bi_x")
    color = st.selectbox("Color", ["smoker", "sex", "region", "bmi_category", "age_group"], key="bi_color")
    trend = st.checkbox("Add OLS trendline", True)
    try:
        fig = px.scatter(d, x=x, y="charges", color=color, opacity=.7, trendline="ols" if trend else None)
    except Exception:
        # trendline needs statsmodels
        fig = px.scatter(d, x=x, y="charges", color=color, opacity=.7)
        if trend:
            st.caption("The trendline needs statsmodels (pip install statsmodels).")
    U.plot(fig, "bi_scatter")
    st.info("In the BMI plot, smokers with BMI above 30 form their own higher group. That is why a "
            "smoker x obese feature helps the models later.")
    st.subheader("Scatter matrix")
    U.plot(px.scatter_matrix(d, dimensions=["age", "bmi", "children", "charges"], color="smoker",
                             opacity=.5, height=650), "bi_matrix")

# ---------------------------------------------------------------- correlation
with tabs[4]:
    enc = ml.make_features(df, False).assign(charges=df["charges"])
    method = st.radio("Method", ["pearson", "spearman", "kendall"], horizontal=True)
    corr = enc.corr(method=method)
    U.plot(px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     aspect="auto", title=f"{method.title()} correlation (encoded data)"), "corr_heat")
    s = corr["charges"].drop("charges").sort_values().rename("corr").rename_axis("feature").reset_index()
    U.plot(px.bar(s, x="corr", y="feature", orientation="h", color="corr", color_continuous_scale="RdBu_r",
                  title="Correlation with charges"), "corr_bar")

# ---------------------------------------------------------------- groups
with tabs[5]:
    g1 = st.selectbox("Group by", ["smoker", "sex", "region", "children", "bmi_category", "age_group"], key="g1")
    agg = d.groupby(g1).agg(count=("charges", "size"), mean=("charges", "mean"), median=("charges", "median"),
                            std=("charges", "std"), min=("charges", "min"), max=("charges", "max")).round(1)
    st.dataframe(agg)
    g2 = st.selectbox("Second variable for the heatmap", ["smoker", "sex", "region", "bmi_category", "age_group"],
                      index=3, key="g2")
    piv = d.pivot_table(index=g1, columns=g2, values="charges", aggfunc="mean").round(0)
    U.plot(px.imshow(piv, text_auto=True, color_continuous_scale="Tealgrn", aspect="auto",
                     title=f"Mean charges: {g1} by {g2}"), "grp_heat")
    st.write("Mean charges by BMI category and smoking status")
    st.dataframe(d.pivot_table(index="bmi_category", columns="smoker", values="charges", aggfunc="mean").round(0))
