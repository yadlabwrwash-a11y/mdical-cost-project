import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import ml
import st_utils as U

U.setup("Linear Regression", "Predicting medical charges")
df, _ = U.get_clean()
p = U.prep_cfg()
res = U.cached_linear(df, p["test_size"], p["seed"], p["scaler"])
m, preds = res["metrics"], res["preds"]
test = preds[preds.split == "test"]

st.success(f"Best model by cross-validation: {res['model_name']} | feature set: {res['feature_set']} | "
           f"log target: {res['log_target']} | parameters: {res['best_params']}")
U.metric_row({"Test R2": m["test"]["R2"], "CV R2 (all data)": m["cv"]["R2"],
              "Test MAE ($)": m["test"]["MAE"], "Test RMSE ($)": m["test"]["RMSE"]},
             deltas={"Test R2": f"{m['test']['R2'] - m['baseline']['R2']:+.3f} vs baseline"})

U.notes("How the model was built", """
1. **Baseline**: ordinary linear regression on the original columns. Everything is compared against this.
2. **Feature engineering**: smoker x obese, smoker x BMI, smoker x age, age squared and an obesity flag.
3. **Polynomial features** (degree 2) are tried as another option.
4. **Regularization**: Ridge, Lasso and ElasticNet with alpha chosen by 5-fold grid search.
5. **Target**: raw charges and log(charges) are both tried. Metrics are always computed in dollars.
6. The choice is made with cross-validation on the training rows only. The test set is used once at the end.
""")

tabs = st.tabs(["Model search", "Metrics", "Plots", "Coefficients", "Diagnostics", "Predict", "Export"])

with tabs[0]:
    s = res["search"].copy()
    s["best_params"] = s["best_params"].astype(str)
    st.dataframe(s.round(4))
    s["combo"] = s["features"] + " | " + np.where(s["log_target"], "log", "raw") + " | " + s["model"]
    U.plot(px.bar(s.head(15).iloc[::-1], x="cv_R2", y="combo", orientation="h", error_x="cv_R2_std",
                  title="Top 15 candidates (cross-validated R2)"), "lin_search")

with tabs[1]:
    table = pd.DataFrame({"Baseline (test)": m["baseline"], "Train": m["train"], "Test": m["test"],
                          "CV (all data)": m["cv"]}).T
    st.dataframe(table.round(4))
    cmp = pd.DataFrame({"model": ["Baseline", "Tuned"], "R2": [m["baseline"]["R2"], m["test"]["R2"]]})
    U.plot(px.bar(cmp, x="model", y="R2", color="model", text=cmp["R2"].round(3),
                  title="Test R2: baseline vs tuned model"), "lin_compare")
    gap = m["train"]["R2"] - m["test"]["R2"]
    st.info(f"R2 gap between train and test: {gap:+.3f}. " +
            ("No clear overfitting." if abs(gap) < .05 else "Check for overfitting."))
    st.caption("R2 is the share of variance explained, MAE the average error in dollars, RMSE punishes big errors, "
               "MedAE is the median error and MAPE the average percentage error.")

with tabs[2]:
    which = st.radio("Data", ["test", "train", "all"], horizontal=True)
    d = preds if which == "all" else preds[preds.split == which]
    color = st.selectbox("Color by", ["smoker", "sex", "region", "children"], key="lin_color")
    top = float(max(d.actual.max(), d.predicted.max()))
    fig = px.scatter(d, x="actual", y="predicted", color=d[color].astype(str), opacity=.7,
                     title="Actual vs predicted charges", labels={"color": color})
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect fit",
                             line=dict(dash="dash", color="white")))
    U.plot(fig, "lin_avp")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(d, x="predicted", y="residual", color=d[color].astype(str), opacity=.7,
                         title="Residuals vs fitted", labels={"color": color})
        fig.add_hline(y=0, line_dash="dash")
        U.plot(fig, "lin_resid")
    with c2:
        U.plot(px.histogram(d, x="residual", nbins=50, marginal="box", title="Residual distribution"), "lin_rhist")
    (osm, osr), (sl, ic, _) = stats.probplot(d.residual, dist="norm")
    fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", name="residuals"),
                     go.Scatter(x=osm, y=sl * osm + ic, mode="lines", name="normal")])
    fig.update_layout(title="Residual QQ plot")
    U.plot(fig, "lin_qq")
    st.write("Error by group (test rows)")
    g = st.selectbox("Group", ["smoker", "sex", "region", "children"], key="lin_group")
    st.dataframe(test.groupby(g).agg(rows=("actual", "size"), MAE=("abs_error", "mean"),
                                     MAPE=("pct_error", "mean"), bias=("residual", "mean")).round(1))

with tabs[3]:
    cf = res["coefs"]
    k = st.slider("Number of coefficients", 5, min(40, len(cf)), min(15, len(cf)))
    U.plot(px.bar(cf.head(k).iloc[::-1], x="coef_scaled", y="feature", orientation="h", color="coef_scaled",
                  color_continuous_scale="RdBu_r", title="Largest coefficients (on scaled features)"), "lin_coef")
    st.dataframe(cf.round(4))
    st.caption("The features are scaled, so coefficients can be compared with each other. Lasso sets weak ones to zero.")

with tabs[4]:
    dg = res["diag"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean residual ($)", f"{dg['resid_mean']:,.0f}")
    c2.metric("Shapiro p-value", f"{dg['shapiro_p']:.2e}")
    c3.metric("|resid| vs fitted (Spearman)", f"{dg['hetero_rho']:.2f}")
    st.markdown(f"- Residual normality: {'looks fine' if dg['shapiro_p'] > .05 else 'not normal'} "
                f"(skew {dg['resid_skew']:.2f})\n"
                f"- Constant variance: {'looks fine' if dg['hetero_p'] > .05 else 'not constant, errors grow with the predicted cost'}")
    st.caption("Heteroscedasticity is common with cost data. For proper standard errors use the robust OLS on the Inference page.")
    st.write("VIF of the original features")
    st.dataframe(res["vif"])

with tabs[5]:
    row = U.patient_form("lin")
    st.metric("Predicted charges", f"${ml.predict_linear(res, row):,.0f}")
    st.caption(f"Typical error on the test set: about ${m['test']['MAE']:,.0f} (MAE).")

with tabs[6]:
    U.export_section(res["exports"], "linear")
