import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml
import st_utils as U

U.setup("Logistic Regression", "Classifying customers")
df, _ = U.get_clean()
p = U.prep_cfg()

with st.sidebar:
    st.header("Logistic settings")
    target = st.radio("Target", ["high_cost", "smoker"],
                      format_func=lambda x: {"high_cost": "High cost customer", "smoker": "Is a smoker"}[x])
    pct, use_charges = 50, True
    if target == "high_cost":
        pct = st.slider("High cost = charges above this percentile", 30, 90, 50, 5)
    else:
        use_charges = st.checkbox("Use charges as a feature", True,
                                  help="Without charges the model cannot tell smokers well from age and BMI alone.")
    objective = st.selectbox("Threshold objective", ["f1", "accuracy", "balanced_accuracy"])

res = U.cached_logistic(df, target, pct, use_charges, p["test_size"], p["seed"], p["scaler"], objective)
m, info = res["metrics"], res["info"]
labels = info["labels"]

st.success(f"Target: {info['desc']} | best feature set: {res['feature_set']} | "
           f"decision threshold: {res['threshold']:.2f} (chosen on the training data)")
U.metric_row({"Accuracy": m["test"]["Accuracy"], "F1": m["test"]["F1"], "ROC AUC": m["test"]["ROC_AUC"],
              "Precision": m["test"]["Precision"], "Recall": m["test"]["Recall"]},
             deltas={"Accuracy": f"{m['test']['Accuracy'] - m['baseline']['Accuracy']:+.3f} vs baseline",
                     "ROC AUC": f"{m['test']['ROC_AUC'] - m['baseline']['ROC_AUC']:+.3f} vs baseline"})
if target == "smoker" and use_charges:
    st.warning("Smoking pushes charges up, so predicting smoking from charges is very accurate but it goes in the "
               "reverse direction. It is useful for validating records, not for predicting before the fact.")

U.notes("How the model was tuned", """
1. Three feature sets (base, engineered, polynomial) are compared with ROC AUC using stratified 5-fold cross-validation.
2. **C** (regularization strength) and **class_weight** are tuned with grid search.
3. Instead of the default 0.5, the decision threshold is chosen from out-of-fold probabilities on the training data.
4. The final numbers come from a held-out stratified test set that is used once.
""")

tabs = st.tabs(["Model search", "Metrics", "Confusion matrix", "ROC and PR", "Threshold", "Coefficients", "Predict", "Export"])

with tabs[0]:
    st.dataframe(res["search"].round(4))
    U.plot(px.bar(res["search"], x="features", y=["cv_ROC_AUC", "cv_Accuracy"], barmode="group",
                  title="Feature sets (cross-validation)"), "log_search")

with tabs[1]:
    table = pd.DataFrame({"Baseline (test @0.5)": m["baseline"], "Train": m["train"], "Test": m["test"],
                          "Test @0.5": m["test_05"], "CV (all data)": m["cv"]}).T
    st.dataframe(table.round(4))
    st.write(f"Positive class in the test set: {np.mean(res['y_test']):.1%}")
    st.info(f"Accuracy gap between train and test: {m['train']['Accuracy'] - m['test']['Accuracy']:+.3f}")

with tabs[2]:
    cm = res["cm"]
    U.plot(px.imshow(cm, text_auto=True, x=[f"Predicted {labels[0]}", f"Predicted {labels[1]}"],
                     y=[f"Actual {labels[0]}", f"Actual {labels[1]}"], color_continuous_scale="Teal",
                     title=f"Confusion matrix on the test set (threshold {res['threshold']:.2f})"), "log_cm")
    tn, fp, fn, tp = cm.ravel()
    st.markdown(f"- True positives: **{tp}** ({labels[1]} predicted correctly)\n"
                f"- True negatives: **{tn}** ({labels[0]} predicted correctly)\n"
                f"- False positives: **{fp}** ({labels[1]} predicted by mistake)\n"
                f"- False negatives: **{fn}** ({labels[1]} that the model missed)")
    pt = pd.DataFrame({"probability": res["prob_test"],
                       "actual": np.where(res["y_test"] == 1, labels[1], labels[0])})
    fig = px.histogram(pt, x="probability", color="actual", nbins=40, barmode="overlay", opacity=.7,
                       title="Predicted probability by actual class")
    fig.add_vline(x=res["threshold"], line_dash="dash")
    U.plot(fig, "log_prob")

with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.area(res["roc"], x="fpr", y="tpr", title=f"ROC curve (AUC = {m['test']['ROC_AUC']:.3f})")
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="random"))
        U.plot(fig, "log_roc")
    with c2:
        U.plot(px.area(res["pr"], x="recall", y="precision",
                       title=f"Precision-recall curve (AP = {m['test']['PR_AUC']:.3f})"), "log_pr")

with tabs[4]:
    t = st.slider("Decision threshold", 0.05, 0.95, float(res["threshold"]), 0.01)
    mm = ml.cls_metrics(res["y_test"], res["prob_test"], t)
    U.metric_row({k: mm[k] for k in ["Accuracy", "Precision", "Recall", "F1", "MCC"]})
    sw = res["sweep"].melt("threshold", var_name="metric", value_name="value")
    fig = px.line(sw, x="threshold", y="value", color="metric", title="Metrics at different thresholds")
    fig.add_vline(x=t, line_dash="dash")
    U.plot(fig, "log_sweep")
    st.caption("Lower the threshold to catch more positives (higher recall). Raise it to get fewer false alarms (higher precision).")

with tabs[5]:
    cf = res["coefs"]
    k = st.slider("Number of coefficients", 5, min(30, len(cf)), min(12, len(cf)), key="log_k")
    U.plot(px.bar(cf.head(k).iloc[::-1], x="coef_scaled", y="feature", orientation="h", color="coef_scaled",
                  color_continuous_scale="RdBu_r", title="Largest coefficients (scaled features)"), "log_coef")
    st.dataframe(cf.round(4))
    st.caption("odds_ratio_per_SD: if the feature goes up by one standard deviation, the odds are multiplied by this number.")

with tabs[6]:
    row = U.patient_form("log", with_charges=(target == "smoker" and use_charges))
    pr = ml.predict_logistic(res, row)
    c1, c2 = st.columns(2)
    c1.metric(f"Probability of: {labels[1]}", f"{pr:.1%}")
    c2.metric("Decision", labels[1] if pr >= res["threshold"] else labels[0])
    st.progress(float(min(max(pr, 0), 1)))

with tabs[7]:
    U.export_section(res["exports"], "logistic")
