import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

import ml
import st_utils as U

U.setup("Preprocessing", "Encoding, feature engineering, scaling and the train/test split")
df, _ = U.get_clean()
cfg = U.prep_cfg()

with st.sidebar:
    st.header("Preprocessing settings")
    scaler = st.selectbox("Scaler", list(ml.SCALERS), index=list(ml.SCALERS).index(cfg["scaler"]))
    test_size = st.slider("Test size", 0.1, 0.4, float(cfg["test_size"]), 0.05)
    seed = st.number_input("Random seed", 0, 9999, int(cfg["seed"]))
st.session_state["prep_cfg"] = dict(scaler=scaler, test_size=test_size, seed=int(seed))
st.caption(f"These settings are used by the models: scaler = {scaler}, test size = {test_size}, seed = {int(seed)}")

tabs = st.tabs(["Encoding", "Feature engineering", "Target transform", "Scaling", "Multicollinearity", "Train/test split"])

with tabs[0]:
    st.markdown("""
- `sex` becomes `sex_male` (0/1) and `smoker` becomes `smoker_yes` (0/1)
- `region` is one-hot encoded and one column is dropped, which leaves 3 columns
- One-hot is used for region because the regions have no natural order. Label encoding would
  make the model think one region is "bigger" than another.
""")
    c1, c2 = st.columns(2)
    c1.write("Before")
    c1.dataframe(df[["sex", "smoker", "region"]].head(8))
    c2.write("After")
    c2.dataframe(ml.make_features(df, False).iloc[:8, 3:])

with tabs[1]:
    X = ml.make_features(df, True)
    st.markdown("""
| Feature | Meaning | Why it helps |
|---|---|---|
| `bmi_obese` | BMI of 30 or more | The effect of BMI jumps at the obesity line, it is not a straight line |
| `smoker_obese` | smoker x obese | Obese smokers cost far more than the two effects added together |
| `smoker_bmi` | smoker x BMI | BMI matters more for smokers |
| `smoker_age` | smoker x age | Age matters more for smokers |
| `age_sq` | age squared | Charges grow faster at higher ages |
""")
    corr_all = pd.concat([ml.make_features(df, False).corrwith(df.charges),
                          X[ml.ENG_FEATURES].corrwith(df.charges)]).sort_values()
    cdf = corr_all.rename("corr").rename_axis("feature").reset_index()
    cdf["type"] = np.where(cdf["feature"].isin(ml.ENG_FEATURES), "engineered", "original")
    U.plot(px.bar(cdf, x="corr", y="feature", color="type", orientation="h",
                  title="Correlation with charges"), "pp_fe")
    st.dataframe(X.head(10))
    grp = np.where(X.smoker_obese == 1, "smoker and obese", np.where(X.smoker_yes == 1, "smoker", "non-smoker"))
    fig = px.scatter(df.assign(group=grp), x="bmi", y="charges", color="group", opacity=.7,
                     title="BMI vs charges by group")
    fig.add_vline(x=30, line_dash="dash")
    U.plot(fig, "pp_fe_scatter")

with tabs[2]:
    log_ch = np.log1p(df.charges)
    c1, c2 = st.columns(2)
    with c1:
        U.plot(px.histogram(df, x="charges", nbins=50, title=f"charges (skew = {df.charges.skew():.2f})"), "pp_t1")
    with c2:
        U.plot(px.histogram(x=log_ch, nbins=50, title=f"log1p(charges) (skew = {log_ch.skew():.2f})"), "pp_t2")
    st.info("The log transform reduces the skew. The linear regression page tries the raw target and the log target, "
            "keeps the one with the better cross-validated score, and always reports errors in dollars.")

with tabs[3]:
    Xb = ml.make_features(df, False)[["age", "bmi", "children"]]
    Xs = ml.make_scaled_preview(Xb, scaler)
    c1, c2 = st.columns(2)
    c1.write("Before")
    c1.dataframe(Xb.describe().T.round(2))
    c2.write(f"After ({scaler})")
    c2.dataframe(Xs.describe().T.round(2))
    fig = go.Figure()
    for c in Xs.columns:
        fig.add_trace(go.Box(y=Xs[c], name=c))
    fig.update_layout(title=f"Scaled features ({scaler})")
    U.plot(fig, "pp_scaled")
    st.caption("In the models the scaler is part of a pipeline, so it is fitted on the training data only.")

with tabs[4]:
    vif = ml.compute_vif(ml.make_features(df, False))
    st.dataframe(vif)
    U.plot(px.bar(vif, x="feature", y="VIF", title="VIF of the original features (above 10 is a problem)"), "pp_vif")
    st.write("VIF after adding the engineered features")
    st.dataframe(ml.compute_vif(ml.make_features(df, True)))
    st.caption("Interaction and squared terms are correlated with the original columns by construction. "
               "Ridge, Lasso and ElasticNet handle that well.")

with tabs[5]:
    tr, te = train_test_split(np.arange(len(df)), test_size=test_size, random_state=int(seed))
    c1, c2, c3 = st.columns(3)
    c1.metric("Train rows", len(tr))
    c2.metric("Test rows", len(te))
    c3.metric("Engineered features", ml.make_features(df, True).shape[1])
    chk = pd.DataFrame({"train": df.iloc[tr][["age", "bmi", "charges"]].mean(),
                        "test": df.iloc[te][["age", "bmi", "charges"]].mean()})
    chk.loc["smoker_rate"] = [(df.iloc[tr].smoker == "yes").mean(), (df.iloc[te].smoker == "yes").mean()]
    st.write("Check that both parts look alike")
    st.dataframe(chk.round(3))
    st.download_button("Download feature matrix",
                       ml.make_features(df, True).assign(charges=df.charges).to_csv(index=False).encode("utf-8-sig"),
                       "features.csv", "text/csv")
