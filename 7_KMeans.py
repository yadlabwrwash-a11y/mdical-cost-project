import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml
import st_utils as U

U.setup("K-Means Segmentation", "Grouping customers into segments")
df, _ = U.get_clean()
p = U.prep_cfg()

with st.sidebar:
    st.header("K-Means settings")
    feats = st.multiselect("Features", ml.CLUSTER_FEATURE_OPTIONS, default=ml.DEFAULT_CLUSTER_FEATURES)
    if len(feats) < 2:
        st.error("Pick at least two features.")
        st.stop()
    kmin, kmax = st.slider("Range of k to test", 2, 12, (2, 10))
    mode = st.radio("How to choose k", ["Automatic", "Elbow", "Manual"])
    manual_k = st.slider("Manual k", kmin, kmax, min(3, kmax)) if mode == "Manual" else None
    n_init = st.select_slider("n_init", [10, 20, 50, 100], value=50)
    n_boot = st.select_slider("Stability bootstraps", [0, 10, 30, 50], value=30)
    scaler = st.selectbox("Scaler", list(ml.SCALERS), index=list(ml.SCALERS).index(p["scaler"]))

# first run (no stability) only to find the suggested k values
pre = U.cached_kmeans(df, tuple(feats), None, kmin, kmax, scaler, n_init, p["seed"], 0)
k = {"Automatic": pre["k_auto"], "Elbow": pre["k_elbow"], "Manual": manual_k}[mode]
res = U.cached_kmeans(df, tuple(feats), int(k), kmin, kmax, scaler, n_init, p["seed"], n_boot)
m, data, prof = res["metrics"], res["data"], res["profile"]

st.success(f"Using k = {res['k']} (automatic suggestion: {res['k_auto']}, elbow: {res['k_elbow']})")
U.metric_row({"Silhouette": m["silhouette"], "Calinski-Harabasz": m["calinski_harabasz"],
              "Davies-Bouldin": m["davies_bouldin"], "Stability (ARI)": m["stability_ARI"]})

U.notes("How the clustering is evaluated", """
- **Silhouette** (-1 to 1): higher means clearer clusters. Above 0.5 is good, 0.25 to 0.5 is acceptable.
- **Calinski-Harabasz**: higher is better (between-cluster spread over within-cluster spread).
- **Davies-Bouldin**: lower is better.
- **Stability (ARI)**: the clustering is repeated on bootstrap samples and compared with the main result. Close to 1 means the segments are stable.
- The automatic k is the one with the best average rank over silhouette, Calinski-Harabasz and Davies-Bouldin.
- `k-means++` initialization with many restarts (`n_init`) avoids bad local minima.
""")

tabs = st.tabs(["Choose k", "Visualize", "Profiles", "Centroids", "Composition", "Predict segment", "Export"])

with tabs[0]:
    sc = res["scan"]
    st.dataframe(sc.round(4))
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(sc, x="k", y="inertia", markers=True, title="Elbow (inertia)")
        fig.add_vline(x=res["k_elbow"], line_dash="dash", annotation_text="elbow")
        U.plot(fig, "km_elbow")
        U.plot(px.line(sc, x="k", y="calinski_harabasz", markers=True, title="Calinski-Harabasz (higher is better)"), "km_ch")
    with c2:
        fig = px.line(sc, x="k", y="silhouette", markers=True, title="Silhouette (higher is better)")
        fig.add_vline(x=res["k"], line_dash="dash", annotation_text="chosen")
        U.plot(fig, "km_sil")
        U.plot(px.line(sc, x="k", y="davies_bouldin", markers=True, title="Davies-Bouldin (lower is better)"), "km_db")

with tabs[1]:
    d = data.copy()
    var = res["pca_var"]
    U.plot(px.scatter(d, x="pca1", y="pca2", color="segment", opacity=.75,
                      hover_data=["age", "bmi", "charges", "smoker"],
                      title=f"PCA view ({var.sum():.0%} of the variance)",
                      labels={"pca1": f"PC1 ({var[0]:.0%})", "pca2": f"PC2 ({var[1]:.0%})"}), "km_pca")
    c1, c2 = st.columns(2)
    with c1:
        U.plot(px.scatter(d, x="age", y="charges", color="segment", opacity=.7, title="Age vs charges"), "km_age")
    with c2:
        U.plot(px.scatter(d, x="bmi", y="charges", color="segment", opacity=.7, title="BMI vs charges"), "km_bmi")
    U.plot(px.scatter_3d(d, x="age", y="bmi", z="charges", color="segment", opacity=.7, height=600,
                         title="3D view"), "km_3d")
    U.plot(px.box(d, x="segment", y="silhouette", color="segment",
                  title="Silhouette per segment (values below 0 are badly placed points)"), "km_silbox")

with tabs[2]:
    st.dataframe(prof.round(2))
    metric = st.selectbox("Compare segments by", ["avg_charges", "avg_age", "avg_bmi", "smoker_rate", "obese_rate",
                                                  "customers", "total_charges"])
    U.plot(px.bar(prof, x="segment", y=metric, color="segment", text=prof[metric].round(2)), "km_prof")
    U.plot(px.pie(prof, names="segment", values="total_charges", title="Share of total charges"), "km_pie")

with tabs[3]:
    cen = res["centers"].set_index("cluster")
    Z = (cen - cen.mean()) / cen.std(ddof=0).replace(0, 1)
    U.plot(px.imshow(Z.round(2), text_auto=True, color_continuous_scale="RdBu_r", aspect="auto",
                     title="Centroids (z-score across segments)"), "km_centroids")
    st.write("Centroids in original units")
    st.dataframe(cen.round(2))
    radar = go.Figure()
    for cl in Z.index:
        vals = list(Z.loc[cl])
        radar.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=list(Z.columns) + [Z.columns[0]],
                                        fill="toself", name=res["names"][cl]))
    radar.update_layout(title="Radar chart of the centroids")
    U.plot(radar, "km_radar")

with tabs[4]:
    for c in ["smoker", "sex", "region", "bmi_category", "age_group"]:
        ct = pd.crosstab(data["segment"], data[c], normalize="index").reset_index().melt("segment")
        U.plot(px.bar(ct, x="segment", y="value", color=c, barmode="stack",
                      title=f"{c} inside each segment"), f"km_comp_{c}")
    U.plot(px.violin(data, x="segment", y="charges", color="segment", box=True,
                     title="Charges by segment"), "km_violin")

with tabs[5]:
    row = U.patient_form("km", with_charges=True)
    cl = ml.predict_cluster(res, row)
    st.metric("Segment", res["names"][cl])
    st.dataframe(prof[prof.cluster == cl].round(2))

with tabs[6]:
    U.export_section(res["exports"], "kmeans")
