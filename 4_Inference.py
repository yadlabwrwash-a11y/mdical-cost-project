import itertools

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import ml
import st_utils as U

U.setup("Inference", "Hypothesis tests, confidence intervals and effect sizes")
df, _ = U.get_clean()
alpha = st.sidebar.select_slider("Significance level (alpha)", [0.01, 0.05, 0.10], value=0.05)


def verdict(p):
    if p < alpha:
        return f"p = {p:.2e}, below alpha. We reject H0: the difference is statistically significant."
    return f"p = {p:.3f}, not below alpha. There is not enough evidence to reject H0."


tabs = st.tabs(["Normality", "Smoker", "Sex", "Region and children", "Chi-square", "Correlation", "OLS and CI"])

with tabs[0]:
    st.markdown("H0: the variable is normally distributed. Charges is clearly skewed, so non-parametric tests "
                "are shown next to the parametric ones.")
    st.dataframe(ml.normality_table(df).round(4))
    col = st.selectbox("QQ plot for", ["age", "bmi", "charges"], index=2)
    (osm, osr), (slope, intercept, _) = stats.probplot(df[col], dist="norm")
    fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", name="data"),
                     go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="normal line")])
    fig.update_layout(title=f"QQ plot of {col}", xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles")
    U.plot(fig, "inf_qq")

with tabs[1]:
    st.markdown("H0: mean charges of smokers and non-smokers are equal. H1: they are different.")
    tests, names, eff = ml.two_group_tests(df, "smoker")
    st.dataframe(tests.round(6))
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Mean charges ({names[0]})", f"${eff['mean_a']:,.0f}")
    c2.metric(f"Mean charges ({names[1]})", f"${eff['mean_b']:,.0f}")
    c3.metric("Cohen's d", f"{eff['cohen_d']:.2f}", help="0.2 small, 0.5 medium, 0.8 large")
    st.write(verdict(tests.loc[0, "p_value"]))
    rows = []
    for name, g in df.groupby("smoker"):
        m, lo, hi = ml.mean_ci(g.charges)
        _, blo, bhi = ml.bootstrap_ci(g.charges.values, n_boot=1000)
        rows.append({"group": name, "mean": m, "t_ci_low": lo, "t_ci_high": hi, "boot_ci_low": blo, "boot_ci_high": bhi})
    ci = pd.DataFrame(rows)
    st.dataframe(ci.round(0))
    fig = go.Figure(go.Scatter(x=ci["group"], y=ci["mean"], mode="markers", marker_size=12,
                               error_y=dict(type="data", symmetric=False, array=ci.t_ci_high - ci["mean"],
                                            arrayminus=ci["mean"] - ci.t_ci_low)))
    fig.update_layout(title="Mean charges with 95% confidence interval")
    U.plot(fig, "inf_ci")

with tabs[2]:
    st.markdown("H0: mean charges of men and women are equal.")
    tests, names, eff = ml.two_group_tests(df, "sex")
    st.dataframe(tests.round(6))
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Mean charges ({names[0]})", f"${eff['mean_a']:,.0f}")
    c2.metric(f"Mean charges ({names[1]})", f"${eff['mean_b']:,.0f}")
    c3.metric("Cohen's d", f"{eff['cohen_d']:.3f}")
    st.write(verdict(tests.loc[0, "p_value"]))
    st.caption("Look at the effect size too. A significant p-value with a tiny Cohen's d is not a big difference.")

with tabs[3]:
    for g in ["region", "children"]:
        st.markdown(f"#### charges by {g}")
        an = ml.anova_kruskal(df, g)
        st.dataframe(an.round(6))
        st.write(verdict(an.loc[0, "p_value"]))
        U.plot(px.box(df.assign(**{g: df[g].astype(str)}), x=g, y="charges", color=g), f"inf_anova_{g}")
    st.markdown("#### Tukey HSD for region")
    try:
        parts = [(n, x.charges.values) for n, x in df.groupby("region")]
        th = stats.tukey_hsd(*[p[1] for p in parts])
        rows = [{"A": parts[i][0], "B": parts[j][0], "mean_diff": parts[i][1].mean() - parts[j][1].mean(),
                 "p_value": th.pvalue[i, j], "significant": th.pvalue[i, j] < alpha}
                for i, j in itertools.combinations(range(len(parts)), 2)]
        st.dataframe(pd.DataFrame(rows).round(4))
    except Exception as e:
        st.warning(f"Tukey HSD needs scipy 1.8 or newer ({e})")

with tabs[4]:
    for a, b in [("smoker", "sex"), ("smoker", "region")]:
        ct, r = ml.chi_square(df, a, b)
        st.markdown(f"#### {a} and {b}")
        c1, c2 = st.columns(2)
        c1.dataframe(ct)
        c2.dataframe(pd.Series(r, name="value").to_frame().round(5))
        st.write(verdict(r["p_value"]) + f" Cramer's V = {r['cramers_v']:.3f}.")
        U.plot(px.imshow(ct.div(ct.sum(axis=1), axis=0).round(3), text_auto=True, color_continuous_scale="Teal",
                         title=f"Row proportions: {a} by {b}"), f"inf_chi_{a}_{b}")

with tabs[5]:
    ct = ml.correlation_tests(df)
    st.dataframe(ct.round(6))
    for _, r in ct.iterrows():
        st.write(f"**{r.feature}**: Pearson r = {r.pearson_r:.3f}. {verdict(r.pearson_p)}")
    st.caption("Spearman is useful here because charges is skewed and the relationships are not perfectly linear.")

with tabs[6]:
    st.markdown("#### OLS summary")
    try:
        import statsmodels.api as sm
        X = sm.add_constant(ml.make_features(df, True).astype(float))
        fit = sm.OLS(df.charges, X).fit(cov_type="HC3")
        st.code(fit.summary().as_text())
        st.caption("Robust (HC3) standard errors are used because the variance of charges is not constant.")
    except ImportError:
        st.warning("Install statsmodels to see the OLS summary: pip install statsmodels")
    st.markdown("#### Confidence interval for the mean of charges")
    m, lo, hi = ml.mean_ci(df.charges)
    bm, blo, bhi = ml.bootstrap_ci(df.charges.values)
    st.dataframe(pd.DataFrame({"method": ["t interval", "bootstrap"], "mean": [m, bm],
                               "low": [lo, blo], "high": [hi, bhi]}).round(1))
