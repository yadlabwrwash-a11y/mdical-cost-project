import pandas as pd
import plotly.express as px
import streamlit as st

import st_utils as U

U.setup("Medical Cost Analytics", "Data cleaning, inference and three models on the Medical Cost Personal dataset")
raw = U.get_raw()
df, log = U.get_clean()

st.markdown("""
The goal of this project is to understand what drives medical insurance charges and to build three models on top of it:

- **Linear Regression** to predict the charges of a customer
- **Logistic Regression** to classify customers (high cost customer, or smoker)
- **K-Means** to split customers into segments

Use the pages in the sidebar from top to bottom. Each page uses the cleaned data and the settings chosen on the
Data Cleaning and Preprocessing pages.
""")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows (raw)", f"{len(raw):,}")
c2.metric("Rows (clean)", f"{len(df):,}")
c3.metric("Average charges", f"${df.charges.mean():,.0f}")
c4.metric("Smokers", f"{(df.smoker == 'yes').mean():.1%}")
c5.metric("Average BMI", f"{df.bmi.mean():.1f}")

st.subheader("Pages")
st.table(pd.DataFrame({
    "Page": ["Data Overview", "Data Cleaning", "Preprocessing", "Inference", "Linear Regression",
             "Logistic Regression", "KMeans", "PowerBI Export"],
    "What it does": [
        "Exploratory analysis: statistics, distributions, relationships, correlation",
        "Missing values, duplicates, invalid values and four outlier methods, with before/after",
        "Encoding, feature engineering, log transform, scaling, VIF and the train/test split",
        "Normality, t-tests, ANOVA, chi-square, correlation tests, confidence intervals, OLS",
        "Searches over feature sets and regularized models, then diagnostics and a predictor",
        "Tunes C and class weight, picks a threshold, ROC and PR curves, and a predictor",
        "Chooses k with four metrics, checks stability, PCA view, segment profiles",
        "Exports every table needed for the Power BI dashboards"]}).set_index("Page"))

with st.expander("Data dictionary", expanded=True):
    st.table(pd.DataFrame({
        "Column": ["age", "sex", "bmi", "children", "smoker", "region", "charges"],
        "Type": ["integer", "category", "float", "integer", "category", "category", "float (target)"],
        "Description": ["Age of the policy holder", "male or female", "Body mass index (30 or more means obese)",
                        "Number of covered children", "Smoker: yes or no", "Residential area in the US (4 regions)",
                        "Medical insurance cost in dollars"]}).set_index("Column"))

st.subheader("Quick look")
st.dataframe(df.head(10))
fig = px.scatter(df, x="age", y="charges", color="smoker", opacity=.7,
                 title="Charges by age: smokers sit in a much higher band")
U.plot(fig, key="home_scatter")
