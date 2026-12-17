# ml.py
# All the data handling and modelling code lives here (no streamlit in this file)
# so the same functions are used by the app pages and by export_powerbi.py.

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, calinski_harabasz_score, confusion_matrix, davies_bouldin_score,
    f1_score, log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error,
    median_absolute_error, precision_recall_curve, precision_score, r2_score, recall_score,
    roc_auc_score, roc_curve, silhouette_samples, silhouette_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42
DATA_PATH = Path(__file__).parent / "data" / "insurance.csv"
RAW_COLS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
NUM_COLS = ["age", "bmi", "children", "charges"]
CAT_COLS = ["sex", "smoker", "region"]
REGIONS = ["northeast", "northwest", "southeast", "southwest"]
BASE_FEATURES = ["age", "bmi", "children", "sex_male", "smoker_yes",
                 "region_northwest", "region_southeast", "region_southwest"]
ENG_FEATURES = ["bmi_obese", "smoker_obese", "smoker_bmi", "smoker_age", "age_sq"]
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


# ---------------------------------------------------------------- loading / quality
def load_data(source=None):
    """Read the csv. source can be a path, a file object, or None (uses data/insurance.csv)."""
    if source is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Could not find {DATA_PATH}. Put insurance.csv inside the data folder "
                "or upload it from the sidebar.")
        source = DATA_PATH
    df = pd.read_csv(source)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"These columns are missing from the file: {missing}")
    return df[RAW_COLS].copy()


def quality_report(raw):
    d = raw.copy()
    d.columns = [c.strip().lower() for c in d.columns]
    num = {c: pd.to_numeric(d[c], errors="coerce") for c in NUM_COLS}
    text = {c: d[c].astype(str).str.strip().str.lower() for c in CAT_COLS}
    invalid = {
        "age outside 0-120": int(((num["age"] < 0) | (num["age"] > 120)).sum()),
        "bmi outside 10-100": int(((num["bmi"] < 10) | (num["bmi"] > 100)).sum()),
        "negative children": int((num["children"] < 0).sum()),
        "charges <= 0": int((num["charges"] <= 0).sum()),
        "unknown sex value": int((~text["sex"].isin(["male", "female"])).sum()),
        "unknown smoker value": int((~text["smoker"].isin(["yes", "no"])).sum()),
        "unknown region value": int((~text["region"].isin(REGIONS)).sum()),
    }
    return {"rows": len(d), "cols": d.shape[1], "missing": d.isna().sum(),
            "duplicates": int(d.duplicated().sum()), "invalid": invalid}


def outlier_summary(df, cols=NUM_COLS, iqr_k=1.5, z_thresh=3.0):
    rows = []
    for c in cols:
        s = df[c].astype(float)
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
        z = np.abs(stats.zscore(s, nan_policy="omit"))
        out = (s < lo) | (s > hi)
        rows.append({"column": c, "Q1": q1, "Q3": q3, "IQR": iqr, "lower_bound": lo, "upper_bound": hi,
                     "iqr_outliers": int(out.sum()), "iqr_outliers_pct": round(100 * out.mean(), 2),
                     "zscore_outliers": int((z > z_thresh).sum()),
                     "skew": round(float(s.skew()), 3), "kurtosis": round(float(s.kurt()), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- cleaning
def clean_data(raw, drop_duplicates=True, impute=True, outlier_method="none",
               outlier_cols=("bmi",), iqr_k=1.5, z_thresh=3.0):
    """
    outlier_method: none, iqr_cap, iqr_remove or zscore_remove
    returns (clean dataframe, log) where log is a list of (step, rows_after, details)
    """
    log = []
    d = raw.copy()
    d.columns = [c.strip().lower() for c in d.columns]
    d = d[RAW_COLS].copy()
    log.append(("Initial data", len(d), "rows in the original file"))

    # tidy text columns
    for c in CAT_COLS:
        d[c] = d[c].astype(object).map(lambda v: v.strip().lower() if isinstance(v, str) else np.nan)
    d.loc[~d["sex"].isin(["male", "female"]), "sex"] = np.nan
    d.loc[~d["smoker"].isin(["yes", "no"]), "smoker"] = np.nan
    d.loc[~d["region"].isin(REGIONS), "region"] = np.nan

    # numeric columns, impossible values become NaN
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.loc[(d["age"] < 0) | (d["age"] > 120), "age"] = np.nan
    d.loc[(d["bmi"] < 10) | (d["bmi"] > 100), "bmi"] = np.nan
    d.loc[d["children"] < 0, "children"] = np.nan
    d.loc[d["charges"] <= 0, "charges"] = np.nan
    log.append(("Standardize and validate", len(d), "text cleaned, impossible values set to missing"))

    # never impute the target
    n0 = len(d)
    d = d.dropna(subset=["charges"])
    log.append(("Drop missing target", len(d), f"removed {n0 - len(d)} rows with no charges"))

    if drop_duplicates:
        n0 = len(d)
        d = d.drop_duplicates()
        log.append(("Drop duplicates", len(d), f"removed {n0 - len(d)} duplicated rows"))

    if impute:
        n_miss = int(d.isna().sum().sum())
        for c in ["age", "bmi", "children"]:
            d[c] = d[c].fillna(d[c].median())
        for c in CAT_COLS:
            d[c] = d[c].fillna(d[c].mode().iloc[0])
        log.append(("Impute missing values", len(d), f"filled {n_miss} cells (median / mode)"))
    else:
        n0 = len(d)
        d = d.dropna()
        log.append(("Drop rows with missing values", len(d), f"removed {n0 - len(d)} rows"))

    outlier_cols = [c for c in outlier_cols if c in NUM_COLS]
    if outlier_method != "none" and outlier_cols:
        n0 = len(d)
        if outlier_method == "iqr_cap":
            changed = 0
            for c in outlier_cols:
                q1, q3 = d[c].quantile(.25), d[c].quantile(.75)
                lo, hi = q1 - iqr_k * (q3 - q1), q3 + iqr_k * (q3 - q1)
                changed += int(((d[c] < lo) | (d[c] > hi)).sum())
                d[c] = d[c].clip(lo, hi)
            log.append(("Outliers: IQR capping", len(d), f"{changed} values clipped to the fences"))
        else:
            keep = pd.Series(True, index=d.index)
            for c in outlier_cols:
                if outlier_method == "iqr_remove":
                    q1, q3 = d[c].quantile(.25), d[c].quantile(.75)
                    keep &= d[c].between(q1 - iqr_k * (q3 - q1), q3 + iqr_k * (q3 - q1))
                elif outlier_method == "zscore_remove":
                    keep &= np.abs(stats.zscore(d[c])) <= z_thresh
            d = d[keep]
            log.append((f"Outliers: {outlier_method}", len(d), f"removed {n0 - len(d)} rows"))
    else:
        log.append(("Outliers", len(d), "nothing removed"))

    d["children"] = d["children"].round().astype(int)
    d = d.reset_index(drop=True)
    log.append(("Final clean data", len(d), "ready for modelling"))
    return d, log


# ---------------------------------------------------------------- preprocessing
def make_features(df, engineered=True):
    """Encoded feature matrix. Works for the whole table or a single row (text must be lowercase)."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"].astype(float)
    X["bmi"] = df["bmi"].astype(float)
    X["children"] = df["children"].astype(float)
    X["sex_male"] = (df["sex"] == "male").astype(int)
    X["smoker_yes"] = (df["smoker"] == "yes").astype(int)
    for r in REGIONS[1:]:
        X[f"region_{r}"] = (df["region"] == r).astype(int)
    if engineered:
        X["bmi_obese"] = (X["bmi"] >= 30).astype(int)
        X["smoker_obese"] = X["smoker_yes"] * X["bmi_obese"]
        X["smoker_bmi"] = X["smoker_yes"] * X["bmi"]
        X["smoker_age"] = X["smoker_yes"] * X["age"]
        X["age_sq"] = X["age"] ** 2
    return X


def add_descriptive_columns(df):
    d = df.copy()
    d["bmi_category"] = pd.cut(d["bmi"], [0, 18.5, 25, 30, 100], right=False,
                               labels=["Underweight", "Normal", "Overweight", "Obese"]).astype(str)
    d["age_group"] = pd.cut(d["age"], [0, 25, 35, 45, 55, 120], right=False,
                            labels=["18-24", "25-34", "35-44", "45-54", "55+"]).astype(str)
    d["log_charges"] = np.log(d["charges"])
    return d


def make_scaled_preview(X, method="standard"):
    return pd.DataFrame(SCALERS[method]().fit_transform(X), columns=X.columns, index=X.index)


def compute_vif(X):
    """VIF by hand: regress every column on the others."""
    Xv = X.astype(float)
    out = []
    for c in Xv.columns:
        y = Xv[c].values
        A = np.column_stack([np.ones(len(Xv)), Xv.drop(columns=[c]).values])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        ss_res = np.sum((y - A @ beta) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        out.append({"feature": c, "VIF": round(1 / (1 - r2), 3) if r2 < 0.999999 else np.inf})
    return pd.DataFrame(out).sort_values("VIF", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- inference
def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    m, se = x.mean(), stats.sem(x)
    h = se * stats.t.ppf((1 + conf) / 2, len(x) - 1)
    return m, m - h, m + h


def two_group_tests(df, group_col, value_col="charges"):
    parts = [(n, g[value_col].values) for n, g in df.groupby(group_col)]
    names = [p[0] for p in parts]
    a, b = parts[0][1], parts[1][1]
    welch = stats.ttest_ind(a, b, equal_var=False)
    student = stats.ttest_ind(a, b, equal_var=True)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    lev = stats.levene(a, b)
    table = pd.DataFrame([
        {"test": "Welch t-test", "statistic": welch.statistic, "p_value": welch.pvalue},
        {"test": "Student t-test", "statistic": student.statistic, "p_value": student.pvalue},
        {"test": "Mann-Whitney U", "statistic": mw.statistic, "p_value": mw.pvalue},
        {"test": "Levene (equal variance)", "statistic": lev.statistic, "p_value": lev.pvalue},
    ])
    return table, names, {"cohen_d": cohen_d(a, b), "mean_a": a.mean(), "mean_b": b.mean()}


def anova_kruskal(df, group_col, value_col="charges"):
    groups = [g[value_col].values for _, g in df.groupby(group_col)]
    f = stats.f_oneway(*groups)
    k = stats.kruskal(*groups)
    grand = df[value_col].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((df[value_col] - grand) ** 2).sum()
    return pd.DataFrame([
        {"test": "One-way ANOVA", "statistic": f.statistic, "p_value": f.pvalue, "eta_squared": ss_between / ss_total},
        {"test": "Kruskal-Wallis", "statistic": k.statistic, "p_value": k.pvalue, "eta_squared": np.nan},
    ])


def chi_square(df, a, b):
    ct = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return ct, {"chi2": chi2, "p_value": p, "dof": dof, "cramers_v": v}


def normality_table(df, cols=("age", "bmi", "charges")):
    rows = []
    for c in cols:
        s = df[c]
        sh = stats.shapiro(s.sample(min(len(s), 5000), random_state=RANDOM_STATE))
        dag = stats.normaltest(s)
        rows.append({"column": c, "skew": s.skew(), "kurtosis": s.kurt(), "shapiro_p": sh.pvalue,
                     "dagostino_p": dag.pvalue, "looks_normal": "yes" if sh.pvalue > .05 else "no"})
    return pd.DataFrame(rows)


def correlation_tests(df, target="charges", cols=("age", "bmi", "children")):
    rows = []
    for c in cols:
        pr, sp = stats.pearsonr(df[c], df[target]), stats.spearmanr(df[c], df[target])
        rows.append({"feature": c, "pearson_r": pr[0], "pearson_p": pr[1],
                     "spearman_rho": sp[0], "spearman_p": sp[1]})
    return pd.DataFrame(rows)


def bootstrap_ci(x, stat=np.mean, n_boot=2000, conf=0.95, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    boots = np.array([stat(rng.choice(x, len(x), replace=True)) for _ in range(n_boot)])
    a = (1 - conf) / 2
    return stat(x), np.quantile(boots, a), np.quantile(boots, 1 - a)


# ---------------------------------------------------------------- linear regression
def reg_metrics(y, p, n_feat):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    r2 = r2_score(y, p)
    adj = 1 - (1 - r2) * (n - 1) / max(n - n_feat - 1, 1)
    return {"R2": r2, "Adj_R2": adj, "MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))), "MedAE": median_absolute_error(y, p),
            "MAPE_pct": float(np.mean(np.abs((y - p) / y)) * 100)}


def _linear_models():
    alphas = np.logspace(-3, 3, 9)
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"alpha": alphas}),
        "Lasso": (Lasso(max_iter=50000, tol=1e-3), {"alpha": alphas}),
        "ElasticNet": (ElasticNet(max_iter=50000, tol=1e-3),
                       {"alpha": np.logspace(-3, 2, 6), "l1_ratio": [0.2, 0.8]}),
    }


def _feature_set(df, name):
    if name == "base":
        return make_features(df, False)
    if name == "engineered":
        return make_features(df, True)
    if name == "poly2":
        # polynomial terms on the original columns plus the obesity flag
        return make_features(df, True)[BASE_FEATURES + ["bmi_obese"]]
    raise ValueError(name)


def _linear_pipe(fs, est, scaler, log_target):
    steps = []
    if fs == "poly2":
        steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
    steps += [("scale", SCALERS[scaler]()), ("model", est)]
    pipe = Pipeline(steps)
    if log_target:
        wrapped = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1,
                                             check_inverse=False)
        return wrapped, "regressor__model__"
    return pipe, "model__"


def train_linear(df, test_size=0.2, seed=RANDOM_STATE, scaler="standard", cv_folds=5,
                 feature_sets=("base", "engineered", "poly2"), try_log=True):
    y = df["charges"].values
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
    df_tr, df_te = df.iloc[tr], df.iloc[te]
    y_tr, y_te = y[tr], y[te]
    kf = KFold(cv_folds, shuffle=True, random_state=seed)

    # plain model with no tricks, used as the reference point
    Xb_tr, Xb_te = _feature_set(df_tr, "base"), _feature_set(df_te, "base")
    base = Pipeline([("scale", SCALERS[scaler]()), ("model", LinearRegression())]).fit(Xb_tr, y_tr)
    baseline = reg_metrics(y_te, base.predict(Xb_te), Xb_tr.shape[1])

    # model selection uses cross-validation on the training part only
    rows, best = [], None
    for fs in feature_sets:
        Xtr = _feature_set(df_tr, fs)
        for log_t in ([False, True] if try_log else [False]):
            for mname, (est, grid) in _linear_models().items():
                model, prefix = _linear_pipe(fs, est, scaler, log_t)
                gs = GridSearchCV(model, {prefix + k: v for k, v in grid.items()},
                                  cv=kf, scoring="r2", n_jobs=-1)
                gs.fit(Xtr, y_tr)
                rows.append({"features": fs, "log_target": log_t, "model": mname,
                             "cv_R2": gs.best_score_,
                             "cv_R2_std": gs.cv_results_["std_test_score"][gs.best_index_],
                             "best_params": {k.split("__")[-1]: round(float(v), 6)
                                             for k, v in gs.best_params_.items()}})
                if best is None or gs.best_score_ > best[0]:
                    best = (gs.best_score_, gs, fs, log_t, mname)
    search = pd.DataFrame(rows).sort_values("cv_R2", ascending=False).reset_index(drop=True)
    _, gs, fs, log_t, mname = best
    fitted = gs.best_estimator_

    X_all = _feature_set(df, fs)
    pred_all = fitted.predict(X_all)
    pred_tr, pred_te = pred_all[tr], pred_all[te]

    inner = fitted.regressor_ if hasattr(fitted, "regressor_") else fitted
    coef = inner.named_steps["model"].coef_
    names = (inner.named_steps["poly"].get_feature_names_out(list(X_all.columns))
             if "poly" in inner.named_steps else list(X_all.columns))
    coefs = pd.DataFrame({"feature": names, "coef_scaled": coef, "abs_coef": np.abs(coef)}) \
        .sort_values("abs_coef", ascending=False).reset_index(drop=True)
    n_feat = len(coef)

    m_tr, m_te = reg_metrics(y_tr, pred_tr, n_feat), reg_metrics(y_te, pred_te, n_feat)
    cv_all = cross_val_predict(fitted, X_all, y, cv=kf)
    m_cv = reg_metrics(y, cv_all, n_feat)

    resid = y_te - pred_te
    rho, rho_p = stats.spearmanr(np.abs(resid), pred_te)
    diag = {"shapiro_p": float(stats.shapiro(resid).pvalue), "resid_skew": float(stats.skew(resid)),
            "hetero_rho": float(rho), "hetero_p": float(rho_p), "resid_mean": float(resid.mean())}

    preds = df[["age", "sex", "bmi", "children", "smoker", "region"]].copy()
    preds["split"] = "train"
    preds.loc[preds.index[te], "split"] = "test"
    preds["actual"] = y
    preds["predicted"] = pred_all
    preds["residual"] = preds["actual"] - preds["predicted"]
    preds["abs_error"] = preds["residual"].abs()
    preds["pct_error"] = preds["abs_error"] / preds["actual"] * 100
    preds["cv_predicted"] = cv_all

    metrics_df = pd.DataFrame([{"set": "Baseline (test)", **baseline}, {"set": "Train", **m_tr},
                               {"set": "Test", **m_te}, {"set": "CV (all data)", **m_cv}])
    return {
        "model": fitted, "feature_set": fs, "log_target": log_t, "model_name": mname,
        "best_params": search.iloc[0]["best_params"], "search": search,
        "metrics": {"baseline": baseline, "train": m_tr, "test": m_te, "cv": m_cv},
        "coefs": coefs, "preds": preds, "diag": diag, "n_features": n_feat,
        "vif": compute_vif(make_features(df, False)),
        "exports": {"linear_predictions.csv": preds, "linear_metrics.csv": metrics_df,
                    "linear_coefficients.csv": coefs,
                    "linear_model_search.csv": search.assign(best_params=search["best_params"].astype(str))},
    }


def predict_linear(res, row):
    d = pd.DataFrame([row])
    for c in CAT_COLS:
        d[c] = d[c].astype(str).str.lower()
    return float(res["model"].predict(_feature_set(d, res["feature_set"]))[0])


# ---------------------------------------------------------------- logistic regression
def build_classification_data(df, target="high_cost", pct=50, use_charges=True):
    info = {"target": target}
    if target == "high_cost":
        thr = float(df["charges"].quantile(pct / 100))
        y = (df["charges"] > thr).astype(int)
        Xb, Xe = make_features(df, False), make_features(df, True)
        info.update(threshold=thr, labels=("Normal cost", "High cost"),
                    desc=f"high cost = charges above {thr:,.0f} (percentile {pct})")
    elif target == "smoker":
        y = (df["smoker"] == "yes").astype(int)
        Xb = make_features(df, False).drop(columns=["smoker_yes"])
        Xe = make_features(df, True).drop(columns=["smoker_yes", "smoker_obese", "smoker_bmi", "smoker_age"])
        if use_charges:
            Xb["charges"] = df["charges"]
            Xe["charges"] = df["charges"]
            Xe["log_charges"] = np.log(df["charges"])
            Xe["charges_per_age"] = df["charges"] / df["age"]
        info.update(labels=("Non-smoker", "Smoker"), desc="is a smoker")
    else:
        raise ValueError(target)
    return Xb, Xe, y, info


def cls_metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Balanced_Acc": balanced_accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, prob), "PR_AUC": average_precision_score(y, prob),
            "Log_Loss": log_loss(y, prob), "Brier": brier_score_loss(y, prob),
            "MCC": matthews_corrcoef(y, pred)}


def best_threshold(y, prob, objective="f1"):
    ths = np.round(np.linspace(0.05, 0.95, 91), 2)
    fn = {"f1": f1_score, "accuracy": accuracy_score, "balanced_accuracy": balanced_accuracy_score}[objective]
    scores = [fn(y, (prob >= t).astype(int)) for t in ths]
    top = max(scores)
    ties = [t for t, s in zip(ths, scores) if s >= top - 1e-12]
    return float(min(ties, key=lambda t: abs(t - 0.5)))   # closest to 0.5 if several are equal


def _logit_pipe(fs, scaler):
    steps = []
    if fs == "poly2":
        steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
    steps += [("scale", SCALERS[scaler]()), ("model", LogisticRegression(max_iter=10000))]
    return Pipeline(steps)


def train_logistic(df, target="high_cost", pct=50, use_charges=True, test_size=0.2,
                   seed=RANDOM_STATE, scaler="standard", cv_folds=5, objective="f1"):
    Xb, Xe, y, info = build_classification_data(df, target, pct, use_charges)
    y = y.values
    tr, te = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed, stratify=y)
    skf = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)
    sets = {"base": Xb, "engineered": Xe, "poly2": Xe}
    grid = {"model__C": np.logspace(-3, 3, 13), "model__class_weight": [None, "balanced"]}

    rows, best = [], None
    for fs, X in sets.items():
        gs = GridSearchCV(_logit_pipe(fs, scaler), grid, cv=skf, scoring="roc_auc", n_jobs=-1)
        gs.fit(X.iloc[tr], y[tr])
        cv_pred = cross_val_predict(gs.best_estimator_, X.iloc[tr], y[tr], cv=skf)
        rows.append({"features": fs, "cv_ROC_AUC": gs.best_score_,
                     "cv_Accuracy": accuracy_score(y[tr], cv_pred),
                     "C": float(gs.best_params_["model__C"]),
                     "class_weight": str(gs.best_params_["model__class_weight"])})
        if best is None or gs.best_score_ > best[0]:
            best = (gs.best_score_, gs, fs, X)
    search = pd.DataFrame(rows).sort_values("cv_ROC_AUC", ascending=False).reset_index(drop=True)
    _, gs, fs, X_best = best
    model = gs.best_estimator_

    # threshold is picked from out-of-fold probabilities on the training data
    oof = cross_val_predict(model, X_best.iloc[tr], y[tr], cv=skf, method="predict_proba")[:, 1]
    thr = best_threshold(y[tr], oof, objective)
    prob_all = model.predict_proba(X_best)[:, 1]
    prob_tr, prob_te = prob_all[tr], prob_all[te]

    base = _logit_pipe("base", scaler).fit(Xb.iloc[tr], y[tr])
    base_m = cls_metrics(y[te], base.predict_proba(Xb.iloc[te])[:, 1], 0.5)
    m_te, m_te_05 = cls_metrics(y[te], prob_te, thr), cls_metrics(y[te], prob_te, 0.5)
    m_tr = cls_metrics(y[tr], prob_tr, thr)
    cv_prob = cross_val_predict(model, X_best, y, cv=skf, method="predict_proba")[:, 1]
    m_cv = cls_metrics(y, cv_prob, thr)

    fpr, tpr, roc_th = roc_curve(y[te], prob_te)
    prec, rec, _ = precision_recall_curve(y[te], prob_te)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_th})
    pr_df = pd.DataFrame({"precision": prec, "recall": rec})
    cm = confusion_matrix(y[te], (prob_te >= thr).astype(int))
    cm_df = pd.DataFrame([
        {"actual": "Negative", "predicted": "Negative", "count": int(cm[0, 0]), "type": "TN"},
        {"actual": "Negative", "predicted": "Positive", "count": int(cm[0, 1]), "type": "FP"},
        {"actual": "Positive", "predicted": "Negative", "count": int(cm[1, 0]), "type": "FN"},
        {"actual": "Positive", "predicted": "Positive", "count": int(cm[1, 1]), "type": "TP"}])
    keep = ("Accuracy", "Precision", "Recall", "F1")
    sweep = pd.DataFrame([{"threshold": t, **{k: v for k, v in cls_metrics(y[te], prob_te, t).items() if k in keep}}
                          for t in np.round(np.linspace(0.05, 0.95, 37), 3)])

    names = (model.named_steps["poly"].get_feature_names_out(list(X_best.columns))
             if "poly" in model.named_steps else list(X_best.columns))
    coef = model.named_steps["model"].coef_[0]
    coefs = pd.DataFrame({"feature": names, "coef_scaled": coef, "odds_ratio_per_SD": np.exp(coef),
                          "abs_coef": np.abs(coef)}).sort_values("abs_coef", ascending=False).reset_index(drop=True)

    preds = df[["age", "sex", "bmi", "children", "smoker", "region", "charges"]].copy()
    preds["split"] = "train"
    preds.loc[preds.index[te], "split"] = "test"
    preds["actual"] = y
    preds["probability"] = prob_all
    preds["predicted"] = (prob_all >= thr).astype(int)
    preds["correct"] = (preds["actual"] == preds["predicted"]).astype(int)
    preds["outcome"] = np.select(
        [(preds.actual == 1) & (preds.predicted == 1), (preds.actual == 0) & (preds.predicted == 0),
         (preds.actual == 0) & (preds.predicted == 1)], ["TP", "TN", "FP"], "FN")

    metrics_df = pd.DataFrame([{"set": "Baseline (test @0.5)", **base_m}, {"set": "Train", **m_tr},
                               {"set": "Test", **m_te}, {"set": "Test @0.5", **m_te_05},
                               {"set": "CV (all data)", **m_cv}])
    return {
        "model": model, "feature_set": fs, "feature_names": list(X_best.columns), "info": info,
        "target": target, "threshold": thr, "objective": objective, "search": search,
        "metrics": {"baseline": base_m, "train": m_tr, "test": m_te, "test_05": m_te_05, "cv": m_cv},
        "coefs": coefs, "roc": roc_df, "pr": pr_df, "cm": cm, "sweep": sweep, "preds": preds,
        "y_test": y[te], "prob_test": prob_te, "use_charges": use_charges, "pct": pct,
        "exports": {"logistic_predictions.csv": preds, "logistic_metrics.csv": metrics_df,
                    "logistic_roc.csv": roc_df, "logistic_pr.csv": pr_df,
                    "logistic_confusion.csv": cm_df, "logistic_coefficients.csv": coefs,
                    "logistic_threshold_sweep.csv": sweep, "logistic_model_search.csv": search},
    }


def _single_row_features(d, res):
    """Build the same columns the logistic model was trained on, for one new row."""
    engineered = res["feature_set"] != "base"
    X = make_features(d, engineered)
    if res["target"] == "smoker":
        drop = ["smoker_yes", "smoker_obese", "smoker_bmi", "smoker_age"]
        X = X.drop(columns=[c for c in drop if c in X.columns])
        if res["use_charges"]:
            X["charges"] = d["charges"].astype(float)
            if engineered:
                X["log_charges"] = np.log(X["charges"])
                X["charges_per_age"] = X["charges"] / X["age"]
    return X[res["feature_names"]]


def predict_logistic(res, row):
    d = pd.DataFrame([row])
    for c in CAT_COLS:
        d[c] = d[c].astype(str).str.lower()
    return float(res["model"].predict_proba(_single_row_features(d, res))[0, 1])


# ---------------------------------------------------------------- k-means
CLUSTER_FEATURE_OPTIONS = ["age", "bmi", "children", "charges", "log_charges", "smoker_yes", "sex_male",
                           "bmi_obese", "region_northwest", "region_southeast", "region_southwest"]
DEFAULT_CLUSTER_FEATURES = ["age", "bmi", "log_charges", "smoker_yes"]


def cluster_matrix(df, features):
    X = make_features(df, True)
    X["charges"] = df["charges"].astype(float)
    X["log_charges"] = np.log(df["charges"].astype(float))
    return X[list(features)]


def kmeans_scan(Xs, kmin=2, kmax=10, n_init=30, seed=RANDOM_STATE):
    rows = []
    for k in range(kmin, kmax + 1):
        km = KMeans(k, n_init=n_init, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Xs, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(Xs, km.labels_),
                     "davies_bouldin": davies_bouldin_score(Xs, km.labels_)})
    return pd.DataFrame(rows)


def elbow_k(scan):
    # point furthest from the straight line between the first and last inertia values
    x = scan["k"].values.astype(float)
    y = scan["inertia"].values
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    dist = np.abs(yn - (yn[0] + (yn[-1] - yn[0]) * xn))
    return int(x[np.argmax(dist)])


def auto_k(scan):
    # average rank over silhouette, calinski-harabasz and davies-bouldin
    r = (scan["silhouette"].rank(ascending=False) + scan["calinski_harabasz"].rank(ascending=False)
         + scan["davies_bouldin"].rank(ascending=True)) / 3
    return int(scan.loc[r.idxmin(), "k"])


def kmeans_stability(Xs, k, n_boot=30, n_init=10, seed=RANDOM_STATE):
    ref = KMeans(k, n_init=30, random_state=seed).fit(Xs)
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        s = rng.choice(len(Xs), len(Xs), replace=True)
        km = KMeans(k, n_init=n_init, random_state=int(rng.integers(1_000_000))).fit(Xs[s])
        aris.append(adjusted_rand_score(ref.labels_, km.predict(Xs)))
    return float(np.mean(aris)), float(np.std(aris))


def _cluster_names(full):
    k = full["cluster"].nunique()
    tiers = {2: ["Low cost", "High cost"], 3: ["Low cost", "Mid cost", "High cost"],
             4: ["Low cost", "Mid cost", "Upper mid", "High cost"]}
    names = {}
    for c in range(k):
        g = full[full["cluster"] == c]
        tag = tiers.get(k, [f"Tier {i + 1}" for i in range(k)])[c]
        extra = []
        smoke = (g["smoker"] == "yes").mean()
        if smoke > .6:
            extra.append("smokers")
        elif smoke < .1:
            extra.append("non-smokers")
        if g["age"].mean() >= 46:
            extra.append("older")
        elif g["age"].mean() <= 32:
            extra.append("younger")
        if (g["bmi"] >= 30).mean() > .65:
            extra.append("obese")
        names[c] = f"{c}: {tag}" + (f" ({', '.join(extra)})" if extra else "")
    return names


def run_kmeans(df, features=tuple(DEFAULT_CLUSTER_FEATURES), k=None, kmin=2, kmax=10,
               scaler="standard", n_init=50, seed=RANDOM_STATE, n_boot=30):
    X = cluster_matrix(df, features)
    sc = SCALERS[scaler]()
    Xs = sc.fit_transform(X)
    scan = kmeans_scan(Xs, kmin, kmax, n_init=max(10, n_init // 2), seed=seed)
    k_auto, k_elbow = auto_k(scan), elbow_k(scan)
    k_use = int(k) if k else k_auto
    km = KMeans(k_use, n_init=n_init, random_state=seed).fit(Xs)

    # renumber clusters so 0 is the cheapest group
    order = pd.Series(df["charges"].values).groupby(km.labels_).mean().sort_values().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in km.labels_])
    centers = pd.DataFrame(sc.inverse_transform(km.cluster_centers_[order]), columns=list(features))
    centers.insert(0, "cluster", range(k_use))

    pca = PCA(2, random_state=seed)
    pcs = pca.fit_transform(Xs)
    full = add_descriptive_columns(df)
    full["cluster"] = labels
    full["pca1"], full["pca2"] = pcs[:, 0], pcs[:, 1]
    full["silhouette"] = silhouette_samples(Xs, labels)
    names = _cluster_names(full)
    full["segment"] = full["cluster"].map(names)

    prof = full.groupby("cluster").agg(
        customers=("charges", "size"), avg_age=("age", "mean"), avg_bmi=("bmi", "mean"),
        avg_children=("children", "mean"), avg_charges=("charges", "mean"),
        median_charges=("charges", "median"), total_charges=("charges", "sum"),
        smoker_rate=("smoker", lambda s: (s == "yes").mean()),
        male_rate=("sex", lambda s: (s == "male").mean()),
        obese_rate=("bmi", lambda s: (s >= 30).mean()),
        avg_silhouette=("silhouette", "mean")).reset_index()
    prof["share_pct"] = prof["customers"] / prof["customers"].sum() * 100
    prof.insert(1, "segment", prof["cluster"].map(names))

    stab = kmeans_stability(Xs, k_use, n_boot=n_boot, seed=seed) if n_boot else (np.nan, np.nan)
    metrics = {"silhouette": float(silhouette_score(Xs, labels)),
               "calinski_harabasz": float(calinski_harabasz_score(Xs, labels)),
               "davies_bouldin": float(davies_bouldin_score(Xs, labels)),
               "inertia": float(km.inertia_), "stability_ARI": stab[0], "stability_ARI_std": stab[1]}
    scan_out = scan.assign(chosen=scan["k"] == k_use)
    return {
        "kmeans": km, "scaler": sc, "features": list(features), "k": k_use, "k_auto": k_auto,
        "k_elbow": k_elbow, "scan": scan_out, "labels": labels, "profile": prof, "centers": centers,
        "data": full, "metrics": metrics, "pca_var": pca.explained_variance_ratio_, "order": order,
        "names": names,
        "exports": {"kmeans_clusters.csv": full, "kmeans_profiles.csv": prof,
                    "kmeans_scan.csv": scan_out, "kmeans_centroids.csv": centers},
    }


def predict_cluster(res, row):
    d = pd.DataFrame([row])
    for c in CAT_COLS:
        d[c] = d[c].astype(str).str.lower()
    X = cluster_matrix(d, res["features"])
    raw_label = res["kmeans"].predict(res["scaler"].transform(X))[0]
    return int(res["order"].index(raw_label))


# ---------------------------------------------------------------- export for power bi
def export_all(df_clean, outdir="powerbi_exports"):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    lin, log, km = train_linear(df_clean), train_logistic(df_clean), run_kmeans(df_clean)
    tables = {"cleaned_data.csv": add_descriptive_columns(df_clean)}
    for r in (lin, log, km):
        tables.update(r["exports"])
    for name, t in tables.items():
        t.to_csv(out / name, index=False, encoding="utf-8-sig")
    return {"linear": lin, "logistic": log, "kmeans": km, "tables": list(tables)}
