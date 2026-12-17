# Medical Cost Analytics

Streamlit app for the Medical Cost Personal dataset: data cleaning, preprocessing, statistical inference and
three models (linear regression, logistic regression, k-means) with exports for Power BI.

## Run it in VS Code (Windows)

1. Install **Python 3.10+** (tick "Add Python to PATH") and **VS Code** with the **Python** extension.
2. Unzip the project, then in VS Code use **File > Open Folder** and pick the `project` folder.
3. Download `insurance.csv` from Kaggle (Medical Cost Personal Datasets) and put it in the `data` folder.
   You can also upload it from the sidebar inside the app.
4. Open a terminal in VS Code (**Terminal > New Terminal**) and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell blocks the activation script, run this once and try again:
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
   If VS Code asks "We noticed a new environment", click **Yes**. Otherwise press `Ctrl+Shift+P`,
   choose **Python: Select Interpreter** and pick the one inside `.venv`.
5. Install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
6. Start the app, either from the terminal:
   ```
   python -m streamlit run app.py
   ```
   or press **F5** and pick **Run Streamlit app** (the launch config is in `.vscode/launch.json`).
7. The browser opens on http://localhost:8501. Stop the app with `Ctrl+C` in the terminal.

The first time you open the Linear or Logistic page the models are trained (around 20 seconds), after that
the results are cached.

Tip: if the project sits inside a OneDrive folder, pause syncing or keep `.venv` outside of it, because the
virtual environment has thousands of small files.

## Power BI files

Either open the **Power BI Export** page in the app, or run `python export_powerbi.py`.
Both create the csv files used in `powerbi_guide.md`.

## Project layout

```
app.py                      home page
pages/1_Data_Overview.py    exploratory analysis
pages/2_Data_Cleaning.py    missing values, duplicates, invalid values, 4 outlier methods
pages/3_Preprocessing.py    encoding, feature engineering, log target, scaling, VIF, split
pages/4_Inference.py        t-tests, ANOVA + Tukey, chi-square, correlation tests, CI, OLS
pages/5_Linear_Regression.py
pages/6_Logistic_Regression.py
pages/7_KMeans.py
pages/8_PowerBI_Export.py
ml.py                       data and model code (no streamlit)
st_utils.py                 theme, caching and small helpers
export_powerbi.py           command line export
.streamlit/config.toml      colors
.vscode/                    launch and task settings
```

## Notes on model quality

- Every choice (features, regularization, log target, k, threshold) is made with cross-validation on the training
  rows. The test set is only used for the final numbers.
- The biggest gain for the linear model comes from the interaction features (smoker x obese and friends).
- For the logistic model the default target is "high cost customer". The "smoker" target gets very accurate
  when charges is used as a feature, but that works backwards in time (see the warning in the app).

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized | use `python -m streamlit run app.py` |
| ModuleNotFoundError | the virtual environment is not active, or run the pip install command again |
| "Could not find data/insurance.csv" | put the csv in `data/` or upload it from the sidebar |
| Page looks white | make sure you start the app from the project folder so `.streamlit/config.toml` is found |
