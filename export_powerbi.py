# Creates all the Power BI csv files without opening streamlit.
#   python export_powerbi.py                 uses data/insurance.csv
#   python export_powerbi.py some_file.csv   uses another file
import sys

import ml

src = sys.argv[1] if len(sys.argv) > 1 else None
raw = ml.load_data(src)
df, log = ml.clean_data(raw)
for step, n, note in log:
    print(f"{step:32s}{n:6d}   {note}")

out = ml.export_all(df, "powerbi_exports")
print("\nSaved to ./powerbi_exports")
for t in out["tables"]:
    print("  -", t)
lin, log_, km = out["linear"], out["logistic"], out["kmeans"]
print(f"\nLinear:   test R2 = {lin['metrics']['test']['R2']:.4f}")
print(f"Logistic: test accuracy = {log_['metrics']['test']['Accuracy']:.4f}, AUC = {log_['metrics']['test']['ROC_AUC']:.4f}")
print(f"KMeans:   k = {km['k']}, silhouette = {km['metrics']['silhouette']:.4f}")
