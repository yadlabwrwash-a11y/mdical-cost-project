# Power BI guide

Three dashboard pages, one per model, plus an optional overview page.

## 1. Load the data

Create the csv files first (`python export_powerbi.py` or the Power BI Export page), then in Power BI Desktop use
**Get Data > Text/CSV** for each file below and rename the tables like this:

| Table name | File |
|---|---|
| Clean | cleaned_data.csv |
| LinPred | linear_predictions.csv |
| LinMetrics | linear_metrics.csv |
| LinCoef | linear_coefficients.csv |
| LinSearch | linear_model_search.csv |
| LogPred | logistic_predictions.csv |
| LogMetrics | logistic_metrics.csv |
| LogROC | logistic_roc.csv |
| LogPR | logistic_pr.csv |
| LogCM | logistic_confusion.csv |
| LogCoef | logistic_coefficients.csv |
| LogSweep | logistic_threshold_sweep.csv |
| Clusters | kmeans_clusters.csv |
| ClusterProfile | kmeans_profiles.csv |
| ClusterScan | kmeans_scan.csv |
| ClusterCentroids | kmeans_centroids.csv |

Check the data types in Power Query: numbers as Decimal Number, `split`, `segment` and `outcome` as Text.
The model tables do not need relationships between each other. If you want slicers that filter several pages
(smoker, region), create small dimension tables and connect them many-to-one.

## 2. Linear regression page

Measures on `LinPred`:
```DAX
Avg Actual    = AVERAGE ( LinPred[actual] )
Avg Predicted = AVERAGE ( LinPred[predicted] )
MAE           = AVERAGE ( LinPred[abs_error] )
RMSE          = SQRT ( AVERAGEX ( LinPred, LinPred[residual] ^ 2 ) )
MAPE          = AVERAGE ( LinPred[pct_error] ) / 100
Bias          = AVERAGE ( LinPred[residual] )
SSE           = SUMX ( LinPred, LinPred[residual] ^ 2 )
SST           = SUMX ( LinPred, ( LinPred[actual] - [Avg Actual] ) ^ 2 )
R2            = 1 - DIVIDE ( [SSE], [SST] )
Within 10 Pct = DIVIDE ( COUNTROWS ( FILTER ( LinPred, LinPred[pct_error] <= 10 ) ), COUNTROWS ( LinPred ) )
```
Slicers: `split` (set it to test), `smoker`, `region`, `sex`.

Visuals:
1. Cards: R2, MAE, RMSE, MAPE, Within 10 Pct.
2. Scatter: X = actual, Y = predicted, legend = smoker.
3. Scatter: X = predicted, Y = residual (add a constant line at 0 in the Analytics pane).
4. Histogram of residuals: right click `residual` > New group > Bin size 1000, then a column chart with the count.
5. Clustered bar: axis = smoker or region, values = MAE and Bias.
6. Horizontal bar from `LinCoef`: axis = feature, values = coef_scaled (top 12 by abs_coef).
7. Table from `LinMetrics` (baseline, train, test, CV) with conditional formatting on R2.
8. Bar from `LinSearch`: axis = model, values = cv_R2, legend = features.

## 3. Logistic regression page

Measures on `LogPred`:
```DAX
TP = CALCULATE ( COUNTROWS ( LogPred ), LogPred[outcome] = "TP" )
TN = CALCULATE ( COUNTROWS ( LogPred ), LogPred[outcome] = "TN" )
FP = CALCULATE ( COUNTROWS ( LogPred ), LogPred[outcome] = "FP" )
FN = CALCULATE ( COUNTROWS ( LogPred ), LogPred[outcome] = "FN" )
Accuracy    = DIVIDE ( [TP] + [TN], [TP] + [TN] + [FP] + [FN] )
Precision   = DIVIDE ( [TP], [TP] + [FP] )
Recall      = DIVIDE ( [TP], [TP] + [FN] )
Specificity = DIVIDE ( [TN], [TN] + [FP] )
F1          = DIVIDE ( 2 * [Precision] * [Recall], [Precision] + [Recall] )
```
Slicers: `split` (test), `smoker`, `region`.

Visuals:
1. Cards: Accuracy, Precision, Recall, F1.
2. Matrix for the confusion matrix: from `LogCM`, rows = actual, columns = predicted, values = sum of count.
3. Line chart from `LogROC`: X = fpr, Y = tpr (set the X axis to continuous).
4. Line chart from `LogPR`: X = recall, Y = precision.
5. Line chart from `LogSweep`: X = threshold, values = Accuracy, Precision, Recall, F1.
6. Column chart from `LogPred`: axis = probability (bin size 0.05), legend = actual, values = count.
7. Bar from `LogCoef`: axis = feature, values = odds_ratio_per_SD.
8. Table from `LogPred` filtered to outcome FP or FN, to inspect the mistakes.

Optional what-if threshold: Modeling > New parameter > Numeric range from 0.05 to 0.95, step 0.01, name it `Thr`.
Power BI creates a measure called `Thr Value`. Then:
```DAX
TP dyn        = CALCULATE ( COUNTROWS ( LogPred ), LogPred[probability] >= [Thr Value], LogPred[actual] = 1 )
FP dyn        = CALCULATE ( COUNTROWS ( LogPred ), LogPred[probability] >= [Thr Value], LogPred[actual] = 0 )
FN dyn        = CALCULATE ( COUNTROWS ( LogPred ), LogPred[probability] <  [Thr Value], LogPred[actual] = 1 )
Precision dyn = DIVIDE ( [TP dyn], [TP dyn] + [FP dyn] )
Recall dyn    = DIVIDE ( [TP dyn], [TP dyn] + [FN dyn] )
```

## 4. K-means page

Measures on `Clusters`:
```DAX
Customers      = COUNTROWS ( Clusters )
Avg Charges    = AVERAGE ( Clusters[charges] )
Total Charges  = SUM ( Clusters[charges] )
Revenue Share  = DIVIDE ( [Total Charges], CALCULATE ( [Total Charges], ALL ( Clusters ) ) )
Customer Share = DIVIDE ( [Customers], CALCULATE ( [Customers], ALL ( Clusters ) ) )
Smoker Rate    = DIVIDE ( CALCULATE ( [Customers], Clusters[smoker] = "yes" ), [Customers] )
Obese Rate     = DIVIDE ( CALCULATE ( [Customers], Clusters[bmi] >= 30 ), [Customers] )
Avg Silhouette = AVERAGE ( Clusters[silhouette] )
```
Visuals:
1. Cards: Customers, Avg Charges, Avg Silhouette, number of segments (`DISTINCTCOUNT ( Clusters[cluster] )`).
2. Scatter: X = pca1, Y = pca2, legend = segment.
3. Scatter: X = age, Y = charges, legend = segment (and a second one with bmi).
4. Donuts: legend = segment, values = Total Charges, and another with Customers.
5. Clustered column: axis = segment, values = Avg Charges, with Smoker Rate on a secondary axis.
6. 100% stacked bar: axis = segment, legend = bmi_category (or age_group, region), values = Customers.
7. Matrix from `ClusterProfile`: rows = segment, values = avg_age, avg_bmi, avg_charges, smoker_rate, with a color scale.
8. Line chart from `ClusterScan`: X = k, Y = inertia (elbow), and another with silhouette.

## Design tips

- Use one fixed color per segment on every page (Format > Visual > Colors).
- Add a page navigator (Insert > Buttons > Navigator > Page navigator).
- A small tooltip page with Avg Charges and Smoker Rate works well on the scatter plots.
- After you change the cleaning or model settings in the app, export again and press Refresh in Power BI.
