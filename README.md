# Telco Customer Churn Prediction & Retention Strategy (Minor Project)

**Author:** Dibyojyoti Bal  
**Repository:** https://github.com/dibyojyoti05/SKILLAIRO-Minor-Project-

## Project Overview
An end-to-end AI & Machine Learning project built on the Telco Customer Churn dataset (`7,043` customers, `21` features), structured across four phases:
1. **Week 1 — Data Understanding & Churn Analysis:** Data inspection, cleaning (`TotalCharges` imputation for `tenure == 0`), churn rate calculation (`26.54%`), and segment visualizations.
2. **Week 2 — Data Preprocessing & Classification:** Leak-free `ColumnTransformer` + `Pipeline` (`StandardScaler` + `OneHotEncoder`), stratified 80/20 split, and baseline models (Logistic Regression, Decision Tree, Random Forest).
3. **Week 3 — Model Evaluation & Comparison:** Precision, Recall, F1-Score, ROC-AUC, confusion matrices, business cost analysis (False Negatives vs. False Positives), class weighting, and probability threshold tuning.
4. **Week 4 — Model Refinement & Retention Strategy:** 5-fold Stratified `GridSearchCV`, permutation feature importance, customer risk segmentation, and prioritized retention actions.

## Key Results
- **Champion Model:** Tuned Random Forest (`n_estimators=150, max_depth=10, min_samples_leaf=5, class_weight='balanced'`)
- **Test Performance:** ROC-AUC `0.8425`, Recall `0.7968` (`0.826` at threshold `0.45`), F1-Score `0.6340`
- **Top Churn Indicators:** `tenure`, `InternetService`, `Contract`, `TotalCharges`, `TechSupport`, `PaperlessBilling`

## Files
- `Telco_Customer_Churn_Analysis.ipynb` — Google Colab / Jupyter notebook
- `telco_churn_pipeline.py` — Standalone reproducible Python script
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — Raw dataset
- `telco_churn_cleaned.csv` — Cleaned dataset
- `figures/` — Exploratory, evaluation, and feature importance plots
- `Telco_Customer_Churn_Minor_Project_Report.pdf` — Final project report

## Quick Start
```bash
pip install -r requirements.txt
python telco_churn_pipeline.py
```
