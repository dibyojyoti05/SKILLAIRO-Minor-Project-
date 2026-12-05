# Telco Customer Churn Prediction (Minor Project)

**Name:** Dibyojyoti Bal  
**GitHub:** https://github.com/dibyojyoti05/SKILLAIRO-Minor-Project-

## About This Project
This project predicts customer churn using the Kaggle Telco Customer Churn dataset (7,043 rows and 21 columns). I split the work across four weekly stages:

1. **Week 1 (Data Exploration & Cleaning):** Checked data types, duplicates, and missing values. Fixed 11 blank entries in `TotalCharges` (all had `tenure = 0`), calculated the overall churn rate (26.54%), and plotted churn across contract type, tenure, payment method, and internet service.
2. **Week 2 (Preprocessing & Baseline Models):** Removed `customerID`, converted `Churn` to `0/1`, did a stratified 80/20 train-test split, and trained Logistic Regression, Decision Tree, and Random Forest using Scikit-learn pipelines.
3. **Week 3 (Evaluation & Imbalance Handling):** Evaluated models on the test set with precision, recall, F1, ROC-AUC, and confusion matrices. Tested `class_weight='balanced'` and probability thresholds to reduce missed churners.
4. **Week 4 (Tuning & Retention Plan):** Tuned hyperparameters with 5-fold Stratified `GridSearchCV`, checked feature importance with permutation importance, and grouped test customers into Low, Medium, and High risk tiers.

## Summary of Results
- **Best Model:** Tuned Random Forest (`n_estimators=150`, `max_depth=10`, `min_samples_leaf=5`, `class_weight='balanced'`)
- **Test Scores:** ROC-AUC = `0.8425`, Recall = `0.7968` (`0.826` at threshold `0.45`), F1 = `0.6340`
- **Main Indicators:** `tenure`, `InternetService`, `Contract`, `TotalCharges`, `TechSupport`, `PaperlessBilling`

## Repository Files
- `Telco_Customer_Churn_Analysis.ipynb`: Google Colab / Jupyter notebook for Weeks 1 to 4
- `telco_churn_pipeline.py`: Python script that runs the full workflow and saves plots
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: Original Kaggle dataset
- `telco_churn_cleaned.csv`: Cleaned dataset from Week 1
- `figures/`: Saved charts used in the report
- `Telco_Customer_Churn_Minor_Project_Report.pdf`: Final Minor Project report

## How to Run
```bash
pip install -r requirements.txt
python telco_churn_pipeline.py
```
