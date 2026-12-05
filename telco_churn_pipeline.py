"""
Telco Customer Churn Prediction & Retention Strategy
Complete End-to-End Pipeline (Weeks 1 - 4)
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.inspection import permutation_importance

# Set visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

results = {}

# ==============================================================================
# WEEK 1: DATA UNDERSTANDING & CHURN ANALYSIS
# ==============================================================================
print("=" * 70)
print("WEEK 1: DATA UNDERSTANDING & CHURN ANALYSIS")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nData Types:")
print(df.dtypes)

results["raw_shape"] = list(df.shape)
results["columns"] = list(df.columns)

# Duplicates
dup_rows = int(df.duplicated().sum())
dup_ids = int(df["customerID"].duplicated().sum())
print(f"\nDuplicate full rows: {dup_rows}, Duplicate customerIDs: {dup_ids}")
results["dup_rows"] = dup_rows
results["dup_ids"] = dup_ids

# Missing values before TotalCharges conversion
nulls_before = df.isnull().sum().to_dict()
blank_total_charges = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
print(f"Nulls before cleaning: {sum(nulls_before.values())}")
print(f"Blank/whitespace entries in TotalCharges: {blank_total_charges}")
results["blank_total_charges"] = blank_total_charges

# Inspect blank TotalCharges rows
blank_rows = df[df["TotalCharges"].astype(str).str.strip() == ""]
print("Tenures of rows with blank TotalCharges:", blank_rows["tenure"].unique().tolist())

# Convert TotalCharges to numeric & handle blanks (tenure == 0 -> TotalCharges = 0.0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

# Save cleaned dataset
cleaned_path = os.path.join(BASE_DIR, "telco_churn_cleaned.csv")
df.to_csv(cleaned_path, index=False)
print(f"Saved cleaned dataset to {cleaned_path}")

# Target distribution & Overall Churn Rate
churn_counts = df["Churn"].value_counts()
total_customers = len(df)
churned_customers = int(churn_counts["Yes"])
retained_customers = int(churn_counts["No"])
churn_rate = (churned_customers / total_customers) * 100.0

print(f"\nChurn Distribution: No = {retained_customers} ({100 - churn_rate:.2f}%), Yes = {churned_customers} ({churn_rate:.2f}%)")
results["total_customers"] = total_customers
results["churned_customers"] = churned_customers
results["retained_customers"] = retained_customers
results["churn_rate"] = round(churn_rate, 2)

# Tenure groups
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"],
)

# Segment churn rates
segment_stats = {}
for col in ["Contract", "TenureGroup", "PaymentMethod", "InternetService"]:
    ct = df.groupby(col, observed=False)["Churn"].apply(lambda s: (s == "Yes").mean() * 100).round(2)
    counts = df[col].value_counts()
    segment_stats[col] = {
        str(k): {"churn_rate_pct": float(ct[k]), "count": int(counts[k])}
        for k in ct.index
    }
    print(f"\nChurn Rate by {col}:")
    for k in ct.index:
        print(f"  {k}: {ct[k]:.2f}% (n={counts[k]})")

results["segment_stats"] = segment_stats

# --- Week 1 Visualizations ---
# 1. Overall Churn Distribution
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
colors = ["#2b7bba", "#e05a47"]
sns.countplot(data=df, x="Churn", palette=colors, ax=axes[0], order=["No", "Yes"])
axes[0].set_title("Customer Churn Count", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Churn")
axes[0].set_ylabel("Number of Customers")
for p in axes[0].patches:
    axes[0].annotate(
        f"{int(p.get_height()):,}",
        (p.get_x() + p.get_width() / 2.0, p.get_height()),
        ha="center", va="bottom", fontsize=10, fontweight="bold",
    )

axes[1].pie(
    [retained_customers, churned_customers],
    labels=[f"No ({100 - churn_rate:.1f}%)", f"Yes ({churn_rate:.1f}%)"],
    colors=colors,
    startangle=90,
    explode=(0, 0.06),
    autopct="%1.1f%%",
    textprops={"fontsize": 10, "fontweight": "bold"},
)
axes[1].set_title("Overall Churn Proportion", fontsize=12, fontweight="bold")
plt.suptitle("Week 1: Telco Customer Churn Target Distribution", fontsize=14, fontweight="bold", y=1.02)
plt.savefig(os.path.join(FIG_DIR, "week1_churn_overview.png"))
plt.close()

# 2. Categorical Churn Breakdown
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
cat_cols = ["Contract", "TenureGroup", "PaymentMethod", "InternetService"]
titles = ["Churn Rate by Contract Type", "Churn Rate by Tenure Group", "Churn Rate by Payment Method", "Churn Rate by Internet Service"]

for ax, col, title in zip(axes.flat, cat_cols, titles):
    rate_df = df.groupby(col, observed=False)["Churn"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    rate_df.columns = [col, "ChurnRate"]
    sns.barplot(data=rate_df, x=col, y="ChurnRate", palette="viridis", ax=ax)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, max(rate_df["ChurnRate"]) * 1.18)
    if col == "PaymentMethod":
        ax.tick_params(axis="x", rotation=15)
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.1f}%",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

plt.suptitle("Week 1: Churn Rate Across Key Customer & Service Segments", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week1_categorical_churn.png"))
plt.close()

# 3. Numerical Distributions by Churn
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, num_col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.kdeplot(data=df, x=num_col, hue="Churn", fill=True, common_norm=False, palette=colors, ax=ax, alpha=0.45)
    ax.set_title(f"{num_col} Distribution by Churn", fontsize=11, fontweight="bold")
plt.suptitle("Week 1: Numerical Feature Distributions (Churn vs. Non-Churn)", fontsize=14, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week1_numerical_distributions.png"))
plt.close()

# ==============================================================================
# WEEK 2: DATA PREPROCESSING & CLASSIFICATION MODEL DEVELOPMENT
# ==============================================================================
print("\n" + "=" * 70)
print("WEEK 2: DATA PREPROCESSING & CLASSIFICATION MODEL DEVELOPMENT")
print("=" * 70)

# Drop TenureGroup helper & customerID
df_model = df.drop(columns=["customerID", "TenureGroup"]).copy()
df_model["Churn"] = df_model["Churn"].map({"No": 0, "Yes": 1})

X = df_model.drop(columns=["Churn"])
y = df_model["Churn"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [c for c in X.columns if c not in numeric_features]

print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical/Binary features ({len(categorical_features)}): {categorical_features}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Train churn rate: {y_train.mean()*100:.2f}%, Test churn rate: {y_test.mean()*100:.2f}%")

results["train_shape"] = list(X_train.shape)
results["test_shape"] = list(X_test.shape)
results["train_churn_pct"] = round(float(y_train.mean() * 100), 2)
results["test_churn_pct"] = round(float(y_test.mean() * 100), 2)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
    ]
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

trained_pipelines = {}
for name, clf in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe
    print(f"Trained {name} successfully.")

# ==============================================================================
# WEEK 3: MODEL EVALUATION & PERFORMANCE COMPARISON
# ==============================================================================
print("\n" + "=" * 70)
print("WEEK 3: MODEL EVALUATION & PERFORMANCE COMPARISON")
print("=" * 70)

eval_metrics = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, (name, pipe) in zip(axes, trained_pipelines.items()):
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    eval_metrics[name] = metrics
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["No Churn (0)", "Churn (1)"]))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title(f"{name}\nF1={metrics['f1_score']:.3f} | Recall={metrics['recall']:.3f}", fontsize=11, fontweight="bold")

plt.suptitle("Week 3: Confusion Matrices on Held-Out Test Set (n=1,409)", fontsize=14, fontweight="bold", y=1.04)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week3_confusion_matrices.png"))
plt.close()

# Test Class Weighting (applied ONLY to training data via class_weight='balanced')
balanced_models = {
    "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
}
for name, clf in balanced_models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    eval_metrics[name] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    print(f"\n--- {name} ---")
    print(f"Precision={eval_metrics[name]['precision']:.4f}, Recall={eval_metrics[name]['recall']:.4f}, F1={eval_metrics[name]['f1_score']:.4f}, ROC-AUC={eval_metrics[name]['roc_auc']:.4f}")

results["eval_metrics"] = eval_metrics

# Precision-Recall Curves & Threshold Analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, pipe in trained_pipelines.items():
    y_prob = pipe.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    axes[0].plot(rec, prec, lw=2, label=f"{name} (AP={ap:.3f})")

axes[0].set_title("Precision-Recall Curves (Test Set)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Recall (Churn = 1)")
axes[0].set_ylabel("Precision (Churn = 1)")
axes[0].legend(loc="lower left")

# Threshold sweep on best baseline model (Logistic Regression)
lr_probs = trained_pipelines["Logistic Regression"].predict_proba(X_test)[:, 1]
thresholds = np.arange(0.15, 0.80, 0.05)
precs, recs, f1s = [], [], []
for t in thresholds:
    preds = (lr_probs >= t).astype(int)
    precs.append(precision_score(y_test, preds))
    recs.append(recall_score(y_test, preds))
    f1s.append(f1_score(y_test, preds))

axes[1].plot(thresholds, precs, marker="o", label="Precision")
axes[1].plot(thresholds, recs, marker="s", label="Recall")
axes[1].plot(thresholds, f1s, marker="^", label="F1-Score")
axes[1].axvline(0.50, color="gray", linestyle="--", label="Default Threshold (0.50)")
axes[1].axvline(0.35, color="#e05a47", linestyle=":", lw=2, label="Retention Threshold (0.35)")
axes[1].set_title("Logistic Regression: Precision-Recall vs. Threshold", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Classification Threshold")
axes[1].set_ylabel("Score")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week3_pr_curves_thresholds.png"))
plt.close()

# ==============================================================================
# WEEK 4: MODEL REFINEMENT & CUSTOMER RETENTION STRATEGY
# ==============================================================================
print("\n" + "=" * 70)
print("WEEK 4: MODEL REFINEMENT & CUSTOMER RETENTION STRATEGY")
print("=" * 70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Tune Logistic Regression with GridSearchCV
lr_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
])
lr_param_grid = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
    "classifier__class_weight": [None, "balanced"],
}
lr_grid = GridSearchCV(lr_pipe, lr_param_grid, cv=cv, scoring="f1", n_jobs=2)
lr_grid.fit(X_train, y_train)

# Tune Random Forest with GridSearchCV
rf_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42)),
])
rf_param_grid = {
    "classifier__n_estimators": [150],
    "classifier__max_depth": [6, 10],
    "classifier__min_samples_leaf": [2, 5],
    "classifier__class_weight": [None, "balanced"],
}
rf_grid = GridSearchCV(rf_pipe, rf_param_grid, cv=cv, scoring="f1", n_jobs=2)
rf_grid.fit(X_train, y_train)

print(f"Best Tuned Logistic Regression CV F1: {lr_grid.best_score_:.4f} | Params: {lr_grid.best_params_}")
print(f"Best Tuned Random Forest CV F1: {rf_grid.best_score_:.4f} | Params: {rf_grid.best_params_}")

# Evaluate both tuned models on test set
best_lr = lr_grid.best_estimator_
best_rf = rf_grid.best_estimator_

tuned_results = {}
for name, model in [("Tuned Logistic Regression", best_lr), ("Tuned Random Forest", best_rf)]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    tuned_results[name] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    print(f"\n{name} Test Metrics:", tuned_results[name])

# Select final champion model (Tuned Logistic Regression for interpretability + strong F1/ROC-AUC, or Tuned RF if higher)
# Compare threshold 0.35 on baseline LR vs default 0.50 on tuned LR
champion_model = best_lr if tuned_results["Tuned Logistic Regression"]["roc_auc"] >= tuned_results["Tuned Random Forest"]["roc_auc"] else best_rf
champion_name = "Tuned Logistic Regression" if champion_model is best_lr else "Tuned Random Forest"
print(f"\nSelected Champion Model: {champion_name}")

# Threshold analysis on Tuned Model
champ_probs = champion_model.predict_proba(X_test)[:, 1]
threshold_table = {}
for th in [0.35, 0.40, 0.45, 0.50, 0.55]:
    preds = (champ_probs >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    threshold_table[str(th)] = {
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "tp": int(tp), "fn": int(fn), "fp": int(fp),
    }
    print(f"Threshold {th:.2f} -> Precision: {threshold_table[str(th)]['precision']:.3f}, Recall: {threshold_table[str(th)]['recall']:.3f}, F1: {threshold_table[str(th)]['f1_score']:.3f}")

results["tuning"] = {
    "lr_best_cv_f1": round(float(lr_grid.best_score_), 4),
    "lr_best_params": lr_grid.best_params_,
    "rf_best_cv_f1": round(float(rf_grid.best_score_), 4),
    "rf_best_params": rf_grid.best_params_,
    "tuned_test_metrics": tuned_results,
    "champion_name": champion_name,
    "threshold_table": threshold_table,
}

# Permutation Importance on original input columns (using full pipeline on X_test)
perm = permutation_importance(champion_model, X_test, y_test, n_repeats=15, random_state=42, scoring="f1")
perm_df = pd.DataFrame({
    "Feature": X_test.columns,
    "ImportanceMean": perm.importances_mean,
    "ImportanceStd": perm.importances_std,
}).sort_values("ImportanceMean", ascending=False)

print("\nTop 10 Churn Indicators (Permutation Importance on Test Set):")
print(perm_df.head(10).to_string(index=False))
results["top_features"] = perm_df.head(10).to_dict(orient="records")

plt.figure(figsize=(10, 6))
top10 = perm_df.head(10).iloc[::-1]
plt.barh(top10["Feature"], top10["ImportanceMean"], xerr=top10["ImportanceStd"], color="#2b7bba", alpha=0.88)
plt.title(f"Week 4: Top 10 Churn Indicators ({champion_name} - Permutation Importance)", fontsize=12, fontweight="bold")
plt.xlabel("Mean Decrease in F1-Score")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week4_feature_importance.png"))
plt.close()

# Segment Risk Analysis on Test Set
test_seg = X_test.copy()
test_seg["ActualChurn"] = y_test.values
test_seg["PredictedProb"] = champ_probs
test_seg["RiskTier"] = pd.cut(
    test_seg["PredictedProb"],
    bins=[-0.01, 0.35, 0.65, 1.01],
    labels=["Low Risk (<0.35)", "Medium Risk (0.35-0.65)", "High Risk (>0.65)"],
)

risk_summary = test_seg.groupby("RiskTier", observed=False).agg(
    Customers=("ActualChurn", "count"),
    ActualChurnRatePct=("ActualChurn", lambda s: round(float(s.mean() * 100), 2)),
    AvgMonthlyCharges=("MonthlyCharges", lambda s: round(float(s.mean()), 2)),
).reset_index()
print("\nTest Set Risk Tier Summary:")
print(risk_summary.to_string(index=False))
results["risk_summary"] = risk_summary.to_dict(orient="records")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(data=risk_summary, x="RiskTier", y="ActualChurnRatePct", palette=["#4caf50", "#ff9800", "#e05a47"], ax=axes[0])
axes[0].set_title("Actual Churn Rate by Predicted Risk Tier", fontsize=11, fontweight="bold")
axes[0].set_ylabel("Actual Churn Rate (%)")
axes[0].set_xlabel("")
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2, p.get_height()), ha="center", va="bottom", fontweight="bold")

contract_risk = test_seg.groupby("Contract")["PredictedProb"].mean().mul(100).reset_index()
sns.barplot(data=contract_risk, x="Contract", y="PredictedProb", palette="coolwarm", ax=axes[1])
axes[1].set_title("Mean Predicted Churn Probability by Contract", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Mean Predicted Churn Risk (%)")
axes[1].set_xlabel("")
for p in axes[1].patches:
    axes[1].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2, p.get_height()), ha="center", va="bottom", fontweight="bold")

plt.suptitle("Week 4: Customer Risk Segmentation for Retention Prioritisation", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "week4_risk_segments.png"))
plt.close()

# Save JSON summary
with open(os.path.join(BASE_DIR, "analysis_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print("\nAll Week 1-4 analyses, plots, and JSON metrics generated successfully!")
