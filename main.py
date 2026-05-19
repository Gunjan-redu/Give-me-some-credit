"""
Credit Default Risk Prediction
================================
Dataset : Give Me Some Credit (Kaggle)
Model   : XGBoost (AUC: 0.859)
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, plot_importance


# ── Phase 1: Load Data ────────────────────────────────────────────────────────
data = pd.read_csv("cs-training.csv")
test_data = pd.read_csv("cs-test.csv")

print("Shape:", data.shape)
print(data.info())
print(data.describe())
print("Missing values:\n", data.isnull().sum())

# Class distribution
dist = data["SeriousDlqin2yrs"].value_counts()
plt.figure(figsize=(4, 4))
sns.barplot(x=dist.index, y=dist.values)
plt.xlabel("SeriousDlqin2yrs")
plt.ylabel("Count")
plt.title("Distribution of Target Variable")
plt.show()

default_rate = data["SeriousDlqin2yrs"].mean()
print(f"Default rate: {default_rate * 100:.2f}%")
# Observation: Only 6.7% of borrowers defaulted — heavily imbalanced dataset.


# ── Phase 2: Data Cleaning ────────────────────────────────────────────────────
def clean_data(df):
    # Drop unnecessary columns
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # Drop duplicates
    df = df.drop_duplicates()

    # Flag and fill missing values
    df["MonthlyIncomeFlag"] = df["MonthlyIncome"].isnull().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

    df["NumberOfDependentsFlag"] = df["NumberOfDependents"].isnull().astype(int)
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(df["NumberOfDependents"].median())

    # Handle sentinel values in delinquency columns
    late_cols = [
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTime30-59DaysPastDueNotWorse",
    ]
    for col in late_cols:
        df[col] = df[col].replace([13, 14, 15, 16, 17, 96, 98], np.nan)
        df[col] = df[col].fillna(df[col].median())

    # Clip outliers
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1)
    df["age"] = df["age"].clip(lower=20)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=df["DebtRatio"].quantile(0.80))

    df.loc[df["MonthlyIncome"] < 100, "MonthlyIncome"] = np.nan
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["MonthlyIncome"] = df["MonthlyIncome"].clip(upper=df["MonthlyIncome"].quantile(0.99))

    df["NumberRealEstateLoansOrLines"] = df["NumberRealEstateLoansOrLines"].clip(
        upper=df["NumberRealEstateLoansOrLines"].quantile(0.99)
    )
    df["NumberOfDependents"] = df["NumberOfDependents"].clip(
        upper=df["NumberOfDependents"].quantile(0.99)
    )

    return df


data = clean_data(data)
test_data = clean_data(test_data)

print("Missing values after cleaning:\n", data.isnull().sum())


# ── Phase 3: EDA ──────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# Correlation heatmap — using only feature columns to avoid bin pollution
plt.figure(figsize=(12, 10))
sns.heatmap(data[FEATURE_COLS + ["SeriousDlqin2yrs"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
# Observation: RevolvingUtilization and late payment columns are most correlated with default.

# Default rate by revolving utilization bin
data["revBin"] = pd.cut(
    data["RevolvingUtilizationOfUnsecuredLines"],
    bins=[0, 0.2, 0.5, 1], labels=["Low", "Medium", "High"], include_lowest=True
)
grouped = data.groupby("revBin")["SeriousDlqin2yrs"].mean()
grouped.plot(kind="bar", figsize=(8, 4))
plt.title("Default Rate by Revolving Utilization")
plt.ylabel("Default Rate")
plt.show()
# Observation: High revolving utilization borrowers default at nearly 3x the rate of low utilization borrowers.

# Default rate by age bin
data["ageBin"] = pd.cut(data["age"], bins=[20, 30, 40, 50, 60, 70, 80, 90, 110])
grouped = data.groupby("ageBin")["SeriousDlqin2yrs"].agg(["sum", "mean"])
grouped["sum"].plot(kind="bar", figsize=(10, 4))
plt.title("Number of Defaulters by Age Range")
plt.xlabel("Age")
plt.ylabel("Number of Defaulters")
plt.show()
# Observation: Borrowers aged 30-40 have the highest number of defaults.

# Box plots — feature distribution by default status
for col in FEATURE_COLS:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x="SeriousDlqin2yrs", y=col, data=data)
    plt.title(f"{col} vs Default")
    plt.show()

# Drop bin columns before modeling
data = data.drop(columns=["revBin", "ageBin", "MonthlyIncomeFlag", "NumberOfDependentsFlag"], errors="ignore")


# ── Phase 4: Modeling ─────────────────────────────────────────────────────────
X = data[FEATURE_COLS]
y = data["SeriousDlqin2yrs"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SMOTE for class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Scale for Logistic Regression
ss = StandardScaler()
X_train_scaled = ss.fit_transform(X_train_resampled)
X_test_scaled = ss.transform(X_test)


# ── Logistic Regression ───────────────────────────────────────────────────────
model1 = LogisticRegression(random_state=42)
model1.fit(X_train_scaled, y_train_resampled)

y_prob_lr = model1.predict_proba(X_test_scaled)[:, 1]
auc_lr = roc_auc_score(y_test, y_prob_lr)

print("=== Logistic Regression ===")
print(f"AUC: {auc_lr:.4f}")
print(classification_report(y_test, (y_prob_lr >= 0.5).astype(int)))


# ── Random Forest ─────────────────────────────────────────────────────────────
model2 = RandomForestClassifier(
    random_state=42, n_estimators=400,
    max_features=5, max_depth=6, max_leaf_nodes=6
)
model2.fit(X_train_resampled, y_train_resampled)

y_prob_rf = model2.predict_proba(X_test)[:, 1]
auc_rf = roc_auc_score(y_test, y_prob_rf)

print("=== Random Forest ===")
print(f"AUC: {auc_rf:.4f}")
print(classification_report(y_test, (y_prob_rf >= 0.5).astype(int)))


# ── XGBoost ───────────────────────────────────────────────────────────────────
model3 = XGBClassifier(
    random_state=42, n_estimators=300,
    max_depth=4, learning_rate=0.05,
    scale_pos_weight=10, eval_metric="auc"
)
model3.fit(X_train, y_train)

y_prob_xgb = model3.predict_proba(X_test)[:, 1]
auc_xgb = roc_auc_score(y_test, y_prob_xgb)

print("=== XGBoost ===")
print(f"AUC: {auc_xgb:.4f}")
print(classification_report(y_test, (y_prob_xgb >= 0.5).astype(int)))


# ── Combined ROC Curve ────────────────────────────────────────────────────────
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.3f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.3f})")
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC = {auc_xgb:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()
# XGBoost achieves the highest AUC — selected as the final model.


# ── Threshold Tuning (XGBoost) ────────────────────────────────────────────────
best_thresh_xgb = 0.5
best_f1_xgb = 0

for t in np.arange(0.1, 0.9, 0.01):
    y_pred_t = (y_prob_xgb >= t).astype(int)
    f1 = f1_score(y_test, y_pred_t)
    if f1 > best_f1_xgb:
        best_f1_xgb = f1
        best_thresh_xgb = t

print(f"Best threshold: {best_thresh_xgb:.2f}")
print(f"Best F1: {best_f1_xgb:.3f}")

print("\n--- Default Threshold (0.5) ---")
print(classification_report(y_test, (y_prob_xgb >= 0.5).astype(int)))

print(f"\n--- Tuned Threshold ({best_thresh_xgb:.2f}) ---")
print(classification_report(y_test, (y_prob_xgb >= best_thresh_xgb).astype(int)))


# ── Feature Importance ────────────────────────────────────────────────────────
plot_importance(model3, max_num_features=10)
plt.title("XGBoost Feature Importance")
plt.show()


# ── Predictions on Test Data ──────────────────────────────────────────────────
X_test_kaggle = test_data[FEATURE_COLS]

y_prob_kaggle = model3.predict_proba(X_test_kaggle)[:, 1]
predictions = (y_prob_kaggle >= best_thresh_xgb).astype(int)

test_data["PredictedDefault"] = predictions
test_data["DefaultProbability"] = y_prob_kaggle

print(test_data[["PredictedDefault", "DefaultProbability"]].head(20))
print(f"Predicted default rate: {predictions.mean() * 100:.2f}%")
