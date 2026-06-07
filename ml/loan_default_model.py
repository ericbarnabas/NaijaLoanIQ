import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
import joblib
import warnings
warnings.filterwarnings("ignore")

# 1. Load data
df = pd.read_csv("../naija_loan_risk_dataset.csv")
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Select features that actually exist in the dataset
features = [
    "age", "monthly_income_ngn", "monthly_spend_ngn",
    "debt_to_income_ratio", "savings_ratio", "loan_amount_ngn",
    "loan_tenure_months", "prev_loans_taken", "prev_loans_defaulted",
    "historical_repayment_rate", "bvn_verified", "nin_verified",
    "has_guarantor", "gender", "education_level",
    "employment_type", "loan_purpose", "risk_tier"
]
target = "loan_defaulted"

df_ml = df[features + [target]].dropna()
print(f"Working dataset after dropna: {df_ml.shape[0]} rows")

# 3. Encode categorical columns
cat_cols = ["gender", "education_level", "employment_type",
            "loan_purpose", "risk_tier"]

le = LabelEncoder()
for col in cat_cols:
    df_ml = df_ml.copy()
    df_ml[col] = le.fit_transform(df_ml[col])

print("Features encoded successfully")

# 4. Split data
X = df_ml[features]
y = df_ml[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

# 5. Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

print("\n" + "="*50)
print("LOGISTIC REGRESSION RESULTS")
print("="*50)
print(f"Accuracy:  {accuracy_score(y_test, lr_preds):.4f}")
print(f"Precision: {precision_score(y_test, lr_preds):.4f}")
print(f"Recall:    {recall_score(y_test, lr_preds):.4f}")
print(f"F1 Score:  {f1_score(y_test, lr_preds):.4f}")

# 6. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("\n" + "="*50)
print("RANDOM FOREST RESULTS")
print("="*50)
print(f"Accuracy:  {accuracy_score(y_test, rf_preds):.4f}")
print(f"Precision: {precision_score(y_test, rf_preds):.4f}")
print(f"Recall:    {recall_score(y_test, rf_preds):.4f}")
print(f"F1 Score:  {f1_score(y_test, rf_preds):.4f}")

# 7. Feature importance plot
importances = pd.Series(rf.feature_importances_, index=features)
importances = importances.sort_values(ascending=True)

plt.figure(figsize=(10, 7))
importances.plot(kind="barh", color="steelblue")
plt.title("Random Forest - Feature Importance", fontsize=14)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("\nFeature importance chart saved as feature_importance.png")

# 8. Confusion matrix
cm = confusion_matrix(y_test, rf_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Default", "Default"],
            yticklabels=["No Default", "Default"])
plt.title("Random Forest - Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved as confusion_matrix.png")

# 9. Save model
joblib.dump(rf, "naija_loan_rf_model.pkl")
print("Model saved as naija_loan_rf_model.pkl")

print("\nAll done!")