import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Data Creation
# ==========================================
rng = np.random.default_rng(2026)
n = 300
hours = rng.uniform(0, 20, n).round(1)
attendance = rng.uniform(40, 100, n).round(0)
previous = rng.uniform(20, 95, n).round(0)
assignments = rng.integers(0, 11, n)
final = (
    0.8 * hours
    + 0.25 * attendance
    + 0.35 * previous
    + 1.5 * assignments
    - 2
    + rng.normal(0, 6, n)
).clip(0, 100).round(0)

students = pd.DataFrame({
    "hours_studied": hours,
    "attendance": attendance,
    "previous_score": previous,
    "assignments_done": assignments,
    "final_score": final,
})
students["at_risk"] = (students["final_score"] < 50).astype(int)

features = ["hours_studied", "attendance", "previous_score", "assignments_done"]
X = students[features]
y_score = students["final_score"]
y_risk = students["at_risk"]

print("Dataset shape:", students.shape)
print("At-risk class balance:\n", y_risk.value_counts(normalize=True).round(3))

# ==========================================
# 2. Train / Test Split
# ==========================================
X_train, X_test, y_score_train, y_score_test, y_risk_train, y_risk_test = train_test_split(
    X,
    y_score,
    y_risk,
    test_size=0.2,
    random_state=2026,
    stratify=y_risk,
)

# ==========================================
# 3. Model 1: Final Score Prediction (Regression)
# ==========================================
score_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression()),
])
score_model.fit(X_train, y_score_train)
score_preds = score_model.predict(X_test).clip(0, 100)

print("\n=== MODEL 1: FINAL SCORE REGRESSOR (Linear Regression) ===")
print(f"MAE  : {mean_absolute_error(y_score_test, score_preds):.2f} points")
print(f"RMSE : {root_mean_squared_error(y_score_test, score_preds):.2f} points")
print(f"R^2  : {r2_score(y_score_test, score_preds):.3f}")

# Optional non-linear check
rf_score_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=2026)),
])
rf_score_model.fit(X_train, y_score_train)
rf_score_preds = rf_score_model.predict(X_test).clip(0, 100)
print(
    f"Random Forest Regressor -> MAE: {mean_absolute_error(y_score_test, rf_score_preds):.2f} | "
    f"RMSE: {root_mean_squared_error(y_score_test, rf_score_preds):.2f} | "
    f"R^2: {r2_score(y_score_test, rf_score_preds):.3f}"
)

# ==========================================
# 4. Model 2: At-Risk Flagging (Classification)
# ==========================================
risk_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=2026)),
])
risk_model.fit(X_train, y_risk_train)
risk_preds = risk_model.predict(X_test)

print("\n=== MODEL 2: AT-RISK CLASSIFIER (Logistic Regression) ===")
print("Confusion Matrix (rows=actual [0,1], cols=predicted [0,1]):")
print(confusion_matrix(y_risk_test, risk_preds))
print("\nClassification Report:")
print(classification_report(y_risk_test, risk_preds, target_names=["Not At Risk", "At Risk"]))

# Optional tree classifier comparison
rf_risk_model = RandomForestClassifier(n_estimators=200, random_state=2026)
rf_risk_model.fit(X_train, y_risk_train)
rf_risk_preds = rf_risk_model.predict(X_test)
print("Random Forest Classifier Report:")
print(classification_report(y_risk_test, rf_risk_preds, target_names=["Not At Risk", "At Risk"]))
