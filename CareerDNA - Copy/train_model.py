"""
Trains the placement probability model and sets up SHAP explainability.
Run this after generate_data.py: python train_model.py

Expects ../data/students.csv to already exist.
"""

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. Load data --------------------------------------------------------

df = pd.read_csv("data/students.csv")

# Columns the model should NOT see as inputs (identifiers + derived targets)
DROP_COLS = ["student_id", "placement_probability", "readiness_status", "target_role"]

# One-hot encode branch (categorical) so the model can use it
df_encoded = pd.get_dummies(df, columns=["branch"], prefix="branch")

feature_cols = [c for c in df_encoded.columns if c not in DROP_COLS]
X = df_encoded[feature_cols]
y = df_encoded["placement_probability"]

# --- 2. Train / test split -----------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- 3. Train the Random Forest regressor --------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42,
)
model.fit(X_train, y_train)

# --- 4. Evaluate -----------------------------------------------------------

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"Test MAE: {mae:.2f} points (out of 100)")
print(f"Test R^2: {r2:.3f}")

# --- 5. Save model + feature column order (needed at inference time) -----

joblib.dump(model, "model.pkl")
joblib.dump(feature_cols, "feature_cols.pkl")
print("Saved model.pkl and feature_cols.pkl")

# --- 6. Set up SHAP explainer and demo it on one student ------------------

explainer = shap.TreeExplainer(model)

sample_student = X_test.iloc[[0]]
shap_values = explainer.shap_values(sample_student)

contributions = pd.Series(shap_values[0], index=feature_cols).sort_values(
    key=abs, ascending=False
)

print("\nDemo: SHAP explanation for one student")
print(f"Predicted placement probability: {preds[0]:.1f}%")
print("\nTop factors influencing this score:")
for feature, value in contributions.head(6).items():
    direction = "+" if value > 0 else ""
    print(f"  {feature:30s} {direction}{value:.2f}")
