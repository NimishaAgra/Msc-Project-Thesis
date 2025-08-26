#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import io
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from contextlib import redirect_stdout

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

import xgboost as xgb

warnings.filterwarnings("ignore")

# === 0. Setup Output Directory ===
output_dir = "output/ML_code"
os.makedirs(output_dir, exist_ok=True)
log_stream = io.StringIO()

# === 1. Load Data ===
df = pd.read_csv("output/scenario_swaption_prices_with_dates.csv", parse_dates=["Reference_Date"])

# === 2. Define Features and Target ===
feature_cols = [
    "Prepayment", "Maturity", "Forward_Strike",
    "ATM_Surface_Value",
    "ZeroRate_1Y", "ZeroRate_5Y", "ZeroRate_10Y", "ZeroRate_20Y", "ZeroRate_30Y"
]
X = df[feature_cols]
y = df["Swaption_Value"]

# === 3. Train/Val/Test Split ===
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

# === 4. Correlation Plot ===
plt.figure(figsize=(8, 4))
sns.heatmap(df[feature_cols + ["Swaption_Value"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{output_dir}/correlation_matrix.jpg")
plt.close()

# === 5. Swaption_Value Distribution ===
plt.figure(figsize=(6, 4))
sns.histplot(df["Swaption_Value"], kde=True)
plt.title("Swaption_Value Distribution")
plt.xlabel("Swaption_Value")
plt.tight_layout()
plt.savefig(f"{output_dir}/swaption_distribution.jpg")
plt.close()

# === 6. Scale Features ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
X_train_val_scaled = scaler.fit_transform(X_train_val)

# === 7. Cross-validation Helper ===
def cross_validate_model(model, X, y, name):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mse = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error').mean()
    mae = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error').mean()
    r2 = cross_val_score(model, X, y, cv=kf, scoring='r2').mean()
    return {"MSE": mse, "MAE": mae, "R²": r2}

# === 8. Define Models ===
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "Neural Network": MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=1000, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
}

# === 9. Fit All Models and Evaluate on Validation ===
cv_results = {}

with redirect_stdout(log_stream):
    for name, model in models.items():
        print(f"Running CV: {name}")
        cv_results[name] = cross_validate_model(model, X_train_scaled, y_train, name)

    cv_df = pd.DataFrame(cv_results).T
    print("\nCross-Validation Results:")
    print(cv_df)

    # === 10. Fit Best Model ===
    best_model_name = cv_df["MSE"].idxmin()
    best_model = models[best_model_name]
    best_model.fit(X_train_scaled, y_train)

    # === 11. Permutation Feature Importance ===
    print(f"\nCalculating permutation importance for: {best_model_name}")
    perm_result = permutation_importance(best_model, X_val_scaled, y_val, n_repeats=10, random_state=42)
    importance_scores = pd.Series(perm_result.importances_mean, index=X.columns)
    importance_scores = importance_scores.sort_values(ascending=False)

    print("\nPermutation Feature Importance (sorted):")
    print(importance_scores)

# === 12. Plot Feature Importance ===
plt.figure(figsize=(8, 4))
sns.barplot(x=importance_scores.values, y=importance_scores.index)
plt.title(f"{best_model_name} - Permutation Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{output_dir}/feature_importance.jpg")
plt.close()

# === 13. Select Top N Important Features ===
N = 3
top_features = importance_scores.head(N).index.tolist()

with redirect_stdout(log_stream):
    print(f"\nTop {N} selected features: {top_features}")

# === 14. Subset Data ===
X_train_val_selected = X_train_val[top_features]
X_test_selected = X_test[top_features]
X_train_val_selected_scaled = scaler.fit_transform(X_train_val_selected)
X_test_selected_scaled = scaler.transform(X_test_selected)

# === 15. Retrain and Evaluate Models with Selected Features ===
cv_results_selected = {}
with redirect_stdout(log_stream):
    for name, model in models.items():
        print(f"Running CV on selected features: {name}")
        cv_results_selected[name] = cross_validate_model(model, X_train_val_selected_scaled, y_train_val, name)

    cv_selected_df = pd.DataFrame(cv_results_selected).T
    print("\nCross-Validation Results (Reduced Feature Set):")
    print(cv_selected_df)

    # === 16. Final Evaluation ===
    best_model_name_selected = cv_selected_df["MSE"].idxmin()
    best_model_selected = models[best_model_name_selected]
    best_model_selected.fit(X_train_val_selected_scaled, y_train_val)
    y_test_pred_selected = best_model_selected.predict(X_test_selected_scaled)

    test_metrics_selected = {
        "MSE": mean_squared_error(y_test, y_test_pred_selected),
        "MAE": mean_absolute_error(y_test, y_test_pred_selected),
        "R²": r2_score(y_test, y_test_pred_selected)
    }

    print(f"\nBest Model (Reduced Features) on Test Set: {best_model_name_selected}")
    print(test_metrics_selected)

# === 17. Plot Predictions vs Actual ===
def plot_predictions(y_true, y_pred, model_name, filename):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel("Actual Swaption_Value")
    plt.ylabel("Predicted Swaption_Value")
    plt.title(f"{model_name} Predictions vs Actual")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

plot_predictions(y_test, y_test_pred_selected, best_model_name_selected, f"{output_dir}/predictions_vs_actual.jpg")

# === 18. Save Logs to File ===
with open(f"{output_dir}/logs.txt", "w") as f:
    f.write(log_stream.getvalue())

