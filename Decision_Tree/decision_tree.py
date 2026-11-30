
# ==========================================
# HOUSE PRICE PREDICTION USING DECISION TREE
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# STEP 1: FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = Path(__file__).resolve().parent / "House_Pridiction.csv"

MODEL_PATH = BASE_DIR / "decision_tree_model.pkl"
METRICS_PATH = BASE_DIR / "decision_tree_metrics.json"

# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Identify target column
price_columns = [
    col for col in df.columns
    if "price" in str(col).lower()
]

if price_columns:
    target_column = price_columns[-1]
else:
    target_column = df.columns[-1]

print("\nTarget Column:", target_column)

# Remove ID column if present
id_columns = [
    col for col in df.columns
    if str(col).strip().lower() in ["no", "id", "index"]
]

df = df.drop(columns=id_columns, errors="ignore")

# Convert columns into numeric format
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows where target value is missing
df = df.dropna(subset=[target_column])

# Fill missing feature values with median
for col in df.columns:
    if col != target_column:
        df[col] = df[col].fillna(df[col].median())

print("\n========== AFTER DATA CLEANING ==========")
print("Dataset Shape:", df.shape)
print("Missing Values:")
print(df.isnull().sum())

# ==========================================
# STEP 4: CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(10, 7))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Real Estate Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# STEP 5: SELECT FEATURES AND TARGET
# ==========================================

X = df.drop(columns=[target_column])
y = df[target_column]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print(target_column)

# ==========================================
# STEP 6: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# STEP 7: CREATE DECISION TREE MODEL
# ==========================================

model = DecisionTreeRegressor(
    random_state=42,
    max_depth=5
)

# Train model
model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")

# ==========================================
# STEP 8: PREDICTION
# ==========================================

y_pred = model.predict(X_test)

print("\n========== ACTUAL VS PREDICTED ==========")

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))

# ==========================================
# STEP 9: MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# ==========================================
# STEP 10: ACTUAL VS PREDICTED LINE GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(len(y_test)),
    y_test.values,
    color="red",
    marker="o",
    label="Actual Price"
)

plt.plot(
    range(len(y_pred)),
    y_pred,
    color="blue",
    marker="o",
    label="Predicted Price"
)

plt.xlabel("Test Data Samples")
plt.ylabel("House Price per Unit Area")

plt.title("Decision Tree: Actual vs Predicted Prices")

plt.legend(loc="best")

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()
plt.show()

# ==========================================
# STEP 11: FEATURE IMPORTANCE GRAPH
# ==========================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 5))

importance.plot(
    kind="bar",
    title="Decision Tree Feature Importance"
)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

# ==========================================
# STEP 12: SAMPLE HOUSE PRICE PREDICTION
# ==========================================

sample_house = X_test.iloc[[0]]

sample_prediction = model.predict(sample_house)[0]

print("\n========== SAMPLE PREDICTION ==========")

print("Input House Details:")
print(sample_house)

print(f"\nPredicted Price per Unit Area: {sample_prediction:.2f}")

# ==========================================
# STEP 13: SAVE MODEL
# ==========================================

joblib.dump(
    {
        "model": model,
        "columns": X.columns.tolist(),
        "target_column": target_column,
        "metrics": {
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        }
    },
    MODEL_PATH
)

# Save metrics separately for website dashboard
metrics = {
    "algorithm": "Decision Tree Regression",
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2)
}

pd.Series(metrics).to_json(METRICS_PATH, indent=4)

print("\nModel saved successfully!")
print("Model Location:", MODEL_PATH)
print("Metrics Location:", METRICS_PATH)

print("\n========== PROJECT COMPLETED ==========")
