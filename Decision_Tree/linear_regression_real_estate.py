
# ==========================================
# LINEAR REGRESSION ON REAL ESTATE DATASET
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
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

MODEL_PATH = BASE_DIR / "linear_regression_real_estate.pkl"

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
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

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

# Convert columns to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with missing target
df = df.dropna(subset=[target_column])

# Fill missing feature values with median
for col in df.columns:
    if col != target_column:
        df[col] = df[col].fillna(df[col].median())

print("\n========== AFTER CLEANING ==========")
print(df.isnull().sum())

# ==========================================
# STEP 4: CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Real Estate Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# STEP 5: FEATURES AND TARGET
# ==========================================

X = df.drop(columns=[target_column])
y = df[target_column]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:", target_column)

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
# STEP 7: CREATE LINEAR REGRESSION MODEL
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# ==========================================
# STEP 8: PREDICTION
# ==========================================

y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\n========== ACTUAL VS PREDICTED ==========")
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
# STEP 10: ACTUAL VS PREDICTED GRAPH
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

plt.title("Linear Regression: Actual vs Predicted")

plt.legend(loc="best")

plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# ==========================================
# STEP 11: SAMPLE PREDICTION
# ==========================================

sample_house = X_test.iloc[[0]]

sample_prediction = model.predict(sample_house)[0]

print("\n========== SAMPLE PREDICTION ==========")
print(sample_house)

print(f"\nPredicted Price per Unit Area: {sample_prediction:.4f}")

# ==========================================
# STEP 12: SAVE MODEL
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

print("\nLinear Regression Model Saved Successfully!")
print("Model Location:", MODEL_PATH)

print("\n========== PROJECT COMPLETED ==========")

