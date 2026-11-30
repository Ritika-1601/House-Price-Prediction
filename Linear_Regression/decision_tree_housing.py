
# ==========================================
# DECISION TREE REGRESSION ON HOUSING DATASET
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

DATA_PATH = Path(__file__).resolve().parent / "Housing.csv"

MODEL_PATH = BASE_DIR / "decision_tree_housing_model.pkl"

# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

df = df.drop_duplicates()

# Fill missing numeric values
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values
for col in df.select_dtypes(exclude="number").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nDataset after cleaning:")
print(df.isnull().sum())

# ==========================================
# STEP 4: CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Housing Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# STEP 5: FEATURES AND TARGET
# ==========================================

X = df.drop("price", axis=1)
y = df["price"]

# Convert categorical columns into numeric columns
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

print("\nFeatures:")
print(X.head())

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
# STEP 7: DECISION TREE MODEL
# ==========================================

model = DecisionTreeRegressor(
    random_state=42,
    max_depth=5
)

model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")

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

print(f"MAE: ₹{mae:,.0f}")
print(f"MSE: {mse:,.2f} (rupees squared)")
print(f"RMSE: ₹{rmse:,.0f}")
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
plt.ylabel("House Price")

plt.title("Decision Tree: Actual vs Predicted House Prices")

plt.legend(loc="best")

plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# ==========================================
# STEP 11: FEATURE IMPORTANCE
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
# STEP 12: SAMPLE PREDICTION
# ==========================================

sample_house = X_test.iloc[[0]]

sample_prediction = model.predict(sample_house)[0]

print("\n========== SAMPLE HOUSE PREDICTION ==========")
print(sample_house)

print(f"\nPredicted House Price: ₹{sample_prediction:,.0f}")

# ==========================================
# STEP 13: SAVE MODEL
# ==========================================

joblib.dump(
    {
        "model": model,
        "columns": X.columns.tolist(),
        "metrics": {
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        }
    },
    MODEL_PATH
)

print("\nDecision Tree Housing Model Saved Successfully!")
print("Model Location:", MODEL_PATH)

print("\n========== PROJECT COMPLETED ==========")
