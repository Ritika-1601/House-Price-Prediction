
# ==========================================
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION
# ==========================================

# STEP 1: Import Libraries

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

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = Path(__file__).resolve().parent / "Housing.csv"
MODEL_PATH = BASE_DIR / "house_price_model.pkl"


# STEP 2: Load Dataset

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 Rows:")
print(df.head())


# STEP 3: Understand Dataset

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())


# STEP 4: Data Cleaning

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# STEP 5: Correlation Heatmap

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Housing Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()


# STEP 6: Separate Input and Target

X = df.drop("price", axis=1)
y = df["price"]


# STEP 7: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# STEP 8: Categorical Data Encoding

X_train = pd.get_dummies(
    X_train,
    drop_first=True,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    drop_first=True,
    dtype=int
)

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)


# STEP 9: Create Linear Regression Model

model = LinearRegression()


# STEP 10: Train Model

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")


# STEP 11: Make Predictions

y_pred = model.predict(X_test)

print("\nActual Prices:")
print(y_test.head().values)

print("\nPredicted Prices:")
print(y_pred[:5])


# STEP 12: Model Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print(f"MAE: ₹{mae:,.0f}")
print(f"MSE: {mse:,.2f} (rupees squared)")
print(f"RMSE: ₹{rmse:,.0f}")
print(f"R2 Score: {r2:.3f}")


# STEP 13: Actual vs Predicted Line Graph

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
plt.title("Actual vs Predicted House Prices")

plt.legend(loc="best")
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


# STEP 14: Predict New House Price

new_house = pd.DataFrame([{
    "area": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "no",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "parking": 1,
    "prefarea": "yes",
    "furnishingstatus": "semi-furnished"
}])

new_house = pd.get_dummies(
    new_house,
    drop_first=True,
    dtype=int
)

new_house = new_house.reindex(
    columns=X_train.columns,
    fill_value=0
)

predicted_price = model.predict(new_house)[0]

print("\n========== NEW HOUSE PREDICTION ==========")

print(f"Estimated House Price: ₹{predicted_price:,.0f}")


# STEP 15: Save Trained Model

joblib.dump(
    {
        "model": model,
        "columns": X_train.columns.tolist()
    },
    MODEL_PATH
)

print("\nModel Saved Successfully!")
print("Model Location:", MODEL_PATH)
