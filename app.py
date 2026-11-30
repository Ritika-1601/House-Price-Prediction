
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib
import sqlite3
from datetime import datetime
from pathlib import Path

app = Flask(__name__)

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "house_price_model.pkl"
DATABASE_PATH = BASE_DIR / "prediction_history.db"

# ==========================================
# LOAD LINEAR REGRESSION MODEL
# ==========================================

saved = joblib.load(MODEL_PATH)

model = saved["model"]
model_columns = saved["columns"]

# Load metrics if available
metrics = saved.get("metrics", {
    "MAE": 970043,
    "MSE": 1754318687330.66,
    "RMSE": 1324507,
    "R2": 0.653
})

# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def init_db():

    conn = sqlite3.connect(DATABASE_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area INTEGER,
            bedrooms INTEGER,
            bathrooms INTEGER,
            stories INTEGER,
            parking INTEGER,
            mainroad TEXT,
            guestroom TEXT,
            basement TEXT,
            hotwaterheating TEXT,
            airconditioning TEXT,
            prefarea TEXT,
            furnishingstatus TEXT,
            predicted_price REAL,
            prediction_date TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()

# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("home.html")


# ==========================================
# PREDICTION PAGE
# ==========================================



# ==========================================
# DELETE SINGLE PREDICTION FROM HISTORY
# ==========================================

@app.route("/delete_prediction/<int:prediction_id>", methods=["POST"])
def delete_prediction(prediction_id):

    conn = sqlite3.connect(DATABASE_PATH)

    conn.execute(
        "DELETE FROM predictions WHERE id = ?",
        (prediction_id,)
    )

    conn.commit()
    conn.close()

    return redirect(url_for("history"))


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":

        return render_template("index.html")

    try:

        house_data = {
            "area": int(request.form["area"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "stories": int(request.form["stories"]),
            "mainroad": request.form["mainroad"],
            "guestroom": request.form["guestroom"],
            "basement": request.form["basement"],
            "hotwaterheating": request.form["hotwaterheating"],
            "airconditioning": request.form["airconditioning"],
            "parking": int(request.form["parking"]),
            "prefarea": request.form["prefarea"],
            "furnishingstatus": request.form["furnishingstatus"]
        }

        # Convert input into DataFrame
        new_house = pd.DataFrame([house_data])

        # One-hot encoding
        new_house = pd.get_dummies(
            new_house,
            drop_first=True,
            dtype=int
        )

        # Match training columns
        new_house = new_house.reindex(
            columns=model_columns,
            fill_value=0
        )

        # Predict house price
        price = float(model.predict(new_house)[0])

        # ==================================
        # SAVE PREDICTION HISTORY
        # ==================================

        conn = sqlite3.connect(DATABASE_PATH)

        conn.execute("""
            INSERT INTO predictions (
                area, bedrooms, bathrooms, stories, parking,
                mainroad, guestroom, basement, hotwaterheating,
                airconditioning, prefarea, furnishingstatus,
                predicted_price, prediction_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            house_data["area"],
            house_data["bedrooms"],
            house_data["bathrooms"],
            house_data["stories"],
            house_data["parking"],
            house_data["mainroad"],
            house_data["guestroom"],
            house_data["basement"],
            house_data["hotwaterheating"],
            house_data["airconditioning"],
            house_data["prefarea"],
            house_data["furnishingstatus"],
            price,
            datetime.now().strftime("%d-%m-%Y %I:%M %p")
        ))

        conn.commit()
        conn.close()

        return render_template(
            "index.html",
            prediction=f"{price:,.0f}"
        )

    except Exception as e:

        return f"Prediction Error: {str(e)}"


# ==========================================
# MODEL EVALUATION PAGE
# ==========================================

@app.route("/evaluation")
def evaluation():

    return render_template(
        "evaluation.html",
        metrics=metrics
    )


# ==========================================
# ABOUT PAGE
# ==========================================

@app.route("/about")
def about():

    return render_template("about.html")


# ==========================================
# PREDICTION HISTORY PAGE
# ==========================================

@app.route("/history")
def history():

    conn = sqlite3.connect(DATABASE_PATH)

    conn.row_factory = sqlite3.Row

    predictions = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC"
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        predictions=predictions
    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)
