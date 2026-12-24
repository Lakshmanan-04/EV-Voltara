from pathlib import Path
import sqlite3
from contextlib import contextmanager
import os

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "local-development-key-change-before-deployment")

MODEL_PATH = ROOT / "model" / "battery_health_model.pkl"
SCALER_PATH = ROOT / "model" / "scaler.pkl"
if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    raise RuntimeError("Model files not found. Run: python train.py")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
DB_PATH = ROOT / "database.db"


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS vehicles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner TEXT NOT NULL,
            vehicle_no TEXT NOT NULL,
            battery REAL NOT NULL,
            battery_type TEXT NOT NULL,
            range_km REAL NOT NULL,
            motor TEXT NOT NULL,
            charging TEXT NOT NULL,
            purchase_date TEXT NOT NULL
        )""")


init_db()


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        try:
            values = (
                request.form["owner"].strip(), request.form["vehicle_no"].strip(),
                float(request.form["battery"]), request.form["battery_type"],
                float(request.form["range_km"]), request.form["motor"].strip(),
                request.form["charging"], request.form["purchase_date"],
            )
            if not values[0] or not values[1] or not values[5]:
                raise ValueError("Please complete all required fields.")
            with get_db() as conn:
                conn.execute("""INSERT INTO vehicles
                    (owner, vehicle_no, battery, battery_type, range_km, motor, charging, purchase_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", values)
            flash("Vehicle added to your garage.", "success")
            return redirect(url_for("vehicles"))
        except (ValueError, KeyError):
            flash("Please enter valid values in every field.", "error")
    return render_template("register.html")


@app.route("/vehicles")
def vehicles():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM vehicles ORDER BY id DESC").fetchall()
    return render_template("vehicles.html", vehicles=rows)


@app.post("/delete/<int:vehicle_id>")
def delete_vehicle(vehicle_id):
    with get_db() as conn:
        conn.execute("DELETE FROM vehicles WHERE id = ?", (vehicle_id,))
    flash("Vehicle removed.", "success")
    return redirect(url_for("vehicles"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    if request.method == "POST":
        try:
            soc = float(request.form["soc"])
            temperature = float(request.form["temperature"])
            voltage = float(request.form["voltage"])
            if not all(map(lambda x: abs(x) < 1e6, [soc, temperature, voltage])):
                raise ValueError
            features = pd.DataFrame(
                [[soc, temperature, voltage]],
                columns=["SOC", "Temperature", "Voltage"],
            )
            scaled = scaler.transform(features)
            label = int(model.predict(scaled)[0])
            probabilities = model.predict_proba(scaled)[0]
            bad_index = list(model.classes_).index(1)
            bad_probability = float(probabilities[bad_index])
            prediction = {
                "healthy": label == 0,
                "title": "Healthy battery" if label == 0 else "Degraded battery",
                "description": "The readings align more closely with the healthy examples in the training data." if label == 0 else "The readings align more closely with the degraded examples in the training data.",
                "bad_probability": round(bad_probability * 100, 1),
                "confidence": round(float(max(probabilities)) * 100, 1),
            }
        except (ValueError, KeyError, TypeError):
            flash("Enter valid numeric readings for all three inputs.", "error")
    return render_template("predict.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
