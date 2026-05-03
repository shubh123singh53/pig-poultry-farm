"""
sensor_pipeline.py
==================
Simulates environmental sensor data for a farm biosecurity system.
Trains a Random Forest / XGBoost model to predict outbreak risk level.
"""

import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

RISK_LABELS = ["Low", "Medium", "High"]
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "risk_model.pkl")
DATA_PATH    = os.path.join(os.path.dirname(__file__), "..", "data",   "sensor_history.csv")


# ── Synthetic data generation ─────────────────────────────────────────────────

def _label_row(row: dict) -> str:
    """Rule-based threshold labeling for synthetic training data."""
    score = 0
    if row["temperature"] > 30:      score += 2
    elif row["temperature"] > 26:    score += 1
    if row["humidity"] > 75:         score += 2
    elif row["humidity"] > 65:       score += 1
    if row["ammonia_ppm"] > 20:      score += 3
    elif row["ammonia_ppm"] > 10:    score += 1
    if row["movement_events"] > 35:  score += 1
    if row["ppe_violations"] > 2:    score += 2
    elif row["ppe_violations"] > 0:  score += 1
    if score >= 5:  return "High"
    if score >= 2:  return "Medium"
    return "Low"


def generate_synthetic_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic sensor + PPE dataset for training."""
    rng = np.random.default_rng(seed)

    # Simulate day/night and seasonal variation
    hours = rng.integers(0, 24, n_samples)
    day_factor = np.sin(hours * np.pi / 12)  # peaks at noon

    records = []
    for i in range(n_samples):
        df_factor = day_factor[i]
        # Temperature: 18-38 °C, warmer midday
        temp = 24 + 6 * df_factor + rng.normal(0, 2)
        # Humidity: 50-90%
        humid = 65 + 10 * rng.normal(0, 1) + rng.uniform(-10, 15)
        humid = float(np.clip(humid, 40, 95))
        # Ammonia: 0-40 ppm, correlated with humidity
        ammonia = max(0, (humid - 50) / 4 + rng.exponential(3))
        ammonia = float(np.clip(ammonia, 0, 45))
        # Movement events per hour
        movement = max(0, int(20 + 15 * df_factor + rng.normal(0, 8)))
        # PPE violations (0-6)
        ppe_viol = int(rng.choice([0,1,2,3,4,5,6],
                                   p=[0.30,0.25,0.18,0.12,0.08,0.05,0.02]))

        row = {
            "timestamp":       (datetime(2024,1,1) + timedelta(hours=i*0.5)).isoformat(),
            "temperature":     round(float(np.clip(temp, 15, 40)), 1),
            "humidity":        round(humid, 1),
            "ammonia_ppm":     round(ammonia, 2),
            "movement_events": movement,
            "ppe_violations":  ppe_viol,
            "hour":            int(hours[i]),
        }
        row["risk_level"] = _label_row(row)
        records.append(row)

    df = pd.DataFrame(records)
    # Ensure balanced enough classes
    return df


# ── Model training ─────────────────────────────────────────────────────────────

FEATURES = ["temperature", "humidity", "ammonia_ppm",
            "movement_events", "ppe_violations", "hour"]

def train_model(df: pd.DataFrame = None, save: bool = True):
    """Train RandomForest on synthetic data. Returns (model, le, report_str)."""
    if df is None:
        df = generate_synthetic_data()

    X = df[FEATURES].values
    y = df["risk_level"].values

    le = LabelEncoder()
    le.fit(RISK_LABELS)
    y_enc = le.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        zero_division=0,
    )

    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "le": le}, f)

    return model, le, report


def load_model():
    """Load persisted model or train a fresh one."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        return bundle["model"], bundle["le"]
    model, le, _ = train_model(save=True)
    return model, le


# ── Live sensor simulation ─────────────────────────────────────────────────────

_rng = np.random.default_rng()

def get_live_sensor_reading(ppe_violations: int = 0) -> dict:
    """Simulate a single live sensor snapshot."""
    hour = datetime.now().hour
    day_factor = np.sin(hour * np.pi / 12)

    temp    = round(float(np.clip(24 + 6*day_factor + _rng.normal(0, 1.5), 15, 42)), 1)
    humid   = round(float(np.clip(65 + _rng.normal(0, 5), 40, 95)), 1)
    ammonia = round(float(np.clip(max(0, (humid-50)/4 + _rng.exponential(2)), 0, 45)), 2)
    movement = int(max(0, 20 + 12*day_factor + _rng.normal(0, 6)))

    return {
        "timestamp":       datetime.now().isoformat(timespec="seconds"),
        "temperature":     temp,
        "humidity":        humid,
        "ammonia_ppm":     ammonia,
        "movement_events": movement,
        "ppe_violations":  ppe_violations,
        "hour":            hour,
    }


def predict_risk(reading: dict, model=None, le=None) -> tuple[str, np.ndarray]:
    """
    Returns (risk_label, probabilities_array).
    probabilities index: ['High', 'Low', 'Medium'] (alphabetical, LabelEncoder order).
    """
    if model is None or le is None:
        model, le = load_model()

    X = np.array([[
        reading["temperature"],
        reading["humidity"],
        reading["ammonia_ppm"],
        reading["movement_events"],
        reading["ppe_violations"],
        reading["hour"],
    ]])

    pred_enc = model.predict(X)[0]
    proba    = model.predict_proba(X)[0]
    label    = le.inverse_transform([pred_enc])[0]
    return label, proba


def append_to_history(reading: dict, risk_label: str):
    """Append a reading + risk label to the CSV history file."""
    reading = dict(reading)
    reading["risk_level"] = risk_label
    df_new = pd.DataFrame([reading])
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    header = not os.path.exists(DATA_PATH)
    df_new.to_csv(DATA_PATH, mode="a", header=header, index=False)


def load_history(max_rows: int = 200) -> pd.DataFrame:
    """Load recent sensor history."""
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    df = pd.read_csv(DATA_PATH)
    return df.tail(max_rows).reset_index(drop=True)
