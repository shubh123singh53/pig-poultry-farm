"""
generate_sample_data.py
=======================
Run this ONCE to pre-generate training data, train the risk model,
and populate the sensor history CSV.

    python generate_sample_data.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from pipelines.sensor_pipeline import (
    generate_synthetic_data, train_model,
    get_live_sensor_reading, predict_risk, append_to_history,
)

print("=" * 55)
print("  FarmGuard AI — Sample Data Generator")
print("=" * 55)

# 1. Generate training dataset
print("\n[1/3] Generating 2000-row synthetic training dataset...")
df = generate_synthetic_data(n_samples=2000)
os.makedirs("data", exist_ok=True)
df.to_csv("data/training_dataset.csv", index=False)
print(f"  Saved → data/training_dataset.csv  ({len(df)} rows)")
print("  Risk distribution:")
print(df["risk_level"].value_counts().to_string())

# 2. Train model
print("\n[2/3] Training Random Forest risk model...")
model, le, report = train_model(df, save=True)
print("  Saved → models/risk_model.pkl")
print("\n  Classification Report:")
print(report)

# 3. Seed sensor history with 50 readings
print("[3/3] Seeding sensor history (50 readings)...")
for i in range(50):
    ppe_v = (i % 4 == 0) * 2 + (i % 7 == 0)   # sprinkle in some violations
    reading = get_live_sensor_reading(ppe_v)
    risk, _ = predict_risk(reading, model, le)
    append_to_history(reading, risk)

print(f"  Saved → data/sensor_history.csv")

print("\n✅ All done! Now run:")
print("   streamlit run app.py")
