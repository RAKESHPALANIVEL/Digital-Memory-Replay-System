# ============================================================
# models/sample_data_generator.py
# PURPOSE: Generates realistic fake training datasets for
# the accident and flood prediction models.
# Run this FIRST before training models.
# Command: python models/sample_data_generator.py
# ============================================================

import pandas as pd
import numpy as np
import os

os.makedirs("models", exist_ok=True)
np.random.seed(42)
N = 2000  # Number of sample rows

print("Generating accident training data...")

# ─────────────────────────────────────────────────────────────
# ACCIDENT DATASET
# Features that affect road accident probability:
# ─────────────────────────────────────────────────────────────
df_accident = pd.DataFrame({
    # Time features
    "hour_of_day":      np.random.randint(0, 24, N),
    "day_of_week":      np.random.randint(0, 7, N),   # 0=Monday, 6=Sunday
    "is_weekend":       np.random.randint(0, 2, N),

    # Road conditions
    "road_type":        np.random.choice(["highway", "urban", "rural"], N),
    "speed_limit":      np.random.choice([30, 40, 50, 60, 80, 100], N),
    "road_condition":   np.random.choice(["dry", "wet", "icy"], N),
    "visibility_m":     np.random.uniform(50, 500, N),

    # Weather
    "rainfall_mm":      np.random.uniform(0, 100, N),
    "temperature_c":    np.random.uniform(10, 45, N),
    "wind_speed_kmh":   np.random.uniform(0, 80, N),

    # Traffic
    "vehicle_density":  np.random.randint(10, 200, N),
    "trucks_percent":   np.random.uniform(5, 40, N),
})

# Create realistic labels:
# Higher accident risk with: rain + night + high speed + wet road
def accident_risk(row):
    score = 0
    if row["rainfall_mm"] > 20: score += 0.3
    if row["hour_of_day"] < 6 or row["hour_of_day"] > 22: score += 0.2
    if row["speed_limit"] >= 80: score += 0.2
    if row["road_condition"] in ["wet", "icy"]: score += 0.25
    if row["visibility_m"] < 100: score += 0.2
    if row["vehicle_density"] > 150: score += 0.15
    return int(score + np.random.normal(0, 0.1) > 0.5)

df_accident["accident_occurred"] = df_accident.apply(accident_risk, axis=1)
df_accident.to_csv("models/accident_training_data.csv", index=False)
print(f"Accident data saved: {N} rows, {df_accident['accident_occurred'].sum()} accidents")

# ─────────────────────────────────────────────────────────────
# FLOOD DATASET
# ─────────────────────────────────────────────────────────────
print("Generating flood training data...")

df_flood = pd.DataFrame({
    "rainfall_24h_mm":   np.random.uniform(0, 200, N),
    "rainfall_72h_mm":   np.random.uniform(0, 400, N),
    "soil_saturation":   np.random.uniform(0, 100, N),
    "river_level_m":     np.random.uniform(0.5, 8, N),
    "drain_capacity_mm": np.random.uniform(10, 100, N),
    "elevation_m":       np.random.uniform(5, 200, N),
    "slope_percent":     np.random.uniform(0, 30, N),
    "temperature_c":     np.random.uniform(15, 40, N),
    "humidity_percent":  np.random.uniform(40, 100, N),
    "month":             np.random.randint(1, 13, N),
})

def flood_risk(row):
    score = 0
    if row["rainfall_24h_mm"] > 80: score += 0.35
    if row["rainfall_72h_mm"] > 200: score += 0.25
    if row["soil_saturation"] > 80: score += 0.2
    if row["river_level_m"] > 5: score += 0.25
    if row["elevation_m"] < 20: score += 0.15
    if row["month"] in [6, 7, 8, 9]: score += 0.1   # Monsoon months
    return int(score + np.random.normal(0, 0.08) > 0.6)

df_flood["flood_occurred"] = df_flood.apply(flood_risk, axis=1)
df_flood.to_csv("models/flood_training_data.csv", index=False)
print(f"Flood data saved: {N} rows, {df_flood['flood_occurred'].sum()} floods")

print("\nDone! Now run:")
print("  python models/train_accident.py")
print("  python models/train_flood.py")
