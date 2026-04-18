# ============================================================
# models/train_accident.py
# PURPOSE: Trains a Random Forest model to predict accident risk.
# Run AFTER sample_data_generator.py
# Command: python models/train_accident.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

os.makedirs("models", exist_ok=True)

print("=" * 50)
print("ACCIDENT RISK PREDICTION MODEL TRAINING")
print("=" * 50)

# ── Step 1: Load Data ────────────────────────────────────────
print("\nStep 1: Loading training data...")
df = pd.read_csv("models/accident_training_data.csv")
print(f"Loaded {len(df)} rows")

# ── Step 2: Encode Text Columns ─────────────────────────────
print("\nStep 2: Encoding categorical columns...")
le_road_type = LabelEncoder()
le_road_cond = LabelEncoder()
df["road_type"] = le_road_type.fit_transform(df["road_type"])
df["road_condition"] = le_road_cond.fit_transform(df["road_condition"])

# Save encoders for use during prediction
joblib.dump(le_road_type, "models/le_road_type.pkl")
joblib.dump(le_road_cond, "models/le_road_cond.pkl")

# ── Step 3: Split Features and Labels ────────────────────────
feature_cols = [c for c in df.columns if c != "accident_occurred"]
X = df[feature_cols].values
y = df["accident_occurred"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training: {len(X_train)} rows | Test: {len(X_test)} rows")

# ── Step 4: Normalize Features ───────────────────────────────
print("\nStep 3: Normalizing features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "models/accident_scaler.pkl")

# ── Step 5: Train Model ──────────────────────────────────────
print("\nStep 4: Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=150,      # Number of trees
    max_depth=12,          # Maximum tree depth
    min_samples_split=5,   # Minimum samples to split a node
    random_state=42,
    n_jobs=-1,             # Use all CPU cores
    class_weight="balanced"  # Handle imbalanced classes
)
model.fit(X_train, y_train)

# ── Step 6: Evaluate ─────────────────────────────────────────
print("\nStep 5: Evaluating model...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Accident", "Accident"]))
auc = roc_auc_score(y_test, y_prob)
print(f"AUC-ROC Score: {auc:.4f}")

# ── Step 7: Feature Importance ───────────────────────────────
print("\nTop 5 Most Important Features:")
importances = model.feature_importances_
for i in np.argsort(importances)[::-1][:5]:
    print(f"  {feature_cols[i]}: {importances[i]:.4f}")

# ── Step 8: Save Model ───────────────────────────────────────
joblib.dump(model, "models/accident_model.pkl")
joblib.dump(feature_cols, "models/accident_features.pkl")
print("\nModel saved to models/accident_model.pkl")
print("Training complete!")
