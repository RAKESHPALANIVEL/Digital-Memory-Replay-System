# ============================================================
# models/train_flood.py
# PURPOSE: Trains an XGBoost model to predict flood risk.
# Command: python models/train_flood.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

print("=" * 50)
print("FLOOD RISK PREDICTION MODEL TRAINING")
print("=" * 50)

print("\nLoading data...")
df = pd.read_csv("models/flood_training_data.csv")
print(f"Loaded {len(df)} rows")

feature_cols = [c for c in df.columns if c != "flood_occurred"]
X = df[feature_cols].values
y = df["flood_occurred"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "models/flood_scaler.pkl")
joblib.dump(feature_cols, "models/flood_features.pkl")

print("Training XGBoost model...")
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Flood", "Flood"]))
auc = roc_auc_score(y_test, y_prob)
print(f"AUC-ROC Score: {auc:.4f}")

joblib.dump(model, "models/flood_model.pkl")
print("\nFlood model saved to models/flood_model.pkl")
print("Training complete!")
