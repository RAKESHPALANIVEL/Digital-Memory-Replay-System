# ============================================================
# modules/prediction.py
# MODULE 4: PREDICTION MODULE (MACHINE LEARNING)
# PURPOSE: Predicts future emergency risk from historical data.
# Uses trained ML models (Random Forest, XGBoost).
# Returns risk scores per zone for accident, flood, fire risk.
# ============================================================

import os
import time
import random
import numpy as np
from typing import Dict, List
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class RiskPredictor:
    """
    Predicts future emergency risk for zones using ML models.
    
    USAGE:
        predictor = RiskPredictor()
        predictor.load_models()
        
        # Predict accident risk
        features = {
            "hour_of_day": 22,
            "rainfall_mm": 35,
            "speed_limit": 80,
            "road_condition": 1,  # 1=wet
            ...
        }
        result = predictor.predict_accident_risk(features)
        print(result)
        # {"risk_score": 0.78, "risk_label": "high", "model": "random_forest"}
    """

    def __init__(self):
        self.accident_model = None
        self.flood_model = None
        self.accident_scaler = None
        self.flood_scaler = None
        self.accident_features = None
        self.flood_features = None
        self.models_loaded = False

    def load_models(self) -> bool:
        """
        Loads trained ML models from the models/ folder.
        If model files don't exist, uses a statistical fallback.
        Returns True if real models loaded, False if using fallback.
        """
        try:
            import joblib

            accident_path = "models/accident_model.pkl"
            flood_path = "models/flood_model.pkl"

            if os.path.exists(accident_path) and os.path.exists(flood_path):
                self.accident_model = joblib.load(accident_path)
                self.flood_model = joblib.load(flood_path)
                self.accident_scaler = joblib.load("models/accident_scaler.pkl")
                self.flood_scaler = joblib.load("models/flood_scaler.pkl")
                self.accident_features = joblib.load("models/accident_features.pkl")
                self.flood_features = joblib.load("models/flood_features.pkl")
                self.models_loaded = True
                logger.info("ML prediction models loaded successfully")
                return True
            else:
                logger.warning("Model files not found. Run: python models/train_accident.py")
                logger.warning("Using statistical fallback for predictions.")
                self.models_loaded = False
                return False

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            self.models_loaded = False
            return False

    def predict_accident_risk(self, features: Dict) -> Dict:
        """
        Predicts road accident probability for given conditions.
        
        Arguments:
            features: Dict with keys matching accident model features:
                - hour_of_day (0-23)
                - day_of_week (0-6)
                - is_weekend (0 or 1)
                - road_type (0=highway, 1=rural, 2=urban as encoded int)
                - speed_limit (30, 40, 50, 60, 80, 100)
                - road_condition (0=dry, 1=icy, 2=wet as encoded int)
                - visibility_m (50-500)
                - rainfall_mm (0-100)
                - temperature_c (10-45)
                - wind_speed_kmh (0-80)
                - vehicle_density (10-200)
                - trucks_percent (5-40)
        
        Returns:
            {"risk_score": float, "risk_label": str, "model": str}
        """
        if self.models_loaded and self.accident_model is not None:
            try:
                # Build feature vector in the right order
                X = np.array([[features.get(f, 0) for f in self.accident_features]])
                X_scaled = self.accident_scaler.transform(X)
                prob = self.accident_model.predict_proba(X_scaled)[0][1]
                return self._make_prediction_result(prob, "random_forest")
            except Exception as e:
                logger.error(f"Accident prediction failed: {e}")

        # Fallback: calculate risk from raw features using simple rules
        return self._statistical_accident_risk(features)

    def predict_flood_risk(self, features: Dict) -> Dict:
        """
        Predicts flood probability using weather and terrain features.
        
        Arguments:
            features: Dict with keys:
                - rainfall_24h_mm (0-200)
                - rainfall_72h_mm (0-400)
                - soil_saturation (0-100)
                - river_level_m (0.5-8)
                - drain_capacity_mm (10-100)
                - elevation_m (5-200)
                - slope_percent (0-30)
                - temperature_c
                - humidity_percent
                - month (1-12)
        """
        if self.models_loaded and self.flood_model is not None:
            try:
                X = np.array([[features.get(f, 0) for f in self.flood_features]])
                X_scaled = self.flood_scaler.transform(X)
                prob = self.flood_model.predict_proba(X_scaled)[0][1]
                return self._make_prediction_result(prob, "xgboost")
            except Exception as e:
                logger.error(f"Flood prediction failed: {e}")

        return self._statistical_flood_risk(features)

    def predict_fire_risk(self, features: Dict) -> Dict:
        """
        Estimates fire risk from environmental conditions.
        Uses a weighted scoring approach (no separate ML model).
        
        Arguments:
            features: Dict with temperature, humidity, wind_speed, rainfall_mm
        """
        score = 0.0

        temp = features.get("temperature_c", 30)
        humidity = features.get("humidity_percent", 60)
        wind = features.get("wind_speed_kmh", 10)
        rain = features.get("rainfall_mm", 0)

        if temp > 38:       score += 0.25
        elif temp > 32:     score += 0.10

        if humidity < 30:   score += 0.30
        elif humidity < 50: score += 0.15

        if wind > 30:       score += 0.20
        elif wind > 15:     score += 0.10

        if rain == 0:       score += 0.15
        elif rain < 5:      score += 0.05

        score = min(1.0, score)
        return self._make_prediction_result(score, "weighted_rule")

    def predict_all_zones(self, weather_data: Dict = None) -> List[Dict]:
        """
        Runs all predictions for all configured zones.
        Returns a list of prediction results, one per zone.
        Used by the dashboard to show the risk map.
        
        Arguments:
            weather_data: Current weather from WeatherDataFetcher
                          (or uses dummy data if None)
        """
        if weather_data is None:
            weather_data = self._dummy_weather()

        results = []
        for zone_id, zone_info in config.ZONES.items():
            # Add zone-specific factors to weather data
            features_accident = {
                **weather_data,
                "hour_of_day": int(time.strftime("%H")),
                "day_of_week": int(time.strftime("%w")),
                "is_weekend": 1 if int(time.strftime("%w")) in [0, 6] else 0,
                "road_type": 2,
                "speed_limit": 50,
                "road_condition": 2 if weather_data.get("rainfall_mm", 0) > 5 else 0,
                "visibility_m": 500,
                "vehicle_density": random.randint(50, 150),
                "trucks_percent": random.uniform(10, 30),
            }

            features_flood = {
                **weather_data,
                "rainfall_24h_mm": weather_data.get("rainfall_mm", 0) * 24,
                "rainfall_72h_mm": weather_data.get("rainfall_mm", 0) * 72,
                "soil_saturation": random.uniform(40, 90),
                "river_level_m":   random.uniform(1, 6),
                "drain_capacity_mm": 50,
                "elevation_m":     random.uniform(10, 100),
                "slope_percent":   random.uniform(1, 15),
                "month": int(time.strftime("%m")),
            }

            accident_pred = self.predict_accident_risk(features_accident)
            flood_pred    = self.predict_flood_risk(features_flood)
            fire_pred     = self.predict_fire_risk(weather_data)

            # Combined zone risk = max of all three
            combined_score = max(
                accident_pred["risk_score"],
                flood_pred["risk_score"],
                fire_pred["risk_score"]
            )

            results.append({
                "zone_id":       zone_id,
                "zone_name":     zone_info["name"],
                "lat":           zone_info["lat"],
                "lon":           zone_info["lon"],
                "accident_risk": accident_pred["risk_score"],
                "flood_risk":    flood_pred["risk_score"],
                "fire_risk":     fire_pred["risk_score"],
                "combined_risk": round(combined_score, 3),
                "risk_label":    self._score_to_label(combined_score),
                "timestamp":     time.strftime("%Y-%m-%d %H:%M:%S"),
            })

        return results

    # ── Private helpers ──────────────────────────────────────

    def _make_prediction_result(self, score: float, model_name: str) -> Dict:
        score = round(float(np.clip(score, 0.0, 1.0)), 4)
        return {
            "risk_score": score,
            "risk_label": self._score_to_label(score),
            "model": model_name,
        }

    def _score_to_label(self, score: float) -> str:
        if score >= config.HIGH_THRESHOLD:   return "high"
        if score >= config.LOW_THRESHOLD:    return "medium"
        return "low"

    def _statistical_accident_risk(self, f: Dict) -> Dict:
        """Fallback rule-based accident scoring."""
        score = 0.0
        if f.get("rainfall_mm", 0) > 20:    score += 0.25
        if f.get("hour_of_day", 12) < 5:    score += 0.20
        if f.get("speed_limit", 50) >= 80:  score += 0.20
        if f.get("road_condition", 0) > 0:  score += 0.20
        score += random.uniform(-0.05, 0.05)
        return self._make_prediction_result(score, "rule_fallback")

    def _statistical_flood_risk(self, f: Dict) -> Dict:
        """Fallback rule-based flood scoring."""
        score = 0.0
        if f.get("rainfall_24h_mm", 0) > 80:   score += 0.35
        if f.get("soil_saturation", 50) > 80:   score += 0.25
        if f.get("river_level_m", 2) > 5:       score += 0.25
        if f.get("elevation_m", 50) < 20:        score += 0.15
        score += random.uniform(-0.05, 0.05)
        return self._make_prediction_result(score, "rule_fallback")

    def _dummy_weather(self) -> Dict:
        return {
            "temperature_c": random.uniform(28, 38),
            "humidity_percent": random.randint(55, 85),
            "wind_speed_kmh": random.uniform(5, 25),
            "rainfall_mm": random.uniform(0, 30),
            "temperature": random.uniform(28, 38),
            "humidity": random.randint(55, 85),
            "wind_speed": random.uniform(5, 25),
        }
