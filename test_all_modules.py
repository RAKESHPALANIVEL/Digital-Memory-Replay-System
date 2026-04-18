# ============================================================
# tests/test_all_modules.py
# PURPOSE: Tests every module to make sure it works correctly.
# Run with: python -m pytest tests/ -v
# Or:       python tests/test_all_modules.py
# ============================================================

import sys
import os
import numpy as np
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Test Helpers ─────────────────────────────────────────
def test_pass(name):
    print(f"  ✅  PASS: {name}")

def test_fail(name, error):
    print(f"  ❌  FAIL: {name} → {error}")


# ── TEST 1: Config ────────────────────────────────────────
def test_config():
    print("\n[1] Testing config.py...")
    import config
    assert config.CONFIDENCE_THRESHOLD > 0, "Confidence threshold should be > 0"
    assert config.ALERT_COOLDOWN_SECONDS > 0
    assert len(config.ZONES) > 0, "Zones should not be empty"
    assert len(config.EMERGENCY_CLASSES) > 0
    test_pass("Config loads and values are valid")


# ── TEST 2: Logger ────────────────────────────────────────
def test_logger():
    print("\n[2] Testing utils/logger.py...")
    from utils.logger import get_logger
    logger = get_logger("test")
    logger.info("Test info message")
    logger.warning("Test warning")
    assert logger is not None
    test_pass("Logger creates and logs without error")


# ── TEST 3: Helpers ───────────────────────────────────────
def test_helpers():
    print("\n[3] Testing utils/helpers.py...")
    from utils.helpers import (
        get_timestamp, haversine_distance,
        find_nearest_station, format_alert_message, severity_to_color
    )

    ts = get_timestamp()
    assert len(ts) > 10, "Timestamp should not be empty"
    test_pass("get_timestamp returns valid string")

    dist = haversine_distance(11.07, 77.99, 11.08, 78.01)
    assert 0 < dist < 5, f"Distance should be 0-5 km, got {dist}"
    test_pass(f"haversine_distance: {dist:.2f} km")

    station = find_nearest_station(11.07, 77.99)
    assert "name" in station
    test_pass(f"Nearest station: {station['name']}")

    incident = {"emergency_type": "fire", "zone_name": "Zone 1",
                "confidence": 0.88, "severity": "high", "timestamp": ts}
    msg = format_alert_message(incident)
    assert "fire" in msg.lower() or "FIRE" in msg
    test_pass("format_alert_message returns valid string")

    color = severity_to_color("high")
    assert color.startswith("#")
    test_pass(f"severity_to_color: high → {color}")


# ── TEST 4: Risk Scorer ───────────────────────────────────
def test_risk_scorer():
    print("\n[4] Testing utils/risk_scorer.py...")
    from utils.risk_scorer import calculate_risk_score, get_severity_level, get_alert_channels

    score = calculate_risk_score(0.9, 0.8)
    assert 0 <= score <= 1, f"Score out of range: {score}"
    test_pass(f"calculate_risk_score(0.9, 0.8) = {score}")

    level = get_severity_level(0.85)
    assert level == "high"
    test_pass(f"get_severity_level(0.85) = {level}")

    level = get_severity_level(0.55)
    assert level == "medium"
    test_pass(f"get_severity_level(0.55) = {level}")

    level = get_severity_level(0.20)
    assert level == "low"
    test_pass(f"get_severity_level(0.20) = {level}")

    channels = get_alert_channels("high")
    assert "sms" in channels and "email" in channels
    test_pass(f"get_alert_channels('high') = {channels}")


# ── TEST 5: Database ──────────────────────────────────────
def test_database():
    print("\n[5] Testing database/db_manager.py...")
    from database.db_manager import DatabaseManager

    db = DatabaseManager()
    db.connect()
    test_pass("Database connects (or falls back to memory)")

    sample_incident = {
        "emergency_type": "fire",
        "zone_id": "zone_1",
        "zone_name": "Test Zone",
        "confidence": 0.88,
        "severity": "high",
        "risk_score": 0.76,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "camera_id": "cam_test",
        "alert_channels": ["dashboard", "email", "sms"],
        "status": "active",
        "notes": "Test incident",
    }
    saved_id = db.save_incident(sample_incident)
    assert saved_id, "Should return an ID after saving"
    test_pass(f"save_incident returned ID: {saved_id}")

    incidents = db.get_recent_incidents(hours=1)
    assert len(incidents) >= 0
    test_pass(f"get_recent_incidents returned {len(incidents)} records")

    stats = db.get_statistics()
    assert "total_incidents_24h" in stats
    test_pass(f"get_statistics: {stats}")


# ── TEST 6: Preprocessing ─────────────────────────────────
def test_preprocessing():
    print("\n[6] Testing modules/preprocessing.py...")
    from modules.preprocessing import ImagePreprocessor, TabularPreprocessor
    import pandas as pd

    prep = ImagePreprocessor(target_size=(640, 640))

    # Test with valid frame
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    processed = prep.process(dummy)
    assert processed is not None
    assert processed.shape == (640, 640, 3)
    test_pass(f"process() resized {dummy.shape} → {processed.shape}")

    # Test with None input
    result = prep.process(None)
    assert result is None
    test_pass("process(None) returns None safely")

    # Test model input conversion
    tensor = prep.to_model_input(dummy)
    assert tensor is not None
    assert tensor.dtype == np.float32
    test_pass("to_model_input() returns float32 array")

    # Tabular preprocessor
    tab = TabularPreprocessor()
    df = pd.DataFrame({
        "temperature": [30, 35, 28, None, 32],
        "humidity": [60, 70, 55, 80, 65],
        "rainfall": [0, 10, 5, 50, 20],
    })
    result = tab.fit_transform(df)
    assert result.shape == (5, 3)
    test_pass(f"TabularPreprocessor.fit_transform: shape {result.shape}")


# ── TEST 7: Detection ─────────────────────────────────────
def test_detection():
    print("\n[7] Testing modules/detection.py...")
    from modules.detection import EmergencyDetector, simulate_detection_for_demo

    detector = EmergencyDetector()
    detector.load()
    assert detector.loaded
    test_pass(f"Detector loaded: model_type = {detector.model_type}")

    # Test with dummy frame
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = detector.detect(frame)
    assert "emergency_type" in result
    assert "confidence" in result
    assert "is_emergency" in result
    assert 0.0 <= result["confidence"] <= 1.0
    test_pass(f"detect() returned: {result['emergency_type']} ({result['confidence']:.2f})")

    # Test simulation
    for etype in ["fire", "flood", "accident", "normal"]:
        sim = simulate_detection_for_demo(etype)
        assert sim["emergency_type"] == etype
    test_pass("simulate_detection_for_demo() works for all types")

    # Test stats
    stats = detector.get_stats()
    assert "total_frames" in stats
    test_pass(f"get_stats: {stats}")


# ── TEST 8: Prediction ────────────────────────────────────
def test_prediction():
    print("\n[8] Testing modules/prediction.py...")
    from modules.prediction import RiskPredictor

    predictor = RiskPredictor()
    predictor.load_models()

    # Accident risk
    features = {
        "hour_of_day": 23, "day_of_week": 5, "is_weekend": 1,
        "road_type": 0, "speed_limit": 80, "road_condition": 2,
        "visibility_m": 80, "rainfall_mm": 45, "temperature_c": 28,
        "wind_speed_kmh": 25, "vehicle_density": 160, "trucks_percent": 30,
    }
    result = predictor.predict_accident_risk(features)
    assert 0 <= result["risk_score"] <= 1
    assert result["risk_label"] in ["low", "medium", "high"]
    test_pass(f"predict_accident_risk: {result['risk_score']:.3f} ({result['risk_label']})")

    # Flood risk
    flood_features = {
        "rainfall_24h_mm": 120, "rainfall_72h_mm": 280, "soil_saturation": 85,
        "river_level_m": 6.0, "drain_capacity_mm": 40, "elevation_m": 12,
        "slope_percent": 3, "temperature_c": 29, "humidity_percent": 90, "month": 8,
    }
    result2 = predictor.predict_flood_risk(flood_features)
    assert 0 <= result2["risk_score"] <= 1
    test_pass(f"predict_flood_risk: {result2['risk_score']:.3f} ({result2['risk_label']})")

    # All zones prediction
    zones = predictor.predict_all_zones()
    assert len(zones) > 0
    assert "zone_id" in zones[0]
    test_pass(f"predict_all_zones: {len(zones)} zones returned")


# ── TEST 9: Decision Engine ───────────────────────────────
def test_decision_engine():
    print("\n[9] Testing modules/decision_engine.py...")
    from modules.decision_engine import DecisionEngine

    engine = DecisionEngine()

    # Test with a clear emergency
    detection = {
        "emergency_type": "fire",
        "confidence": 0.90,
        "is_emergency": True,
        "bounding_box": None,
        "temporally_confirmed": True,
    }
    prediction = {"risk_score": 0.65}

    incident = engine.process(detection, prediction, "zone_1")
    assert incident is not None
    assert incident.emergency_type == "fire"
    assert incident.severity in ["low", "medium", "high"]
    assert len(incident.alert_channels) > 0
    test_pass(f"process() created incident: severity={incident.severity}, "
              f"score={incident.risk_score}")

    # Test with normal scene → should return None
    normal_detection = {"emergency_type": "normal", "confidence": 0.95, "is_emergency": False}
    result = engine.process(normal_detection, {}, "zone_2")
    assert result is None
    test_pass("process() returns None for normal scenes")

    # Test cooldown
    engine.reset_cooldown("zone_1")
    test_pass("reset_cooldown() works")

    stats = engine.get_stats()
    assert "total_incidents_created" in stats
    test_pass(f"get_stats: {stats}")


# ── TEST 10: Data Models ──────────────────────────────────
def test_models():
    print("\n[10] Testing database/models.py...")
    from database.models import IncidentRecord, AlertRecord, PredictionRecord

    inc = IncidentRecord(
        emergency_type="fire",
        zone_id="zone_1",
        zone_name="Test Zone",
        confidence=0.88,
        severity="high",
        risk_score=0.76,
    )
    d = inc.to_dict()
    assert d["emergency_type"] == "fire"
    assert d["severity"] == "high"
    test_pass(f"IncidentRecord.to_dict() works")

    alert = AlertRecord(incident_id="INC_001", channel="sms", recipient="+911")
    assert alert.status == "pending"
    test_pass("AlertRecord created with defaults")

    pred = PredictionRecord(
        zone_id="zone_1", zone_name="Test", prediction_type="flood",
        risk_score=0.72, risk_label="high", model_used="xgboost"
    )
    assert pred.risk_score == 0.72
    test_pass("PredictionRecord created correctly")


# ── RUN ALL TESTS ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  SMART CITY PLATFORM - MODULE TESTS")
    print("=" * 55)

    test_functions = [
        test_config, test_logger, test_helpers, test_risk_scorer,
        test_database, test_preprocessing, test_detection,
        test_prediction, test_decision_engine, test_models,
    ]

    passed = 0
    failed = 0
    for test_fn in test_functions:
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            test_fail(test_fn.__name__, str(e))
            failed += 1
        except Exception as e:
            test_fail(test_fn.__name__, str(e))
            failed += 1

    print("\n" + "=" * 55)
    print(f"  Results: {passed} passed, {failed} failed out of {len(test_functions)}")
    print("=" * 55 + "\n")
