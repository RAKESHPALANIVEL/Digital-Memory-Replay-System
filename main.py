# ============================================================
# main.py
# ENTRY POINT - Master runner for the entire project.
# Run this file to start the system.
#
# USAGE:
#   python main.py                    → Run full pipeline demo
#   python main.py --dashboard        → Launch Streamlit dashboard
#   python main.py --api              → Launch FastAPI backend only
#   python main.py --train            → Train ML models
#   python main.py --test             → Run all module tests
# ============================================================

import sys
import os
import time
import argparse
import subprocess

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.logger import get_logger
import config

logger = get_logger("main")


def print_banner():
    """Prints a startup banner."""
    print("\n" + "=" * 65)
    print("  SMART CITY EMERGENCY INTELLIGENCE PLATFORM")
    print(f"  Version: {config.APP_VERSION}")
    print("=" * 65)
    print("  Modules: Detection | Prediction | Alerts | Dashboard | API")
    print("=" * 65 + "\n")


def run_pipeline_demo():
    """
    Runs a complete demo of the full AI pipeline without any camera.
    Shows each module working in sequence using simulated data.
    Perfect for understanding how everything connects.
    """
    print_banner()
    logger.info("Starting FULL PIPELINE DEMO (no camera needed)")
    print()

    # ── MODULE 1: Data Collection ─────────────────────────
    print("─" * 50)
    print("MODULE 1: Data Collection")
    print("─" * 50)
    from modules.data_collection import WeatherDataFetcher
    weather = WeatherDataFetcher().get_weather(11.07, 77.99)
    logger.info(f"Weather data fetched: temp={weather['temperature']}°C, "
                f"rain={weather['rainfall_mm']}mm")
    print()

    # ── MODULE 2: Preprocessing ───────────────────────────
    print("─" * 50)
    print("MODULE 2: Preprocessing")
    print("─" * 50)
    import numpy as np
    from modules.preprocessing import ImagePreprocessor
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    preprocessor = ImagePreprocessor()
    processed = preprocessor.process(dummy_frame)
    logger.info(f"Frame preprocessed: {dummy_frame.shape} → {processed.shape}")
    print()

    # ── MODULE 3: Detection ───────────────────────────────
    print("─" * 50)
    print("MODULE 3: Emergency Detection (AI)")
    print("─" * 50)
    from modules.detection import EmergencyDetector, simulate_detection_for_demo
    detector = EmergencyDetector()
    detector.load()

    # Simulate 5 detection cycles
    for i in range(5):
        result = simulate_detection_for_demo()
        status = "🚨 EMERGENCY" if result["is_emergency"] else "✅ Normal"
        logger.info(
            f"Frame {i+1}: {status} | "
            f"Type: {result['emergency_type']:10s} | "
            f"Confidence: {result['confidence']:.2f}"
        )
    print()

    # ── MODULE 4: Prediction ──────────────────────────────
    print("─" * 50)
    print("MODULE 4: Risk Prediction (ML)")
    print("─" * 50)
    from modules.prediction import RiskPredictor
    predictor = RiskPredictor()
    predictor.load_models()

    accident_result = predictor.predict_accident_risk({
        "hour_of_day": 23, "day_of_week": 5, "is_weekend": 1,
        "road_type": 0, "speed_limit": 80, "road_condition": 2,
        "visibility_m": 80, "rainfall_mm": 45, "temperature_c": 28,
        "wind_speed_kmh": 25, "vehicle_density": 160, "trucks_percent": 30,
    })
    flood_result = predictor.predict_flood_risk({
        "rainfall_24h_mm": 120, "rainfall_72h_mm": 280, "soil_saturation": 85,
        "river_level_m": 6.2, "drain_capacity_mm": 40, "elevation_m": 12,
        "slope_percent": 3, "temperature_c": 29, "humidity_percent": 90, "month": 8,
    })

    logger.info(f"Accident Risk: {accident_result['risk_score']:.3f} → {accident_result['risk_label'].upper()}")
    logger.info(f"Flood Risk:    {flood_result['risk_score']:.3f} → {flood_result['risk_label'].upper()}")
    print()

    # ── MODULE 5: Decision Engine ─────────────────────────
    print("─" * 50)
    print("MODULE 5: Decision Engine")
    print("─" * 50)
    from modules.decision_engine import DecisionEngine
    engine = DecisionEngine()

    fire_detection = {
        "emergency_type": "fire",
        "confidence": 0.88,
        "is_emergency": True,
        "bounding_box": None,
        "temporally_confirmed": True,
    }
    incident = engine.process(fire_detection, accident_result, "zone_1")
    if incident:
        logger.info(f"Incident created!")
        logger.info(f"  Type:     {incident.emergency_type}")
        logger.info(f"  Severity: {incident.severity.upper()}")
        logger.info(f"  Score:    {incident.risk_score}")
        logger.info(f"  Channels: {incident.alert_channels}")
        logger.info(f"  Action:   {incident.notes}")
    print()

    # ── MODULE 6: Alert Manager ───────────────────────────
    print("─" * 50)
    print("MODULE 6: Safety Alert Integration")
    print("─" * 50)
    from alerts.alert_manager import AlertManager
    alert_mgr = AlertManager()
    alert_mgr.setup()

    if incident:
        results = alert_mgr.dispatch(incident.to_dict())
        logger.info(f"Alert dispatch results: {results}")
    print()

    # ── MODULE 8: Database ────────────────────────────────
    print("─" * 50)
    print("MODULE 8: Database")
    print("─" * 50)
    from database.db_manager import DatabaseManager
    db = DatabaseManager()
    db.connect()

    if incident:
        saved_id = db.save_incident(incident.to_dict())
        logger.info(f"Incident saved to DB with ID: {saved_id}")

    stats = db.get_statistics()
    logger.info(f"DB Stats: {stats}")
    print()

    # ── SUMMARY ──────────────────────────────────────────
    print("=" * 50)
    print("✅  PIPELINE DEMO COMPLETE")
    print()
    print("All modules are working!")
    print()
    print("Next steps:")
    print("  • Run dashboard: streamlit run modules/dashboard.py")
    print("  • Run API:       python api/backend_api.py")
    print("  • Train models:  python main.py --train")
    print("=" * 50)

    alert_mgr.teardown()


def train_models():
    """Trains all ML prediction models."""
    print_banner()
    logger.info("Training ML models...")

    logger.info("Step 1: Generating training data...")
    subprocess.run([sys.executable, "models/sample_data_generator.py"], check=True)

    logger.info("Step 2: Training accident prediction model...")
    subprocess.run([sys.executable, "models/train_accident.py"], check=True)

    logger.info("Step 3: Training flood prediction model...")
    subprocess.run([sys.executable, "models/train_flood.py"], check=True)

    logger.info("All models trained successfully!")


def launch_dashboard():
    """Launches the Streamlit dashboard."""
    print_banner()
    logger.info("Launching Streamlit dashboard...")
    logger.info("Open your browser at: http://localhost:8501")
    subprocess.run(["streamlit", "run", "modules/dashboard.py",
                    "--server.port", "8501",
                    "--browser.gatherUsageStats", "false"])


def launch_api():
    """Launches the FastAPI backend."""
    print_banner()
    logger.info("Launching FastAPI backend...")
    logger.info("API docs at: http://localhost:8000/docs")
    subprocess.run([sys.executable, "api/backend_api.py"])


def run_tests():
    """Runs all module tests."""
    print_banner()
    logger.info("Running all module tests...")
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=False)


# ── CLI Argument Parser ───────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Smart City Emergency Intelligence Platform"
    )
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit dashboard")
    parser.add_argument("--api",       action="store_true", help="Launch FastAPI backend")
    parser.add_argument("--train",     action="store_true", help="Train ML models")
    parser.add_argument("--test",      action="store_true", help="Run tests")
    args = parser.parse_args()

    if args.dashboard:
        launch_dashboard()
    elif args.api:
        launch_api()
    elif args.train:
        train_models()
    elif args.test:
        run_tests()
    else:
        run_pipeline_demo()
