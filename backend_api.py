# ============================================================
# api/backend_api.py
# MODULE 9: BACKEND / API MODULE
# PURPOSE: FastAPI REST backend that connects all modules.
# Exposes HTTP endpoints for uploading images, getting
# incidents, triggering detections, and fetching predictions.
#
# HOW TO RUN:
#   python api/backend_api.py
#   Then open: http://localhost:8000/docs (interactive API docs)
# ============================================================

import sys
import os
import io
import time
import base64
import numpy as np

# Add parent folder to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
from PIL import Image

from modules.preprocessing import ImagePreprocessor
from modules.detection import EmergencyDetector
from modules.prediction import RiskPredictor
from modules.decision_engine import DecisionEngine
from alerts.alert_manager import AlertManager
from database.db_manager import DatabaseManager
from utils.logger import get_logger
import config

logger = get_logger(__name__)

# ── Initialize all modules ────────────────────────────────
app = FastAPI(
    title=config.APP_TITLE,
    version=config.APP_VERSION,
    description=(
        "REST API for the AI-Powered Smart City Emergency Intelligence Platform. "
        "Upload images for detection, query risk predictions, and manage incidents."
    )
)

# Allow cross-origin requests (needed for React frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Module instances (initialized on startup)
preprocessor = ImagePreprocessor()
detector = EmergencyDetector()
predictor = RiskPredictor()
decision_engine = DecisionEngine()
alert_manager = AlertManager()
db = DatabaseManager()

START_TIME = time.time()


@app.on_event("startup")
async def startup_event():
    """Runs when the API server starts."""
    logger.info("Starting Smart City Emergency API...")
    detector.load()
    predictor.load_models()
    alert_manager.setup()
    db.connect()
    logger.info("All modules loaded. API ready.")


@app.on_event("shutdown")
async def shutdown_event():
    """Runs when the API server stops."""
    alert_manager.teardown()
    logger.info("API server shut down.")


# ── Request / Response Models ─────────────────────────────

class DetectionResponse(BaseModel):
    emergency_type: str
    confidence: float
    is_emergency: bool
    severity: Optional[str] = None
    risk_score: Optional[float] = None
    alert_channels: Optional[List[str]] = None
    recommended_action: Optional[str] = None
    processing_time_ms: float


class PredictionRequest(BaseModel):
    zone_id: str = "zone_1"
    rainfall_mm: float = 0.0
    temperature_c: float = 30.0
    humidity_percent: float = 60.0
    wind_speed_kmh: float = 10.0
    hour_of_day: int = 12
    is_weekend: int = 0


# ── API ENDPOINTS ─────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "app": config.APP_TITLE,
        "version": config.APP_VERSION,
        "uptime_seconds": round(time.time() - START_TIME),
    }


@app.get("/api/v1/health", tags=["Health"])
def health_check():
    """Detailed system health status."""
    return {
        "api": "healthy",
        "detector_loaded": detector.loaded,
        "models_loaded": predictor.models_loaded,
        "db_connected": db.connected,
        "uptime_seconds": round(time.time() - START_TIME),
    }


@app.post("/api/v1/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_emergency(
    file: UploadFile = File(...),
    zone_id: str = Query("zone_1", description="Zone ID for context"),
    camera_id: str = Query("cam_001", description="Camera identifier")
):
    """
    Upload an image to detect emergencies.

    - Accepts JPEG, PNG, BMP images
    - Returns detected emergency type, confidence, and severity
    - Automatically saves incidents to database and triggers alerts

    Example curl:
        curl -X POST "http://localhost:8000/api/v1/detect" \\
             -F "file=@fire_photo.jpg" \\
             -F "zone_id=zone_1"
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, etc.)")

    # Read uploaded image bytes
    contents = await file.read()

    # Convert bytes to numpy array (OpenCV format)
    img_array = np.array(Image.open(io.BytesIO(contents)).convert("RGB"))
    # PIL is RGB, OpenCV is BGR - swap channels
    import cv2
    frame = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Preprocess
    processed = preprocessor.process(frame)
    if processed is None:
        raise HTTPException(status_code=422, detail="Could not process the uploaded image")

    # Detect
    detection = detector.detect(processed)

    # Get zone prediction context
    prediction = predictor.predict_accident_risk({
        "hour_of_day": int(time.strftime("%H")),
        "rainfall_mm": 0,
        "road_condition": 0,
        "speed_limit": 50,
        "vehicle_density": 80,
        "temperature_c": 30,
        "wind_speed_kmh": 10,
        "visibility_m": 300,
        "day_of_week": 1,
        "is_weekend": 0,
        "trucks_percent": 15,
    })

    # Decision engine creates incident if emergency found
    incident = decision_engine.process(detection, prediction, zone_id, camera_id)

    response_data = DetectionResponse(
        emergency_type=detection["emergency_type"],
        confidence=detection["confidence"],
        is_emergency=detection["is_emergency"],
        processing_time_ms=detection.get("processing_time_ms", 0),
    )

    if incident:
        incident_dict = incident.to_dict()
        db.save_incident(incident_dict)
        alert_manager.dispatch(incident_dict)

        response_data.severity = incident.severity
        response_data.risk_score = incident.risk_score
        response_data.alert_channels = incident.alert_channels
        response_data.recommended_action = incident.notes

    return response_data


@app.get("/api/v1/predict", tags=["Prediction"])
def get_risk_predictions(zone_id: Optional[str] = None):
    """
    Get current risk predictions for all zones (or a specific zone).
    Predictions include accident, flood, and fire risk scores.
    """
    all_predictions = predictor.predict_all_zones()

    if zone_id:
        zone_preds = [p for p in all_predictions if p["zone_id"] == zone_id]
        if not zone_preds:
            raise HTTPException(status_code=404, detail=f"Zone '{zone_id}' not found")
        return zone_preds[0]

    return {"predictions": all_predictions, "count": len(all_predictions)}


@app.get("/api/v1/incidents", tags=["Incidents"])
def get_incidents(
    hours: int = Query(24, description="How many hours back to fetch"),
    severity: Optional[str] = Query(None, description="Filter by severity: low/medium/high"),
    limit: int = Query(50, description="Maximum number of results")
):
    """
    Retrieve recent incidents from the database.

    Query parameters:
    - hours: Look back N hours (default: 24)
    - severity: Filter by 'low', 'medium', or 'high'
    - limit: Max records to return
    """
    if severity:
        incidents = db.get_incidents_by_severity(severity)
    else:
        incidents = db.get_recent_incidents(hours=hours)

    return {
        "incidents": incidents[:limit],
        "count": len(incidents[:limit]),
        "hours_searched": hours,
    }


@app.get("/api/v1/statistics", tags=["Dashboard"])
def get_statistics():
    """Returns platform-wide statistics for the dashboard."""
    stats = db.get_statistics()
    stats["detector"] = detector.get_stats()
    stats["decision_engine"] = decision_engine.get_stats()
    stats["alerts"] = alert_manager.get_alert_summary()
    return stats


@app.post("/api/v1/incidents/{incident_id}/acknowledge", tags=["Incidents"])
def acknowledge_incident(incident_id: str, notes: str = ""):
    """Mark an incident as acknowledged by an operator."""
    success = db.acknowledge_incident(incident_id, notes)
    if not success:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"message": "Incident acknowledged", "incident_id": incident_id}


@app.get("/api/v1/zones", tags=["Zones"])
def get_zones():
    """Returns all configured city zones with metadata."""
    return {"zones": config.ZONES}


@app.post("/api/v1/demo/trigger", tags=["Demo"])
def trigger_demo_alert(
    emergency_type: str = Query("fire", description="fire/smoke/accident/violence/flood"),
    zone_id: str = Query("zone_1"),
    severity: str = Query("high")
):
    """
    Triggers a demo alert for testing purposes.
    Does NOT require a camera or real detection.
    """
    from modules.detection import simulate_detection_for_demo
    detection = simulate_detection_for_demo(emergency_type)
    detection["is_emergency"] = True

    incident = decision_engine.process(detection, {}, zone_id)
    if incident:
        incident.severity = severity  # Override with requested severity
        incident_dict = incident.to_dict()
        db.save_incident(incident_dict)
        alert_manager.dispatch(incident_dict)
        return {"message": "Demo alert triggered", "incident": incident_dict}

    return {"message": "No incident created (check confidence threshold)"}


# ── Run the server ────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server on http://localhost:8000")
    logger.info("API docs available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
