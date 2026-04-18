# ============================================================
# config.py
# PURPOSE: Central configuration file for the entire project.
# All settings are read from .env file or use default values.
# Every other module imports from this file.
# ============================================================

import os
from dotenv import load_dotenv

# Load the .env file automatically
load_dotenv()

# ─────────────────────────────────────────────
# TWILIO SMS SETTINGS
# ─────────────────────────────────────────────
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "")
ALERT_TO_NUMBER = os.getenv("ALERT_TO_NUMBER", "")

# ─────────────────────────────────────────────
# EMAIL SETTINGS
# ─────────────────────────────────────────────
EMAIL_SENDER = os.getenv("EMAIL_SENDER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_RECIPIENT = os.getenv("EMAIL_RECIPIENT", "admin@example.com")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))

# ─────────────────────────────────────────────
# DATABASE SETTINGS
# ─────────────────────────────────────────────
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "smart_city_emergency")

# ─────────────────────────────────────────────
# MQTT IOT SETTINGS
# ─────────────────────────────────────────────
MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "emergency/alert")

# ─────────────────────────────────────────────
# DETECTION SETTINGS
# ─────────────────────────────────────────────
# Minimum confidence score to trigger an alert (0.0 to 1.0)
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))

# How many consecutive frames must show detection before alerting
# This prevents false alerts from a single bad frame
TEMPORAL_CONSISTENCY_FRAMES = 3

# ─────────────────────────────────────────────
# ALERT SETTINGS
# ─────────────────────────────────────────────
# Seconds to wait before sending another alert for the same zone
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", "300"))

# Severity score thresholds
# Score < LOW_THRESHOLD  -> Low severity  (dashboard only)
# Score < HIGH_THRESHOLD -> Medium severity (dashboard + email)
# Score >= HIGH_THRESHOLD -> High severity (dashboard + email + SMS + buzzer)
LOW_THRESHOLD = 0.40
HIGH_THRESHOLD = 0.70

# ─────────────────────────────────────────────
# MODEL FILE PATHS
# ─────────────────────────────────────────────
ACCIDENT_MODEL_PATH = "models/accident_model.pkl"
FLOOD_MODEL_PATH = "models/flood_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# ─────────────────────────────────────────────
# CAMERA SETTINGS
# ─────────────────────────────────────────────
# 0 = webcam, or use RTSP URL like "rtsp://192.168.1.100:554/stream"
DEFAULT_CAMERA_SOURCE = 0

# Frames per second to read from camera
CAMERA_FPS = 5

# ─────────────────────────────────────────────
# APP SETTINGS
# ─────────────────────────────────────────────
DEBUG_MODE = os.getenv("DEBUG_MODE", "True").lower() == "true"
APP_TITLE = "Smart City Emergency Intelligence Platform"
APP_VERSION = "1.0.0"

# Emergency class names the detection module will identify
EMERGENCY_CLASSES = ["fire", "smoke", "accident", "violence", "flood", "normal"]

# ─────────────────────────────────────────────
# ZONE DEFINITIONS
# Example zones for a city - add your real locations
# ─────────────────────────────────────────────
ZONES = {
    "zone_1": {"name": "Main Market", "lat": 11.0741, "lon": 77.9997, "type": "commercial"},
    "zone_2": {"name": "College Campus", "lat": 11.0800, "lon": 78.0100, "type": "education"},
    "zone_3": {"name": "Industrial Area", "lat": 11.0650, "lon": 77.9850, "type": "industrial"},
    "zone_4": {"name": "Residential North", "lat": 11.0900, "lon": 78.0200, "type": "residential"},
}
