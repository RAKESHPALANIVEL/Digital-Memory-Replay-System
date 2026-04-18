# ============================================================
# utils/helpers.py
# PURPOSE: Small helper functions used across all modules.
# Keeps code DRY (Don't Repeat Yourself).
# ============================================================

import time
import math
from datetime import datetime
from typing import Tuple, Dict, Any
from utils.logger import get_logger

logger = get_logger(__name__)


def get_timestamp() -> str:
    """Returns current date and time as a formatted string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_iso_timestamp() -> str:
    """Returns ISO format timestamp for database storage."""
    return datetime.now().isoformat()


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculates straight-line distance between two GPS coordinates in kilometers.
    Used by Decision Engine to find nearest emergency station.
    
    Example:
        dist = haversine_distance(11.07, 77.99, 11.08, 78.01)
        print(dist)  # ~1.4 km
    """
    R = 6371  # Earth radius in kilometers

    # Convert degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # Haversine formula
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))

    return R * c


def find_nearest_station(incident_lat: float, incident_lon: float) -> Dict:
    """
    Finds the nearest emergency response station to a given GPS location.
    In a real system, this would query a database of station locations.
    Here we use a hardcoded example list.
    
    Returns: dict with station name, distance, and phone number
    """
    # Example stations - replace with your real database
    stations = [
        {"name": "Central Fire Station", "lat": 11.0741, "lon": 77.9997, "phone": "+91-9876543210", "type": "fire"},
        {"name": "City Police HQ",       "lat": 11.0800, "lon": 78.0100, "phone": "+91-9876543211", "type": "police"},
        {"name": "District Hospital",    "lat": 11.0650, "lon": 77.9850, "phone": "+91-9876543212", "type": "medical"},
        {"name": "Traffic Control",      "lat": 11.0900, "lon": 78.0200, "phone": "+91-9876543213", "type": "traffic"},
    ]

    nearest = None
    min_dist = float("inf")

    for station in stations:
        dist = haversine_distance(incident_lat, incident_lon, station["lat"], station["lon"])
        if dist < min_dist:
            min_dist = dist
            nearest = {**station, "distance_km": round(dist, 2)}

    logger.info(f"Nearest station: {nearest['name']} ({nearest['distance_km']} km)")
    return nearest


def format_alert_message(incident: Dict) -> str:
    """
    Formats a clean alert message string from an incident dictionary.
    Used for SMS and email subjects.
    
    Example output:
        "🚨 HIGH ALERT: fire detected at Zone 1 - Main Market
         Confidence: 87% | Time: 2025-04-10 14:32:01"
    """
    severity_emoji = {"low": "🟡", "medium": "🟠", "high": "🔴"}.get(
        incident.get("severity", "low"), "🔴"
    )

    return (
        f"{severity_emoji} {incident.get('severity', 'UNKNOWN').upper()} ALERT: "
        f"{incident.get('emergency_type', 'Emergency')} detected at "
        f"{incident.get('zone_name', 'Unknown Zone')}\n"
        f"Confidence: {int(incident.get('confidence', 0) * 100)}% | "
        f"Time: {incident.get('timestamp', get_timestamp())}"
    )


def severity_to_color(severity: str) -> str:
    """Maps severity level to a hex color code for dashboard display."""
    colors = {
        "low":    "#FFC107",  # Yellow
        "medium": "#FF7043",  # Orange
        "high":   "#F44336",  # Red
        "normal": "#4CAF50",  # Green
    }
    return colors.get(severity.lower(), "#9E9E9E")


def calculate_uptime(start_time: float) -> str:
    """
    Returns human-readable uptime string.
    
    Example:
        start = time.time()
        time.sleep(3665)
        print(calculate_uptime(start))  # "1h 01m 05s"
    """
    elapsed = int(time.time() - start_time)
    hours = elapsed // 3600
    minutes = (elapsed % 3600) // 60
    seconds = elapsed % 60
    return f"{hours}h {minutes:02d}m {seconds:02d}s"


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamps a value between min and max. Useful for confidence scores."""
    return max(min_val, min(max_val, value))
