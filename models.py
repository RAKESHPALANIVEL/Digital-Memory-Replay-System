# ============================================================
# database/models.py
# PURPOSE: Defines the data structures (like blueprints) for
# all records stored in the database.
# Python dataclasses are used - they automatically give
# __init__, __repr__, and easy dict conversion.
# ============================================================

from dataclasses import dataclass, field, asdict
from typing import Optional, List
from datetime import datetime


@dataclass
class IncidentRecord:
    """
    Represents one detected emergency incident.
    Created every time the detection module finds an emergency.
    
    Example:
        incident = IncidentRecord(
            emergency_type="fire",
            zone_id="zone_1",
            zone_name="Main Market",
            confidence=0.87,
            severity="high",
            risk_score=0.76
        )
        # Save to DB as dict:
        db.save(incident.to_dict())
    """
    # Core fields
    emergency_type: str          # "fire", "smoke", "accident", "violence", "flood"
    zone_id: str                 # "zone_1", "zone_2", etc.
    zone_name: str               # Human-readable zone name
    confidence: float            # AI confidence score (0.0 - 1.0)
    severity: str                # "low", "medium", or "high"
    risk_score: float            # Combined risk score (0.0 - 1.0)

    # Optional fields with defaults
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    camera_id: str = "cam_001"
    lat: float = 0.0
    lon: float = 0.0
    nearest_station: str = ""
    alert_sent: bool = False
    alert_channels: List[str] = field(default_factory=list)
    status: str = "active"      # "active", "acknowledged", "resolved"
    notes: str = ""
    frame_path: str = ""        # Path to saved evidence frame image

    def to_dict(self) -> dict:
        """Converts this object to a plain dictionary for MongoDB storage."""
        return asdict(self)


@dataclass
class AlertRecord:
    """
    Represents one sent alert notification.
    Created for every alert dispatched by the Alert Manager.
    
    Example:
        alert = AlertRecord(
            incident_id="inc_001",
            channel="sms",
            recipient="+91-9876543210",
            status="delivered"
        )
    """
    incident_id: str             # Links back to the IncidentRecord
    channel: str                 # "sms", "email", "dashboard", "iot"
    recipient: str               # Phone number or email address
    status: str = "pending"      # "pending", "delivered", "failed"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    latency_ms: Optional[float] = None  # How long delivery took
    error_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PredictionRecord:
    """
    Represents one risk prediction result for a zone.
    Created by the Prediction Module every refresh cycle.
    """
    zone_id: str
    zone_name: str
    prediction_type: str         # "accident", "flood", "fire"
    risk_score: float            # 0.0 to 1.0
    risk_label: str              # "low", "medium", "high"
    model_used: str              # "random_forest", "xgboost", "lstm"
    features_used: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)
