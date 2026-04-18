# ============================================================
# modules/decision_engine.py
# MODULE 5: DECISION ENGINE
# PURPOSE: Takes detection + prediction outputs and decides:
# 1. What is the severity level?
# 2. What alerts should be sent?
# 3. Who is the nearest responder?
# 4. What action should be recommended?
# Creates a complete IncidentRecord ready for DB and alerts.
# ============================================================

import time
from typing import Dict, Optional
from utils.logger import get_logger
from utils.risk_scorer import calculate_risk_score, get_severity_level, get_alert_channels
from utils.helpers import find_nearest_station, format_alert_message, get_iso_timestamp
from database.models import IncidentRecord
import config

logger = get_logger(__name__)


class DecisionEngine:
    """
    Transforms raw detection/prediction data into a structured
    IncidentRecord with severity, recommended actions, and alert plan.

    USAGE:
        engine = DecisionEngine()

        detection = {"emergency_type": "fire", "confidence": 0.87, "is_emergency": True}
        prediction = {"risk_score": 0.65}
        zone_id = "zone_1"

        incident = engine.process(detection, prediction, zone_id)
        # Returns IncidentRecord if emergency, None if normal
    """

    def __init__(self):
        # Cooldown tracker: zone_id -> last alert timestamp
        # Prevents spamming alerts for the same ongoing incident
        self._cooldown_tracker: Dict[str, float] = {}
        self.total_processed = 0
        self.total_incidents_created = 0

    def process(
        self,
        detection: Dict,
        prediction: Dict = None,
        zone_id: str = "zone_1",
        camera_id: str = "cam_001"
    ) -> Optional[IncidentRecord]:
        """
        Main decision function.
        
        Arguments:
            detection: Output from EmergencyDetector.detect()
            prediction: Output from RiskPredictor.predict_*() (optional)
            zone_id: Which zone the camera is in
            camera_id: Camera identifier
        
        Returns:
            IncidentRecord if an actionable incident was created
            None if no emergency or in cooldown period
        """
        self.total_processed += 1

        # ── 1. Check if this is an emergency at all ──────────
        if not detection.get("is_emergency", False):
            return None  # Normal scene - no action needed

        # ── 2. Get zone information ──────────────────────────
        zone_info = config.ZONES.get(zone_id, {
            "name": "Unknown Zone", "lat": 0.0, "lon": 0.0, "type": "unknown"
        })

        # ── 3. Calculate composite risk score ────────────────
        detection_conf = detection.get("confidence", 0.5)
        prediction_risk = (prediction or {}).get("risk_score", 0.0)
        risk_score = calculate_risk_score(detection_conf, prediction_risk)

        # ── 4. Determine severity level ──────────────────────
        severity = get_severity_level(risk_score)
        alert_channels = get_alert_channels(severity)

        # ── 5. Check cooldown (prevent duplicate alerts) ─────
        last_alert_time = self._cooldown_tracker.get(zone_id, 0)
        time_since_last = time.time() - last_alert_time
        in_cooldown = time_since_last < config.ALERT_COOLDOWN_SECONDS

        if in_cooldown and severity != "high":
            # Only suppress low/medium alerts during cooldown
            # High severity always gets through
            logger.info(
                f"Zone {zone_id} in cooldown ({int(time_since_last)}s / "
                f"{config.ALERT_COOLDOWN_SECONDS}s). Suppressing {severity} alert."
            )
            return None

        # ── 6. Find nearest emergency station ────────────────
        nearest = find_nearest_station(zone_info.get("lat", 0), zone_info.get("lon", 0))

        # ── 7. Generate action recommendation ────────────────
        action = self._recommend_action(detection.get("emergency_type"), severity)

        # ── 8. Build the IncidentRecord ──────────────────────
        incident = IncidentRecord(
            emergency_type = detection.get("emergency_type", "unknown"),
            zone_id        = zone_id,
            zone_name      = zone_info.get("name", "Unknown"),
            confidence     = round(detection_conf, 4),
            severity       = severity,
            risk_score     = round(risk_score, 4),
            timestamp      = get_iso_timestamp(),
            camera_id      = camera_id,
            lat            = zone_info.get("lat", 0.0),
            lon            = zone_info.get("lon", 0.0),
            nearest_station = nearest.get("name", "") if nearest else "",
            alert_channels  = alert_channels,
            notes           = action,
        )

        # ── 9. Update cooldown tracker ───────────────────────
        self._cooldown_tracker[zone_id] = time.time()
        self.total_incidents_created += 1

        logger.info(
            f"INCIDENT CREATED | Type: {incident.emergency_type} | "
            f"Severity: {severity.upper()} | Zone: {zone_info['name']} | "
            f"Score: {risk_score:.3f} | Channels: {alert_channels}"
        )

        return incident

    def _recommend_action(self, emergency_type: str, severity: str) -> str:
        """
        Returns a plain-English recommended action for operators.
        """
        actions = {
            "fire": {
                "high":   "DISPATCH fire brigade immediately. Evacuate building. Call 101.",
                "medium": "Alert fire department. Monitor closely. Prepare evacuation.",
                "low":    "Monitor situation. Verify with camera operator.",
            },
            "smoke": {
                "high":   "Possible fire. Dispatch fire brigade. Investigate immediately.",
                "medium": "Investigate smoke source. Alert facility management.",
                "low":    "Check area for smoke source. May be cooking or vehicle exhaust.",
            },
            "accident": {
                "high":   "Dispatch ambulance and police immediately. Clear traffic. Call 108.",
                "medium": "Alert traffic control. Dispatch patrol vehicle.",
                "low":    "Monitor traffic flow. Alert nearest patrol.",
            },
            "violence": {
                "high":   "DISPATCH police immediately. Do not engage. Preserve evidence.",
                "medium": "Alert police control room. Monitor closely.",
                "low":    "Flag for review. Alert security personnel.",
            },
            "flood": {
                "high":   "Issue flood warning. Initiate evacuation protocol. Notify NDRF.",
                "medium": "Monitor water levels. Alert local authorities. Prepare sandbags.",
                "low":    "Watch water level trend. Inform civic drainage team.",
            },
        }
        return actions.get(emergency_type, {}).get(severity, "Alert relevant authorities and monitor.")

    def get_stats(self) -> Dict:
        """Returns decision engine statistics."""
        return {
            "total_frames_evaluated": self.total_processed,
            "total_incidents_created": self.total_incidents_created,
            "zones_in_cooldown": len([
                z for z, t in self._cooldown_tracker.items()
                if (time.time() - t) < config.ALERT_COOLDOWN_SECONDS
            ]),
        }

    def reset_cooldown(self, zone_id: str):
        """Manually clear cooldown for a zone (for testing)."""
        self._cooldown_tracker.pop(zone_id, None)
        logger.info(f"Cooldown reset for zone: {zone_id}")
