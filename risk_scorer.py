# ============================================================
# utils/risk_scorer.py
# PURPOSE: Calculates a combined risk score from detection
# confidence and prediction risk. Used by Decision Engine
# to decide whether to send Low / Medium / High alert.
# ============================================================

from config import LOW_THRESHOLD, HIGH_THRESHOLD
from utils.logger import get_logger

logger = get_logger(__name__)


def calculate_risk_score(detection_confidence: float, prediction_risk: float = 0.0) -> float:
    """
    Combines the real-time detection confidence with the ML prediction
    risk score into a single composite score (0.0 to 1.0).

    Formula:
        risk_score = (0.6 × detection_confidence) + (0.4 × prediction_risk)

    The 60/40 weighting prioritizes what the camera actually sees (detection)
    over the statistical prediction, but prediction still matters.

    Arguments:
        detection_confidence: float from 0.0 to 1.0
            How sure the AI is that an emergency was detected.
        prediction_risk: float from 0.0 to 1.0
            How risky the zone is based on historical data.

    Returns:
        float: composite risk score from 0.0 to 1.0
    """
    score = (0.6 * detection_confidence) + (0.4 * prediction_risk)
    score = round(min(1.0, max(0.0, score)), 4)  # Clamp to [0.0, 1.0]
    logger.debug(f"Risk score: {score} (conf={detection_confidence}, pred={prediction_risk})")
    return score


def get_severity_level(risk_score: float) -> str:
    """
    Converts a numeric risk score into a severity category string.

    Thresholds (set in config.py):
        score < 0.40  → "low"    → Dashboard notification only
        score < 0.70  → "medium" → Dashboard + Email
        score >= 0.70 → "high"   → Dashboard + Email + SMS + Buzzer

    Arguments:
        risk_score: float from 0.0 to 1.0

    Returns:
        "low", "medium", or "high" as a string
    """
    if risk_score >= HIGH_THRESHOLD:
        severity = "high"
    elif risk_score >= LOW_THRESHOLD:
        severity = "medium"
    else:
        severity = "low"

    logger.debug(f"Severity level: {severity} for score {risk_score}")
    return severity


def get_alert_channels(severity: str) -> list:
    """
    Returns the list of alert channels that should be activated
    for a given severity level.

    Arguments:
        severity: "low", "medium", or "high"

    Returns:
        List of channel names to activate
    """
    channels = {
        "low":    ["dashboard"],
        "medium": ["dashboard", "email"],
        "high":   ["dashboard", "email", "sms", "iot"],
    }
    return channels.get(severity, ["dashboard"])
