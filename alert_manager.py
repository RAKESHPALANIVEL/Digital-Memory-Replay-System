# ============================================================
# alerts/alert_manager.py
# MODULE 6: SAFETY ALERT INTEGRATION MODULE
# PURPOSE: Coordinates all alert channels in one place.
# Receives an IncidentRecord and dispatches to the right
# channels based on severity level.
# SEVERITY → CHANNELS:
#   low    → dashboard only
#   medium → dashboard + email
#   high   → dashboard + email + SMS + IoT buzzer
# ============================================================

import time
import threading
from typing import Dict, List
from alerts.sms_alert import SMSAlerter
from alerts.email_alert import EmailAlerter
from alerts.iot_alert import IoTAlerter
from utils.logger import get_logger

logger = get_logger(__name__)


class AlertManager:
    """
    Central alert coordinator. Receives an incident and dispatches
    all required alert channels simultaneously using threads
    (so no single slow channel blocks the others).

    USAGE:
        manager = AlertManager()
        manager.setup()

        # When an incident is detected:
        results = manager.dispatch(incident_dict)
        print(results)
        # {"sms": True, "email": True, "iot": False, "dashboard": True}
    """

    def __init__(self):
        self.sms = SMSAlerter()
        self.email = EmailAlerter()
        self.iot = IoTAlerter()

        # Keeps a log of all alerts sent this session
        self.alert_log: List[Dict] = []

        # Dashboard notification queue (read by dashboard.py)
        self.dashboard_queue: List[Dict] = []
        self._max_queue_size = 100

    def setup(self):
        """
        Initializes all alert channels.
        Call this once when the application starts.
        """
        logger.info("Setting up alert channels...")
        iot_ok = self.iot.connect()
        logger.info(f"Alert channels ready | IoT: {'✓' if iot_ok else '✗ (disabled)'}")

    def dispatch(self, incident: dict) -> Dict[str, bool]:
        """
        Dispatches alerts to all channels required for this severity.
        Channels run in parallel (threads) to minimise total latency.

        Arguments:
            incident: IncidentRecord.to_dict() or any dict with:
                      emergency_type, severity, zone_name, confidence, etc.

        Returns:
            Dict mapping channel name → True/False (success/failure)
        """
        severity = incident.get("severity", "low")
        channels = incident.get("alert_channels", ["dashboard"])
        results = {}
        start_time = time.time()

        logger.info(
            f"Dispatching alerts | Severity: {severity.upper()} | "
            f"Channels: {channels} | Zone: {incident.get('zone_name', '?')}"
        )

        # ── Always add to dashboard queue ────────────────────
        self._add_to_dashboard(incident)
        results["dashboard"] = True

        # ── Run other channels in parallel threads ────────────
        threads = []
        thread_results = {}

        def send_sms():
            thread_results["sms"] = self.sms.send_incident_alert(incident)

        def send_email():
            thread_results["email"] = self.email.send_incident_alert(incident)

        def trigger_iot():
            thread_results["iot"] = self.iot.trigger_alarm(
                incident.get("emergency_type", "unknown"),
                severity,
                incident.get("zone_name", "")
            )

        # Launch appropriate channels based on severity
        if "sms" in channels:
            t = threading.Thread(target=send_sms, daemon=True)
            threads.append(t)

        if "email" in channels:
            t = threading.Thread(target=send_email, daemon=True)
            threads.append(t)

        if "iot" in channels:
            t = threading.Thread(target=trigger_iot, daemon=True)
            threads.append(t)

        # Start all threads simultaneously
        for t in threads:
            t.start()

        # Wait for all to finish (max 15 seconds)
        for t in threads:
            t.join(timeout=15)

        results.update(thread_results)

        # ── Log this alert dispatch ───────────────────────────
        latency_ms = round((time.time() - start_time) * 1000, 1)
        log_entry = {
            "incident_id":    incident.get("_id", "unknown"),
            "emergency_type": incident.get("emergency_type"),
            "severity":       severity,
            "zone":           incident.get("zone_name"),
            "channels":       channels,
            "results":        results,
            "latency_ms":     latency_ms,
            "timestamp":      time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.alert_log.append(log_entry)

        # Count successes
        success_count = sum(1 for v in results.values() if v)
        logger.info(
            f"Alert dispatch complete | "
            f"{success_count}/{len(results)} channels successful | "
            f"Latency: {latency_ms}ms"
        )

        return results

    def _add_to_dashboard(self, incident: dict):
        """
        Adds incident to the dashboard notification queue.
        Dashboard reads from this queue to show live alerts.
        """
        notification = {
            "emergency_type": incident.get("emergency_type", "unknown"),
            "severity":       incident.get("severity", "low"),
            "zone_name":      incident.get("zone_name", "Unknown"),
            "confidence":     incident.get("confidence", 0),
            "risk_score":     incident.get("risk_score", 0),
            "notes":          incident.get("notes", ""),
            "timestamp":      time.strftime("%H:%M:%S"),
            "read":           False,
        }

        self.dashboard_queue.append(notification)

        # Keep queue from growing infinitely
        if len(self.dashboard_queue) > self._max_queue_size:
            self.dashboard_queue.pop(0)

    def get_unread_alerts(self) -> List[Dict]:
        """Returns alerts not yet shown on the dashboard."""
        unread = [a for a in self.dashboard_queue if not a.get("read")]
        for a in unread:
            a["read"] = True  # Mark as read
        return unread

    def get_alert_summary(self) -> Dict:
        """Returns statistics about all alerts sent this session."""
        if not self.alert_log:
            return {"total": 0}

        sms_ok =   sum(1 for a in self.alert_log if a["results"].get("sms"))
        email_ok = sum(1 for a in self.alert_log if a["results"].get("email"))
        iot_ok =   sum(1 for a in self.alert_log if a["results"].get("iot"))
        avg_ms =   sum(a["latency_ms"] for a in self.alert_log) / len(self.alert_log)

        return {
            "total":           len(self.alert_log),
            "sms_sent":        sms_ok,
            "emails_sent":     email_ok,
            "iot_triggered":   iot_ok,
            "avg_latency_ms":  round(avg_ms, 1),
        }

    def teardown(self):
        """Cleanly shuts down all alert connections."""
        self.iot.disconnect()
        logger.info("Alert manager shut down.")
