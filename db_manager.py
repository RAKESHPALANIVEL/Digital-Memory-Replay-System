# ============================================================
# database/db_manager.py
# MODULE 8: DATABASE MODULE
# PURPOSE: All database read/write operations in one place.
# Uses MongoDB via pymongo. Falls back to a simple in-memory
# list if MongoDB is not installed/running (for testing).
# ============================================================

import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class DatabaseManager:
    """
    Handles all database operations for the platform.

    USAGE:
        db = DatabaseManager()
        db.connect()

        # Save an incident
        db.save_incident(incident_dict)

        # Get all recent incidents
        incidents = db.get_recent_incidents(hours=24)
    """

    def __init__(self):
        self.client = None
        self.db = None
        self.connected = False

        # In-memory fallback storage (used when MongoDB is not available)
        # This lets the system run without MongoDB for testing/demo purposes
        self._memory_incidents: List[Dict] = []
        self._memory_alerts: List[Dict] = []
        self._memory_predictions: List[Dict] = []

    def connect(self) -> bool:
        """
        Connects to MongoDB.
        If MongoDB is not running, falls back to in-memory storage.
        
        Returns: True if connected to MongoDB, False if using fallback.
        """
        try:
            import pymongo
            self.client = pymongo.MongoClient(
                config.MONGO_URI,
                serverSelectionTimeoutMS=3000  # 3 second timeout
            )
            # Test the connection
            self.client.server_info()
            self.db = self.client[config.MONGO_DB_NAME]

            # Create indexes for faster queries
            self.db.incidents.create_index([("timestamp", -1)])
            self.db.incidents.create_index([("zone_id", 1)])
            self.db.incidents.create_index([("severity", 1)])

            self.connected = True
            logger.info(f"Connected to MongoDB: {config.MONGO_URI}")
            return True

        except Exception as e:
            logger.warning(f"MongoDB not available ({e}). Using in-memory storage.")
            self.connected = False
            return False

    # ────────────────────────────────────────────
    # INCIDENT OPERATIONS
    # ────────────────────────────────────────────

    def save_incident(self, incident: Dict) -> str:
        """
        Saves a new incident record to the database.
        
        Arguments:
            incident: Dictionary with all incident fields
            
        Returns:
            String ID of the saved record
        """
        # Add a unique ID based on timestamp
        incident["_id"] = f"INC_{int(time.time() * 1000)}"

        if self.connected:
            result = self.db.incidents.insert_one(incident)
            logger.info(f"Saved incident to MongoDB: {incident['_id']}")
            return str(result.inserted_id)
        else:
            self._memory_incidents.append(incident)
            logger.info(f"Saved incident to memory: {incident['_id']}")
            return incident["_id"]

    def get_recent_incidents(self, hours: int = 24) -> List[Dict]:
        """
        Returns all incidents from the last N hours.
        
        Arguments:
            hours: How many hours back to look (default: 24)
            
        Returns:
            List of incident dictionaries, newest first
        """
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()

        if self.connected:
            cursor = self.db.incidents.find(
                {"timestamp": {"$gte": cutoff}},
                {"_id": 0}  # Exclude MongoDB's _id from results
            ).sort("timestamp", -1)
            return list(cursor)
        else:
            # Filter in-memory list
            return [
                inc for inc in reversed(self._memory_incidents)
                if inc.get("timestamp", "") >= cutoff
            ]

    def get_incidents_by_severity(self, severity: str) -> List[Dict]:
        """Returns all incidents of a specific severity level."""
        if self.connected:
            return list(self.db.incidents.find({"severity": severity}, {"_id": 0}))
        else:
            return [i for i in self._memory_incidents if i.get("severity") == severity]

    def get_incident_count_today(self) -> Dict:
        """
        Returns count of today's incidents grouped by emergency type.
        Useful for the dashboard KPI cards.
        
        Returns:
            Dict like {"fire": 3, "accident": 1, "total": 4}
        """
        today_start = datetime.now().replace(hour=0, minute=0, second=0).isoformat()
        today_incidents = [
            i for i in self.get_recent_incidents(hours=24)
            if i.get("timestamp", "") >= today_start
        ]

        counts = {}
        for inc in today_incidents:
            etype = inc.get("emergency_type", "unknown")
            counts[etype] = counts.get(etype, 0) + 1
        counts["total"] = len(today_incidents)
        return counts

    def acknowledge_incident(self, incident_id: str, notes: str = "") -> bool:
        """Marks an incident as acknowledged by an operator."""
        update = {"status": "acknowledged", "notes": notes}

        if self.connected:
            result = self.db.incidents.update_one(
                {"_id": incident_id},
                {"$set": update}
            )
            return result.modified_count > 0
        else:
            for inc in self._memory_incidents:
                if inc.get("_id") == incident_id:
                    inc.update(update)
                    return True
            return False

    # ────────────────────────────────────────────
    # ALERT LOG OPERATIONS
    # ────────────────────────────────────────────

    def save_alert(self, alert: Dict) -> str:
        """Saves an alert delivery record."""
        alert["_id"] = f"ALT_{int(time.time() * 1000)}"

        if self.connected:
            result = self.db.alerts.insert_one(alert)
            return str(result.inserted_id)
        else:
            self._memory_alerts.append(alert)
            return alert["_id"]

    def get_alert_history(self, limit: int = 50) -> List[Dict]:
        """Returns the most recent N alert records."""
        if self.connected:
            return list(self.db.alerts.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit))
        else:
            return list(reversed(self._memory_alerts))[-limit:]

    # ────────────────────────────────────────────
    # PREDICTION OPERATIONS
    # ────────────────────────────────────────────

    def save_prediction(self, prediction: Dict):
        """Saves a risk prediction result."""
        prediction["_id"] = f"PRED_{int(time.time() * 1000)}"

        if self.connected:
            self.db.predictions.insert_one(prediction)
        else:
            self._memory_predictions.append(prediction)

    def get_latest_predictions(self) -> List[Dict]:
        """Returns the most recent prediction for each zone."""
        if self.connected:
            return list(self.db.predictions.find({}, {"_id": 0}).sort("timestamp", -1).limit(20))
        else:
            return list(reversed(self._memory_predictions))[:20]

    # ────────────────────────────────────────────
    # STATISTICS
    # ────────────────────────────────────────────

    def get_statistics(self) -> Dict:
        """
        Returns dashboard statistics.
        Used by the KPI metrics row on the dashboard.
        """
        recent = self.get_recent_incidents(hours=24)
        high = [i for i in recent if i.get("severity") == "high"]
        medium = [i for i in recent if i.get("severity") == "medium"]

        return {
            "total_incidents_24h": len(recent),
            "high_severity": len(high),
            "medium_severity": len(medium),
            "low_severity": len(recent) - len(high) - len(medium),
            "alerts_sent": len(self.get_alert_history(limit=1000)),
            "db_connected": self.connected,
        }
