# ============================================================
# alerts/sms_alert.py
# PURPOSE: Sends SMS alerts via Twilio API.
# Only runs for HIGH severity incidents.
# ============================================================

from utils.logger import get_logger
import config

logger = get_logger(__name__)


class SMSAlerter:
    """
    Sends SMS messages using Twilio.
    
    SETUP:
    1. Create a free account at https://www.twilio.com
    2. Get Account SID, Auth Token, and a From number
    3. Add them to your .env file
    
    USAGE:
        sms = SMSAlerter()
        success = sms.send("Fire detected at Main Market! Time: 14:32")
    """

    def __init__(self):
        self.account_sid = config.TWILIO_ACCOUNT_SID
        self.auth_token = config.TWILIO_AUTH_TOKEN
        self.from_number = config.TWILIO_FROM_NUMBER
        self.to_number = config.ALERT_TO_NUMBER
        self.client = None

    def _get_client(self):
        """Lazily creates Twilio client on first use."""
        if self.client is None:
            try:
                from twilio.rest import Client
                self.client = Client(self.account_sid, self.auth_token)
            except ImportError:
                logger.error("Twilio not installed. Run: pip install twilio")
            except Exception as e:
                logger.error(f"Twilio client error: {e}")
        return self.client

    def send(self, message: str, to_number: str = None) -> bool:
        """
        Sends an SMS message.
        
        Arguments:
            message: Text to send (max 160 chars for single SMS)
            to_number: Override recipient number (optional)
        
        Returns:
            True if sent successfully, False otherwise
        """
        recipient = to_number or self.to_number

        # Validate credentials exist
        if not self.account_sid or not self.auth_token:
            logger.warning("Twilio credentials missing. SMS not sent. (Check .env file)")
            return False

        client = self._get_client()
        if client is None:
            return False

        try:
            msg = client.messages.create(
                body=message[:1600],  # Twilio max is 1600 chars
                from_=self.from_number,
                to=recipient
            )
            logger.info(f"SMS sent successfully. SID: {msg.sid}")
            return True

        except Exception as e:
            logger.error(f"SMS send failed: {e}")
            return False

    def send_incident_alert(self, incident: dict) -> bool:
        """
        Formats and sends an incident-specific SMS.
        Includes emergency type, location, confidence, and time.
        """
        message = (
            f"EMERGENCY ALERT!\n"
            f"Type: {incident.get('emergency_type', '?').upper()}\n"
            f"Zone: {incident.get('zone_name', '?')}\n"
            f"Severity: {incident.get('severity', '?').upper()}\n"
            f"Confidence: {int(incident.get('confidence', 0) * 100)}%\n"
            f"Action: {incident.get('notes', 'Contact authorities')[:80]}\n"
            f"Time: {incident.get('timestamp', '')[:19]}"
        )
        return self.send(message)
