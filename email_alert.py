# ============================================================
# alerts/email_alert.py
# PURPOSE: Sends HTML email alerts using Python's built-in
# smtplib (no extra library needed).
# Sends for MEDIUM and HIGH severity incidents.
# ============================================================

import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class EmailAlerter:
    """
    Sends HTML-formatted email alerts via Gmail SMTP.

    SETUP:
    1. Use a Gmail account
    2. Go to Google Account → Security → App Passwords
    3. Generate a 16-character App Password
    4. Add EMAIL_SENDER and EMAIL_PASSWORD to your .env file

    USAGE:
        emailer = EmailAlerter()
        emailer.send_incident_alert(incident_dict)
    """

    def __init__(self):
        self.sender = config.EMAIL_SENDER
        self.password = config.EMAIL_PASSWORD
        self.recipient = config.EMAIL_RECIPIENT
        self.smtp_host = config.SMTP_HOST
        self.smtp_port = config.SMTP_PORT

    def send(self, subject: str, html_body: str, recipient: str = None) -> bool:
        """
        Sends an HTML email.

        Arguments:
            subject: Email subject line
            html_body: HTML string for the email body
            recipient: Override recipient email (optional)

        Returns:
            True if sent successfully, False otherwise
        """
        to_addr = recipient or self.recipient

        if not self.sender or not self.password:
            logger.warning("Email credentials missing. Email not sent. (Check .env file)")
            return False

        # Build the email message
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = to_addr
        msg.attach(MIMEText(html_body, "html"))

        try:
            context = ssl.create_default_context()
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.ehlo()
                server.starttls(context=context)
                server.login(self.sender, self.password)
                server.sendmail(self.sender, to_addr, msg.as_string())

            logger.info(f"Email sent to {to_addr}: {subject}")
            return True

        except smtplib.SMTPAuthenticationError:
            logger.error("Email authentication failed. Check credentials in .env")
            return False
        except Exception as e:
            logger.error(f"Email send failed: {e}")
            return False

    def send_incident_alert(self, incident: dict) -> bool:
        """
        Sends a nicely formatted HTML email for an incident.
        Includes all incident details in a colored card layout.
        """
        severity = incident.get("severity", "low")
        etype = incident.get("emergency_type", "unknown").upper()
        zone = incident.get("zone_name", "Unknown Zone")
        confidence = int(incident.get("confidence", 0) * 100)
        risk_score = incident.get("risk_score", 0)
        action = incident.get("notes", "Contact relevant authorities.")
        timestamp = incident.get("timestamp", "")[:19]
        nearest = incident.get("nearest_station", "Unknown")

        # Color scheme based on severity
        colors = {
            "high":   {"bg": "#FFEBEE", "border": "#F44336", "badge": "#F44336"},
            "medium": {"bg": "#FFF3E0", "border": "#FF9800", "badge": "#FF9800"},
            "low":    {"bg": "#FFFDE7", "border": "#FFC107", "badge": "#FFC107"},
        }
        c = colors.get(severity, colors["high"])

        subject = f"🚨 [{severity.upper()}] {etype} detected at {zone}"

        html = f"""
        <html><body style="font-family: Arial, sans-serif; background: #f5f5f5; padding: 20px;">
          <div style="max-width:600px; margin:auto; background:{c['bg']};
               border-left:6px solid {c['border']}; border-radius:8px; padding:24px;">

            <h1 style="color:{c['border']}; margin:0 0 8px 0;">
              🚨 EMERGENCY ALERT
            </h1>
            <span style="background:{c['badge']}; color:white; padding:4px 12px;
                  border-radius:20px; font-size:13px; font-weight:bold;">
              {severity.upper()} SEVERITY
            </span>

            <table style="width:100%; margin-top:20px; border-collapse:collapse;">
              <tr style="background:rgba(0,0,0,0.05);">
                <td style="padding:10px; font-weight:bold; width:40%;">Emergency Type</td>
                <td style="padding:10px;">{etype}</td>
              </tr>
              <tr>
                <td style="padding:10px; font-weight:bold;">Location (Zone)</td>
                <td style="padding:10px;">{zone}</td>
              </tr>
              <tr style="background:rgba(0,0,0,0.05);">
                <td style="padding:10px; font-weight:bold;">AI Confidence</td>
                <td style="padding:10px;">{confidence}%</td>
              </tr>
              <tr>
                <td style="padding:10px; font-weight:bold;">Risk Score</td>
                <td style="padding:10px;">{risk_score:.2f} / 1.00</td>
              </tr>
              <tr style="background:rgba(0,0,0,0.05);">
                <td style="padding:10px; font-weight:bold;">Nearest Station</td>
                <td style="padding:10px;">{nearest}</td>
              </tr>
              <tr>
                <td style="padding:10px; font-weight:bold;">Time Detected</td>
                <td style="padding:10px;">{timestamp}</td>
              </tr>
            </table>

            <div style="margin-top:20px; background:#fff; border-radius:6px; padding:16px;
                        border:1px solid {c['border']};">
              <strong>Recommended Action:</strong><br>
              <span style="color:#333;">{action}</span>
            </div>

            <p style="margin-top:20px; font-size:12px; color:#888;">
              This is an automated alert from the Smart City Emergency Intelligence Platform.
              Please do not reply to this email.
            </p>
          </div>
        </body></html>
        """

        return self.send(subject, html)
