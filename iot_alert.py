# ============================================================
# alerts/iot_alert.py
# PURPOSE: Triggers physical IoT devices (buzzer, siren, LED)
# via MQTT protocol. Works with ESP32, Arduino, Raspberry Pi.
# Only fires for HIGH severity incidents.
# ============================================================

import json
import time
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class IoTAlerter:
    """
    Publishes emergency alerts to an MQTT broker.
    Any subscribed IoT device (ESP32/Arduino) will receive
    the message and activate its buzzer, siren, or LED.

    SETUP:
    1. Install an MQTT broker (e.g., Mosquitto):
       sudo apt install mosquitto mosquitto-clients
    2. Connect your ESP32 to the same MQTT broker
    3. Flash your ESP32 with code to subscribe to the topic
       and activate a buzzer when it receives a message

    USAGE:
        iot = IoTAlerter()
        iot.connect()
        iot.trigger_alarm("fire", "high")
        iot.disconnect()

    ESP32 ARDUINO CODE EXAMPLE (for reference):
        #include <PubSubClient.h>
        WiFiClient espClient;
        PubSubClient client(espClient);
        // Subscribe to "emergency/alert"
        // When message received: digitalWrite(BUZZER_PIN, HIGH)
        //                        delay(3000)
        //                        digitalWrite(BUZZER_PIN, LOW)
    """

    def __init__(self):
        self.broker = config.MQTT_BROKER
        self.port = config.MQTT_PORT
        self.topic = config.MQTT_TOPIC
        self.client = None
        self.connected = False

    def connect(self) -> bool:
        """
        Connects to the MQTT broker.
        Returns True if connected, False if broker not available.
        """
        try:
            import paho.mqtt.client as mqtt

            self.client = mqtt.Client(client_id="smart_city_platform")
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect

            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()  # Start background thread for MQTT

            time.sleep(1)  # Give connection time to establish
            logger.info(f"MQTT broker connected: {self.broker}:{self.port}")
            return True

        except ImportError:
            logger.error("paho-mqtt not installed. Run: pip install paho-mqtt")
            return False
        except ConnectionRefusedError:
            logger.warning(f"MQTT broker not running at {self.broker}:{self.port}. IoT alerts disabled.")
            return False
        except Exception as e:
            logger.warning(f"MQTT connection failed: {e}. IoT alerts disabled.")
            return False

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.connected = True
            logger.info("MQTT connected successfully")
        else:
            logger.error(f"MQTT connection failed with code {rc}")

    def _on_disconnect(self, client, userdata, rc):
        self.connected = False
        logger.warning("MQTT disconnected")

    def trigger_alarm(self, emergency_type: str, severity: str, zone: str = "") -> bool:
        """
        Sends alarm trigger message to all subscribed IoT devices.

        The payload is a JSON string that ESP32/Arduino can parse:
        {
          "type": "fire",
          "severity": "high",
          "zone": "Main Market",
          "action": "ALARM_ON",
          "duration_seconds": 30
        }

        Returns True if published successfully.
        """
        if not self.connected or self.client is None:
            logger.warning("MQTT not connected. IoT alarm not triggered.")
            return False

        # Duration based on severity
        durations = {"high": 30, "medium": 10, "low": 5}

        payload = json.dumps({
            "type":             emergency_type,
            "severity":         severity,
            "zone":             zone,
            "action":           "ALARM_ON",
            "duration_seconds": durations.get(severity, 10),
            "timestamp":        time.strftime("%Y-%m-%d %H:%M:%S"),
        })

        try:
            result = self.client.publish(self.topic, payload, qos=1)
            if result.rc == 0:
                logger.info(f"IoT alarm triggered: {emergency_type} at {zone}")
                return True
            else:
                logger.error(f"MQTT publish failed with code {result.rc}")
                return False
        except Exception as e:
            logger.error(f"IoT alarm error: {e}")
            return False

    def send_all_clear(self, zone: str = "") -> bool:
        """Sends ALL_CLEAR signal to stop alarm devices."""
        if not self.connected or self.client is None:
            return False

        payload = json.dumps({
            "action": "ALL_CLEAR",
            "zone": zone,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

        try:
            self.client.publish(self.topic, payload, qos=1)
            logger.info(f"All-clear sent for zone: {zone}")
            return True
        except Exception as e:
            logger.error(f"All-clear send failed: {e}")
            return False

    def disconnect(self):
        """Cleanly disconnects from MQTT broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
        self.connected = False
        logger.info("MQTT disconnected.")
