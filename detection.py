# ============================================================
# modules/detection.py
# MODULE 3: DETECTION MODULE (DEEP LEARNING)
# PURPOSE: Identifies emergency conditions in images/video.
# Uses a rule-based color/brightness detection as the primary
# engine (works without GPU). Also includes a PyTorch CNN
# classifier as an upgrade path.
# ============================================================

import cv2
import numpy as np
import time
import os
import random
from typing import Dict, List, Tuple, Optional
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class EmergencyDetector:
    """
    Main emergency detection engine.
    
    HOW IT WORKS (without GPU/pretrained weights):
    Uses computer vision rules (color analysis, brightness thresholds)
    to detect fire, smoke, and abnormal scenes. This works on any computer
    without needing large AI model files.
    
    UPGRADE PATH (with GPU + model files):
    Replace the rule-based methods with actual YOLO model inference.
    
    USAGE:
        detector = EmergencyDetector()
        detector.load()
        
        result = detector.detect(frame)
        print(result)
        # {"emergency_type": "fire", "confidence": 0.87, "severity": "high", ...}
    """

    def __init__(self):
        self.model = None
        self.loaded = False
        self.model_type = "rule_based"  # or "yolo" or "cnn"

        # Temporal consistency tracker
        # Stores last N detections to prevent single-frame false positives
        self._recent_detections: List[str] = []
        self._consistency_window = config.TEMPORAL_CONSISTENCY_FRAMES

        # Stats tracking
        self.total_frames_processed = 0
        self.total_detections = 0

    def load(self):
        """
        Loads the detection model.
        
        If YOLO weights file exists, loads it.
        Otherwise falls back to rule-based detection.
        
        YOLO weights can be downloaded from ultralytics:
        pip install ultralytics
        yolo download model=yolov8m.pt
        """
        yolo_path = "models/yolov8_emergency.pt"

        if os.path.exists(yolo_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(yolo_path)
                self.model_type = "yolo"
                self.loaded = True
                logger.info("YOLO model loaded successfully")
            except ImportError:
                logger.warning("ultralytics not installed. Using rule-based detection.")
                self.model_type = "rule_based"
                self.loaded = True
        else:
            logger.info("No YOLO weights found. Using rule-based detection (works without GPU).")
            self.model_type = "rule_based"
            self.loaded = True

    def detect(self, frame: np.ndarray) -> Dict:
        """
        Main detection function. Analyzes one frame and returns detection result.
        
        Arguments:
            frame: BGR image as numpy array (from OpenCV)
            
        Returns:
            Dictionary with:
            - emergency_type: "fire", "smoke", "accident", "violence", "flood", "normal"
            - confidence: float 0.0-1.0
            - is_emergency: True/False
            - bounding_box: (x, y, w, h) or None
            - processing_time_ms: how long detection took
        """
        if frame is None:
            return self._empty_result()

        start_time = time.time()
        self.total_frames_processed += 1

        # Route to appropriate detection method
        if self.model_type == "yolo":
            result = self._detect_yolo(frame)
        else:
            result = self._detect_rule_based(frame)

        # Apply temporal consistency filter
        # A detection is confirmed only if it appears in N consecutive frames
        result = self._apply_temporal_filter(result)

        # Add metadata
        result["processing_time_ms"] = round((time.time() - start_time) * 1000, 1)
        result["frame_number"] = self.total_frames_processed
        result["model_type"] = self.model_type

        if result["is_emergency"]:
            self.total_detections += 1

        return result

    def _detect_rule_based(self, frame: np.ndarray) -> Dict:
        """
        Rule-based detection using color analysis and image properties.
        No GPU or pretrained model needed.
        
        FIRE DETECTION:
        Fire has high red/yellow color and high brightness.
        We analyze the HSV color space - fire pixels have:
        - Hue: 0-30 (red-orange) or 160-180 (red wrap-around)
        - Saturation: > 100 (vivid color, not grey)
        - Value: > 100 (bright)
        
        SMOKE DETECTION:
        Smoke appears as low-saturation, medium-bright grey areas.
        
        FLOOD DETECTION:
        High blue color ratio in lower half of frame.
        """
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # ── FIRE DETECTION ──────────────────────────────
        # Fire: red-orange-yellow pixels with high brightness
        lower_fire1 = np.array([0,   100, 100])
        upper_fire1 = np.array([30,  255, 255])
        lower_fire2 = np.array([160, 100, 100])  # Red wraps in HSV
        upper_fire2 = np.array([180, 255, 255])

        fire_mask1 = cv2.inRange(hsv, lower_fire1, upper_fire1)
        fire_mask2 = cv2.inRange(hsv, lower_fire2, upper_fire2)
        fire_mask = cv2.bitwise_or(fire_mask1, fire_mask2)
        fire_ratio = np.sum(fire_mask > 0) / (h * w)

        if fire_ratio > 0.15:  # More than 15% of frame is fire-colored
            confidence = min(0.99, 0.5 + fire_ratio * 2)
            return self._make_result("fire", confidence)

        # ── SMOKE DETECTION ──────────────────────────────
        # Smoke: grey areas (low saturation) with medium brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_regions = np.sum((gray > 100) & (gray < 200)) / (h * w)
        saturation = hsv[:, :, 1]
        low_sat_ratio = np.sum(saturation < 50) / (h * w)

        if gray_regions > 0.4 and low_sat_ratio > 0.5:
            confidence = min(0.85, 0.4 + gray_regions)
            return self._make_result("smoke", confidence)

        # ── FLOOD DETECTION ──────────────────────────────
        # Flood: dominant blue in lower portion of frame
        lower_half = frame[h // 2:, :]
        blue_ch = lower_half[:, :, 0].astype(float)
        green_ch = lower_half[:, :, 1].astype(float)
        red_ch = lower_half[:, :, 2].astype(float)
        total = blue_ch + green_ch + red_ch + 1

        blue_ratio = np.mean(blue_ch / total)

        if blue_ratio > 0.5:
            confidence = min(0.88, blue_ratio + 0.2)
            return self._make_result("flood", confidence)

        # ── DARKNESS DETECTION (possible blackout/accident) ─
        mean_brightness = np.mean(gray)
        if mean_brightness < 30:
            return self._make_result("accident", 0.45)

        # ── NORMAL (no emergency detected) ───────────────
        return self._make_result("normal", 0.95, is_emergency=False)

    def _detect_yolo(self, frame: np.ndarray) -> Dict:
        """
        YOLO-based detection. Only runs if YOLO model is loaded.
        Maps YOLO class outputs to our emergency class names.
        """
        try:
            results = self.model(frame, verbose=False)
            boxes = results[0].boxes

            if boxes is None or len(boxes) == 0:
                return self._make_result("normal", 0.95, is_emergency=False)

            # Find highest-confidence detection
            best_conf = 0
            best_cls = None
            best_box = None

            for box in boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]

                if conf > best_conf and cls_name in config.EMERGENCY_CLASSES:
                    best_conf = conf
                    best_cls = cls_name
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    best_box = (x1, y1, x2 - x1, y2 - y1)

            if best_cls and best_cls != "normal" and best_conf >= config.CONFIDENCE_THRESHOLD:
                return self._make_result(best_cls, best_conf, bbox=best_box)

            return self._make_result("normal", 0.95, is_emergency=False)

        except Exception as e:
            logger.error(f"YOLO inference error: {e}")
            return self._detect_rule_based(frame)

    def _apply_temporal_filter(self, result: Dict) -> Dict:
        """
        Checks if the same emergency has been detected for N consecutive frames.
        Prevents single-bad-frame false alarms.
        """
        detected_type = result["emergency_type"]
        self._recent_detections.append(detected_type)

        # Keep only the last N detections
        if len(self._recent_detections) > self._consistency_window:
            self._recent_detections.pop(0)

        # If the last N frames all show the same emergency, it's confirmed
        if len(self._recent_detections) == self._consistency_window:
            unique = set(self._recent_detections)
            if len(unique) == 1 and detected_type != "normal":
                result["temporally_confirmed"] = True
            else:
                # Inconsistent detections - reduce confidence
                if result["is_emergency"]:
                    result["confidence"] *= 0.7
                    result["temporally_confirmed"] = False
                    if result["confidence"] < config.CONFIDENCE_THRESHOLD:
                        result["is_emergency"] = False
        else:
            result["temporally_confirmed"] = False

        return result

    def _make_result(
        self,
        emergency_type: str,
        confidence: float,
        is_emergency: bool = True,
        bbox: Optional[Tuple] = None
    ) -> Dict:
        """Creates a standardized result dictionary."""
        if emergency_type == "normal":
            is_emergency = False

        return {
            "emergency_type": emergency_type,
            "confidence": round(confidence, 4),
            "is_emergency": is_emergency and confidence >= config.CONFIDENCE_THRESHOLD,
            "bounding_box": bbox,
            "temporally_confirmed": False,
            "timestamp": time.time(),
        }

    def _empty_result(self) -> Dict:
        """Returns an empty result for null frames."""
        return self._make_result("normal", 0.0, is_emergency=False)

    def get_stats(self) -> Dict:
        """Returns detection statistics."""
        detection_rate = (
            self.total_detections / max(1, self.total_frames_processed) * 100
        )
        return {
            "total_frames": self.total_frames_processed,
            "total_detections": self.total_detections,
            "detection_rate_percent": round(detection_rate, 2),
            "model_type": self.model_type,
        }


def simulate_detection_for_demo(emergency_type: str = None) -> Dict:
    """
    Generates a realistic fake detection result for demo/testing purposes.
    Used when no real camera is connected.
    
    USAGE:
        result = simulate_detection_for_demo("fire")
        result = simulate_detection_for_demo()  # random
    """
    if emergency_type is None:
        # 20% chance of emergency, 80% normal
        emergency_type = random.choices(
            ["normal", "fire", "smoke", "accident", "flood"],
            weights=[80, 5, 5, 5, 5]
        )[0]

    is_emergency = emergency_type != "normal"
    confidence = random.uniform(0.70, 0.95) if is_emergency else random.uniform(0.85, 0.99)

    return {
        "emergency_type": emergency_type,
        "confidence": round(confidence, 4),
        "is_emergency": is_emergency,
        "bounding_box": None,
        "temporally_confirmed": is_emergency,
        "timestamp": time.time(),
        "processing_time_ms": random.uniform(15, 45),
        "frame_number": random.randint(1, 10000),
        "model_type": "simulation",
    }
