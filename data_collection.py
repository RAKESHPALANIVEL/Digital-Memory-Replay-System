# ============================================================
# modules/data_collection.py
# MODULE 1: DATA COLLECTION MODULE
# PURPOSE: Reads frames from cameras or uploaded video/image
# files. Acts as the entry point for all visual data.
# Also fetches weather and traffic data from APIs.
# ============================================================

import cv2
import numpy as np
import time
import threading
import requests
from typing import Optional, Generator, Tuple
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class CameraStream:
    """
    Opens and reads from a camera or RTSP stream continuously.
    Runs in a background thread so it never blocks the main program.

    USAGE:
        # From webcam
        cam = CameraStream(source=0)
        cam.start()

        # From RTSP (network camera)
        cam = CameraStream(source="rtsp://192.168.1.100:554/stream")
        cam.start()

        while True:
            frame = cam.read()
            if frame is not None:
                cv2.imshow("Live", frame)

        cam.stop()
    """

    def __init__(self, source=0, fps: int = None):
        self.source = source
        self.fps = fps or config.CAMERA_FPS
        self.cap = None
        self.frame = None           # Latest frame (updated by background thread)
        self.running = False
        self.frame_count = 0
        self.failed = False
        self._thread = None
        self._lock = threading.Lock()  # Prevents read/write at same time

    def start(self) -> bool:
        """
        Opens the camera and starts the background reading thread.
        Returns True if camera opened successfully.
        """
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            logger.error(f"Cannot open camera: {self.source}")
            self.failed = True
            return False

        # Set camera resolution and FPS
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        self.running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

        logger.info(f"Camera started: {self.source}")
        return True

    def _read_loop(self):
        """
        Background thread that continuously reads frames.
        Stores the latest frame in self.frame.
        The main thread can call read() anytime to get the latest.
        """
        frame_interval = 1.0 / self.fps  # Time between frames in seconds

        while self.running:
            ret, frame = self.cap.read()

            if ret:
                with self._lock:
                    self.frame = frame
                    self.frame_count += 1
            else:
                logger.warning("Camera read failed - retrying...")
                time.sleep(1)
                # Try to reconnect
                self.cap.release()
                self.cap = cv2.VideoCapture(self.source)

            time.sleep(frame_interval)

    def read(self) -> Optional[np.ndarray]:
        """
        Returns the most recent frame from the camera.
        Returns None if no frame is available yet.
        """
        with self._lock:
            if self.frame is None:
                return None
            return self.frame.copy()  # Return a copy to avoid threading issues

    def is_running(self) -> bool:
        """Returns True if camera is active and streaming."""
        return self.running and not self.failed

    def stop(self):
        """Stops the camera stream and releases resources."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        logger.info("Camera stopped.")

    def get_info(self) -> dict:
        """Returns camera metadata."""
        return {
            "source": str(self.source),
            "fps": self.fps,
            "frame_count": self.frame_count,
            "running": self.running,
            "failed": self.failed,
        }


class ImageLoader:
    """
    Loads images or video files for offline/batch processing.
    Used when the user uploads a file through the dashboard.

    USAGE:
        loader = ImageLoader("path/to/video.mp4")
        for frame in loader.read_frames():
            # process frame
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.is_video = file_path.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))

    def read_single_image(self) -> Optional[np.ndarray]:
        """Reads a single image file."""
        img = cv2.imread(self.file_path)
        if img is None:
            logger.error(f"Cannot read image: {self.file_path}")
            return None
        logger.info(f"Loaded image: {self.file_path}")
        return img

    def read_frames(self, every_n: int = 5) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Generator that yields (frame_number, frame) tuples from a video.
        Skips frames for efficiency (every_n=5 means take 1 frame every 5).

        USAGE:
            for frame_num, frame in loader.read_frames(every_n=5):
                process(frame)
        """
        if not self.is_video:
            img = self.read_single_image()
            if img is not None:
                yield (0, img)
            return

        cap = cv2.VideoCapture(self.file_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {self.file_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video loaded: {self.file_path} ({total_frames} frames)")

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num % every_n == 0:  # Skip frames
                yield (frame_num, frame)

            frame_num += 1

        cap.release()
        logger.info(f"Finished reading video: {self.file_path}")


class WeatherDataFetcher:
    """
    Fetches real-time weather data from OpenWeatherMap API.
    Used as input features for the flood and fire risk prediction models.

    USAGE:
        fetcher = WeatherDataFetcher(api_key="your_api_key")
        weather = fetcher.get_weather(lat=11.07, lon=77.99)
        print(weather["rainfall_mm"], weather["temperature"])
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"

    def get_weather(self, lat: float, lon: float) -> dict:
        """
        Fetches current weather for a location.
        Returns a dict with temperature, humidity, wind speed, rainfall.
        Falls back to dummy data if API is unavailable.
        """
        if not self.api_key:
            # Return dummy data for testing without API key
            return self._dummy_weather()

        try:
            response = requests.get(
                self.base_url,
                params={"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"},
                timeout=5
            )
            data = response.json()

            return {
                "temperature": data["main"]["temp"],
                "humidity": data["main"]["humidity"],
                "wind_speed": data["wind"]["speed"],
                "rainfall_mm": data.get("rain", {}).get("1h", 0.0),
                "weather_description": data["weather"][0]["description"],
                "timestamp": time.time(),
            }
        except Exception as e:
            logger.warning(f"Weather API failed: {e}. Using dummy data.")
            return self._dummy_weather()

    def _dummy_weather(self) -> dict:
        """Returns dummy weather data for testing."""
        import random
        return {
            "temperature": round(random.uniform(25, 40), 1),
            "humidity": random.randint(40, 90),
            "wind_speed": round(random.uniform(0, 20), 1),
            "rainfall_mm": round(random.uniform(0, 50), 1),
            "weather_description": "partly cloudy",
            "timestamp": time.time(),
        }
