# ============================================================
# modules/preprocessing.py
# MODULE 2: PREPROCESSING MODULE
# PURPOSE: Cleans and prepares raw data before it goes into
# the AI detection or ML prediction models.
# Two pipelines: one for images/video, one for tabular data.
# ============================================================

import cv2
import numpy as np
import pandas as pd
from typing import Optional, Tuple
from utils.logger import get_logger

logger = get_logger(__name__)


class ImagePreprocessor:
    """
    Prepares a raw image/frame for AI model inference.
    Applies resizing, noise removal, contrast enhancement, and normalization.

    USAGE:
        preprocessor = ImagePreprocessor(target_size=(640, 640))
        clean_frame = preprocessor.process(raw_frame)

        # For model input (returns float array):
        tensor = preprocessor.to_model_input(raw_frame)
    """

    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """
        target_size: (width, height) that the model expects.
            - YOLOv8: (640, 640)
            - CNN classifiers: (224, 224)
        """
        self.target_size = target_size

    def process(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Full preprocessing pipeline for a single frame.
        
        Steps:
        1. Validate input
        2. Resize to model input size
        3. CLAHE (contrast enhancement for dark scenes)
        4. Gaussian blur (remove noise)
        5. Return cleaned uint8 image
        
        Returns: Preprocessed BGR image, or None if input was invalid.
        """
        if frame is None or frame.size == 0:
            logger.warning("Received empty frame - skipping")
            return None

        # Step 1: Resize to model's expected input size
        resized = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)

        # Step 2: CLAHE on luminance channel for low-light enhancement
        # CLAHE = Contrast Limited Adaptive Histogram Equalization
        # It brightens dark areas without overexposing bright areas
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        enhanced = cv2.cvtColor(cv2.merge([l_channel, a, b]), cv2.COLOR_LAB2BGR)

        # Step 3: Gentle Gaussian blur to reduce camera noise
        # Kernel (3,3) is small enough to preserve edge detail
        blurred = cv2.GaussianBlur(enhanced, (3, 3), sigmaX=0.5)

        return blurred

    def to_model_input(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Converts a raw frame to a normalized float32 array
        ready for neural network input.
        
        Output shape: (height, width, 3) with values in [0.0, 1.0]
        """
        processed = self.process(frame)
        if processed is None:
            return None

        # Convert to float32 and normalize pixel values from [0,255] to [0.0,1.0]
        normalized = processed.astype(np.float32) / 255.0

        # Apply ImageNet mean/std normalization
        # These exact values are standard for models pretrained on ImageNet
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        normalized = (normalized - mean) / std

        return normalized

    def add_detection_overlay(
        self,
        frame: np.ndarray,
        label: str,
        confidence: float,
        severity: str,
        bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Draws a detection result overlay on a frame for display.
        Shows the label, confidence, and a colored border based on severity.
        
        Arguments:
            frame: Original BGR frame
            label: Emergency type ("fire", "accident", etc.)
            confidence: 0.0 to 1.0
            severity: "low", "medium", or "high"
            bbox: Optional (x, y, w, h) bounding box coordinates
        
        Returns: Frame with overlay drawn on it
        """
        output = frame.copy()
        height, width = output.shape[:2]

        # Choose color based on severity
        color_map = {
            "high":   (0, 0, 255),    # Red
            "medium": (0, 165, 255),  # Orange
            "low":    (0, 255, 255),  # Yellow
            "normal": (0, 255, 0),    # Green
        }
        color = color_map.get(severity, (128, 128, 128))

        # Draw bounding box if provided
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        # Draw a colored border around the entire frame
        border_thickness = 8 if severity == "high" else 4
        cv2.rectangle(output, (0, 0), (width - 1, height - 1), color, border_thickness)

        # Draw text label with confidence
        label_text = f"{label.upper()} {int(confidence * 100)}%"
        cv2.putText(
            output, label_text, (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA
        )

        # Draw severity badge
        badge_text = f"SEVERITY: {severity.upper()}"
        cv2.putText(
            output, badge_text, (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA
        )

        return output


class TabularPreprocessor:
    """
    Prepares structured (table) data for machine learning models.
    Handles missing values, normalizes numbers, and encodes categories.

    USAGE:
        prep = TabularPreprocessor()

        # Training time:
        X_clean = prep.fit_transform(X_train_df)

        # Prediction time (use same learned parameters):
        X_ready = prep.transform(X_new_df)
    """

    def __init__(self):
        self.feature_means = {}   # Stored during fit() for imputation
        self.feature_stds = {}    # Stored during fit() for normalization
        self.fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Learns statistics from training data AND transforms it.
        Call this ONLY on training data, never on test/live data.
        """
        df_clean = df.copy()

        # Step 1: Fill missing values with column median
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            self.feature_means[col] = df_clean[col].mean()
            self.feature_stds[col] = df_clean[col].std()

        # Step 2: Encode categorical columns (convert text to numbers)
        for col in df_clean.select_dtypes(include=["object"]).columns:
            df_clean[col] = pd.Categorical(df_clean[col]).codes

        # Step 3: Z-score normalization on numeric columns
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            std = self.feature_stds.get(col, 1)
            if std > 0:
                df_clean[col] = (df_clean[col] - self.feature_means[col]) / std

        self.fitted = True
        logger.info(f"TabularPreprocessor fitted on {len(df)} rows, {len(df.columns)} columns")
        return df_clean.values

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transforms new data using statistics learned during fit_transform().
        Call this on test data and live prediction data.
        """
        if not self.fitted:
            logger.warning("Preprocessor not fitted. Calling fit_transform instead.")
            return self.fit_transform(df)

        df_clean = df.copy()

        # Fill missing with learned means
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            mean = self.feature_means.get(col, 0)
            df_clean[col].fillna(mean, inplace=True)

        # Encode categories
        for col in df_clean.select_dtypes(include=["object"]).columns:
            df_clean[col] = pd.Categorical(df_clean[col]).codes

        # Normalize using learned parameters
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            mean = self.feature_means.get(col, 0)
            std = self.feature_stds.get(col, 1)
            if std > 0:
                df_clean[col] = (df_clean[col] - mean) / std

        return df_clean.values

    def transform_single(self, feature_dict: dict) -> np.ndarray:
        """
        Transforms a single prediction sample given as a dictionary.
        
        USAGE:
            features = {"temperature": 38, "humidity": 85, "wind_speed": 5}
            X = prep.transform_single(features)
            risk = model.predict_proba(X)[0][1]
        """
        df = pd.DataFrame([feature_dict])
        return self.transform(df)
