# ============================================================
# utils/logger.py
# PURPOSE: Sets up a nice colored logger used by all modules.
# Every module imports get_logger() from here.
# ============================================================

import logging
import colorlog
import os
from datetime import datetime

# Create logs folder if it doesn't exist
os.makedirs("logs", exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a logger with:
    - Color-coded console output (green=INFO, yellow=WARNING, red=ERROR)
    - File output saved to logs/app_YYYY-MM-DD.log
    
    HOW TO USE in any module:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("This is an info message")
        logger.warning("This is a warning")
        logger.error("This is an error")
    """
    logger = logging.getLogger(name)

    # Prevent adding duplicate handlers if logger already exists
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ── Console Handler (with colors) ──────────────────────
    console_handler = colorlog.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_format = colorlog.ColoredFormatter(
        "%(log_color)s[%(asctime)s] %(name)s - %(levelname)s: %(message)s%(reset)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        }
    )
    console_handler.setFormatter(console_format)

    # ── File Handler (plain text, no colors) ───────────────
    log_filename = f"logs/app_{datetime.now().strftime('%Y-%m-%d')}.log"
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter(
        "[%(asctime)s] %(name)s - %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
