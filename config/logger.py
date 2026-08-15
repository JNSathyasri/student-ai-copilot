"""
Application-wide logging configuration.

Provides a singleton logger instance that can be imported
throughout the project.

Example:
    from config.logger import logger

    logger.info("Application started")
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.config import settings

# ---------------------------------------------------------------------
# Log directory
# ---------------------------------------------------------------------
LOG_DIR = settings.PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "student_ai_copilot.log"

# ---------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------
logger = logging.getLogger(settings.APP_NAME)

# Prevent duplicate handlers if imported multiple times
if not logger.handlers:

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # -------------------------------------------------------------
    # Console Handler
    # -------------------------------------------------------------
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # -------------------------------------------------------------
    # File Handler
    # -------------------------------------------------------------
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.propagate = False