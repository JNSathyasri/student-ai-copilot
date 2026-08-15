"""
Utility functions for the Student Performance AI Copilot.

Provides reusable helper functions for:
- Random seed initialization
- Model persistence
- CSV loading/saving
- File validation
- Directory creation
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.config import settings
from config.logger import logger


def set_random_seed(seed: int = settings.RANDOM_SEED) -> None:
    """
    Set random seed for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)

    logger.info("Random seed set to %d", seed)


def ensure_directory(path: Path) -> None:
    """
    Create directory if it doesn't exist.

    Parameters
    ----------
    path : Path
        Directory path.
    """
    path.mkdir(parents=True, exist_ok=True)


def validate_file(path: Path) -> None:
    """
    Validate that a file exists.

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    """
    if not path.exists():
        logger.error("File not found: %s", path)
        raise FileNotFoundError(f"{path} does not exist.")


def save_model(model: Any, path: Path) -> None:
    """
    Save a trained model.

    Parameters
    ----------
    model : Any
        Trained model.
    path : Path
        Destination path.
    """
    ensure_directory(path.parent)

    joblib.dump(model, path)

    logger.info("Model saved to %s", path)


def load_model(path: Path) -> Any:
    """
    Load a saved model.

    Parameters
    ----------
    path : Path

    Returns
    -------
    Any
        Loaded model.
    """
    validate_file(path)

    logger.info("Loading model from %s", path)

    return joblib.load(path)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """
    Save DataFrame as CSV.
    """
    ensure_directory(path.parent)

    df.to_csv(path, index=False)

    logger.info("DataFrame saved to %s", path)


def load_dataframe(path: Path) -> pd.DataFrame:
    """
    Load CSV into DataFrame.
    """
    validate_file(path)

    logger.info("Loading DataFrame from %s", path)

    return pd.read_csv(path)


def project_summary() -> None:
    """
    Print project configuration summary.
    """
    logger.info("=" * 60)
    logger.info("Application : %s", settings.APP_NAME)
    logger.info("Version     : %s", settings.APP_VERSION)
    logger.info("Project Root: %s", settings.PROJECT_ROOT)
    logger.info("Model Dir   : %s", settings.MODEL_DIR)
    logger.info("Vector DB   : %s", settings.VECTOR_DB_DIR)
    logger.info("Random Seed : %d", settings.RANDOM_SEED)
    logger.info("=" * 60)