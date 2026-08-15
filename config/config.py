"""
Central configuration for the Student Performance AI Copilot.

This module loads environment variables, defines project paths,
creates required directories, and exposes a singleton `settings`
object that can be imported throughout the application.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load variables from .env (if present)
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application configuration."""
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    GPA_MIN: float = 0.0
    GPA_MAX: float = 20.0
    # ------------------------------------------------------------------
    # Project Root
    # ------------------------------------------------------------------
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    VECTORSTORE_PATH: Path = PROJECT_ROOT / "models" / "vectorstore"
    SHAP_DIR: Path = PROJECT_ROOT / "artifacts" / "shap"
    REPORT_DIR = PROJECT_ROOT / "reports"
    # ------------------------------------------------------------------
    # Data Directories
    # ------------------------------------------------------------------
    RAW_DATA_DIR: Path = PROJECT_ROOT / os.getenv(
        "RAW_DATA_DIR", "data/raw"
    )

    DATASET_PATH: Path = RAW_DATA_DIR / "student_math.csv"

    PROCESSED_DATA_DIR: Path = PROJECT_ROOT / os.getenv(
        "PROCESSED_DATA_DIR", "data/processed"
    )

    KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / os.getenv(
        "KNOWLEDGE_BASE_DIR", "data/knowledge"
    )

    # ------------------------------------------------------------------
    # Model Directories
    # ------------------------------------------------------------------
    MODEL_DIR: Path = PROJECT_ROOT / os.getenv(
        "MODEL_DIR", "models"
    )

    VECTOR_DB_DIR: Path = PROJECT_ROOT / os.getenv(
        "VECTOR_DB_DIR", "vectorstore"
    )

    # ------------------------------------------------------------------
    # Saved Models
    # ------------------------------------------------------------------
    GPA_MODEL_PATH: Path = MODEL_DIR / "gpa_model.joblib"

    BURNOUT_MODEL_PATH: Path = MODEL_DIR / "burnout_model.joblib"

    PREPROCESSOR_PATH: Path = MODEL_DIR / "preprocessor.joblib"

    # ------------------------------------------------------------------
    # AI Models
    # ------------------------------------------------------------------
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "all-MiniLM-L6-v2",
    )

    LLM_MODEL: str = os.getenv(
        "LLM_MODEL",
        "gemini-2.5-flash",
    )

    GOOGLE_API_KEY: str = os.getenv(
        "GOOGLE_API_KEY",
        "",
    )

    # ------------------------------------------------------------------
    # LLM Fallback (used when Gemini is rate-limited / out of quota)
    # ------------------------------------------------------------------
    # A different Gemini model tried first when the primary model
    # returns a quota / rate-limit error (separate quota bucket).
    LLM_FALLBACK_MODEL: str = os.getenv(
        "LLM_FALLBACK_MODEL",
        "gemini-2.0-flash",
    )

    # Optional second Gemini API key (e.g. from a different Google
    # Cloud project) tried if both the primary and fallback models
    # are out of quota on the primary key. Safe to leave empty.
    GEMINI_API_KEY_FALLBACK: str = os.getenv(
        "GEMINI_API_KEY_FALLBACK",
        "",
    )

    # ------------------------------------------------------------------
    # App Metadata
    # ------------------------------------------------------------------
    APP_NAME: str = os.getenv(
        "APP_NAME",
        "Student Performance AI Copilot",
    )

    APP_VERSION: str = os.getenv(
        "APP_VERSION",
        "1.0.0",
    )

    DEBUG: bool = (
        os.getenv("DEBUG", "False").lower() == "true"
    )

    RANDOM_SEED: int = int(
        os.getenv("RANDOM_SEED", "42")
    )


settings = Settings()

# ----------------------------------------------------------------------
# Create directories automatically
# ----------------------------------------------------------------------
for directory in [
    settings.RAW_DATA_DIR,
    settings.PROCESSED_DATA_DIR,
    settings.KNOWLEDGE_BASE_DIR,
    settings.MODEL_DIR,
    settings.VECTORSTORE_PATH,
    settings.SHAP_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)