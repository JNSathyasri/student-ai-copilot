"""
Data loading utilities for the Student Performance AI Copilot.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from config.logger import logger
from src.utils import validate_file


class DataLoader:
    """Utility class for loading datasets."""

    def load_csv(self, file_path: Path) -> pd.DataFrame:
        """
        Load a CSV file with automatic delimiter detection.
        """

        validate_file(file_path)

        logger.info("Loading dataset: %s", file_path)

        try:
            # Detect delimiter automatically
            with open(file_path, "r", encoding="utf-8") as f:
                sample = f.read(2048)
                delimiter = csv.Sniffer().sniff(
                    sample,
                    delimiters=",;"
                ).delimiter

            logger.info("Detected delimiter: '%s'", delimiter)

            df = pd.read_csv(
                file_path,
                sep=delimiter,
            )

            # Standardize column names
            df.columns = (
                df.columns
                .str.strip()
                .str.lower()
            )

            logger.info(
                "Dataset loaded successfully. Shape: %s",
                df.shape,
            )

            return df

        except Exception:
            logger.exception("Failed to load dataset.")
            raise

    @staticmethod
    def dataset_summary(df: pd.DataFrame) -> None:
        """Log dataset summary."""

        logger.info("=" * 60)
        logger.info("Rows             : %d", len(df))
        logger.info("Columns          : %d", len(df.columns))
        logger.info("Missing Values   : %d", df.isna().sum().sum())
        logger.info("Duplicate Rows   : %d", df.duplicated().sum())
        logger.info("=" * 60)

    @staticmethod
    def validate_columns(
        df: pd.DataFrame,
        required_columns: list[str],
    ) -> bool:
        """Validate required columns."""

        missing = [
            c for c in required_columns
            if c not in df.columns
        ]

        if missing:
            logger.error("Missing columns: %s", missing)
            return False

        logger.info("All required columns are present.")

        return True