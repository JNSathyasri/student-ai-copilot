"""
Data preprocessing module for the Student Performance AI Copilot.

Provides a reusable preprocessing pipeline for training
and inference using scikit-learn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.config import settings
from config.logger import logger


class Preprocessor:
    """
    Handles preprocessing for training and prediction.
    """

    def __init__(self) -> None:
        self.pipeline: ColumnTransformer | None = None
        self.numeric_features: list[str] = []
        self.categorical_features: list[str] = []
        self.feature_names: list[str] = []

    def _identify_features(self, df: pd.DataFrame) -> None:
        """
        Automatically identify numerical and categorical columns.
        """

        self.numeric_features = (
            df.select_dtypes(include=["int64", "float64"])
            .columns.tolist()
        )

        self.categorical_features = (
            df.select_dtypes(include=["object", "category", "bool"])
            .columns.tolist()
        )

        logger.info(
            "Detected %d numerical features.",
            len(self.numeric_features),
        )

        logger.info(
            "Detected %d categorical features.",
            len(self.categorical_features),
        )

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit preprocessing pipeline and transform data.

        Parameters
        ----------
        df : pd.DataFrame
        target_column : str

        Returns
        -------
        X_processed
        y
        """

        logger.info("Starting preprocessing pipeline...")

        df = df.copy()

        df = df.drop_duplicates()

        y = df[target_column]

        X = df.drop(columns=[target_column])

        self._identify_features(X)

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                    ),
                ),
            ]
        )

        self.pipeline = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numeric_pipeline,
                    self.numeric_features,
                ),
                (
                    "cat",
                    categorical_pipeline,
                    self.categorical_features,
                ),
            ]
        )

        X_processed = self.pipeline.fit_transform(X)
        self.feature_names = self.pipeline.get_feature_names_out().tolist()

        logger.info(
            "Generated %d processed features.",
            len(self.feature_names),
        )

        logger.info("Preprocessing completed successfully.")

        X_processed = pd.DataFrame(
            X_processed,
            columns=self.feature_names,
            index=X.index,
        )

        return X_processed, y


    def transform(
        self,
        df: pd.DataFrame,
    ):
        """
        Transform unseen data.
        """

        if self.pipeline is None:
            raise RuntimeError(
                "Pipeline has not been fitted."
            )

        logger.info("Transforming new data...")

        transformed = self.pipeline.transform(df)

        return pd.DataFrame(
            transformed,
            columns=self.feature_names,
            index=df.index,
        )

    def save(
        self,
        path: Path = settings.PREPROCESSOR_PATH,
    ) -> None:
        """
        Save fitted pipeline.
        """

        if self.pipeline is None:
            raise RuntimeError(
                "No fitted pipeline to save."
            )

        dump(self, path)

        logger.info(
            "Preprocessor saved to %s",
            path,
        )

    @property
    def processed_feature_names(self) -> list[str]:
        return self.feature_names
        
    @staticmethod
    def load(
        path: Path = settings.PREPROCESSOR_PATH,
    ) -> "Preprocessor":
        """
        Load saved preprocessor.
        """

        logger.info(
            "Loading preprocessor from %s",
            path,
        )

        return load(path)