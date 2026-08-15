"""
Prediction engine for the Student Performance AI Copilot.

Loads the trained model and preprocessor,
accepts raw student data,
and returns predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.config import settings
from config.logger import logger

from src.preprocessing import Preprocessor
from src.trainer import ModelTrainer
from src.burnout import BurnoutEstimator
from src.placement import PlacementEstimator


class Predictor:
    """
    Prediction engine.

    Handles:
    ----------
    - Loading model
    - Loading preprocessor
    - Data preprocessing
    - Prediction
    """

    def __init__(
        self,
        model_path: Path = settings.GPA_MODEL_PATH,
        preprocessor_path: Path = settings.PREPROCESSOR_PATH,
    ) -> None:

        logger.info("Initializing Predictor...")

        self.model = ModelTrainer.load_model(
            model_path
        )

        self.preprocessor = Preprocessor.load(
            preprocessor_path
        )

        logger.info("Predictor initialized successfully.")

    def preprocess(
        self,
        student_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply the saved preprocessing pipeline.
        """

        return self.preprocessor.transform(
            student_data
        )

    def predict(
        self,
        student_data: pd.DataFrame,
    ) -> dict[str, Any]:
        """
        Predict GPA.

        Parameters
        ----------
        student_data : pd.DataFrame

        Returns
        -------
        dict
        """

        processed = self.preprocess(
            student_data
        )

        prediction = self.model.predict(
            processed
        )

        # ----------------------------
        # Burnout Estimation
        # ----------------------------
        student_dict = student_data.iloc[0].to_dict()

        burnout = BurnoutEstimator.estimate(
            student_dict
        )

        placement = PlacementEstimator.estimate(
            student_dict,
            float(prediction[0]),
        )

        return {
            "prediction": float(prediction[0]),
            "burnout": burnout["risk"],
            "burnout_score": burnout["score"],
            "model": type(self.model).__name__,
            "placement": placement["readiness"],
            "placement_stars": placement["stars"],
            "placement_score": placement["score"],
        }

    def batch_predict(
        self,
        student_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Predict multiple students.
        """

        processed = self.preprocess(
            student_data
        )

        predictions = self.model.predict(
            processed
        )

        results = student_data.copy()

        results["Predicted_GPA"] = predictions

        return results