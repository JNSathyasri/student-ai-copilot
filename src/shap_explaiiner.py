"""
SHAP Explainability Module
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import shap

from config.config import settings
from config.logger import logger

from src.trainer import ModelTrainer
from src.preprocessing import Preprocessor

import joblib
import matplotlib.pyplot as plt

class SHAPExplainer:
    """
    Generate SHAP explanations for trained models.
    """

    def __init__(
        self,
        model_path: Path = settings.GPA_MODEL_PATH,
        preprocessor_path: Path = settings.PREPROCESSOR_PATH,
    ):

        logger.info("Loading model for SHAP...")

        self.model = ModelTrainer.load_model(
            model_path
        )

        self.preprocessor = Preprocessor.load(
            preprocessor_path
        )

        self.explainer = shap.TreeExplainer(
            self.model
        )

        logger.info("SHAP Explainer initialized.")

    def explain(
        self,
        student_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Explain a student's prediction.
        """

        processed = self.preprocessor.transform(
            student_data
        )

        shap_values = self.explainer.shap_values(
            processed
        )

        explanation = pd.DataFrame(
            {
                "Feature": self.preprocessor.processed_feature_names,
                "SHAP_Value": shap_values[0],
            }
        )

        explanation["Abs_SHAP"] = (
            explanation["SHAP_Value"]
            .abs()
        )

        explanation = explanation.sort_values(
            by="Abs_SHAP",
            ascending=False,
        )

        self.explanation = self.explainer(processed)

        self.shap_values = self.explanation.values

        self.processed_data = processed

        return explanation

    def global_importance(
        self,
        processed_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute global SHAP importance.
        """

        shap_values = self.explainer.shap_values(
            processed_data
        )

        importance = pd.DataFrame(
            {
                "Feature": processed_data.columns,
                "Importance": abs(
                    shap_values
                ).mean(axis=0),
            }
        )

        importance = importance.sort_values(
            by="Importance",
            ascending=False,
        )

        return importance
    def _save_current_plot(
        self,
        filename: str,
    ) -> Path:
        """
        Save the current matplotlib figure.
        """

        settings.SHAP_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = settings.SHAP_DIR / filename

        plt.tight_layout()

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logger.info(
            "Saved SHAP plot: %s",
            path,
        )

        return path
    def summary_plot(
        self,
    ):
        """
        Generate SHAP summary plot.
        """

        shap.summary_plot(

            self.shap_values,
            
            self.processed_data,

            show=False,
        )

        return self._save_current_plot(
            "summary.png"
        )
    def waterfall_plot(
        self,
        index: int = 0,
    ):
        """
        Generate SHAP waterfall plot.
        """

        shap.plots.waterfall(

            self.explanation[index],

            show=False,
        )

        return self._save_current_plot(
            "waterfall.png"
        )
    def force_plot(
        self,
        index: int = 0,
    ):
        """
        Generate interactive force plot.
        """

        settings.SHAP_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        force = shap.plots.force(

            self.explanation[index],

            matplotlib=False,
        )

        path = settings.SHAP_DIR / "force.html"

        shap.save_html(
            str(path),
            force,
        )

        logger.info(
            "Saved SHAP force plot."
        )

        return path
    def bar_plot(
        self,
        X: pd.DataFrame,
    ):
        """
        Generate SHAP bar plot.
        """

        shap.plots.bar(

            self.explanation,

            show=False,
        )

        return self._save_current_plot(
            "bar.png"
        )