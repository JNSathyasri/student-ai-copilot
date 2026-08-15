"""
Production SHAP Explainability Module.
Compatible with SHAP >= 0.51
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap

from config.config import settings
from config.logger import logger

from src.preprocessing import Preprocessor
from src.trainer import ModelTrainer


class SHAPExplainer:
    """
    SHAP explainability engine for GPA prediction.
    """

    def __init__(
        self,
        model_path: Path = settings.GPA_MODEL_PATH,
        preprocessor_path: Path = settings.PREPROCESSOR_PATH,
    ) -> None:

        logger.info("Loading SHAP resources...")

        self.model = ModelTrainer.load_model(model_path)

        self.preprocessor = Preprocessor.load(
            preprocessor_path
        )

        self.explainer = shap.TreeExplainer(
            self.model
        )

        self.explanation = None

        self.shap_values = None

        self.processed_data = None

        logger.info(
            "SHAP Explainer initialized successfully."
        )

    def explain(
        self,
        student_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate local SHAP explanation.
        """

        logger.info(
            "Generating SHAP explanation..."
        )

        processed = self.preprocessor.transform(
            student_data
        )

        self.processed_data = processed

        self.explanation = self.explainer(
            processed
        )

        self.shap_values = (
            self.explanation.values
        )

        values = self.shap_values

        if values.ndim == 3:
            values = values[:, :, 0]

        explanation = pd.DataFrame(
            {
                "Feature":
                    processed.columns,

                "SHAP_Value":
                    values[0],
            }
        )

        explanation["Abs_SHAP"] = (
            explanation["SHAP_Value"].abs()
        )

        explanation = explanation.sort_values(
            by="Abs_SHAP",
            ascending=False,
        )

        return explanation.reset_index(
            drop=True
        )

    def global_importance(
        self,
        processed_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute global SHAP feature importance.
        """

        logger.info(
            "Computing global SHAP importance..."
        )

        explanation = self.explainer(
            processed_data
        )

        values = explanation.values

        if values.ndim == 3:
            values = values[:, :, 0]

        importance = pd.DataFrame(
            {
                "Feature":
                    processed_data.columns,

                "Importance":
                    abs(values).mean(axis=0),
            }
        )

        return importance.sort_values(
            by="Importance",
            ascending=False,
        ).reset_index(drop=True)

    def get_top_features(
        self,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """
        Return top SHAP features from the
        latest explanation.
        """

        if self.explanation is None:
            raise RuntimeError(
                "Run explain() first."
            )

        values = self.shap_values

        if values.ndim == 3:
            values = values[:, :, 0]

        df = pd.DataFrame(
            {
                "Feature":
                    self.processed_data.columns,

                "SHAP_Value":
                    values[0],
            }
        )

        df["Abs_SHAP"] = (
            df["SHAP_Value"].abs()
        )

        return (
            df.sort_values(
                by="Abs_SHAP",
                ascending=False,
            )
            .head(top_k)
            .reset_index(drop=True)
        )
    # ==========================================================
    # Plot Utilities
    # ==========================================================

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

        output_path = (
            settings.SHAP_DIR / filename
        )

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        logger.info(
            "Saved SHAP plot: %s",
            output_path,
        )

        return output_path

    # ==========================================================
    # Summary Plot
    # ==========================================================

    def summary_plot(
        self,
    ) -> Path:
        """
        Generate SHAP Summary Plot.
        """

        if self.explanation is None:
            raise RuntimeError(
                "Run explain() first."
            )

        shap.summary_plot(

            self.shap_values,

            self.processed_data,

            show=False,
        )

        return self._save_current_plot(
            "summary.png"
        )

    # ==========================================================
    # Bar Plot
    # ==========================================================

    def bar_plot(
        self,
    ) -> Path:
        """
        Generate SHAP Feature Importance Bar Plot.
        """

        if self.explanation is None:
            raise RuntimeError(
                "Run explain() first."
            )

        shap.plots.bar(

            self.explanation,

            show=False,
        )

        return self._save_current_plot(
            "bar.png"
        )

    # ==========================================================
    # Waterfall Plot
    # ==========================================================

    def waterfall_plot(
        self,
        index: int = 0,
    ) -> Path:
        """
        Generate SHAP Waterfall Plot.
        """

        if self.explanation is None:
            raise RuntimeError(
                "Run explain() first."
            )

        shap.plots.waterfall(

            self.explanation[index],

            show=False,
        )

        return self._save_current_plot(
            "waterfall.png"
        )

    # ==========================================================
    # Force Plot
    # ==========================================================

    def force_plot(
        self,
        index: int = 0,
    ) -> Path:
        """
        Save interactive SHAP Force Plot.
        """

        if self.explanation is None:
            raise RuntimeError(
                "Run explain() first."
            )

        settings.SHAP_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        force = shap.plots.force(

            self.explanation[index],

            matplotlib=False,
        )

        output_path = (
            settings.SHAP_DIR
            / "force.html"
        )

        shap.save_html(
            str(output_path),
            force,
        )

        logger.info(
            "Saved SHAP force plot: %s",
            output_path,
        )

        return output_path

    # ==========================================================
    # Generate Everything
    # ==========================================================

    def generate_all_plots(
        self,
    ) -> dict[str, Path]:
        """
        Generate every SHAP visualization.
        """

        logger.info(
            "Generating all SHAP plots..."
        )

        return {

            "summary":
                self.summary_plot(),

            "bar":
                self.bar_plot(),

            "waterfall":
                self.waterfall_plot(),

            "force":
                self.force_plot(),
        }