"""
AI Engine

Central orchestration layer for the
Student Performance AI Copilot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from config.logger import logger

from src.predictor import Predictor
from src.burnout_model import BurnoutModel
from src.study_plan import StudyPlanner
from src.shap_explainer import SHAPExplainer


# ============================================================
# Result Object
# ============================================================

@dataclass
class AnalysisResult:
    """
    Stores the complete AI analysis.
    """

    predicted_gpa: float | None = None

    prediction_confidence: float | None = None

    burnout_level: str | None = None

    burnout_probability: float | None = None

    top_features: list = field(default_factory=list)

    study_plan: str = ""

    summary_plot: Path | None = None

    bar_plot: Path | None = None

    waterfall_plot: Path | None = None

    force_plot: Path | None = None

    retrieved_context: str = ""

    llm_response: str = ""

    career_goal: str = ""

    student_data: pd.DataFrame | None = None


# ============================================================
# AI Engine
# ============================================================

class AIEngine:
    """
    Central AI orchestrator.
    """

    def __init__(self):

        logger.info(
            "Initializing AI Engine..."
        )

        self.predictor = Predictor()

        self.burnout = BurnoutModel()

        self.shap = SHAPExplainer()

        self.planner = StudyPlanner()

        logger.info(
            "AI Engine initialized successfully."
        )

    # ========================================================

    def predict_gpa(
        self,
        student: pd.DataFrame,
    ) -> float:

        prediction = self.predictor.predict(
            student
        )

        return float(prediction)

    # ========================================================

    def predict_burnout(
        self,
        student: pd.DataFrame,
    ) -> tuple[str, float]:

        label = self.burnout.predict(
            student
        )

        probability = None

        if hasattr(
            self.burnout,
            "predict_probability",
        ):

            probability = (
                self.burnout.predict_probability(
                    student
                )
            )

        return label, probability

    # ========================================================

    def explain(
        self,
        student: pd.DataFrame,
    ):

        explanation = self.shap.explain(
            student
        )

        return explanation

    # ========================================================

    def create_plots(
        self,
    ):

        return self.shap.generate_all_plots()

    # ========================================================

    def generate_plan(
        self,
        student: pd.DataFrame,
        career_goal: str,
    ) -> str:

        return self.planner.generate_plan(

            student,

            career_goal,
        )
