"""
AI Study Plan Generator.

Combines:
- ML Prediction
- SHAP Explainability
- RAG Retrieval
- Gemini LLM
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.config import settings
from config.logger import logger

from src.llm_client import LLMClient
from src.predictor import Predictor
from src.prompts import PromptBuilder
from src.rag_pipeline import RAGPipeline
from src.shap_explainer import SHAPExplainer


class StudyPlanner:
    """
    AI-powered personalized study planner.
    """

    def __init__(self) -> None:

        logger.info("Initializing Study Planner...")

        self.predictor = Predictor()

        self.explainer = SHAPExplainer()

        self.rag = RAGPipeline()

        self.rag.build_index()

        self.llm = LLMClient()

        logger.info("Study Planner initialized.")

    def _top_features(
        self,
        student_data: pd.DataFrame,
        top_k: int = 5,
    ) -> str:
        """
        Return top SHAP features as formatted text.
        """

        explanation = self.explainer.explain(
            student_data
        )

        top = explanation.head(top_k)

        lines = []

        for _, row in top.iterrows():

            direction = (
                "Positive"
                if row["SHAP_Value"] >= 0
                else "Negative"
            )

            lines.append(
                f"- {row['Feature']}: {direction} "
                f"({row['SHAP_Value']:.3f})"
            )

        return "\n".join(lines)

    def generate(
        self,
        student_data: pd.DataFrame,
        career_goal: str = "AI Engineer",
    ) -> dict:
        """
        Generate a personalized study plan.
        """

        logger.info(
            "Generating personalized study plan..."
        )

        prediction = self.predictor.predict(
            student_data
        )

        predicted_gpa = prediction["prediction"]

        burnout_risk = prediction["burnout"]

        placement = prediction["placement"]

        placement_stars = prediction["placement_stars"]

        shap_summary = self._top_features(
            student_data
        )

        context = self.rag.retrieve_context(
            "Generate a study plan for improving GPA."
        )

        prompt = PromptBuilder.study_plan(
            prediction=predicted_gpa,
            burnout_risk=burnout_risk,
            placement_readiness=placement,
            weak_features=shap_summary,
            career_goal=career_goal,
        )

        final_prompt = f"""
Retrieved Knowledge

{context}

------------------------------------

{prompt}
"""

        response = self.llm.generate(
            final_prompt
        )

        return {

            "predicted_gpa": predicted_gpa,

            "burnout_risk": burnout_risk,

            "placement": placement,

            "placement_stars": placement_stars,

            "career_goal": career_goal,

            "shap_summary": shap_summary,

            "retrieved_context": context,

            "study_plan": response,

        }