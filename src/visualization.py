"""
Visualization utilities for Student Performance AI Copilot.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class Visualizer:
    """
    Generates Plotly visualizations used throughout
    the dashboard.
    """

    @staticmethod
    def gpa_gauge(predicted_gpa: float) -> go.Figure:
        """
        GPA Gauge.
        """

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",

                value=predicted_gpa,

                title={"text": "Predicted GPA"},

                gauge={
                    "axis": {
                        "range": [
                            settings.GPA_MIN,
                            settings.GPA_MAX,
                        ]
                    },

                    "bar": {"color": "royalblue"},

                    "steps": [

                        {
                            "range": [0, 8],
                            "color": "#ffcccc",
                        },

                        {
                            "range": [8, 14],
                            "color": "#fff4b3",
                        },

                        {
                            "range": [14, 20],
                            "color": "#ccffcc",
                        },
                    ],
                },
            )
        )

        fig.update_layout(
            height=350,
        )

        return fig

    @staticmethod
    def burnout_gauge(
        burnout_score: float,
    ) -> go.Figure:
        """
        Burnout Gauge.
        """

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",

                value=burnout_score,

                title={
                    "text": "Burnout Risk (%)"
                },

                gauge={

                    "axis": {
                        "range": [0, 100]
                    },

                    "steps": [

                        {
                            "range": [0, 40],
                            "color": "#ccffcc",
                        },

                        {
                            "range": [40, 70],
                            "color": "#fff4b3",
                        },

                        {
                            "range": [70, 100],
                            "color": "#ffcccc",
                        },
                    ],
                },
            )
        )

        fig.update_layout(
            height=350,
        )

        return fig

    @staticmethod
    def feature_importance(
        importance_df: pd.DataFrame,
        top_k: int = 10,
    ) -> go.Figure:
        """
        Plot feature importance.
        """

        df = importance_df.head(top_k)

        fig = px.bar(

            df,

            x="Importance",

            y="Feature",

            orientation="h",

            title="Top Feature Importance",
        )

        fig.update_layout(

            yaxis=dict(
                autorange="reversed"
            ),

            height=500,
        )

        return fig

    @staticmethod
    def shap_bar(
        shap_df: pd.DataFrame,
        top_k: int = 10,
    ) -> go.Figure:
        """
        SHAP Bar Plot.
        """

        df = shap_df.head(top_k)

        fig = px.bar(

            df,

            x="SHAP_Value",

            y="Feature",

            orientation="h",

            title="Top SHAP Features",
        )

        fig.update_layout(

            yaxis=dict(
                autorange="reversed"
            ),

            height=500,
        )

        return fig

    @staticmethod
    def prediction_card(
        prediction: float,
        model_name: str,
    ) -> dict:
        """
        Summary card values.
        """

        return {

            "Predicted GPA": round(
                prediction,
                2,
            ),

            "Model": model_name,
        }