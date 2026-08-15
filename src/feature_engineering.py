"""
Feature engineering module for the Student Performance AI Copilot.

Creates derived features from raw educational datasets.
"""

from __future__ import annotations

import pandas as pd

from config.logger import logger


class FeatureEngineer:
    """
    Performs feature engineering on student datasets.
    """

    @staticmethod
    def transform(df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate engineered features.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        logger.info("Starting feature engineering...")

        data = df.copy()

        # ---------------------------------------------------------
        # Standardize column names
        # ---------------------------------------------------------
        data.columns = (
            data.columns
            .str.strip()
            .str.lower()
        )

        # ---------------------------------------------------------
        # Binary helpers
        # ---------------------------------------------------------

        def yes_no(series):
            return (
                series.astype(str)
                .str.lower()
                .map({"yes": 1, "no": 0})
            )

        # ---------------------------------------------------------
        # Academic Risk Score
        # ---------------------------------------------------------
        if {"failures", "absences"} <= set(data.columns):

            data["academic_risk_score"] = (
                data["failures"] * 2
                + data["absences"] / 5
            )

        # ---------------------------------------------------------
        # Support Score
        # ---------------------------------------------------------
        support_cols = [
            c
            for c in [
                "schoolsup",
                "famsup",
                "paid",
                "activities",
                "internet",
            ]
            if c in data.columns
        ]

        if support_cols:

            temp = pd.DataFrame()

            for col in support_cols:
                temp[col] = yes_no(data[col])

            data["support_score"] = temp.sum(axis=1)

        # ---------------------------------------------------------
        # Higher Education Motivation
        # ---------------------------------------------------------
        if "higher" in data.columns:

            data["higher_education_goal"] = yes_no(
                data["higher"]
            )

        # ---------------------------------------------------------
        # Weekend Alcohol Indicator
        # ---------------------------------------------------------
        if {"dalc", "walc"} <= set(data.columns):

            data["total_alcohol"] = (
                data["dalc"] + data["walc"]
            )

        # ---------------------------------------------------------
        # Parent Education
        # ---------------------------------------------------------
        if {"medu", "fedu"} <= set(data.columns):

            data["parent_education"] = (
                data["medu"] + data["fedu"]
            ) / 2

        logger.info(
            "Feature engineering completed successfully."
        )

        return data