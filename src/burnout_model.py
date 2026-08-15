"""
Burnout Risk Prediction Model.

Part 1:
- Academic Burnout Index (ABI)
- Label Generation
- Random Forest Training
"""

from __future__ import annotations

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split

from config.config import settings
from config.logger import logger


class BurnoutModel:

    def __init__(self):

        logger.info(
            "Initializing Burnout Model..."
        )

        self.model = RandomForestClassifier(

            n_estimators=200,

            random_state=settings.RANDOM_SEED,

            n_jobs=-1,
        )

        self.feature_columns = None

    @staticmethod
    def _normalize(
        series: pd.Series,
    ) -> pd.Series:

        minimum = series.min()

        maximum = series.max()

        if maximum == minimum:
            return pd.Series(
                0,
                index=series.index,
            )

        return (
            (series - minimum)
            /
            (maximum - minimum)
        )

    def create_burnout_index(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create Academic Burnout Index (0-100).
        """

        logger.info(
            "Creating Academic Burnout Index..."
        )

        burnout = (

            0.25 * self._normalize(df["failures"])

            + 0.20 * self._normalize(df["absences"])

            + 0.15 * (
                1 - self._normalize(df["studytime"])
            )

            + 0.10 * (
                1 - self._normalize(df["health"])
            )

            + 0.10 * self._normalize(df["goout"])

            + 0.10 * self._normalize(df["dalc"])

            + 0.05 * self._normalize(df["walc"])

            + 0.05 * (
                1 - self._normalize(df["freetime"])
            )
        )

        df = df.copy()

        df["burnout_score"] = (
            burnout * 100
        ).round(2)

        df["burnout_level"] = pd.qcut(
            df["burnout_score"],
            q=3,
            labels=[
                "Low",
                "Medium",
                "High",
            ],
        )

        logger.info(
            "Burnout labels generated."
        )

        return df

    def train(
        self,
        df: pd.DataFrame,
    ) -> None:

        df = self.create_burnout_index(
            df
        )
        print(df["burnout_level"].value_counts())

        X = df.drop(

            columns=[
                "burnout_score",
                "burnout_level",
            ]
        )

        X = pd.get_dummies(X)

        y = df["burnout_level"]

        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(

            X,

            y,

            test_size=0.2,

            random_state=settings.RANDOM_SEED,

            stratify=y,
        )

        logger.info(
            "Training Burnout Classifier..."
        )

        self.model.fit(
            X_train,
            y_train,
        )

        preds = self.model.predict(
            X_test
        )

        logger.info(
            "Accuracy : %.4f",
            accuracy_score(
                y_test,
                preds,
            ),
        )

        logger.info(
            "\n%s",
            classification_report(
                y_test,
                preds,
            ),
        )