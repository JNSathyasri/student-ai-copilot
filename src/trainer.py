"""
Generic Model Trainer for Student Performance AI Copilot.

Supports:
- Regression
- Classification
- Automatic model comparison
- Best model selection
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from sklearn.model_selection import train_test_split

from xgboost import (
    XGBRegressor,
    XGBClassifier,
)

from lightgbm import (
    LGBMRegressor,
    LGBMClassifier,
)

from config.config import settings
from config.logger import logger


class ModelTrainer:
    """
    Generic trainer supporting both regression and classification.
    """

    def __init__(self) -> None:

        logger.info("Initializing Model Trainer...")

        self.best_model: Any | None = None
        self.best_model_name: str | None = None
        self.best_score: float = float("-inf")

        self.results: list[dict] = []

        # --------------------------------------------------
        # Regression Models
        # --------------------------------------------------

        self.regression_models = {

            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=settings.RANDOM_SEED,
                n_jobs=-1,
            ),

            "LightGBM": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                random_state=settings.RANDOM_SEED,
            ),

            "XGBoost": XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=settings.RANDOM_SEED,
            ),

        }

        # --------------------------------------------------
        # Classification Models
        # --------------------------------------------------

        self.classification_models = {

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=settings.RANDOM_SEED,
                n_jobs=-1,
            ),

            "LightGBM": LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                random_state=settings.RANDOM_SEED,
            ),

            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                random_state=settings.RANDOM_SEED,
            ),

            "XGBoost": XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=settings.RANDOM_SEED,
                eval_metric="logloss",
            ),
        }

    # ======================================================
    # Regression
    # ======================================================

    def train_regression(
        self,
        X,
        y,
        test_size: float = 0.2,
    ):

        logger.info("=" * 60)
        logger.info("Training Regression Models")
        logger.info("=" * 60)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=settings.RANDOM_SEED,
        )

        self.results = []
        self.best_model = None
        self.best_model_name = None
        self.best_score = float("-inf")

        for name, model in self.regression_models.items():

            logger.info("Training %s...", name)

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_test,
            )

            mae = mean_absolute_error(
                y_test,
                predictions,
            )

            mse = mean_squared_error(
                y_test,
                predictions,
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                y_test,
                predictions,
            )

            self.results.append(
                {
                    "Model": name,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2": round(r2, 4),
                }
            )

            logger.info(
                "%s | MAE=%.4f RMSE=%.4f R2=%.4f",
                name,
                mae,
                rmse,
                r2,
            )

            if r2 > self.best_score:

                self.best_score = r2
                self.best_model = model
                self.best_model_name = name

        logger.info("=" * 60)
        logger.info("Best Model : %s", self.best_model_name)
        logger.info("Best R2    : %.4f", self.best_score)
        logger.info("Model Comparison")
        logger.info("\n%s", pd.DataFrame(self.results))
        logger.info("=" * 60)

        pd.DataFrame(self.results).to_csv(
            "model_comparison.csv",
            index=False
        )

        return self.best_model

    # ======================================================
    # Classification
    # ======================================================

    def train_classification(
        self,
        X,
        y,
        test_size: float = 0.2,
    ):

        logger.info("=" * 60)
        logger.info("Training Classification Models")
        logger.info("=" * 60)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=settings.RANDOM_SEED,
            stratify=y,
        )

        self.results = []
        self.best_model = None
        self.best_model_name = None
        self.best_score = float("-inf")

        for name, model in self.classification_models.items():

            logger.info("Training %s...", name)

            model.fit(
                X_train,
                y_train,
            )

            predictions = model.predict(
                X_test,
            )

            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            self.results.append(
                {
                    "Model": name,
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1": round(f1, 4),
                }
            )

            logger.info(
                "%s | Accuracy=%.4f F1=%.4f",
                name,
                accuracy,
                f1,
            )

            if accuracy > self.best_score:

                self.best_score = accuracy
                self.best_model = model
                self.best_model_name = name

        logger.info("=" * 60)
        logger.info("Best Model : %s", self.best_model_name)
        logger.info("Best Accuracy : %.4f", self.best_score)
        logger.info("=" * 60)

        return self.best_model
    
    # ======================================================
    # Results
    # ======================================================

    def get_results_df(self) -> pd.DataFrame:
        """
        Return training results as a DataFrame.
        """

        if not self.results:
            raise RuntimeError(
                "No training results available."
            )

        return pd.DataFrame(self.results)

    # ======================================================
    # Save / Load
    # ======================================================

    def save_best_model(
        self,
        model_path,
    ) -> None:
        """
        Save the best trained model.
        """

        if self.best_model is None:
            raise RuntimeError(
                "No trained model available."
            )

        joblib.dump(
            self.best_model,
            model_path,
        )

        logger.info(
            "Best model saved to %s",
            model_path,
        )

    @staticmethod
    def load_model(
        model_path,
    ):
        """
        Load a saved model.
        """

        logger.info(
            "Loading model from %s",
            model_path,
        )

        return joblib.load(model_path)

    # ======================================================
    # Prediction
    # ======================================================

    def predict(
        self,
        X,
    ):
        """
        Predict using the best trained model.
        """

        if self.best_model is None:
            raise RuntimeError(
                "Model has not been trained."
            )

        return self.best_model.predict(X)

    # ======================================================
    # Feature Importance
    # ======================================================

    def get_feature_importance(
        self,
        feature_names: list[str],
    ) -> pd.DataFrame:
        """
        Return feature importance for tree-based models.
        """

        if self.best_model is None:
            raise RuntimeError(
                "No trained model."
            )

        if not hasattr(
            self.best_model,
            "feature_importances_",
        ):
            raise ValueError(
                "Current model does not expose feature importance."
            )

        importance = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": self.best_model.feature_importances_,
            }
        )

        importance = (
            importance
            .sort_values(
                by="Importance",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        return importance

    # ======================================================
    # Properties
    # ======================================================

    @property
    def model_name(self) -> str | None:
        """
        Return the name of the best model.
        """
        return self.best_model_name

    @property
    def score(self) -> float:
        """
        Return the score of the best model.
        """
        return self.best_score