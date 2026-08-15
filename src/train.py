from pathlib import Path

import pandas as pd

from config.config import settings
from config.logger import logger

from src.feature_engineering import FeatureEngineer
from src.preprocessing import Preprocessor
from src.trainer import ModelTrainer


TARGET_COLUMN = "g3"


def main():

    logger.info("=" * 60)
    logger.info("Student Performance AI Copilot Training")
    logger.info("=" * 60)

    # -----------------------------
    # Load Dataset
    # -----------------------------
    logger.info("Loading dataset...")

    df = pd.read_csv(
        settings.DATASET_PATH,
        sep=";"
    )

    logger.info("Dataset Shape: %s", df.shape)

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    logger.info("Running feature engineering...")

    df = FeatureEngineer.transform(df)

    # -----------------------------
    # Preprocessing
    # -----------------------------
    logger.info("Running preprocessing...")

    preprocessor = Preprocessor()

    X, y = preprocessor.fit_transform(
        df=df,
        target_column=TARGET_COLUMN,
    )

    preprocessor.save()

    logger.info("Preprocessor saved.")

    # -----------------------------
    # Train Models
    # -----------------------------
    trainer = ModelTrainer()

    trainer.train_regression(
        X,
        y,
    )

    results = trainer.get_results_df()

    print("\n")
    print(results)

    # -----------------------------
    # Save Comparison
    # -----------------------------
    results.to_csv(
        settings.MODEL_DIR / "model_comparison.csv",
        index=False,
    )

    # -----------------------------
    # Save Best Model
    # -----------------------------
    trainer.save_best_model(
        settings.GPA_MODEL_PATH,
    )

    logger.info("Best Model : %s", trainer.model_name)
    logger.info("Best Score : %.4f", trainer.score)

    logger.info("Training Complete!")


if __name__ == "__main__":
    main()