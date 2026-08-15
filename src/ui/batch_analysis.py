from __future__ import annotations

import pandas as pd
import streamlit as st

from src.feature_engineering import FeatureEngineer
from src.predictor import Predictor


def render_batch_analysis():

    st.header("📊 Batch Student Analysis")

    st.caption(
        "Upload a CSV file and predict GPA, burnout risk and placement readiness."
    )

    uploaded = st.file_uploader(
        "Upload Student CSV",
        type=["csv"],
    )

    if uploaded is None:
        st.info("Please upload a CSV file.")
        return

    df = pd.read_csv(uploaded)

    st.subheader("Preview")

    st.dataframe(df.head(), use_container_width=True)

    if st.button("🚀 Analyze Entire Dataset", type="primary"):

        with st.spinner("Running batch analysis..."):

            predictor = Predictor()

            df = FeatureEngineer.transform(df)

            results = []

            for _, row in df.iterrows():

                student = pd.DataFrame([row])

                prediction = predictor.predict(student)

                results.append({
                    "Predicted GPA": prediction["prediction"],
                    "Burnout": prediction["burnout"],
                    "Placement": prediction["placement"],
                    "Model": prediction["model"],
                })

            results_df = pd.concat(
                [df.reset_index(drop=True),
                 pd.DataFrame(results)],
                axis=1,
            )

            st.success("Analysis Complete!")

            st.dataframe(
                results_df,
                use_container_width=True,
            )

            st.download_button(
                "⬇ Download Results",
                data=results_df.to_csv(index=False),
                file_name="batch_predictions.csv",
                mime="text/csv",
            )