"""
Home page.
"""

from __future__ import annotations

import streamlit as st


def render_home() -> None:

    st.markdown(
        """
#  Welcome

Welcome to the **Student Performance AI Copilot**.

This application combines

- Machine Learning
- Explainable AI
- Retrieval-Augmented Generation
- Gemini
- Burnout Prediction
- Personalized Study Planning

to help students improve academic performance.
"""
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "ML Models",
            "2",
        )

        st.caption(
            "GPA + Burnout"
        )

    with c2:

        st.metric(
            "Knowledge Base",
            "429",
        )

        st.caption(
            "Semantic Chunks"
        )

    with c3:

        st.metric(
            "LLM",
            "Gemini"
        )

        st.caption(
            "AI Study Planner"
        )

    st.divider()

    st.subheader(
        "Features"
    )

    features = [

        "Predict Student GPA",

        "Estimate Burnout Risk",

        "Explain Predictions using SHAP",

        "Generate AI Study Plans",

        "Ask Questions using RAG",

        "Batch Student Analysis",

        "Academic Report Generation",

    ]

    for feature in features:

        st.markdown(
            f" {feature}"
        )

    st.divider()

    st.info(
        """
Select **Student Analysis**
from the sidebar to start using
the AI Copilot.
"""
    )