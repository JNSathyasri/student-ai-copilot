"""
About page.
"""

from __future__ import annotations

import streamlit as st


def render_about():

    st.header("ℹ About")

    st.markdown(
        """
## Student Performance AI Copilot

This application combines modern AI techniques to
assist students in improving academic performance.

### Technologies

- Machine Learning
- Explainable AI (SHAP)
- Burnout Risk Prediction
- Retrieval-Augmented Generation
- Google Gemini
- FAISS Vector Database
- Streamlit

### Features

- GPA Prediction
- Burnout Risk Estimation
- Personalized Study Plans
- AI Academic Assistant
- Explainable Predictions
- Academic Report Generation

---

Developed as an M.Tech AI Project.
"""
    )