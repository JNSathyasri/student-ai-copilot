"""
Streamlit Dashboard for Student Performance AI Copilot.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config.logger import logger

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer

from src.study_plan import StudyPlanner
from src.shap_explainer import SHAPExplainer
from src.visualization import Visualizer

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(

    page_title="Student Performance AI Copilot",

    page_icon="🎓",

    layout="wide",

    initial_sidebar_state="expanded",
)


# ==========================================================
# Session State
# ==========================================================

if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "student" not in st.session_state:
    st.session_state.student = None

@st.cache_resource
def get_planner():

    return StudyPlanner()


@st.cache_resource
def get_explainer():

    return SHAPExplainer()

# ==========================================================
# Header
# ==========================================================

def render_header():

    st.title(
        "🎓 Student Performance AI Copilot"
    )

    st.markdown(
        """
An Explainable RAG-based Intelligent Academic Advisor

Predict student performance,
understand predictions using Explainable AI,
retrieve academic knowledge using RAG,
and generate personalized study plans.
"""
    )

def render_prediction():

    if st.session_state.student is None:
        return

    st.header("🎯 AI Academic Analysis")

    if not st.button(
        "Generate AI Analysis",
        type="primary",
    ):
        return

    planner = get_planner()

    result = planner.generate(
        st.session_state.student,
        career_goal="Machine Learning Engineer",
    )

    st.session_state.analysis = result

    st.success("Analysis completed.")

def render_results():

    if "analysis" not in st.session_state:
        return

    result = st.session_state.analysis

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(

            Visualizer.gpa_gauge(
                result["predicted_gpa"]
            ),

            use_container_width=True,
        )

    with col2:

        st.metric(

            "Predicted GPA",

            f"{result['predicted_gpa']:.2f}",
        )

        st.write("Career Goal")

        st.success(
            result["career_goal"]
        )

# ==========================================================
# Sidebar
# ==========================================================

def render_sidebar():

    with st.sidebar:

        st.header("Navigation")

        st.success("ML Pipeline")

        st.success("Explainable AI")

        st.success("Gemini")

        st.success("RAG")

        st.success("Study Planner")

        st.markdown("---")

        st.header("Project")

        st.write(
            "M.Tech Capstone Project"
        )


# ==========================================================
# Dataset Upload
# ==========================================================

def render_dataset():

    st.header("📂 Dataset")

    uploaded = st.file_uploader(

        "Upload Student Dataset",

        type=["csv"],
    )

    if uploaded is None:

        st.info(
            "Or use the sample dataset below."
        )

        if st.button(
            "Load Sample Dataset"
        ):

            loader = DataLoader()

            df = loader.load_csv(

                Path(
                    "data/raw/student_math.csv"
                )
            )

            df = FeatureEngineer.transform(
                df
            )

            st.session_state.dataset = df

            st.success(
                "Sample dataset loaded."
            )

        return

    df = pd.read_csv(
        uploaded,
        sep=";"
    )

    df = FeatureEngineer.transform(
        df
    )

    st.session_state.dataset = df

    st.success("Dataset uploaded.")


# ==========================================================
# Dataset Preview
# ==========================================================

def render_preview():

    if st.session_state.dataset is None:
        return

    st.header("Dataset Preview")

    st.dataframe(

        st.session_state.dataset.head(),

        use_container_width=True,
    )

    st.write(

        f"Rows: {len(st.session_state.dataset)}"

    )


# ==========================================================
# Student Selector
# ==========================================================

def render_student_selector():

    if st.session_state.dataset is None:
        return

    st.header("Select Student")

    index = st.number_input(

        "Student Index",

        min_value=0,

        max_value=len(
            st.session_state.dataset
        ) - 1,

        value=0,
    )

    student = (

        st.session_state.dataset

        .drop(columns=["g3"])

        .iloc[[index]]
    )

    st.session_state.student = student

    st.success(
        f"Student {index} selected."
    )

def render_results():

    if "analysis" not in st.session_state:
        return

    result = st.session_state.analysis

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(

            Visualizer.gpa_gauge(
                result["predicted_gpa"]
            ),

            use_container_width=True,
        )

    with col2:

        st.metric(

            "Predicted GPA",

            f"{result['predicted_gpa']:.2f}",
        )

        st.write("Career Goal")

        st.success(
            result["career_goal"]
        )

def render_context():

    if "analysis" not in st.session_state:
        return

    st.header("📚 Retrieved Knowledge")

    st.text_area(

        "Context",

        st.session_state.analysis[
            "retrieved_context"
        ],

        height=250,
    )

def render_study_plan():

    if "analysis" not in st.session_state:
        return

    st.header("📖 Personalized Study Plan")

    st.markdown(

        st.session_state.analysis[
            "study_plan"
        ]
    )

def render_chat():

    st.header("💬 Ask AI Copilot")

    question = st.text_input(
        "Ask an academic question"
    )

    if not question:
        return

    planner = get_planner()

    context = planner.rag.retrieve_context(
        question
    )

    from src.prompts import PromptBuilder

    prompt = PromptBuilder.rag_prompt(
        question,
        context,
    )

    answer = planner.llm.generate(
        prompt
    )

    st.markdown(answer)



# ==========================================================
# Main
# ==========================================================

def main():

    render_header()

    render_sidebar()

    render_dataset()

    render_preview()

    render_student_selector()

    st.divider()

    render_prediction()

    render_results()

    render_shap()

    render_context()

    render_study_plan()

    render_chat()


if __name__ == "__main__":

    main()