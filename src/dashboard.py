"""
Dashboard 2.0

Main controller for the
Student Performance AI Copilot.
"""

from __future__ import annotations
from src.ui import render_ai_chat

import streamlit as st

from src.ui import (
    render_about,
    render_home,
    render_sidebar,
    render_student_form,
)


# =====================================================
# Page Configuration
# =====================================================

st.set_page_config(
    page_title="Student Performance AI Copilot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# Session State
# =====================================================

DEFAULT_STATE = {

    "prediction": None,

    "burnout": None,

    "study_plan": None,

    "student": None,

    "career_goal": "AI Engineer",

    "chat_history": [],

}


def initialize_session() -> None:
    """
    Initialize Streamlit session state.
    """

    for key, value in DEFAULT_STATE.items():

        if key not in st.session_state:

            st.session_state[key] = value


# =====================================================
# Header
# =====================================================

def render_header() -> None:

    st.title(
        "Student Performance AI Copilot"
    )

    st.caption(
        """
        Explainable AI • Retrieval Augmented Generation •
        Burnout Prediction • Personalized Study Planning
        """
    )

    st.divider()


# =====================================================
# Main
# =====================================================

def main() -> None:

    initialize_session()

    render_header()

    page = render_sidebar()

    if page == "Home":

        render_home()

    elif page == "Student Analysis":
        render_student_form()

    elif page == "About":

        render_about()
    
    elif page == "AI Assistant":
        
        render_ai_chat()


if __name__ == "__main__":

    main()