"""
Sidebar component for Dashboard 2.0
"""

from __future__ import annotations

import streamlit as st


def render_sidebar() -> str:
    """
    Render application sidebar.

    Returns
    -------
    str
        Selected page.
    """

    with st.sidebar:

        # st.image(
        #     "https://img.icons8.com/color/96/artificial-intelligence.png",
        #     width=75,
        # )

        st.title("Student AI Copilot")

        st.caption(
            "AI Academic Advisor"
        )

        st.divider()

        page = st.radio(

            "Navigation",
            [
                "Home",

                "Student Analysis",

                "AI Assistant",

                "About",
            ],

            label_visibility="collapsed",
        )

        st.divider()

        st.metric(
            "Knowledge Docs",
            "10",
        )

        st.metric(
            "Chunks",
            "429",
        )

        st.metric(
            "Embedding",
            "384D",
        )

        st.divider()

        st.caption(
            "Version 1.0"
        )

    return page