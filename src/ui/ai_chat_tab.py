"""
AI Academic Assistant UI.
"""

from __future__ import annotations

import streamlit as st

from src.llm_client import LLMClient
from src.rag_pipeline import RAGPipeline


@st.cache_resource
def load_rag():

    rag = RAGPipeline()
    rag.build_index()

    return rag


@st.cache_resource
def load_llm():

    return LLMClient()


def render_ai_chat():

    st.header("🤖 Academic AI Assistant")

    st.caption(
        "Ask anything related to academics, placements, exams, productivity or learning."
    )

    rag = load_rag()

    llm = load_llm()

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask your question..."
    )

    if prompt:

        st.session_state.chat_history.append(

            {

                "role": "user",

                "content": prompt,

            }

        )

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.spinner("Thinking..."):

            context = rag.retrieve_context(
                prompt
            )

            final_prompt = f"""
You are an experienced academic advisor.

Use the following retrieved knowledge while answering.

------------------------------------------------

{context}

------------------------------------------------

Student Question:

{prompt}

Provide a practical answer.
"""

            answer = llm.generate(
                final_prompt
            )

        st.session_state.chat_history.append(

            {

                "role": "assistant",

                "content": answer,

            }

        )

        with st.chat_message("assistant"):

            st.markdown(answer)

        with st.expander("📚 Retrieved Context"):

            st.write(context)

    if st.button("🗑 Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()