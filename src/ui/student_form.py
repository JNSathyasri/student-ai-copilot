"""
Student Analysis UI.

Interactive form for collecting student information
and running the complete AI pipeline.
"""

from __future__ import annotations

from src.report_generator import ReportGenerator
import pandas as pd
import streamlit as st

from src.predictor import Predictor
from src.shap_explainer import SHAPExplainer
from src.study_plan import StudyPlanner
from src.feature_engineering import FeatureEngineer

# ==========================================================
# DEFAULT STUDENT
# ==========================================================

DEFAULT_STUDENT = {

    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",

    "medu": 2,
    "fedu": 2,

    "Mjob": "other",
    "Fjob": "other",

    "reason": "course",

    "guardian": "mother",

    "traveltime": 1,

    "studytime": 2,

    "failures": 0,

    "schoolsup": "no",

    "famsup": "yes",

    "paid": "no",

    "activities": "yes",

    "nursery": "yes",

    "higher": "yes",

    "internet": "yes",

    "romantic": "no",

    "famrel": 4,

    "freetime": 3,

    "goout": 3,

    # NOTE: Workday/Weekend Alcohol inputs were removed from the
    # form itself, but the underlying trained model/preprocessor
    # still expects these columns, so we keep neutral defaults
    # here so predictions keep working without exposing the
    # sliders to the user.
    "dalc": 1,

    "walc": 1,

    "health": 4,

    "absences": 4,

    "g1": 10,

    "g2": 10,

}


# ==========================================================
# PAGE
# ==========================================================

def render_student_form():

    st.header("Student Analysis")

    st.caption(
        "Predict GPA, explain predictions using SHAP, "
        "and generate an AI study plan."
    )

    st.divider()

    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    # ------------------------------------------------------
    # LEFT
    # ------------------------------------------------------

    with col1:

        st.subheader("📚 Academic")

        age = st.slider(
            "Age",
            15,
            22,
            DEFAULT_STUDENT["age"],
        )

        studytime = st.slider(
            "Study Time",
            1,
            4,
            DEFAULT_STUDENT["studytime"],
        )

        failures = st.selectbox(
            "Previous Failures",
            [0,1,2,3],
            index=0,
        )

        absences = st.number_input(
            "Absences",
            0,
            100,
            DEFAULT_STUDENT["absences"],
        )

        g1 = st.slider(
            "Previous Grade G1",
            0,
            20,
            DEFAULT_STUDENT["g1"],
        )

        g2 = st.slider(
            "Previous Grade G2",
            0,
            20,
            DEFAULT_STUDENT["g2"],
        )

        st.divider()

        st.subheader("🏠 Support")

        internet = st.toggle(
            "Internet Access",
            value=True,
        )

        famsup = st.toggle(
            "Family Support",
            value=True,
        )

        schoolsup = st.toggle(
            "School Support",
            value=False,
        )

        activities = st.toggle(
            "Extra Activities",
            value=True,
        )

    # ------------------------------------------------------
    # RIGHT
    # ------------------------------------------------------

    with col2:

        st.subheader("❤️ Lifestyle")

        health = st.slider(
            "Health",
            1,
            5,
            DEFAULT_STUDENT["health"],
        )

        freetime = st.slider(
            "Free Time",
            1,
            5,
            DEFAULT_STUDENT["freetime"],
        )

        goout = st.slider(
            "Social Activity",
            1,
            5,
            DEFAULT_STUDENT["goout"],
        )

        st.divider()

        st.subheader("🎯 Career Goal")

        career_goal = st.selectbox(

            "Career",

            [

                "AI Engineer",

                "Data Scientist",

                "Software Engineer",

                "Cybersecurity",

                "Research",

                "Higher Studies",

            ],

        )

        analyze = st.button(

            "🧠 AI Analysis",

            use_container_width=True,

            type="primary",

        )

    # ======================================================
    # RUN PIPELINE
    # ======================================================

    if analyze:

        with st.spinner(
            "Running AI analysis..."
        ):

            student = DEFAULT_STUDENT.copy()

            student["age"] = age
            student["studytime"] = studytime
            student["failures"] = failures
            student["absences"] = absences

            student["health"] = health
            student["freetime"] = freetime
            student["goout"] = goout

            student["g1"] = g1
            student["g2"] = g2

            student["internet"] = (
                "yes" if internet else "no"
            )

            student["famsup"] = (
                "yes" if famsup else "no"
            )

            student["schoolsup"] = (
                "yes" if schoolsup else "no"
            )

            student["activities"] = (
                "yes" if activities else "no"
            )

            student_df = pd.DataFrame(
                [student]
            )

            predictor = Predictor()

            student_df = FeatureEngineer.transform(student_df)

            prediction = predictor.predict(
                student_df
            )

            predicted_gpa = prediction["prediction"]

            burnout_risk = prediction["burnout"]

            burnout_score = prediction["burnout_score"]

            placement = prediction["placement"]

            placement_score = prediction["placement_score"]

            placement_stars = prediction["placement_stars"]

            model_name = prediction["model"]

            explainer = SHAPExplainer()

            shap_table = explainer.explain(
                student_df
            )

            top_features = explainer.get_top_features(
                top_k=10
            )

            plots = explainer.generate_all_plots()
            # ===============================================
            # STUDY PLAN
            # ===============================================

            planner = StudyPlanner()

            study_results = planner.generate(

                student_df,

                career_goal=career_goal,

            )

            study_plan = study_results["study_plan"]

            # ===============================================
            # GENERATE PDF REPORT
            # ===============================================

            generator = ReportGenerator()

            pdf_file = generator.generate(
                student=student_df,
                prediction=predicted_gpa,
                burnout_risk=burnout_risk,
                placement=placement,
                model_name=model_name,
                shap_df=top_features,
                study_plan=study_plan,
            )

            # ===============================================
            # PERSIST RESULTS IN SESSION STATE
            # ===============================================
            # Streamlit reruns this whole script on every widget
            # interaction (including clicking a download button).
            # `analyze` is only True on the exact run the button
            # was pressed, so results must live in session_state
            # to survive later reruns (e.g. downloading a file)
            # instead of disappearing.

            st.session_state["analysis_results"] = {

                "predicted_gpa": predicted_gpa,

                "model_name": model_name,

                "burnout_risk": burnout_risk,

                "burnout_score": burnout_score,

                "placement": placement,

                "placement_score": placement_score,

                "placement_stars": placement_stars,

                "top_features": top_features,

                "plots": plots,

                "study_plan": study_plan,

                "study_results": study_results,

                "pdf_file": pdf_file,

            }

        st.success(
            "AI Analysis completed successfully!"
        )

    # ======================================================
    # RESULTS
    # ======================================================
    # Rendered from session_state so it stays on screen across
    # reruns (e.g. after clicking any of the download buttons)
    # until the user explicitly clears it.

    results = st.session_state.get("analysis_results")

    if results:

        predicted_gpa = results["predicted_gpa"]
        model_name = results["model_name"]
        burnout_risk = results["burnout_risk"]
        burnout_score = results["burnout_score"]
        placement = results["placement"]
        placement_score = results["placement_score"]
        placement_stars = results["placement_stars"]
        top_features = results["top_features"]
        plots = results["plots"]
        study_plan = results["study_plan"]
        study_results = results["study_results"]
        pdf_file = results["pdf_file"]

        st.divider()

        header_col, clear_col = st.columns([4, 1])

        with header_col:

            st.header("📊 Prediction Results")

        with clear_col:

            if st.button(
                "🗑 Clear Results",
                use_container_width=True,
            ):

                st.session_state["analysis_results"] = None

                st.rerun()

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(

                "🎯 Predicted GPA",

                f"{predicted_gpa:.2f}",

            )

        with col2:
            st.metric(
                "🔥 Burnout Risk",
                burnout_risk,
            )

            st.caption(
                f"Score : {burnout_score}"
            )

        with col3:

            st.metric(
                "💼 Placement",
                placement
            )

            st.caption(
                placement_stars
            )

        with col4:

            st.metric(

                "🤖 Model",

                model_name,

            )

        st.divider()

        st.subheader(
            "🔍 Top SHAP Features"
        )

        st.dataframe(

            top_features,

            use_container_width=True,

            hide_index=True,

        )

        st.divider()

        st.subheader(
            "📈 SHAP Visualizations"
        )

        tab1, tab2, tab3 = st.tabs(

            [

                "Summary",

                "Bar",

                "Waterfall",

            ]

        )

        with tab1:

            st.image(

                str(plots["summary"]),

                use_container_width=True,

            )

        with tab2:

            st.image(

                str(plots["bar"]),

                use_container_width=True,

            )

        with tab3:

            st.image(

                str(plots["waterfall"]),

                use_container_width=True,

            )

        st.divider()

        st.subheader(
            "🧠 Personalized AI Study Plan"
        )

        st.markdown(

            study_plan

        )

        with st.expander(

            "📚 Retrieved Knowledge"

        ):

            st.write(

                study_results[
                    "retrieved_context"
                ]

            )

        with st.expander(

            "⚡ SHAP Summary"

        ):

            st.code(

                study_results[
                    "shap_summary"
                ]

            )

        st.divider()

        st.download_button(

            label="💾 Download Study Plan",

            data=study_plan,

            file_name="study_plan.txt",

            mime="text/plain",

            use_container_width=True,

            key="download_study_plan",

        )

        st.download_button(

            label="💾 Download SHAP Features",

            data=top_features.to_csv(

                index=False

            ),

            file_name="shap_features.csv",

            mime="text/csv",

            use_container_width=True,

            key="download_shap_features",

        )

        with open(pdf_file, "rb") as pdf:

            st.download_button(

                label="📄 Download Academic Report",

                data=pdf,

                file_name=pdf_file.name,

                mime="application/pdf",

                use_container_width=True,

                key="download_academic_report",

            )
