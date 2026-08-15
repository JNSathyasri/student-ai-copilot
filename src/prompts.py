"""
Prompt templates for the Student Performance AI Copilot.
"""

from __future__ import annotations


class PromptBuilder:
    """
    Centralized prompt builder for all Gemini interactions.
    """

    @staticmethod
    def explain_prediction(
        prediction: float,
        shap_summary: str,
        student_question: str,
    ) -> str:
        """
        Build prompt for explaining GPA prediction.
        """

        return f"""
You are an experienced Academic Advisor.

A machine learning model predicted the student's GPA as:

Predicted GPA:
{prediction:.2f}

Important factors influencing the prediction:

{shap_summary}

Student Question:

{student_question}

Instructions:

- Explain the prediction in simple language.
- Mention both strengths and weaknesses.
- Give practical recommendations.
- Do not invent information.
- If information is unavailable, clearly say so.
- Keep the answer under 250 words.
"""

    @staticmethod
    def study_plan(
        prediction: float,
        burnout_risk: str,
        placement_readiness: str,
        weak_features: str,
        career_goal: str,
    ) -> str:
        """
        Generate a personalized study plan.
        """

        return f"""
You are an expert academic mentor and career advisor.

Student Academic Profile
------------------------

Predicted GPA:
{prediction:.2f}

Burnout Risk:
{burnout_risk}

Placement Readiness:
{placement_readiness}

Career Goal:
{career_goal}

Important Academic Factors
--------------------------

{weak_features}

Instructions
------------

Generate a professional personalized study plan.

Your response MUST contain the following sections:

1. Academic Performance Summary
   - Explain the student's current academic standing.

2. Strengths
   - Mention positive academic indicators.

3. Areas for Improvement
   - Explain weak areas using the SHAP factors.

4. Daily Study Plan
   - Recommend a practical daily routine.

5. Weekly Study Schedule
   - Suggest weekly goals and revision strategy.

6. Burnout Prevention Tips
   - Give practical advice based on burnout risk.

7. Placement Preparation
   - Explain how to improve placement readiness.

8. Career Roadmap
   - Suggest skills, certifications, projects and learning resources
     aligned with the selected career goal.

9. Final Motivation
   - End with a short motivational message.

Use Markdown headings.

Use bullet points whenever possible.

Keep the tone encouraging, professional and actionable.

Do not invent information that is not provided.
"""

    @staticmethod
    def burnout_advice(
        burnout_risk: str,
        shap_summary: str,
    ) -> str:
        """
        Generate burnout prevention advice.
        """

        return f"""
You are a student wellness advisor.

Burnout Risk:

{burnout_risk}

Key Factors:

{shap_summary}

Provide:

- Why burnout risk is at this level.
- Immediate actions.
- Weekly habits.
- Time management suggestions.
- Mental health recommendations.

Avoid giving medical advice.
"""

    @staticmethod
    def academic_chat(
        question: str,
    ) -> str:
        """
        General academic Q&A.
        """

        return f"""
You are the Student AI Copilot.

Answer the student's question accurately.

If you don't know the answer,
say so instead of making it up.

Question:

{question}
"""

    @staticmethod
    def career_guidance(
        career_goal: str,
        strengths: str,
        weaknesses: str,
    ) -> str:
        """
        Career roadmap generation.
        """

        return f"""
You are a career mentor.

Career Goal:

{career_goal}

Student Strengths:

{strengths}

Student Weaknesses:

{weaknesses}

Generate:

- Required skills

- Learning roadmap

- Suggested certifications

- Interview preparation tips

- Project ideas

- Estimated learning timeline
"""

    @staticmethod
    def rag_prompt(
        question: str,
        retrieved_context: str,
    ) -> str:
        """
        Prompt used by the RAG pipeline.
        """

        return f"""
You are the Student Performance AI Copilot.

Use ONLY the information below to answer.

Context:

{retrieved_context}

Student Question:

{question}

Instructions:

- If the answer exists in the context,
  answer it.

- If it does not,
  explicitly say that the information
  is unavailable.

Never hallucinate.

Always cite the relevant context naturally.
"""