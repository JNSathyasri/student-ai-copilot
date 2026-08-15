"""
Generate the RAG knowledge base using Gemini.

Run only once.

python src/knowledge_generator.py
"""

from __future__ import annotations

from pathlib import Path

from config.logger import logger
from src.llm_client import LLMClient


KNOWLEDGE_TOPICS = {
    "study_strategies.md": """
Create a comprehensive markdown guide for university students.

Include:

# Study Strategies

- Active Recall
- Spaced Repetition
- Feynman Technique
- Cornell Notes
- Pomodoro Technique
- Revision Planning
- Avoiding Procrastination
- Practical Examples
- Summary

Length: 1000-1500 words.

Use markdown headings and bullet points.
""",

    "burnout_prevention.md": """
Create a markdown guide on preventing academic burnout.

Include:

- Causes
- Warning signs
- Prevention
- Sleep
- Exercise
- Nutrition
- Mental wellbeing
- Time management
- Summary

Length: 1000-1500 words.
""",

    "time_management.md": """
Create a markdown guide on time management for university students.

Include:

- Goal setting
- Prioritization
- Weekly scheduling
- Daily planning
- Avoiding distractions
- Digital wellbeing
- Summary

Length: 1000 words.
""",

    "exam_preparation.md": """
Create a markdown guide for preparing effectively for university examinations.

Include:

- Long-term preparation
- Last-week revision
- Mock tests
- Exam-day strategy
- Common mistakes
- Summary

Length: 1000 words.
""",

    "placement_preparation.md": """
Create a markdown guide for software engineering placements.

Include:

- Resume
- DSA
- Aptitude
- Projects
- Communication
- HR interviews
- Technical interviews
- Timeline

Length: 1200 words.
""",

    "career_roadmaps.md": """
Create a markdown guide covering AI Engineer, Data Scientist,
Software Engineer and ML Engineer career paths.

Include:

Skills

Roadmaps

Projects

Certifications

Timeline

Length: 1500 words.
""",

    "programming_learning.md": """
Create a markdown guide on learning programming efficiently.

Include:

Python

Java

C++

Projects

Git

GitHub

Problem Solving

Open Source

Length: 1200 words.
""",

    "academic_regulations.md": """
Create a generic university academic handbook.

Include:

Attendance

Academic Integrity

Assignments

CGPA

Semester Planning

Student Support

Length: 1000 words.
""",

    "learning_science.md": """
Create a markdown guide explaining the science of learning.

Include:

Memory

Retrieval Practice

Spacing

Interleaving

Deep Work

Cognitive Load

Length: 1200 words.
""",

    "productivity.md": """
Create a markdown guide on student productivity.

Include:

Habits

Focus

Routine

Goal Tracking

Digital Minimalism

Weekly Review

Length: 1000 words.
""",
}


class KnowledgeGenerator:

    def __init__(self):

        self.llm = LLMClient()

        self.output_dir = Path("docs/knowledge")

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def generate(self):

        logger.info("=" * 60)
        logger.info("Generating Knowledge Base")
        logger.info("=" * 60)

        for filename, prompt in KNOWLEDGE_TOPICS.items():

            logger.info(
                "Generating %s...",
                filename,
            )

            content = self.llm.generate(prompt)

            if not content.strip():
                logger.warning(
                    "Skipping %s because Gemini returned empty content.",
                    filename,
                )
                continue

            path = self.output_dir / filename

            path.write_text(
                content,
                encoding="utf-8",
            )

            logger.info(
                "Saved %s (%d characters)",
                filename,
                len(content),
            )

        logger.info("=" * 60)
        logger.info("Knowledge Base Generated Successfully")
        logger.info("=" * 60)


def main():

    generator = KnowledgeGenerator()

    generator.generate()


if __name__ == "__main__":
    main()