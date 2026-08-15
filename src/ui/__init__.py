"""
UI Components for the Student Performance AI Copilot.
"""

from .sidebar import render_sidebar
from .home import render_home
from .student_form import render_student_form
from .about import render_about
from .ai_chat_tab import render_ai_chat

__all__ = [
    "render_sidebar",
    "render_home",
    "render_student_form",
    "render_about",
    "render_ai_chat",
]