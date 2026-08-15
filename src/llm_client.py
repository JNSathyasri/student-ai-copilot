"""
Gemini LLM Client for Student Performance AI Copilot.

Includes a fallback strategy for when the Gemini API is
rate-limited or out of quota:

1. Try the primary model on the primary API key.
2. If that fails with a quota / rate-limit error, retry with a
   fallback model on the same key (separate quota bucket).
3. If that also fails with a quota / rate-limit error and a
   secondary API key is configured, retry the fallback model on
   that key.
4. If every attempt is exhausted, return a graceful, clearly
   labeled fallback message instead of crashing the app. Any
   non-quota error (bad prompt, auth failure, etc.) is raised
   immediately since retrying/falling back wouldn't help.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from config.config import settings
from config.logger import logger


# Substrings that indicate a quota / rate-limit error across the
# different exception shapes the google-genai SDK can raise.
_QUOTA_ERROR_MARKERS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "rate limit",
    "rate_limit",
)


def _is_quota_error(error: Exception) -> bool:
    """
    Best-effort check for whether an exception represents a
    Gemini quota / rate-limit error (as opposed to a genuine
    failure like a bad prompt or invalid credentials).
    """

    status_code = getattr(error, "status_code", None) or getattr(
        error, "code", None
    )

    if status_code == 429:
        return True

    message = str(error).lower()

    return any(marker in message for marker in _QUOTA_ERROR_MARKERS)


class LLMClient:
    """
    Wrapper around the Gemini API with a built-in quota fallback.
    """

    def __init__(self) -> None:

        if not settings.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found in .env"
            )

        logger.info("Initializing Gemini client...")

        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY
        )

        self.model = settings.LLM_MODEL or "gemini-2.5-flash"

        self.fallback_model = (
            settings.LLM_FALLBACK_MODEL or "gemini-2.0-flash"
        )

        self.fallback_client = None

        if settings.GEMINI_API_KEY_FALLBACK:

            self.fallback_client = genai.Client(
                api_key=settings.GEMINI_API_KEY_FALLBACK
            )

        logger.info(
            "Gemini client initialized successfully."
        )

    def _call(
        self,
        client: "genai.Client",
        model: str,
        prompt: str,
        temperature: float,
    ) -> str:

        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
            ),
        )

        return response.text.strip()

    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
    ) -> str:
        """
        Generate a response from Gemini, automatically falling
        back to a secondary model/key if the primary is out of
        quota, and degrading gracefully if all options fail.
        """

        # Ordered list of (client, model) attempts to try.
        attempts = [
            (self.client, self.model),
            (self.client, self.fallback_model),
        ]

        if self.fallback_client is not None:

            attempts.append(
                (self.fallback_client, self.fallback_model)
            )

        last_error: Exception | None = None

        for attempt_index, (client, model) in enumerate(attempts):

            try:

                if attempt_index > 0:

                    logger.warning(
                        "Gemini fallback attempt %d using model '%s'.",
                        attempt_index,
                        model,
                    )

                return self._call(
                    client,
                    model,
                    prompt,
                    temperature,
                )

            except Exception as e:

                last_error = e

                if not _is_quota_error(e):

                    logger.exception(
                        "LLM generation failed (non-quota error)."
                    )

                    raise RuntimeError(str(e))

                logger.warning(
                    "Gemini quota/rate-limit hit on model '%s': %s",
                    model,
                    e,
                )

        # All attempts were exhausted due to quota/rate-limit errors.
        logger.error(
            "All Gemini fallback attempts exhausted due to quota "
            "limits. Returning degraded fallback response."
        )

        return (
            "⚠️ The AI service is temporarily unavailable because "
            "the Gemini API quota has been reached. Please try "
            "again in a few minutes.\n\n"
            f"(Last error: {last_error})"
        )
