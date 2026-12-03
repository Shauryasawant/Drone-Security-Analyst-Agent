"""Shared Gemini client setup and retry behavior."""

import time
from typing import Any

import httpx2
from google import genai
from google.genai import errors

from src.config import GEMINI_API_KEY


MAX_GEMINI_ATTEMPTS = 3


class MissingGeminiAPIKeyError(RuntimeError):
    """Raised when a live Gemini request has no configured API key."""


class GeminiServiceError(RuntimeError):
    """Raised when a Gemini request fails after supported retries."""


def create_gemini_client(api_key: str | None = None) -> Any:
    """Create the official SDK client only when a live call is requested."""
    resolved_key = api_key or GEMINI_API_KEY
    if not resolved_key:
        raise MissingGeminiAPIKeyError(
            "Set GEMINI_API_KEY to enable Gemini features."
        )
    return genai.Client(api_key=resolved_key)


def generate_content_with_retries(client: Any, **request: Any) -> Any:
    """Retry transient API and network errors, then report a clear failure."""
    for attempt in range(MAX_GEMINI_ATTEMPTS):
        try:
            return client.models.generate_content(**request)
        except errors.APIError as error:
            retryable = error.code == 429 or error.code >= 500
            if not retryable:
                raise GeminiServiceError(
                    _api_error_message(error.code, error.message)
                ) from error
            if attempt + 1 == MAX_GEMINI_ATTEMPTS:
                raise GeminiServiceError(
                    _api_error_message(error.code, error.message)
                ) from error
        except (
            httpx2.TransportError,
            TimeoutError,
            ConnectionError,
        ) as error:
            if attempt + 1 == MAX_GEMINI_ATTEMPTS:
                raise GeminiServiceError(
                    "Gemini did not respond after several attempts."
                ) from error

        time.sleep(2**attempt)

    raise GeminiServiceError("Gemini request failed unexpectedly.")


def _api_error_message(status_code: int, detail: str | None = None) -> str:
    """Translate common API failures into actionable, secret-free messages."""
    safe_detail = " ".join(detail.split()) if detail else ""
    if GEMINI_API_KEY and safe_detail:
        safe_detail = safe_detail.replace(GEMINI_API_KEY, "[redacted]")
    if len(safe_detail) > 400:
        safe_detail = f"{safe_detail[:397]}..."

    if status_code in (401, 403):
        message = (
            f"Gemini rejected authentication or access (HTTP {status_code}). "
            "Check GEMINI_API_KEY and model access."
        )
    elif status_code == 404:
        message = (
            "Gemini could not find the configured model (HTTP 404). "
            "Check GEMINI_MODEL."
        )
    elif status_code == 429:
        message = (
            "Gemini rate limit or free-tier quota was reached after retries. "
            "Try again later."
        )
    elif status_code >= 500:
        message = "Gemini is temporarily unavailable after retries. Please try again later."
    else:
        message = f"Gemini rejected the request (HTTP {status_code})."

    return f"{message} Provider detail: {safe_detail}" if safe_detail else message
