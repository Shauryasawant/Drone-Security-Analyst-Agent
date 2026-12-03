"""Application settings shared by the agent components."""

import os

from dotenv import load_dotenv
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

# Read local .env values for development; deployed environments can set variables directly.
load_dotenv()


def _get_api_key(name: str) -> str | None:
    """Read an API key from the environment or Streamlit's app secrets."""
    value = os.getenv(name)
    if value:
        return value

    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None

    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    return value or None


# Keep the model name in one place so it can be swapped without changing callers.
MISTRAL_MODEL = "mistral-small-latest"
GEMINI_MODEL = "gemini-3.5-flash-lite"
# Pixtral 12B is deprecated; use Mistral's recommended vision-capable model.
MISTRAL_VISION_MODEL = "ministral-14b-2512"

# These may be None when the app is running without live model features.
GEMINI_API_KEY = _get_api_key("GEMINI_API_KEY")
MISTRAL_API_KEY = _get_api_key("MISTRAL_API_KEY")
