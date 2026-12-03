"""Application settings shared by the agent components."""

import os

from dotenv import load_dotenv

# Read local .env values for development; deployed environments can set variables directly.
load_dotenv()

# Keep the model name in one place so it can be swapped without changing callers.
MISTRAL_MODEL = "mistral-small-latest"
GEMINI_MODEL = "gemini-3.5-flash-lite"
# Pixtral 12B is deprecated; use Mistral's recommended vision-capable model.
MISTRAL_VISION_MODEL = "ministral-14b-2512"

# These may be None when the app is running without live model features.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
