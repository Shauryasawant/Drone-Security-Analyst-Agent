from types import SimpleNamespace

import pytest
from streamlit.errors import StreamlitSecretNotFoundError

import src.config as config


def test_api_key_prefers_environment_over_streamlit_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(secrets={"GEMINI_API_KEY": "streamlit-key"}),
    )

    assert config._get_api_key("GEMINI_API_KEY") == "environment-key"


def test_api_key_loads_from_streamlit_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(secrets={"GEMINI_API_KEY": "streamlit-key"}),
    )

    assert config._get_api_key("GEMINI_API_KEY") == "streamlit-key"


def test_api_key_is_optional_when_streamlit_secrets_are_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingSecrets:
        def get(self, name: str) -> None:
            raise StreamlitSecretNotFoundError("No secrets configured.")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "st", SimpleNamespace(secrets=MissingSecrets()))

    assert config._get_api_key("GEMINI_API_KEY") is None
