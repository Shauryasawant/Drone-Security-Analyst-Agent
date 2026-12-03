"""Smoke test for the Streamlit dashboard's offline initial render."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.store import SQLiteStore


def _show_processed_patrol(app: AppTest, database_path: Path) -> AppTest:
    """Simulate the completed processing action for a prebuilt test database."""
    app.session_state[f"processed-patrol:{database_path.resolve()}"] = True
    return app.run()


def test_dashboard_renders_all_tabs_without_live_api_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(tmp_path / "video.sqlite3"))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()

    assert not app.exception
    assert [title.value for title in app.title] == ["Drone Security Analyst"]
    assert len(app.tabs) == 3
    assert [metric.label for metric in app.metric] == [
        "Frames",
        "Tracked objects",
        "Alerts",
    ]
    assert [metric.value for metric in app.metric] == ["0", "0", "0"]
    assert any(header.value == "AI Analyst Agent" for header in app.subheader)
    assert not any("SQLite:" in caption.value for caption in app.caption)


def test_sample_video_view_embeds_clip_player(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(tmp_path / "video.sqlite3"))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Sample drone video").run()

    assert not app.exception
    assert any(
        header.value == "Sample video playback" for header in app.subheader
    )


def test_upload_mode_prompts_for_a_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(tmp_path / "video.sqlite3"))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Upload a video").run()

    assert not app.exception
    assert any("Upload a clip to process" in item.value for item in app.caption)


def test_alert_tab_offers_local_recommendations_without_gemini(
    patrol_database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(patrol_database))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app = _show_processed_patrol(app, patrol_database)
    recommendation_button = next(
        button
        for button in app.button
        if button.label == "Show rule-based follow-up recommendations"
    )
    app = recommendation_button.click().run()

    assert not app.exception
    assert any("Suggested follow-up" in item.value for item in app.markdown)
    assert any("authorized" in item.value for item in app.markdown)


def test_analyst_form_answers_from_the_local_patrol_database(
    patrol_database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(patrol_database))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app = _show_processed_patrol(app, patrol_database)
    question = next(
        item for item in app.text_input if item.label == "Ask the analyst"
    )
    question.set_value("Show all truck events")
    submit = next(button for button in app.button if button.label == "Ask the Analyst")

    app = submit.click().run()

    assert not app.exception
    history = app.session_state[f"chat:{patrol_database}"]
    assert history[0] == {"role": "user", "content": "Show all truck events"}
    assert history[1]["role"] == "assistant"
    assert "Blue Ford F150" in history[1]["content"]


def test_alert_empty_state_explains_the_configured_rules(
    patrol_database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SQLiteStore(patrol_database)
    store.connection.execute("DELETE FROM alerts")
    store.connection.commit()
    store.close()

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    monkeypatch.setenv("DRONE_VIDEO_DATABASE", str(patrol_database))
    app_path = Path(__file__).parent.parent / "app.py"

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app = _show_processed_patrol(app, patrol_database)

    assert not app.exception
    assert any(
        "Object detections alone do not trigger alerts" in item.value
        for item in app.info
    )
    assert any("repeat-vehicle re-entry" in item.value for item in app.caption)
