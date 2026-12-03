"""Tests for event-timeline summaries using an offline Mistral client mock."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.schema import Event
from src.store import SQLiteStore
from src.summarizer import (
    GeminiVideoSummarizer,
    VideoSummarizer,
    summarize_offline,
)


class MockChat:
    """Return fixed responses and record model requests."""

    def __init__(self, responses: list[str]):
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def complete(self, **request: Any) -> Any:
        self.requests.append(request)
        text = self.responses.pop(0)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text, tool_calls=None)
                )
            ]
        )


class MockModels:
    """Return queued Gemini text responses and record their inputs."""

    def __init__(self, responses: list[str]):
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, **request: Any) -> Any:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(text=response)


def add_event(store: SQLiteStore, frame_id: str, timestamp: str) -> None:
    store.add_frame(frame_id, timestamp, "main_gate", "A person is at the gate.")
    store.add_event(
        Event(
            timestamp=timestamp,
            frame_id=frame_id,
            object_type="person",
            attributes={"description": "Person standing by gate"},
            zone="main_gate",
            confidence=0.95,
            track_id=f"person-{frame_id}",
            source="video",
        )
    )


def test_short_video_summary_uses_stored_timeline(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "patrol.sqlite")
    add_event(store, "frame-1", "2026-06-20T00:01:00Z")
    chat = MockChat(["A person was observed at the main gate around midnight."])
    try:
        summary = VideoSummarizer(store, client=SimpleNamespace(chat=chat)).summarize()

        assert summary == "A person was observed at the main gate around midnight."
        assert len(chat.requests) == 1
        assert (
            "YOLO person candidate #1 detected at main gate, "
            "00:01:00 (detector score 0.95)."
            in chat.requests[0]["messages"][1]["content"]
        )
    finally:
        store.close()


def test_long_video_summary_uses_minute_summaries_then_overall(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "patrol.sqlite")
    for minute in range(6):
        add_event(store, f"frame-{minute}", f"2026-06-20T00:{minute:02d}:00Z")
    chat = MockChat(
        ["Minute summary."] * 6 + ["Overall patrol summary in one sentence."]
    )
    try:
        summary = VideoSummarizer(store, client=SimpleNamespace(chat=chat)).summarize()

        assert summary == "Overall patrol summary in one sentence."
        assert len(chat.requests) == 7
        final_prompt = chat.requests[-1]["messages"][1]["content"]
        assert final_prompt.count("Minute summary.") == 6
    finally:
        store.close()


def test_offline_summary_uses_only_stored_records(patrol_database: Path) -> None:
    store = SQLiteStore(patrol_database)
    try:
        summary = summarize_offline(store)

        assert "observations" in summary
        assert "tracked objects" in summary
        assert "rule-based alert" in summary
    finally:
        store.close()


def test_gemini_short_summary_uses_the_stored_event_timeline(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "patrol.sqlite")
    add_event(store, "frame-1", "2026-06-20T00:01:00Z")
    models = MockModels(["A person was observed at the main gate around midnight."])
    try:
        summary = GeminiVideoSummarizer(
            store, client=SimpleNamespace(models=models)
        ).summarize()

        assert summary == "A person was observed at the main gate around midnight."
        assert len(models.requests) == 1
        assert (
            "YOLO person candidate #1 detected at main gate, "
            "00:01:00 (detector score 0.95)."
            in models.requests[0]["contents"]
        )
        assert models.requests[0]["model"] == "gemini-3.5-flash-lite"
    finally:
        store.close()


def test_gemini_long_summary_uses_minute_summaries_then_one_overall_summary(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "patrol.sqlite")
    for minute in range(6):
        add_event(store, f"frame-{minute}", f"2026-06-20T00:{minute:02d}:00Z")
    models = MockModels(
        ["Minute summary."] * 6 + ["Overall patrol summary in one sentence."]
    )
    try:
        summary = GeminiVideoSummarizer(
            store, client=SimpleNamespace(models=models)
        ).summarize()

        assert summary == "Overall patrol summary in one sentence."
        assert len(models.requests) == 7
        assert models.requests[-1]["contents"].count("Minute summary.") == 6
    finally:
        store.close()


def test_gemini_rate_limit_shows_a_local_summary(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from google.genai.errors import APIError

    monkeypatch.setattr("src.gemini.time.sleep", lambda _: None)
    store = SQLiteStore(tmp_path / "patrol.sqlite")
    add_event(store, "frame-1", "2026-06-20T00:01:00Z")
    models = MockModels([APIError(429, {}), APIError(429, {}), APIError(429, {})])
    try:
        summary = GeminiVideoSummarizer(
            store, client=SimpleNamespace(models=models)
        ).summarize()

        assert "Gemini rate limit or free-tier quota" in summary
        assert "Local summary:" in summary
        assert "1 observations" in summary
        assert len(models.requests) == 3
    finally:
        store.close()
