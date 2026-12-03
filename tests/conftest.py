"""Reusable video-patrol records for offline tests."""

from pathlib import Path

import pytest

from src.schema import Alert, Event
from src.store import SQLiteStore


@pytest.fixture
def patrol_database(tmp_path: Path) -> Path:
    """Create a small indexed patrol without shipping a scripted scenario."""
    database_path = tmp_path / "patrol.sqlite"
    store = SQLiteStore(database_path)
    records = [
        (
            "frame-001",
            "2026-06-19T23:00:00Z",
            "main_gate",
            "Blue Ford F150 at main gate.",
            "truck",
            {"color": "blue", "make_model": "Ford F150"},
            "truck-blue-f150-01",
        ),
        (
            "frame-002",
            "2026-06-19T23:58:00Z",
            "main_gate",
            "Person near main gate.",
            "person",
            {"description": "Person near main gate"},
            "person-gate-01",
        ),
        (
            "frame-003",
            "2026-06-19T23:59:00Z",
            "main_gate",
            "Person still near main gate.",
            "person",
            {"description": "Person still near main gate"},
            "person-gate-01",
        ),
        (
            "frame-004",
            "2026-06-20T00:01:00Z",
            "main_gate",
            "Person at main gate after midnight.",
            "person",
            {"description": "Person at main gate"},
            "person-gate-01",
        ),
        (
            "frame-005",
            "2026-06-20T00:03:00Z",
            "restricted_zone",
            "Person in restricted zone.",
            "person",
            {"description": "Person in restricted zone"},
            "person-restricted-01",
        ),
        (
            "frame-006",
            "2026-06-20T12:05:00Z",
            "garage",
            "Blue Ford F150 at garage.",
            "truck",
            {"color": "blue", "make_model": "Ford F150"},
            "truck-blue-f150-01",
        ),
    ]

    for frame_id, timestamp, zone, caption, object_type, attributes, track_id in records:
        store.add_frame(frame_id, timestamp, zone, caption)
        store.add_event(
            Event(
                timestamp=timestamp,
                frame_id=frame_id,
                object_type=object_type,
                attributes=attributes,
                zone=zone,
                confidence=0.95,
                track_id=track_id,
                source="video",
            )
        )

    store.add_alert(
        Alert(
            timestamp="2026-06-20T00:03:00Z",
            severity="high",
            zone="restricted_zone",
            reason="Person entered restricted zone.",
            frame_ids=("frame-005",),
            rule="restricted_zone",
            track_id="person-restricted-01",
        )
    )
    store.close()
    return database_path
