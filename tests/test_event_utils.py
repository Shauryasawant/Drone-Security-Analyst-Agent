"""Tests for readable video event logs."""

from src.event_utils import format_event_log
from src.schema import Event


def test_track_visit_log_avoids_guessed_color_and_shows_detector_score() -> None:
    event = Event(
        timestamp="2026-06-20T16:31:10Z",
        frame_id="frame-1",
        object_type="car",
        attributes={
            "color": "red",
            "first_seen": "2026-06-20T16:31:02Z",
            "last_seen": "2026-06-20T16:31:10Z",
        },
        zone="parking_row_a",
        confidence=0.9,
        track_id="car-12",
        source="video",
        event_type="first_seen",
    )

    assert format_event_log(event) == (
        "YOLO car candidate #12 at parking row A, "
        "16:31:02-16:31:10 (detector score 0.90)."
    )
