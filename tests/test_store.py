"""Tests for SQLite storage, filtering, and full-text search."""

from pathlib import Path

from src.schema import Alert, Event, Telemetry
from src.store import SQLiteStore


def create_store(tmp_path: Path) -> SQLiteStore:
    """Build a store with representative observations from the scenario."""
    store = SQLiteStore(tmp_path / "test.sqlite")
    frames = [
        ("frame-001", "2026-06-18T12:00:00Z", "main_gate", "Blue Ford F150 enters."),
        ("frame-002", "2026-06-19T23:58:00Z", "main_gate", "Person by main gate."),
        ("frame-004", "2026-06-20T00:03:00Z", "restricted_zone", "Person in restricted zone."),
        ("frame-005", "2026-06-20T12:05:00Z", "main_gate", "Blue Ford F150 enters again."),
    ]
    for frame_id, timestamp, zone, caption in frames:
        store.add_frame(frame_id, timestamp, zone, caption)

    events = [
        Event(
            "2026-06-18T12:00:00Z",
            "frame-001",
            "truck",
            {"color": "blue", "make_model": "Ford F150"},
            "main_gate",
            0.99,
            "truck-blue-f150-01",
            "video",
        ),
        Event(
            "2026-06-19T23:58:00Z",
            "frame-002",
            "person",
            {"description": "Person by main gate"},
            "main_gate",
            0.96,
            "person-gate-01",
            "video",
        ),
        Event(
            "2026-06-20T00:03:00Z",
            "frame-004",
            "person",
            {"description": "Person in restricted equipment zone"},
            "restricted_zone",
            0.94,
            "person-restricted-01",
            "video",
        ),
        Event(
            "2026-06-20T12:05:00Z",
            "frame-005",
            "truck",
            {"color": "blue", "make_model": "Ford F150"},
            "main_gate",
            0.99,
            "truck-blue-f150-01",
            "video",
        ),
    ]
    for event in events:
        store.add_event(event)

    store.add_telemetry(
        "frame-001",
        Telemetry("2026-06-18T12:00:00Z", "main_gate", 37.4219, -122.084, 18, 82),
    )
    return store


def test_query_frames_by_time_range(tmp_path: Path) -> None:
    store = create_store(tmp_path)
    try:
        frames = store.query_frames(
            start_time="2026-06-19T23:00:00Z",
            end_time="2026-06-20T01:00:00Z",
        )
        assert [frame["frame_id"] for frame in frames] == ["frame-002", "frame-004"]
    finally:
        store.close()


def test_query_frames_by_object_and_zone(tmp_path: Path) -> None:
    store = create_store(tmp_path)
    try:
        trucks = store.query_frames(object_type="truck")
        restricted = store.query_frames(zone="restricted_zone")
        assert [frame["frame_id"] for frame in trucks] == ["frame-001", "frame-005"]
        assert [frame["frame_id"] for frame in restricted] == ["frame-004"]
    finally:
        store.close()


def test_query_all_truck_events(tmp_path: Path) -> None:
    store = create_store(tmp_path)
    try:
        events = store.query_events_by_object("truck")
        assert [event["frame_id"] for event in events] == ["frame-001", "frame-005"]
        assert all(event["attributes"]["make_model"] == "Ford F150" for event in events)
    finally:
        store.close()


def test_full_text_search_matches_captions_and_attributes(tmp_path: Path) -> None:
    store = create_store(tmp_path)
    try:
        caption_matches = store.search_frames("restricted")
        attribute_matches = store.search_frames("Ford")
        assert [frame["frame_id"] for frame in caption_matches] == ["frame-004"]
        assert [frame["frame_id"] for frame in attribute_matches] == [
            "frame-001",
            "frame-005",
        ]
    finally:
        store.close()


def test_timestamps_are_normalized_before_storage(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite")
    try:
        store.add_frame("frame-utc", "2026-06-18T05:30:00+05:30", "garage")
        frames = store.query_frames(start_time="2026-06-18T00:00:00Z")
        assert frames[0]["timestamp"] == "2026-06-18T00:00:00.000000Z"
    finally:
        store.close()


def test_alerts_are_saved_with_their_triggering_frames(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite")
    try:
        store.add_alert(
            Alert(
                timestamp="2026-06-20T00:01:00Z",
                severity="medium",
                zone="main_gate",
                reason="Person loitering at main_gate for 3 minutes.",
                frame_ids=("frame-002", "frame-003"),
                rule="loitering",
                track_id="person-01",
            )
        )

        alerts = store.query_alerts()
        assert len(alerts) == 1
        assert alerts[0]["severity"] == "medium"
        assert alerts[0]["frame_ids"] == ["frame-002", "frame-003"]
        assert alerts[0]["rule"] == "loitering"
        assert alerts[0]["track_id"] == "person-01"
    finally:
        store.close()


def test_existing_alert_table_is_migrated_with_tracking_metadata(
    tmp_path: Path,
) -> None:
    import sqlite3

    database_path = tmp_path / "old.sqlite"
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE alerts (
            id INTEGER PRIMARY KEY,
            timestamp TEXT NOT NULL,
            severity TEXT NOT NULL,
            zone TEXT NOT NULL,
            reason TEXT NOT NULL,
            frame_ids TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY,
            frame_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            object_type TEXT NOT NULL,
            track_id TEXT NOT NULL,
            attributes TEXT NOT NULL,
            confidence REAL NOT NULL,
            source TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        INSERT INTO alerts (timestamp, severity, zone, reason, frame_ids)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("2026-06-20T00:01:00Z", "medium", "main_gate", "Loitering", '["f-1"]'),
    )
    connection.commit()
    connection.close()

    store = SQLiteStore(database_path)
    try:
        alert = store.query_alerts()[0]
        assert alert["rule"] == "unknown"
        assert alert["track_id"] == "unknown"
        event_columns = {
            row["name"] for row in store.connection.execute("PRAGMA table_info(events)")
        }
        assert "zone" in event_columns
        assert "event_type" in event_columns
    finally:
        store.close()


def test_event_lifecycle_type_is_persisted(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "lifecycle.sqlite")
    try:
        store.add_frame("frame-1", "2026-06-20T16:31:02Z", "parking_row_a")
        store.add_event(
            Event(
                timestamp="2026-06-20T16:31:02Z",
                frame_id="frame-1",
                object_type="car",
                attributes={"color": "red"},
                zone="parking_row_a",
                confidence=0.9,
                track_id="car-12",
                source="video",
                event_type="first_seen",
            )
        )

        event = store.query_events()[0]
        assert event["event_type"] == "first_seen"
        assert event["zone"] == "parking_row_a"
    finally:
        store.close()


def test_detection_zone_is_persisted_and_used_for_frame_filtering(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "zones.sqlite")
    try:
        store.add_frame(
            "frame-1",
            "2026-06-20T16:31:02Z",
            "perimeter",
        )
        store.add_event(
            Event(
                timestamp="2026-06-20T16:31:02Z",
                frame_id="frame-1",
                object_type="car",
                attributes={"color": "red"},
                zone="parking_row_a",
                confidence=0.9,
                track_id="car-12",
                source="video",
            )
        )

        assert store.query_events(zone="parking_row_a")[0]["track_id"] == "car-12"
        assert store.query_frames(zone="parking_row_a")[0]["frame_id"] == "frame-1"
    finally:
        store.close()
