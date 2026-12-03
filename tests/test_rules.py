"""Tests for deterministic security alert rules."""

import json
from pathlib import Path

from src.rules import AlertRules, DEFAULT_RULES_PATH
from src.schema import Event, EventKind, Telemetry


def person_event(
    timestamp: str,
    frame_id: str,
    zone: str = "main_gate",
    track_id: str = "person-01",
) -> Event:
    return Event(
        timestamp=timestamp,
        frame_id=frame_id,
        object_type="person",
        attributes={"description": "Person observed"},
        zone=zone,
        confidence=0.95,
        track_id=track_id,
        source="video",
    )


def truck_event(
    timestamp: str,
    frame_id: str,
    track_id: str = "truck-01",
    event_type: EventKind = "first_seen",
    zone: str = "main_gate",
) -> Event:
    return Event(
        timestamp=timestamp,
        frame_id=frame_id,
        object_type="truck",
        attributes={"color": "blue", "make_model": "Ford F150"},
        zone=zone,
        confidence=0.99,
        track_id=track_id,
        source="video",
        event_type=event_type,
    )


def test_midnight_loitering_alert_fires_but_noon_does_not() -> None:
    rules = AlertRules()
    midnight_alerts = rules.evaluate(
        [
            person_event("2026-06-19T23:58:00Z", "frame-1"),
            person_event("2026-06-20T00:01:00Z", "frame-2"),
        ],
        {},
    )
    noon_alerts = rules.evaluate(
        [
            person_event("2026-06-20T12:00:00Z", "frame-3"),
            person_event("2026-06-20T12:03:00Z", "frame-4"),
        ],
        {},
    )

    assert any("loitering" in alert.reason for alert in midnight_alerts)
    loitering_alert = next(
        alert for alert in midnight_alerts if "loitering" in alert.reason
    )
    assert loitering_alert.severity == "medium"
    assert not any("loitering" in alert.reason for alert in noon_alerts)


def test_restricted_zone_entry_alert_fires() -> None:
    alerts = AlertRules().evaluate(
        [person_event("2026-06-20T00:03:00Z", "frame-1", "restricted_zone")],
        {},
    )

    restricted_alerts = [alert for alert in alerts if "restricted zone" in alert.reason]
    assert len(restricted_alerts) == 1
    assert restricted_alerts[0].severity == "high"
    assert restricted_alerts[0].frame_ids == ("frame-1",)
    assert restricted_alerts[0].rule == "restricted_zone"
    assert restricted_alerts[0].track_id == "person-01"


def test_alert_cooldown_deduplicates_by_track_and_rule() -> None:
    alerts = AlertRules().evaluate(
        [
            person_event("2026-06-20T00:00:00Z", "frame-1", "restricted_zone"),
            person_event("2026-06-20T00:02:00Z", "frame-2", "restricted_zone"),
            person_event("2026-06-20T00:02:00Z", "frame-3", "restricted_zone", "person-02"),
            person_event("2026-06-20T00:11:00Z", "frame-4", "restricted_zone"),
        ],
        {},
    )

    restricted_alerts = [alert for alert in alerts if alert.rule == "restricted_zone"]
    assert [(alert.track_id, alert.frame_ids) for alert in restricted_alerts] == [
        ("person-01", ("frame-1",)),
        ("person-02", ("frame-3",)),
        ("person-01", ("frame-4",)),
    ]


def test_repeat_vehicle_alert_counts_two_sightings_in_one_day() -> None:
    alerts = AlertRules().evaluate(
        [
            truck_event("2026-06-20T08:00:00Z", "frame-1"),
            truck_event("2026-06-20T12:05:00Z", "frame-2"),
        ],
        {},
    )

    repeat_alerts = [alert for alert in alerts if "Repeat vehicle" in alert.reason]
    assert len(repeat_alerts) == 1
    assert "2 sightings" in repeat_alerts[0].reason
    assert repeat_alerts[0].frame_ids == ("frame-1", "frame-2")
    assert repeat_alerts[0].severity == "medium"


def test_repeat_vehicle_ignores_zone_changes_and_distinct_tracks() -> None:
    alerts = AlertRules().evaluate(
        [
            truck_event("2026-06-20T08:00:00Z", "frame-1"),
            truck_event(
                "2026-06-20T08:02:00Z",
                "frame-2",
                event_type="zone_change",
            ),
            truck_event(
                "2026-06-20T12:05:00Z",
                "frame-3",
                track_id="truck-02",
            ),
        ],
        {},
    )

    assert not any(alert.rule == "repeat_vehicle" for alert in alerts)


def test_vehicle_activity_alert_uses_configured_tracks_per_zone_threshold() -> None:
    events = [
        truck_event(
            f"2026-06-20T08:00:{second:02d}Z",
            f"frame-{second}",
            track_id=f"truck-{second}",
            zone="parking_row_a",
        )
        for second in range(40)
    ]

    below_threshold = AlertRules().evaluate(events[:39], {})
    at_threshold = AlertRules().evaluate(events, {})

    assert not any(alert.rule == "vehicle_activity" for alert in below_threshold)
    activity_alerts = [
        alert for alert in at_threshold if alert.rule == "vehicle_activity"
    ]
    assert len(activity_alerts) == 1
    assert activity_alerts[0].severity == "low"
    assert activity_alerts[0].zone == "parking_row_a"
    assert "40 distinct tracks" in activity_alerts[0].reason
    assert activity_alerts[0].frame_ids == tuple(f"frame-{i}" for i in range(40))


def test_person_near_vehicle_alert_links_frames_without_claiming_loitering() -> None:
    observations = []
    for frame_index in range(3):
        timestamp = f"2026-06-20T12:00:0{frame_index}Z"
        frame_id = f"frame-{frame_index}"
        observations.extend(
            [
                Event(
                    timestamp=timestamp,
                    frame_id=frame_id,
                    object_type="person",
                    attributes={"bounding_box": [10, 10, 25, 45]},
                    zone="property_view",
                    confidence=0.9,
                    track_id="person-7",
                    source="video",
                ),
                Event(
                    timestamp=timestamp,
                    frame_id=frame_id,
                    object_type="car",
                    attributes={"bounding_box": [25, 10, 90, 60]},
                    zone="property_view",
                    confidence=0.9,
                    track_id="car-4",
                    source="video",
                ),
            ]
        )

    alerts = AlertRules().evaluate([], {}, frame_observations=observations)

    proximity_alerts = [
        alert for alert in alerts if alert.rule == "person_near_vehicle"
    ]
    assert len(proximity_alerts) == 1
    assert proximity_alerts[0].severity == "low"
    assert proximity_alerts[0].track_id == "person-7"
    assert proximity_alerts[0].frame_ids == ("frame-0", "frame-1", "frame-2")
    assert "does not establish loitering" in proximity_alerts[0].reason


def test_person_near_vehicle_alert_requires_nearby_vehicle_and_persistent_samples() -> None:
    observations = []
    for frame_index in range(3):
        timestamp = f"2026-06-20T12:00:0{frame_index}Z"
        frame_id = f"frame-{frame_index}"
        vehicle_box = (
            [25, 10, 90, 60]
            if frame_index < 2
            else [250, 250, 300, 300]
        )
        observations.extend(
            [
                Event(
                    timestamp=timestamp,
                    frame_id=frame_id,
                    object_type="person",
                    attributes={"bounding_box": [10, 10, 25, 45]},
                    zone="property_view",
                    confidence=0.9,
                    track_id="person-7",
                    source="video",
                ),
                Event(
                    timestamp=timestamp,
                    frame_id=frame_id,
                    object_type="car",
                    attributes={"bounding_box": vehicle_box},
                    zone="property_view",
                    confidence=0.9,
                    track_id="car-4",
                    source="video",
                ),
            ]
        )

    alerts = AlertRules().evaluate([], {}, frame_observations=observations)
    assert not any(alert.rule == "person_near_vehicle" for alert in alerts)


def test_alert_cooldown_can_be_changed_in_rules_config(tmp_path: Path) -> None:
    config = json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))
    config["cooldown_minutes"] = 2
    config_path = tmp_path / "rules.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    alerts = AlertRules(config_path).evaluate(
        [
            person_event("2026-06-20T00:00:00Z", "frame-1", "restricted_zone"),
            person_event("2026-06-20T00:03:00Z", "frame-2", "restricted_zone"),
        ],
        {},
    )

    assert len([alert for alert in alerts if alert.rule == "restricted_zone"]) == 2


def test_safety_alerts_cover_battery_altitude_and_telemetry_gap() -> None:
    telemetry = {
        "frame-1": Telemetry("2026-06-20T10:00:00Z", "garage", None, None, 18, 19),
        "frame-2": Telemetry("2026-06-20T11:30:00Z", "garage", None, None, 60, 80),
    }

    alerts = AlertRules().evaluate([], telemetry)
    reasons = [alert.reason for alert in alerts]

    assert any("Low drone battery" in reason for reason in reasons)
    assert any("altitude out of range" in reason for reason in reasons)
    assert any("Telemetry gap" in reason for reason in reasons)
