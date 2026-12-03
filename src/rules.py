"""Deterministic alert rules for loitering, access, repeat vehicles, and safety."""

import json
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.schema import Alert, Event, Telemetry


DEFAULT_RULES_PATH = Path(__file__).parent.parent / "data" / "rules.json"


def _parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and return it in UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _is_night(timestamp: datetime, start: str, end: str) -> bool:
    """Check a time against a night interval that may cross midnight."""
    current_time = timestamp.time()
    night_start = time.fromisoformat(start)
    night_end = time.fromisoformat(end)
    if night_start <= night_end:
        return night_start <= current_time < night_end
    return current_time >= night_start or current_time < night_end


class AlertRules:
    """Evaluate configured rules without making any network or LLM calls."""

    def __init__(self, config_path: str | Path = DEFAULT_RULES_PATH):
        with Path(config_path).open(encoding="utf-8") as rules_file:
            self.config: dict[str, Any] = json.load(rules_file)

    def evaluate(
        self,
        events: Iterable[Event],
        telemetry_by_frame: Mapping[str, Telemetry],
        frame_observations: Iterable[Event] | None = None,
    ) -> list[Alert]:
        """Return cooldown-deduplicated alerts for observations and telemetry."""
        event_list = list(events)
        alerts = self._find_loitering(event_list)
        alerts.extend(self._find_restricted_zone_entries(event_list))
        alerts.extend(self._find_repeat_vehicles(event_list))
        alerts.extend(self._find_vehicle_activity(event_list))
        observations = (
            list(frame_observations) if frame_observations is not None else event_list
        )
        alerts.extend(self._find_person_near_vehicle(observations))
        alerts.extend(self._find_safety_alerts(telemetry_by_frame))
        return self._apply_cooldown(alerts)

    def _apply_cooldown(self, alerts: list[Alert]) -> list[Alert]:
        """Keep only one alert per track and rule during its configured cooldown."""
        cooldown_minutes = self.config["cooldown_minutes"]
        if cooldown_minutes < 0:
            raise ValueError("Alert cooldown must not be negative.")
        cooldown = timedelta(minutes=cooldown_minutes)
        last_emitted: dict[tuple[str, str], datetime] = {}
        filtered: list[Alert] = []
        for alert in sorted(
            alerts,
            key=lambda item: (_parse_timestamp(item.timestamp), item.rule, item.track_id),
        ):
            key = (alert.track_id, alert.rule)
            current_time = _parse_timestamp(alert.timestamp)
            previous_time = last_emitted.get(key)
            if previous_time is not None and current_time - previous_time < cooldown:
                continue
            filtered.append(alert)
            last_emitted[key] = current_time
        return filtered

    def _find_loitering(self, events: list[Event]) -> list[Alert]:
        rule = self.config["loitering"]
        tracks: dict[tuple[str, str], list[Event]] = defaultdict(list)
        for event in events:
            if event.object_type == "person":
                tracks[(event.track_id, event.zone)].append(event)

        alerts: list[Alert] = []
        maximum_gap = timedelta(minutes=rule["maximum_observation_gap_minutes"])
        minimum_duration = timedelta(minutes=rule["minimum_duration_minutes"])
        for (_, zone), observations in tracks.items():
            observations.sort(key=lambda event: _parse_timestamp(event.timestamp))
            for segment in self._split_observations(observations, maximum_gap):
                first_seen = _parse_timestamp(segment[0].timestamp)
                last_seen = _parse_timestamp(segment[-1].timestamp)
                if last_seen - first_seen <= minimum_duration:
                    continue
                if rule["night_only"] and not any(
                    _is_night(
                        _parse_timestamp(event.timestamp),
                        rule["night_start"],
                        rule["night_end"],
                    )
                    for event in segment
                ):
                    continue

                minutes = int((last_seen - first_seen).total_seconds() // 60)
                alerts.append(
                    Alert(
                        timestamp=segment[-1].timestamp,
                        severity=rule["severity"],
                        zone=zone,
                        reason=f"Person loitering at {zone} for {minutes} minutes.",
                        frame_ids=tuple(event.frame_id for event in segment),
                        rule="loitering",
                        track_id=segment[0].track_id,
                    )
                )
        return alerts

    @staticmethod
    def _split_observations(
        observations: list[Event], maximum_gap: timedelta
    ) -> list[list[Event]]:
        """Separate track observations into visits when there is a long gap."""
        segments: list[list[Event]] = []
        for event in observations:
            if not segments:
                segments.append([event])
                continue
            previous = _parse_timestamp(segments[-1][-1].timestamp)
            current = _parse_timestamp(event.timestamp)
            if current - previous > maximum_gap:
                segments.append([event])
            else:
                segments[-1].append(event)
        return segments

    def _find_restricted_zone_entries(self, events: list[Event]) -> list[Alert]:
        rule = self.config["restricted_zone"]
        restricted_zones = set(rule["zones"])
        allowed_types = set(rule["object_types"])
        return [
            Alert(
                timestamp=event.timestamp,
                severity=rule["severity"],
                zone=event.zone,
                reason=f"{event.object_type.title()} entered restricted zone {event.zone}.",
                frame_ids=(event.frame_id,),
                rule="restricted_zone",
                track_id=event.track_id,
            )
            for event in events
            if event.zone in restricted_zones and event.object_type in allowed_types
        ]

    def _find_repeat_vehicles(self, events: list[Event]) -> list[Alert]:
        rule = self.config["repeat_vehicle"]
        vehicle_types = set(rule["object_types"])
        sightings: dict[tuple[str, str], list[Event]] = defaultdict(list)

        for event in events:
            if event.object_type not in vehicle_types:
                continue
            if event.source == "video" and event.event_type != "first_seen":
                continue
            attributes = event.attributes
            plate = str(attributes.get("license_plate", "")).casefold().strip()
            identity = f"plate:{plate}" if plate else f"track:{event.track_id}"
            day = _parse_timestamp(event.timestamp).date().isoformat()
            sightings[(day, identity)].append(event)

        alerts: list[Alert] = []
        minimum_sightings = rule["minimum_sightings_per_day"]
        for observations in sightings.values():
            frame_ids = tuple(dict.fromkeys(event.frame_id for event in observations))
            if len(frame_ids) < minimum_sightings:
                continue
            latest = max(observations, key=lambda event: _parse_timestamp(event.timestamp))
            vehicle_name = latest.attributes.get("make_model") or latest.object_type
            alerts.append(
                Alert(
                    timestamp=latest.timestamp,
                    severity=rule["severity"],
                    zone=latest.zone,
                    reason=(
                        f"Repeat vehicle {vehicle_name}: {len(frame_ids)} sightings "
                        f"on {_parse_timestamp(latest.timestamp).date().isoformat()}."
                    ),
                    frame_ids=frame_ids,
                    rule="repeat_vehicle",
                    track_id=latest.track_id,
                )
            )
        return alerts

    def _find_vehicle_activity(self, events: list[Event]) -> list[Alert]:
        """Flag a configurable burst of distinct vehicle tracks in one zone."""
        rule = self.config["vehicle_activity"]
        vehicle_types = set(rule["object_types"])
        tracks_by_zone: dict[str, list[Event]] = defaultdict(list)

        for event in events:
            if (
                event.object_type in vehicle_types
                and event.source == "video"
                and event.event_type == "first_seen"
            ):
                tracks_by_zone[event.zone].append(event)

        minimum_tracks = rule["minimum_tracks_per_zone"]
        window = timedelta(minutes=rule["window_minutes"])
        alerts: list[Alert] = []
        for zone, observations in tracks_by_zone.items():
            observations.sort(key=lambda event: _parse_timestamp(event.timestamp))
            start_index = 0
            for end_index, latest in enumerate(observations):
                latest_time = _parse_timestamp(latest.timestamp)
                while (
                    latest_time - _parse_timestamp(
                        observations[start_index].timestamp
                    )
                    > window
                ):
                    start_index += 1

                window_events = observations[start_index : end_index + 1]
                track_ids = {event.track_id for event in window_events}
                if len(track_ids) < minimum_tracks:
                    continue

                alerts.append(
                    Alert(
                        timestamp=latest.timestamp,
                        severity=rule["severity"],
                        zone=zone,
                        reason=(
                            "Vehicle activity threshold reached: "
                            f"{len(track_ids)} distinct tracks within "
                            f"{rule['window_minutes']} minutes."
                        ),
                        frame_ids=tuple(
                            dict.fromkeys(event.frame_id for event in window_events)
                        ),
                        rule="vehicle_activity",
                        track_id=f"vehicle-activity:{zone}",
                    )
                )
                break
        return alerts

    def _find_person_near_vehicle(self, observations: list[Event]) -> list[Alert]:
        """Flag a sustained, same-frame person and vehicle detection for review."""
        rule = self.config["person_near_vehicle_demo"]
        vehicle_types = set(rule["vehicle_types"])
        observations_by_frame: dict[str, list[Event]] = defaultdict(list)
        for event in observations:
            observations_by_frame[event.frame_id].append(event)

        matched_person_frames: dict[tuple[str, str], dict[str, Event]] = defaultdict(dict)
        maximum_distance = rule["maximum_bbox_distance_pixels"]
        for frame_events in observations_by_frame.values():
            people = [event for event in frame_events if event.object_type == "person"]
            vehicles = [
                event for event in frame_events if event.object_type in vehicle_types
            ]
            for person in people:
                person_box = person.attributes.get("bounding_box")
                if not _is_bounding_box(person_box):
                    continue
                for vehicle in vehicles:
                    vehicle_box = vehicle.attributes.get("bounding_box")
                    if not _is_bounding_box(vehicle_box):
                        continue
                    if _bounding_box_distance(person_box, vehicle_box) <= maximum_distance:
                        matched_person_frames[(person.track_id, person.zone)][
                            person.frame_id
                        ] = person
                        break

        minimum_observations = rule["minimum_observations"]
        minimum_duration = rule["minimum_duration_seconds"]
        maximum_gap = timedelta(seconds=rule["maximum_observation_gap_seconds"])
        alerts: list[Alert] = []
        for (track_id, zone), frame_events in matched_person_frames.items():
            matches = sorted(
                frame_events.values(),
                key=lambda event: _parse_timestamp(event.timestamp),
            )
            for segment in self._split_observations(matches, maximum_gap):
                duration_seconds = (
                    _parse_timestamp(segment[-1].timestamp)
                    - _parse_timestamp(segment[0].timestamp)
                ).total_seconds()
                if (
                    len(segment) < minimum_observations
                    or duration_seconds < minimum_duration
                ):
                    continue

                alerts.append(
                    Alert(
                        timestamp=segment[-1].timestamp,
                        severity=rule["severity"],
                        zone=zone,
                        reason=(
                            "Person tracked near a vehicle across about "
                            f"{duration_seconds:g} seconds. Review the linked frames; "
                            "brief proximity alone does not establish loitering."
                        ),
                        frame_ids=tuple(event.frame_id for event in segment),
                        rule="person_near_vehicle",
                        track_id=track_id,
                    )
                )
        return alerts

    def _find_safety_alerts(
        self, telemetry_by_frame: Mapping[str, Telemetry]
    ) -> list[Alert]:
        rule = self.config["safety"]
        ordered = sorted(
            telemetry_by_frame.items(),
            key=lambda item: _parse_timestamp(item[1].timestamp),
        )
        alerts: list[Alert] = []

        for frame_id, telemetry in ordered:
            if telemetry.battery_percent < rule["low_battery_percent"]:
                alerts.append(
                    Alert(
                        timestamp=telemetry.timestamp,
                        severity=rule["severity"],
                        zone=telemetry.zone,
                        reason=f"Low drone battery: {telemetry.battery_percent:g}%.",
                        frame_ids=(frame_id,),
                        rule="low_battery",
                        track_id="drone",
                    )
                )
            if not (
                rule["minimum_altitude_m"]
                <= telemetry.altitude_m
                <= rule["maximum_altitude_m"]
            ):
                alerts.append(
                    Alert(
                        timestamp=telemetry.timestamp,
                        severity=rule["severity"],
                        zone=telemetry.zone,
                        reason=f"Drone altitude out of range: {telemetry.altitude_m:g} m.",
                        frame_ids=(frame_id,),
                        rule="altitude_out_of_range",
                        track_id="drone",
                    )
                )

        maximum_gap = timedelta(minutes=rule["maximum_telemetry_gap_minutes"])
        for previous, current in zip(ordered, ordered[1:]):
            previous_frame, previous_data = previous
            current_frame, current_data = current
            gap = _parse_timestamp(current_data.timestamp) - _parse_timestamp(
                previous_data.timestamp
            )
            if gap > maximum_gap:
                alerts.append(
                    Alert(
                        timestamp=current_data.timestamp,
                        severity=rule["severity"],
                        zone=current_data.zone,
                        reason=f"Telemetry gap of {int(gap.total_seconds() // 60)} minutes.",
                        frame_ids=(previous_frame, current_frame),
                        rule="telemetry_gap",
                        track_id="drone",
                    )
                )
        return alerts


def _is_bounding_box(value: Any) -> bool:
    """Check that the event has four numeric bounding-box coordinates."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(coordinate, (int, float)) for coordinate in value)
    )


def _bounding_box_distance(
    first: list[float] | tuple[float, ...],
    second: list[float] | tuple[float, ...],
) -> float:
    """Return the shortest pixel distance between two axis-aligned boxes."""
    horizontal_gap = max(first[0] - second[2], second[0] - first[2], 0)
    vertical_gap = max(first[1] - second[3], second[1] - first[3], 0)
    return (horizontal_gap**2 + vertical_gap**2) ** 0.5
