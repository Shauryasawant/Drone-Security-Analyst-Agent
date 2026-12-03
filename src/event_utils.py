"""Formatting and per-track context helpers shared by the video agent."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

from src.schema import Event, ObjectSummary


def _parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and return it in UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _display_name(event: Event) -> str:
    """Label detector output as a candidate, without guessing its color or model."""
    make_model = event.attributes.get("make_model")
    if make_model:
        color = event.attributes.get("color")
        color_prefix = f"{color.title()} " if color else ""
        return f"{color_prefix}{make_model}"

    track_number = event.track_id.rsplit("-", 1)[-1]
    if not track_number.isdigit():
        track_number = event.track_id
    return f"YOLO {event.object_type} candidate #{track_number}"


def _detector_score(event: Event) -> str:
    """Show the model score so detector output is not mistaken for certainty."""
    return f" (detector score {event.confidence:.2f})"


def format_event_log(event: Event) -> str:
    """Create a concise human-readable observation line."""
    zone = event.zone.replace("_", " ")
    if zone.startswith("parking row "):
        zone = f"parking row {zone.rsplit(' ', 1)[-1].upper()}"
    if event.event_type in ("first_seen", "zone_change"):
        first_seen = _parse_timestamp(event.attributes["first_seen"]).strftime(
            "%H:%M:%S"
        )
        last_seen = _parse_timestamp(event.attributes["last_seen"]).strftime(
            "%H:%M:%S"
        )
        return (
            f"{_display_name(event)} at {zone}, {first_seen}-{last_seen}"
            f"{_detector_score(event)}."
        )

    time_seen = _parse_timestamp(event.timestamp).strftime("%H:%M:%S")
    if event.event_type == "became_stationary":
        return (
            f"{_display_name(event)} showed little measured movement at {zone}, "
            f"{time_seen}{_detector_score(event)}."
        )
    if event.event_type == "last_seen":
        return (
            f"{_display_name(event)} last detected at {zone}, {time_seen}"
            f"{_detector_score(event)}."
        )
    return (
        f"{_display_name(event)} detected at {zone}, {time_seen}"
        f"{_detector_score(event)}."
    )


def summarize_objects(
    events: Iterable[Event], entry_gap_minutes: int = 5
) -> dict[str, ObjectSummary]:
    """Summarize each track and count distinct visits, not repeated frames."""
    grouped: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        grouped[event.track_id].append(event)

    summaries: dict[str, ObjectSummary] = {}
    maximum_gap = timedelta(minutes=entry_gap_minutes)
    for track_id, observations in grouped.items():
        observations.sort(key=lambda event: _parse_timestamp(event.timestamp))
        first_seen = observations[0]
        previous = observations[0]
        count_entries = 1
        zones: list[str] = []

        for event in observations:
            if event.zone not in zones:
                zones.append(event.zone)
        for event in observations[1:]:
            gap = _parse_timestamp(event.timestamp) - _parse_timestamp(
                previous.timestamp
            )
            if event.zone != previous.zone or gap > maximum_gap:
                count_entries += 1
            previous = event

        summaries[track_id] = ObjectSummary(
            track_id=track_id,
            object_type=first_seen.object_type,
            display_name=_display_name(first_seen),
            first_seen=first_seen.timestamp,
            last_seen=observations[-1].timestamp,
            count_entries=count_entries,
            zones_visited=tuple(zones),
        )
    return summaries
