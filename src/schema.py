"""Shared data structures for observations and drone telemetry."""

from dataclasses import dataclass
from typing import Any, Literal


Source = Literal["video"]
EventKind = Literal[
    "observation",
    "first_seen",
    "zone_change",
    "became_stationary",
    "last_seen",
]


@dataclass(frozen=True)
class Event:
    """One detected object observation; timestamps use ISO-8601 with a timezone."""

    timestamp: str
    frame_id: str
    object_type: str
    attributes: dict[str, Any]
    zone: str
    confidence: float
    track_id: str
    source: Source
    event_type: EventKind = "observation"


@dataclass(frozen=True)
class Telemetry:
    """Drone measurements associated with a frame."""

    timestamp: str
    zone: str
    latitude: float | None
    longitude: float | None
    altitude_m: float
    battery_percent: float


@dataclass(frozen=True)
class Frame:
    """A stored frame's timestamp, fused zone, and searchable caption."""

    frame_id: str
    timestamp: str
    zone: str
    caption: str
    thumbnail_path: str | None = None


@dataclass(frozen=True)
class Alert:
    """A deterministic rule-engine finding tied to one or more frames."""

    timestamp: str
    severity: str
    zone: str
    reason: str
    frame_ids: tuple[str, ...]
    rule: str = "unknown"
    track_id: str = "unknown"


@dataclass(frozen=True)
class ObjectSummary:
    """Visit-level context accumulated for one tracked object."""

    track_id: str
    object_type: str
    display_name: str
    first_seen: str
    last_seen: str
    count_entries: int
    zones_visited: tuple[str, ...]
