"""OpenCV sampling, YOLO tracking, telemetry fusion, and key-frame captions."""

import base64
import json
import math
import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
from google.genai import types
import imageio_ffmpeg

from src.agent import complete_with_retries, create_mistral_client
from src.config import GEMINI_MODEL, MISTRAL_VISION_MODEL
from src.gemini import (
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    create_gemini_client,
    generate_content_with_retries,
)
from src.rules import AlertRules
from src.schema import Alert, Event, EventKind, Frame, Telemetry
from src.store import SQLiteStore


DEFAULT_VIDEO_PATH = (
    Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
)
DEFAULT_VIDEO_DATABASE_PATH = (
    Path(__file__).parent.parent / "data" / "video" / "person_observations.sqlite3"
)
DEFAULT_THUMBNAIL_DIRECTORY = (
    Path(__file__).parent.parent / "data" / "video" / "person_frames"
)
DEFAULT_ZONE_CONFIG_PATH = Path(__file__).parent.parent / "data" / "video" / "zones.json"
DEFAULT_PATROL_START_TIME = datetime(2026, 6, 20, 16, 30, tzinfo=timezone.utc)
YOLO_MODEL = "yolov8n.pt"
YOLO_CLASS_IDS = [0, 2, 3, 5, 7]
YOLO_MIN_CONFIDENCE_BY_CLASS = {
    "person": 0.18,
    "car": 0.5,
    "motorcycle": 0.5,
    "bus": 0.55,
    "truck": 0.6,
}
STATIONARY_DISTANCE_PX = 20
STATIONARY_MIN_SAMPLES = 3
TRACK_REENTRY_GAP_MINUTES = 5
ANNOTATED_BOX_HOLD_SECONDS = 1.0
SCENE_CUT_MEAN_DIFFERENCE = 45.0
TRACK_REASSOCIATION_IOU_THRESHOLD = 0.3
SUPPORTED_OBJECT_TYPES = {
    "person": "person",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}


@dataclass(frozen=True)
class ZoneRectangle:
    """Named half-open rectangle in source-image pixel coordinates."""

    name: str
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x < self.x_max and self.y_min <= y < self.y_max


@dataclass(frozen=True)
class ZoneConfiguration:
    """Named zones and the reference image size used to define them."""

    image_width: int
    image_height: int
    rectangles: tuple[ZoneRectangle, ...]


def _load_zone_configuration(config_path: str | Path) -> ZoneConfiguration:
    """Load and validate named zone rectangles and their reference dimensions."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    width = config.get("image_width")
    height = config.get("image_height")
    zone_configs = config.get("zones")
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("Zone config must define integer image dimensions.")
    if width <= 0 or height <= 0 or not isinstance(zone_configs, list):
        raise ValueError("Zone config must define positive dimensions and a zones list.")

    rectangles: list[ZoneRectangle] = []
    names: set[str] = set()
    for zone_config in zone_configs:
        if not isinstance(zone_config, dict):
            raise ValueError("Each configured zone must be an object.")
        name = zone_config.get("name")
        coordinates = [
            zone_config.get("x_min"),
            zone_config.get("y_min"),
            zone_config.get("x_max"),
            zone_config.get("y_max"),
        ]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Each zone must have a unique, non-empty name.")
        if any(not isinstance(value, int) for value in coordinates):
            raise ValueError(f"Zone {name!r} coordinates must be integers.")

        x_min, y_min, x_max, y_max = coordinates
        if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
            raise ValueError(f"Zone {name!r} must fit inside the configured image.")
        rectangles.append(ZoneRectangle(name, x_min, y_min, x_max, y_max))
        names.add(name)
    return ZoneConfiguration(width, height, tuple(rectangles))


def _assign_detection_zone(
    detection: "Detection",
    zones: Sequence[ZoneRectangle],
    image_size: tuple[int, int] | None = None,
    reference_size: tuple[int, int] | None = None,
) -> str:
    """Assign a zone to a bbox center, scaling it to the zone reference image."""
    x_min, y_min, x_max, y_max = detection.bounding_box
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    if (image_size is None) != (reference_size is None):
        raise ValueError("Image and reference sizes must be provided together.")
    if image_size is not None and reference_size is not None:
        image_width, image_height = image_size
        reference_width, reference_height = reference_size
        if min(image_width, image_height, reference_width, reference_height) <= 0:
            raise ValueError("Image dimensions must be positive.")
        center_x *= reference_width / image_width
        center_y *= reference_height / image_height
    for zone in zones:
        if zone.contains(center_x, center_y):
            return zone.name
    return "unknown"


def _intersection_over_union(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Measure overlap between two detection boxes for brief ID recovery."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(
        0.0, first[3] - first[1]
    )
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _annotate_detections(image: Any, detections: Sequence["Detection"]) -> Any:
    """Draw readable boxes and labels without changing the source frame."""
    annotated = image.copy()
    image_height, image_width = annotated.shape[:2]
    line_thickness = max(2, round(min(image_width, image_height) / 500))
    for detection in detections:
        x_min, y_min, x_max, y_max = detection.bounding_box
        left = max(0, min(image_width - 1, round(x_min)))
        top = max(0, min(image_height - 1, round(y_min)))
        right = max(0, min(image_width - 1, round(x_max)))
        bottom = max(0, min(image_height - 1, round(y_max)))
        if left >= right or top >= bottom:
            continue

        box_color = (0, 0, 255) if detection.object_type == "person" else (0, 255, 0)
        cv2.rectangle(
            annotated,
            (left, top),
            (right, bottom),
            box_color,
            line_thickness,
        )
        track_number = detection.track_id.rsplit("-", 1)[-1]
        label = f"{detection.class_name} #{track_number}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, 1
        )
        label_height = text_height + baseline + 4
        label_top = max(0, top - label_height)
        label_bottom = min(image_height - 1, label_top + label_height)
        label_right = min(image_width - 1, left + text_width + 6)
        cv2.rectangle(
            annotated,
            (left, label_top),
            (label_right, label_bottom),
            box_color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (left + 3, label_bottom - baseline - 2),
            font,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _write_annotated_video(
    source_path: Path,
    output_path: Path,
    fps: float,
    detections_by_frame_index: Mapping[int, Sequence["Detection"]],
) -> None:
    """Render tracked detections and bridge short detector dropouts in playback."""
    if source_path.resolve() == output_path.resolve():
        raise ValueError("The annotated video path must differ from the source.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not reopen video file: {source_path}")

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise ValueError(f"Video has invalid frame dimensions: {source_path}")

    writer: Any | None = None
    try:
        with tempfile.TemporaryDirectory(
            dir=output_path.parent,
            prefix=f".{output_path.stem}-",
        ) as temporary_directory:
            temporary_path = Path(temporary_directory) / output_path.name
            writer = cv2.VideoWriter(
                str(temporary_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (frame_width, frame_height),
            )
            frame_index = 0
            hold_frames = round(fps * ANNOTATED_BOX_HOLD_SECONDS)
            active_tracks: dict[str, tuple[Detection, int]] = {}
            previous_gray: Any | None = None
            try:
                if not writer.isOpened():
                    raise OSError(
                        f"OpenCV could not create annotated video: {output_path}"
                    )
                while True:
                    read_success, image = capture.read()
                    if not read_success:
                        break
                    current_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    if previous_gray is not None and float(
                        cv2.absdiff(previous_gray, current_gray).mean()
                    ) > SCENE_CUT_MEAN_DIFFERENCE:
                        active_tracks.clear()
                    previous_gray = current_gray
                    if frame_index in detections_by_frame_index:
                        for detection in detections_by_frame_index[frame_index]:
                            active_tracks[detection.track_id] = (
                                detection,
                                frame_index,
                            )
                    active_tracks = {
                        track_id: tracked
                        for track_id, tracked in active_tracks.items()
                        if frame_index - tracked[1] <= hold_frames
                    }
                    writer.write(
                        _annotate_detections(
                            image,
                            [tracked[0] for tracked in active_tracks.values()],
                        )
                    )
                    frame_index += 1
            finally:
                writer.release()
                writer = None

            if frame_index == 0:
                raise ValueError(f"No video frames could be decoded from: {source_path}")
            _transcode_for_browser_playback(temporary_path, output_path)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def _transcode_for_browser_playback(source_path: Path, output_path: Path) -> None:
    """Encode OpenCV output as H.264 so Streamlit playback works in browsers."""
    encoded_path = output_path.with_suffix(".h264.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(source_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(encoded_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        encoded_path.unlink(missing_ok=True)
        raise OSError(
            "Could not encode browser-compatible annotated video: "
            f"{completed.stderr.strip()}"
        )
    os.replace(encoded_path, output_path)


def _event_center(event: Event) -> tuple[float, float]:
    """Return a tracked bounding box center from its stored attributes."""
    x_min, y_min, x_max, y_max = event.attributes["bounding_box"]
    return (x_min + x_max) / 2, (y_min + y_max) / 2


def _stationary_transitions(
    observations: Sequence[Event],
) -> list[Event]:
    """Find samples where a track has stayed within the stationary threshold."""
    transitions: list[Event] = []
    run_start = 0
    stationary = False
    stationary_anchor = _event_center(observations[0])

    for index in range(1, len(observations)):
        current_center = _event_center(observations[index])
        if stationary:
            if math.dist(stationary_anchor, current_center) > STATIONARY_DISTANCE_PX:
                stationary = False
                run_start = index
            continue

        run_center = _event_center(observations[run_start])
        if math.dist(run_center, current_center) > STATIONARY_DISTANCE_PX:
            run_start = index
            continue
        if index - run_start + 1 >= STATIONARY_MIN_SAMPLES:
            transitions.append(observations[index])
            stationary = True
            stationary_anchor = current_center
    return transitions


def _lifecycle_event(
    source: Event,
    event_type: EventKind,
    first_seen: str,
    last_seen: str,
) -> Event:
    """Copy one track sample into a lifecycle event with its zone time range."""
    attributes = dict(source.attributes)
    attributes["first_seen"] = first_seen
    attributes["last_seen"] = last_seen
    return Event(
        timestamp=source.timestamp,
        frame_id=source.frame_id,
        object_type=source.object_type,
        attributes=attributes,
        zone=source.zone,
        confidence=source.confidence,
        track_id=source.track_id,
        source=source.source,
        event_type=event_type,
    )


def _aggregate_track_events(observations: Sequence[Event]) -> list[Event]:
    """Emit track lifecycle events rather than one event per detection."""
    tracks: dict[str, list[Event]] = {}
    for observation in observations:
        tracks.setdefault(observation.track_id, []).append(observation)

    lifecycle_events: list[Event] = []
    for track_observations in tracks.values():
        track_observations.sort(key=lambda event: _parse_timestamp(event.timestamp))
        visits: list[list[Event]] = [[]]
        for observation in track_observations:
            previous = visits[-1][-1] if visits[-1] else None
            if previous is not None and (
                _parse_timestamp(observation.timestamp)
                - _parse_timestamp(previous.timestamp)
                > timedelta(minutes=TRACK_REENTRY_GAP_MINUTES)
            ):
                visits.append([])
            visits[-1].append(observation)

        for visit in visits:
            zone_segments: list[list[Event]] = []
            for observation in visit:
                if (
                    not zone_segments
                    or observation.zone != zone_segments[-1][-1].zone
                ):
                    zone_segments.append([observation])
                else:
                    zone_segments[-1].append(observation)

            for segment_index, segment in enumerate(zone_segments):
                first = segment[0]
                last = segment[-1]
                entry_type: EventKind = (
                    "first_seen" if segment_index == 0 else "zone_change"
                )
                lifecycle_events.append(
                    _lifecycle_event(
                        first, entry_type, first.timestamp, last.timestamp
                    )
                )
                for stationary_sample in _stationary_transitions(segment):
                    lifecycle_events.append(
                        _lifecycle_event(
                            stationary_sample,
                            "became_stationary",
                            first.timestamp,
                            last.timestamp,
                        )
                    )

            lifecycle_events.append(
                _lifecycle_event(
                    visit[-1],
                    "last_seen",
                    visit[0].timestamp,
                    visit[-1].timestamp,
                )
            )

    event_order = {
        "first_seen": 0,
        "zone_change": 1,
        "became_stationary": 2,
        "last_seen": 3,
        "observation": 4,
    }
    return sorted(
        lifecycle_events,
        key=lambda event: (
            _parse_timestamp(event.timestamp),
            event_order[event.event_type],
            event.track_id,
        ),
    )


def _describe_detections(detections: Sequence["Detection"]) -> str:
    """Create a short searchable caption using local detector results only."""
    if not detections:
        return "No supported people or vehicles were detected."

    plural_names = {
        "person": "people",
        "bus": "buses",
    }
    counts = Counter(detection.class_name for detection in detections)
    descriptions = []
    for name, count in sorted(counts.items()):
        plural = plural_names.get(name, f"{name}s")
        descriptions.append(f"{count} {name if count == 1 else plural}")
    return f"Detected {', '.join(descriptions)}."


@dataclass(frozen=True)
class Detection:
    """One supported YOLO detection with its tracker identity and box."""

    object_type: str
    class_name: str
    confidence: float
    track_id: str
    bounding_box: tuple[float, float, float, float]


@dataclass(frozen=True)
class VideoPipelineResult:
    """Processed video data, including all data required for storage."""

    frames: tuple[Frame, ...]
    events: tuple[Event, ...]
    telemetry_by_frame: dict[str, Telemetry]
    alerts: tuple[Alert, ...] = ()
    filtered_track_count: int = 0
    caption_error: str | None = None
    frame_observations: tuple[Event, ...] = ()
    annotated_video_path: str | None = None


class YOLOTracker:
    """Use Ultralytics YOLO tracking for people and common vehicle classes."""

    def __init__(
        self,
        model_path: str = YOLO_MODEL,
        model: Any | None = None,
        image_size: int = 640,
        confidence: float = 0.25,
        sample_interval_seconds: float = 0.5,
    ):
        if image_size <= 0:
            raise ValueError("image_size must be greater than zero.")
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be greater than zero and at most one.")
        if sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be greater than zero.")
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_path)
        self.model = model
        self.image_size = image_size
        self.confidence = confidence
        self._sample_interval_seconds = sample_interval_seconds
        self._sample_index = 0
        self._recent_tracks: dict[
            str, tuple[str, tuple[float, float, float, float], int]
        ] = {}

    def set_sample_interval(self, seconds: float) -> None:
        """Keep short-gap track recovery proportional to the detector cadence."""
        if seconds <= 0:
            raise ValueError("sample interval must be greater than zero.")
        self._sample_interval_seconds = seconds

    def detect_and_track(self, image: Any, frame_id: str) -> list[Detection]:
        """Run persistent ByteTrack tracking and convert boxes to simple records."""
        sample_index = self._sample_index
        self._sample_index += 1
        maximum_gap_samples = max(1, math.ceil(1.0 / self._sample_interval_seconds))
        self._recent_tracks = {
            track_id: track
            for track_id, track in self._recent_tracks.items()
            if sample_index - track[2] <= maximum_gap_samples
        }
        results = self.model.track(
            image,
            persist=True,
            classes=YOLO_CLASS_IDS,
            tracker="bytetrack.yaml",
            imgsz=self.image_size,
            conf=self.confidence,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        result = results[0]
        for box_index, box in enumerate(result.boxes):
            class_id = int(box.cls[0].item())
            class_name = result.names[class_id]
            object_type = SUPPORTED_OBJECT_TYPES.get(class_name)
            if object_type is None:
                continue
            confidence = float(box.conf[0].item())
            if confidence < YOLO_MIN_CONFIDENCE_BY_CLASS.get(class_name, 0.0):
                continue

            coordinates = [float(value) for value in box.xyxy[0].tolist()]
            if len(coordinates) != 4:
                raise ValueError("YOLO returned a bounding box with an invalid shape.")
            bounding_box = (
                coordinates[0],
                coordinates[1],
                coordinates[2],
                coordinates[3],
            )
            tracker_ids = box.id
            if tracker_ids is None:
                track_id = self._match_recent_track(class_name, bounding_box)
                if track_id is None:
                    track_id = f"{object_type}-{frame_id}-{box_index}"
            else:
                track_id = f"{object_type}-{int(tracker_ids[0].item())}"
                for previous_id, previous in list(self._recent_tracks.items()):
                    if (
                        previous_id != track_id
                        and previous[0] == class_name
                        and _intersection_over_union(previous[1], bounding_box) > 0.75
                    ):
                        del self._recent_tracks[previous_id]
            self._recent_tracks[track_id] = (
                class_name,
                bounding_box,
                sample_index,
            )
            detections.append(
                Detection(
                    object_type=object_type,
                    class_name=class_name,
                    confidence=confidence,
                    track_id=track_id,
                    bounding_box=bounding_box,
                )
            )
        return detections

    def _match_recent_track(
        self,
        class_name: str,
        bounding_box: tuple[float, float, float, float],
    ) -> str | None:
        """Reuse an ID only when a no-ID box strongly overlaps a recent track."""
        matches = [
            (
                _intersection_over_union(previous_box, bounding_box),
                last_seen,
                track_id,
            )
            for track_id, (previous_class, previous_box, last_seen)
            in self._recent_tracks.items()
            if previous_class == class_name
        ]
        if not matches:
            return None

        overlap, _, track_id = max(matches)
        if overlap < TRACK_REASSOCIATION_IOU_THRESHOLD:
            return None
        return track_id


class MistralFrameCaptioner:
    """Caption selected video frames through the official Mistral SDK."""

    def __init__(self, client: Any | None = None, api_key: str | None = None):
        self.client = client
        self.api_key = api_key

    def caption(self, image: Any) -> str:
        """Describe one JPEG-encoded frame without sending adjacent frames."""
        encoded, jpeg = cv2.imencode(".jpg", image)
        if not encoded:
            raise ValueError("OpenCV could not encode the frame for captioning.")
        image_data = base64.b64encode(jpeg.tobytes()).decode("ascii")
        image_uri = f"data:image/jpeg;base64,{image_data}"

        if self.client is None:
            self.client = create_mistral_client(self.api_key)
        response = complete_with_retries(
            self.client,
            model=MISTRAL_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Briefly describe visible people, vehicles, and "
                                "activity. Do not guess identities or details."
                            ),
                        },
                        {"type": "image_url", "image_url": image_uri},
                    ],
                }
            ],
        )
        return _response_text(response.choices[0].message.content)


class GeminiFrameCaptioner:
    """Caption selected video frames through the official Gemini SDK."""

    def __init__(self, client: Any | None = None, api_key: str | None = None):
        self.client = client
        self.api_key = api_key

    def caption(self, image: Any) -> str:
        """Describe one JPEG frame without sending adjacent frames."""
        encoded, jpeg = cv2.imencode(".jpg", image)
        if not encoded:
            raise ValueError("OpenCV could not encode the frame for captioning.")

        if self.client is None:
            self.client = create_gemini_client(self.api_key)
        response = generate_content_with_retries(
            self.client,
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_text(
                    text=(
                        "Describe only what is visible in this aerial security "
                        "frame. Mention visible people, vehicles, their locations, "
                        "and actions. Do not guess identities or unclear details. "
                        "Use one or two concise sentences."
                    )
                ),
                types.Part.from_bytes(
                    data=jpeg.tobytes(),
                    mime_type="image/jpeg",
                ),
            ],
        )
        caption = getattr(response, "text", None)
        if not isinstance(caption, str) or not caption.strip():
            raise GeminiServiceError("Gemini returned an empty frame caption.")
        return caption.strip()


class VideoPipeline:
    """Extract sampled frames, tracked events, captions, and fused telemetry."""

    def __init__(
        self,
        detector: Any | None = None,
        captioner: Any | None = None,
        sample_interval_seconds: float = 1.0,
        caption_interval_seconds: float = 10.0,
        default_zone: str = "perimeter",
        zone_config_path: str | Path = DEFAULT_ZONE_CONFIG_PATH,
        minimum_track_length: int = 2,
        thumbnail_directory: str | Path | None = None,
        annotated_video_path: str | Path | None = None,
    ):
        if sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be greater than zero.")
        if caption_interval_seconds <= 0:
            raise ValueError("caption_interval_seconds must be greater than zero.")
        if not default_zone:
            raise ValueError("default_zone must be a non-empty zone name.")
        if minimum_track_length < 1:
            raise ValueError("minimum_track_length must be at least one.")

        self.detector = detector
        self.captioner = captioner
        self.sample_interval_seconds = sample_interval_seconds
        self.caption_interval_seconds = caption_interval_seconds
        self.default_zone = default_zone
        self.zone_configuration = _load_zone_configuration(zone_config_path)
        self.zones = self.zone_configuration.rectangles
        self.minimum_track_length = minimum_track_length
        self.thumbnail_directory = (
            Path(thumbnail_directory) if thumbnail_directory is not None else None
        )
        self.annotated_video_path = (
            Path(annotated_video_path) if annotated_video_path is not None else None
        )

    def process(
        self,
        video_path: str | Path,
        telemetry_samples: Sequence[Telemetry] = (),
        clip_start: datetime | None = None,
    ) -> VideoPipelineResult:
        """Process sampled frames and associate each with the closest telemetry."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file does not exist: {path}")

        start_time = clip_start or DEFAULT_PATROL_START_TIME
        if start_time.tzinfo is None:
            raise ValueError("clip_start must include a timezone.")
        start_time = start_time.astimezone(timezone.utc)

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"OpenCV could not open video file: {path}")

        frames: list[Frame] = []
        events: list[Event] = []
        detections_by_frame: dict[str, list[Detection]] = {}
        detections_by_frame_index: dict[int, list[Detection]] = {}
        telemetry_by_frame: dict[str, Telemetry] = {}
        caption_error: str | None = None
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            capture.release()
            raise ValueError(f"Video has an invalid frame rate: {path}")

        detector = self.detector if self.detector is not None else YOLOTracker()
        if isinstance(detector, YOLOTracker):
            detector.set_sample_interval(self.sample_interval_seconds)
        captioner = self.captioner
        self.detector = detector
        self.captioner = captioner

        frame_step = max(1, round(fps * self.sample_interval_seconds))
        next_caption_seconds = 0.0
        frame_index = 0
        try:
            while True:
                read_success, image = capture.read()
                if not read_success:
                    break
                if frame_index % frame_step == 0:
                    elapsed_seconds = frame_index / fps
                    timestamp = _format_timestamp(
                        start_time + timedelta(seconds=elapsed_seconds)
                    )
                    frame_id = f"{path.stem}-{frame_index:06d}"
                    detections = detector.detect_and_track(image, frame_id)
                    if (
                        captioner is not None
                        and elapsed_seconds >= next_caption_seconds
                    ):
                        try:
                            caption = captioner.caption(image)
                        except (
                            GeminiServiceError,
                            MissingGeminiAPIKeyError,
                        ) as error:
                            caption_error = str(error)
                            captioner = None
                            self.captioner = None
                            caption = ""
                        else:
                            next_caption_seconds += self.caption_interval_seconds
                    else:
                        caption = ""

                    telemetry = _telemetry_for_frame(
                        timestamp, telemetry_samples, self.default_zone
                    )
                    thumbnail_path = self._save_thumbnail(frame_id, image)
                    frame = Frame(
                        frame_id=frame_id,
                        timestamp=timestamp,
                        zone=telemetry.zone,
                        caption=caption,
                        thumbnail_path=thumbnail_path,
                    )
                    frames.append(frame)
                    detections_by_frame[frame_id] = detections
                    detections_by_frame_index[frame_index] = detections
                    telemetry_by_frame[frame_id] = telemetry

                    for detection in detections:
                        events.append(
                            Event(
                                timestamp=timestamp,
                                frame_id=frame_id,
                                object_type=detection.object_type,
                                attributes={
                                    "class_name": detection.class_name,
                                    "description": detection.class_name,
                                    "bounding_box": list(detection.bounding_box),
                                },
                                zone=_assign_detection_zone(
                                    detection,
                                    self.zones,
                                    image_size=(image.shape[1], image.shape[0]),
                                    reference_size=(
                                        self.zone_configuration.image_width,
                                        self.zone_configuration.image_height,
                                    ),
                                ),
                                confidence=detection.confidence,
                                track_id=detection.track_id,
                                source="video",
                            )
                        )
                frame_index += 1
        finally:
            capture.release()

        if not frames:
            raise ValueError(f"No video frames could be decoded from: {path}")
        track_observation_counts = Counter(event.track_id for event in events)
        filtered_tracks = {
            track_id
            for track_id, observation_count in track_observation_counts.items()
            if observation_count < self.minimum_track_length
        }
        events = [
            event for event in events if event.track_id not in filtered_tracks
        ]
        accepted_detections_by_frame = {
            frame_id: [
                detection
                for detection in frame_detections
                if detection.track_id not in filtered_tracks
            ]
            for frame_id, frame_detections in detections_by_frame.items()
        }
        accepted_detections_by_frame_index = {
            frame_index: [
                detection
                for detection in frame_detections
                if detection.track_id not in filtered_tracks
            ]
            for frame_index, frame_detections in detections_by_frame_index.items()
        }
        if captioner is None:
            frames = [
                replace(
                    frame,
                    caption=_describe_detections(
                        accepted_detections_by_frame[frame.frame_id]
                    ),
                )
                for frame in frames
            ]
        for frame in frames:
            self._annotate_thumbnail(
                frame.thumbnail_path,
                accepted_detections_by_frame[frame.frame_id],
            )

        frame_observations = tuple(events)
        if self.annotated_video_path is not None:
            _write_annotated_video(
                path,
                self.annotated_video_path,
                fps,
                accepted_detections_by_frame_index,
            )
        events = _aggregate_track_events(events)
        return VideoPipelineResult(
            frames=tuple(frames),
            events=tuple(events),
            telemetry_by_frame=telemetry_by_frame,
            filtered_track_count=len(filtered_tracks),
            caption_error=caption_error,
            frame_observations=frame_observations,
            annotated_video_path=(
                str(self.annotated_video_path)
                if self.annotated_video_path is not None
                else None
            ),
        )

    def _save_thumbnail(self, frame_id: str, image: Any) -> str | None:
        """Save a source frame so filtered detections can be drawn afterward."""
        if self.thumbnail_directory is None:
            return None
        self.thumbnail_directory.mkdir(parents=True, exist_ok=True)
        thumbnail_path = self.thumbnail_directory / f"{frame_id}.jpg"
        if not cv2.imwrite(str(thumbnail_path), image):
            raise OSError(f"Could not save frame thumbnail: {thumbnail_path}")
        return str(thumbnail_path)

    def _annotate_thumbnail(
        self,
        thumbnail_path: str | None,
        detections: Sequence["Detection"],
    ) -> None:
        """Overlay only detections from tracks that passed the length filter."""
        if thumbnail_path is None:
            return
        image = cv2.imread(thumbnail_path)
        if image is None:
            raise OSError(f"Could not read frame thumbnail: {thumbnail_path}")
        annotated = _annotate_detections(image, detections)
        if not cv2.imwrite(thumbnail_path, annotated):
            raise OSError(f"Could not update frame thumbnail: {thumbnail_path}")


def run_video_pipeline(
    video_path: str | Path = DEFAULT_VIDEO_PATH,
    database_path: str | Path = DEFAULT_VIDEO_DATABASE_PATH,
    telemetry_samples: Sequence[Telemetry] = (),
    clip_start: datetime | None = None,
    detector: Any | None = None,
    captioner: Any | None = None,
    sample_interval_seconds: float = 1.0,
    caption_interval_seconds: float = 10.0,
    default_zone: str = "perimeter",
    zone_config_path: str | Path = DEFAULT_ZONE_CONFIG_PATH,
    minimum_track_length: int = 2,
    thumbnail_directory: str | Path | None = DEFAULT_THUMBNAIL_DIRECTORY,
    annotated_video_path: str | Path | None = None,
) -> VideoPipelineResult:
    """Process a clip and replace the contents of its dedicated SQLite database."""
    pipeline = VideoPipeline(
        detector=detector,
        captioner=captioner,
        sample_interval_seconds=sample_interval_seconds,
        caption_interval_seconds=caption_interval_seconds,
        default_zone=default_zone,
        zone_config_path=zone_config_path,
        minimum_track_length=minimum_track_length,
        thumbnail_directory=thumbnail_directory,
        annotated_video_path=annotated_video_path,
    )
    result = pipeline.process(video_path, telemetry_samples, clip_start)
    alerts = AlertRules().evaluate(
        result.events,
        result.telemetry_by_frame,
        frame_observations=result.frame_observations,
    )
    result = replace(result, alerts=tuple(alerts))

    database = str(database_path)
    if database != ":memory:":
        Path(database).parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(database)
    try:
        store.clear_data()
        for frame in result.frames:
            store.add_frame(
                frame.frame_id,
                frame.timestamp,
                frame.zone,
                frame.caption,
                frame.thumbnail_path,
            )
            store.add_telemetry(frame.frame_id, result.telemetry_by_frame[frame.frame_id])
        for event in result.events:
            store.add_event(event)
        for alert in result.alerts:
            store.add_alert(alert)
    finally:
        store.close()
    return result


def _format_timestamp(timestamp: datetime) -> str:
    """Render a timestamp in the canonical UTC ISO-8601 form."""
    return timestamp.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _telemetry_for_frame(
    timestamp: str,
    telemetry_samples: Sequence[Telemetry],
    default_zone: str,
) -> Telemetry:
    """Use the latest sample at or before a frame, or transparent demo defaults."""
    frame_time = _parse_timestamp(timestamp)
    ordered_samples = sorted(
        telemetry_samples,
        key=lambda sample: _parse_timestamp(sample.timestamp),
    )
    eligible_samples = [
        sample
        for sample in ordered_samples
        if _parse_timestamp(sample.timestamp) <= frame_time
    ]
    if eligible_samples:
        sample = eligible_samples[-1]
        return replace(sample, timestamp=timestamp)

    # The bundled demonstration clip has no synchronized drone telemetry.
    return Telemetry(
        timestamp=timestamp,
        zone=default_zone,
        latitude=None,
        longitude=None,
        altitude_m=18.0,
        battery_percent=100.0,
    )


def _parse_timestamp(timestamp: str) -> datetime:
    """Parse an ISO-8601 timestamp and return it in UTC."""
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Telemetry timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _response_text(content: Any) -> str:
    """Read plain text from the SDK's supported content shapes."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            if isinstance(part, dict)
            else getattr(part, "text", "")
            for part in content
        )
    return ""
