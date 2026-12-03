"""Offline tests for real-video sampling, detection, and caption payloads."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from src.config import GEMINI_MODEL, MISTRAL_VISION_MODEL
from src.gemini import GeminiServiceError
from src.rules import AlertRules
from src.schema import Event, Telemetry
from src.store import SQLiteStore
from src.video_pipeline import (
    DEFAULT_ZONE_CONFIG_PATH,
    Detection,
    GeminiFrameCaptioner,
    MistralFrameCaptioner,
    YOLOTracker,
    ZoneRectangle,
    _annotate_detections,
    _assign_detection_zone,
    _aggregate_track_events,
    _load_zone_configuration,
    run_video_pipeline,
    _write_annotated_video,
)


class FakeDetector:
    """Return one stable car track for every sampled frame."""

    def __init__(self):
        self.frame_ids: list[str] = []

    def detect_and_track(self, image: Any, frame_id: str) -> list[Detection]:
        self.frame_ids.append(frame_id)
        return [
            Detection(
                object_type="car",
                class_name="car",
                confidence=0.9,
                track_id="car-7",
                bounding_box=(1.0, 2.0, 30.0, 40.0),
            )
        ]


class FakeCaptioner:
    """Count key-frame captions without making a network request."""

    def __init__(self):
        self.calls = 0

    def caption(self, image: Any) -> str:
        self.calls += 1
        return f"Sampled aerial frame {self.calls}."


def test_bundled_zone_configuration_is_available() -> None:
    configuration = _load_zone_configuration(DEFAULT_ZONE_CONFIG_PATH)

    assert (configuration.image_width, configuration.image_height) == (1280, 720)
    assert [zone.name for zone in configuration.rectangles] == ["property_view"]


def test_real_clip_runs_through_pipeline_with_fused_telemetry(
    tmp_path: Path,
) -> None:
    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    database_path = tmp_path / "video.sqlite"
    thumbnail_directory = tmp_path / "thumbnails"
    clip_start = datetime(2026, 6, 20, 12, 0, tzinfo=timezone.utc)
    telemetry = [
        Telemetry(
            timestamp=clip_start.isoformat().replace("+00:00", "Z"),
            zone="main_gate",
            latitude=37.4219,
            longitude=-122.084,
            altitude_m=18.0,
            battery_percent=90.0,
        ),
        Telemetry(
            timestamp=(clip_start + timedelta(seconds=12))
            .isoformat()
            .replace("+00:00", "Z"),
            zone="garage",
            latitude=37.422,
            longitude=-122.083,
            altitude_m=17.0,
            battery_percent=85.0,
        ),
    ]
    detector = FakeDetector()
    captioner = FakeCaptioner()

    result = run_video_pipeline(
        video_path=clip_path,
        database_path=database_path,
        telemetry_samples=telemetry,
        clip_start=clip_start,
        detector=detector,
        captioner=captioner,
        sample_interval_seconds=8,
        caption_interval_seconds=10,
        thumbnail_directory=thumbnail_directory,
        annotated_video_path=tmp_path / "annotated.mp4",
    )

    assert len(result.frames) == 3
    assert len(result.events) == 3
    assert captioner.calls == 2
    assert result.annotated_video_path == str(tmp_path / "annotated.mp4")
    assert Path(result.annotated_video_path).is_file()
    playback = cv2.VideoCapture(result.annotated_video_path)
    try:
        assert playback.isOpened()
        assert playback.read()[0]
    finally:
        playback.release()
    assert detector.frame_ids == [frame.frame_id for frame in result.frames]
    assert [frame.timestamp for frame in result.frames] == [
        "2026-06-20T12:00:00Z",
        "2026-06-20T12:00:08Z",
        "2026-06-20T12:00:16Z",
    ]
    assert [frame.zone for frame in result.frames] == [
        "main_gate",
        "main_gate",
        "garage",
    ]
    assert all(event.source == "video" for event in result.events)
    assert all(event.zone == "property_view" for event in result.events)
    assert all("color" not in event.attributes for event in result.events)
    assert all(event.attributes["description"] == "car" for event in result.events)
    assert all(Path(frame.thumbnail_path or "").is_file() for frame in result.frames)

    store = SQLiteStore(database_path)
    try:
        saved_frames = store.query_frames()
        assert len(saved_frames) == 3
        assert all(frame["thumbnail_path"] for frame in saved_frames)
        assert len(store.query_events_by_object("car")) == 3
    finally:
        store.close()


def test_video_pipeline_uses_local_detection_captions_without_captioner(
    tmp_path: Path,
) -> None:
    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    result = run_video_pipeline(
        video_path=clip_path,
        database_path=tmp_path / "offline-video.sqlite",
        detector=FakeDetector(),
        sample_interval_seconds=12,
        thumbnail_directory=None,
    )

    assert result.frames
    assert all(frame.caption == "Detected 1 car." for frame in result.frames)
    assert result.frames[0].timestamp == "2026-06-20T16:30:00Z"
    assert result.frames[1].timestamp == "2026-06-20T16:30:12Z"


def test_processing_video_persists_vehicle_activity_alert(tmp_path: Path) -> None:
    class VehicleFlowDetector:
        def __init__(self) -> None:
            self.sample_count = 0

        def detect_and_track(self, image: Any, frame_id: str) -> list[Detection]:
            track_id = f"car-{self.sample_count // 2}"
            self.sample_count += 1
            return [
                Detection(
                    object_type="car",
                    class_name="car",
                    confidence=0.9,
                    track_id=track_id,
                    bounding_box=(1.0, 2.0, 30.0, 40.0),
                )
            ]

    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    database_path = tmp_path / "activity-alert.sqlite"
    result = run_video_pipeline(
        video_path=clip_path,
        database_path=database_path,
        detector=VehicleFlowDetector(),
        sample_interval_seconds=0.25,
        thumbnail_directory=None,
    )

    activity_alerts = [
        alert for alert in result.alerts if alert.rule == "vehicle_activity"
    ]
    assert len(activity_alerts) == 1
    assert activity_alerts[0].zone == "property_view"
    assert "40 distinct tracks" in activity_alerts[0].reason

    store = SQLiteStore(database_path)
    try:
        saved_alerts = store.query_alerts()
        assert [alert["rule"] for alert in saved_alerts] == ["vehicle_activity"]
    finally:
        store.close()


def test_processing_video_persists_person_near_vehicle_alert(tmp_path: Path) -> None:
    class PersonBesideCarDetector:
        def detect_and_track(self, image: Any, frame_id: str) -> list[Detection]:
            return [
                Detection(
                    object_type="person",
                    class_name="person",
                    confidence=0.9,
                    track_id="person-7",
                    bounding_box=(100, 100, 150, 300),
                ),
                Detection(
                    object_type="car",
                    class_name="car",
                    confidence=0.9,
                    track_id="car-4",
                    bounding_box=(140, 90, 400, 320),
                ),
            ]

    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    database_path = tmp_path / "person-alert.sqlite"
    result = run_video_pipeline(
        video_path=clip_path,
        database_path=database_path,
        detector=PersonBesideCarDetector(),
        sample_interval_seconds=0.5,
        thumbnail_directory=None,
    )

    person_alerts = [
        alert for alert in result.alerts if alert.rule == "person_near_vehicle"
    ]
    assert len(person_alerts) == 1
    assert person_alerts[0].track_id == "person-7"
    assert len(person_alerts[0].frame_ids) >= 3

    store = SQLiteStore(database_path)
    try:
        saved_alerts = store.query_alerts()
        assert [alert["rule"] for alert in saved_alerts] == ["person_near_vehicle"]
        assert saved_alerts[0]["frame_ids"] == list(person_alerts[0].frame_ids)
    finally:
        store.close()


def test_video_pipeline_filters_tracks_seen_in_only_one_sampled_frame(
    tmp_path: Path,
) -> None:
    class StableAndGhostDetector:
        def detect_and_track(self, image: Any, frame_id: str) -> list[Detection]:
            return [
                Detection("car", "car", 0.9, "car-stable", (1, 2, 30, 40)),
                Detection("person", "person", 0.7, f"ghost-{frame_id}", (2, 3, 20, 30)),
            ]

    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    result = run_video_pipeline(
        video_path=clip_path,
        database_path=tmp_path / "filtered-video.sqlite",
        detector=StableAndGhostDetector(),
        sample_interval_seconds=12,
        minimum_track_length=2,
        thumbnail_directory=None,
    )

    assert len(result.events) == 2
    assert {event.track_id for event in result.events} == {"car-stable"}
    assert result.filtered_track_count == 2
    assert all(frame.caption == "Detected 1 car." for frame in result.frames)


def test_yolo_adapter_uses_persistent_tracking_and_maps_supported_class() -> None:
    class FakeYOLO:
        def __init__(self):
            self.options: dict[str, Any] = {}

        def track(self, image: Any, **options: Any) -> list[Any]:
            self.options = options
            box = SimpleNamespace(
                cls=np.array([2]),
                id=np.array([7]),
                xyxy=np.array([[1.0, 2.0, 30.0, 40.0]]),
                conf=np.array([0.88]),
            )
            result = SimpleNamespace(boxes=[box], names={2: "car"})
            return [result]

    model = FakeYOLO()
    detections = YOLOTracker(model=model).detect_and_track(
        np.zeros((10, 10, 3), dtype=np.uint8), "sample-000000"
    )

    assert model.options["persist"] is True
    assert model.options["tracker"] == "bytetrack.yaml"
    assert model.options["imgsz"] == 640
    assert model.options["conf"] == 0.25
    assert len(detections) == 1
    assert detections[0].object_type == "car"
    assert detections[0].track_id == "car-7"


@pytest.mark.parametrize(
    ("class_name", "confidence", "expected_count"),
    [
        ("bus", 0.50, 0),
        ("bus", 0.55, 1),
        ("person", 0.17, 0),
        ("person", 0.18, 1),
        ("person", 0.19, 1),
        ("person", 0.20, 1),
        ("car", 0.49, 0),
        ("car", 0.50, 1),
        ("truck", 0.59, 0),
        ("truck", 0.60, 1),
    ],
)
def test_yolo_adapter_applies_class_specific_confidence_thresholds(
    class_name: str,
    confidence: float,
    expected_count: int,
) -> None:
    class FakeYOLO:
        def track(self, image: Any, **options: Any) -> list[Any]:
            class_ids = {"person": 0, "car": 2, "bus": 5, "truck": 7}
            class_id = class_ids[class_name]
            box = SimpleNamespace(
                cls=np.array([class_id]),
                id=np.array([13]),
                xyxy=np.array([[10.0, 20.0, 40.0, 60.0]]),
                conf=np.array([confidence]),
            )
            return [SimpleNamespace(boxes=[box], names={class_id: class_name})]

    detections = YOLOTracker(
        model=FakeYOLO(), image_size=1280, confidence=0.1
    ).detect_and_track(
        np.zeros((80, 80, 3), dtype=np.uint8), "sample-000000"
    )

    assert len(detections) == expected_count
    if detections:
        assert detections[0].object_type == class_name


def test_yolo_adapter_recovers_track_id_after_short_detection_gap() -> None:
    def person_box(track_id: int | None, x_offset: float = 0) -> Any:
        return SimpleNamespace(
            cls=np.array([0]),
            id=np.array([track_id]) if track_id is not None else None,
            xyxy=np.array([[10.0 + x_offset, 10.0, 40.0 + x_offset, 60.0]]),
            conf=np.array([0.9]),
        )

    class FakeYOLO:
        def __init__(self) -> None:
            self.results = [
                [person_box(7)],
                [],
                [person_box(None, 1)],
                [],
                [],
                [],
                [],
                [],
                [person_box(None, 1)],
            ]

        def track(self, image: Any, **options: Any) -> list[Any]:
            boxes = self.results.pop(0)
            return [SimpleNamespace(boxes=boxes, names={0: "person"})]

    tracker = YOLOTracker(
        model=FakeYOLO(),
        confidence=0.1,
        sample_interval_seconds=0.25,
    )
    image = np.zeros((80, 80, 3), dtype=np.uint8)

    initial = tracker.detect_and_track(image, "sample-000000")
    tracker.detect_and_track(image, "sample-000025")
    recovered = tracker.detect_and_track(image, "sample-000050")
    for frame_index in range(3, 8):
        tracker.detect_and_track(image, f"sample-{frame_index * 25:06d}")
    after_expiration = tracker.detect_and_track(image, "sample-000200")

    assert initial[0].track_id == "person-7"
    assert recovered[0].track_id == "person-7"
    assert after_expiration[0].track_id == "person-sample-000200-0"


def test_annotated_video_holds_boxes_briefly_and_clears_them_at_scene_cut(
    tmp_path: Path, monkeypatch: Any
) -> None:
    source_path = tmp_path / "source.mp4"
    output_path = tmp_path / "annotated.mp4"
    writer = cv2.VideoWriter(
        str(source_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        4.0,
        (64, 64),
    )
    assert writer.isOpened()
    try:
        for frame_index in range(8):
            brightness = 0 if frame_index < 7 else 255
            writer.write(np.full((64, 64, 3), brightness, dtype=np.uint8))
    finally:
        writer.release()

    rendered_tracks: list[list[str]] = []

    def record_annotations(image: Any, detections: Any) -> Any:
        rendered_tracks.append([detection.track_id for detection in detections])
        return image

    monkeypatch.setattr(
        "src.video_pipeline._annotate_detections", record_annotations
    )
    _write_annotated_video(
        source_path,
        output_path,
        4.0,
        {
            0: [
                Detection(
                    "person",
                    "person",
                    0.9,
                    "person-7",
                    (10.0, 10.0, 40.0, 50.0),
                )
            ],
            6: [
                Detection(
                    "person",
                    "person",
                    0.9,
                    "person-7",
                    (10.0, 10.0, 40.0, 50.0),
                )
            ],
        },
    )

    assert rendered_tracks[:5] == [["person-7"]] * 5
    assert rendered_tracks[5:] == [[], ["person-7"], []]
    assert output_path.is_file()


def test_detection_zone_uses_bbox_center_and_unknown_outside_rectangles() -> None:
    zones = (
        ZoneRectangle("parking_row_a", 0, 0, 100, 50),
        ZoneRectangle("parking_row_b", 0, 50, 100, 100),
    )
    row_a_detection = Detection(
        object_type="car",
        class_name="car",
        confidence=0.9,
        track_id="car-1",
        bounding_box=(10, 10, 20, 20),
    )
    row_b_detection = Detection(
        object_type="person",
        class_name="person",
        confidence=0.9,
        track_id="person-1",
        bounding_box=(10, 60, 20, 80),
    )
    outside_detection = Detection(
        object_type="car",
        class_name="car",
        confidence=0.9,
        track_id="car-2",
        bounding_box=(110, 110, 120, 120),
    )

    assert _assign_detection_zone(row_a_detection, zones) == "parking_row_a"
    assert _assign_detection_zone(row_b_detection, zones) == "parking_row_b"
    assert _assign_detection_zone(outside_detection, zones) == "unknown"


def test_detection_zone_scales_to_uploaded_video_dimensions() -> None:
    zones = (
        ZoneRectangle("parking_row_a", 0, 0, 100, 50),
        ZoneRectangle("parking_row_b", 0, 50, 100, 100),
    )
    detection = Detection(
        object_type="person",
        class_name="person",
        confidence=0.9,
        track_id="person-1",
        bounding_box=(15, 35, 25, 45),
    )

    assert (
        _assign_detection_zone(
            detection,
            zones,
            image_size=(50, 50),
            reference_size=(100, 100),
        )
        == "parking_row_b"
    )


def test_annotated_frame_has_detection_box_without_mutating_source() -> None:
    image = np.zeros((60, 60, 3), dtype=np.uint8)
    detection = Detection(
        object_type="car",
        class_name="car",
        confidence=0.9,
        track_id="car-7",
        bounding_box=(10, 15, 40, 45),
    )

    annotated = _annotate_detections(image, [detection])

    assert tuple(annotated[30, 10]) == (0, 255, 0)
    assert tuple(image[30, 10]) == (0, 0, 0)

    person = Detection(
        object_type="person",
        class_name="person",
        confidence=0.9,
        track_id="person-1",
        bounding_box=(2, 2, 20, 20),
    )
    annotated_with_person = _annotate_detections(image, [person])
    assert tuple(annotated_with_person[2, 10]) == (0, 0, 255)


def test_track_events_emit_lifecycle_transitions_and_zone_visit_ranges() -> None:
    track_samples = []
    for frame_index in range(5):
        seconds = frame_index * 2
        track_samples.append(
            Event(
                timestamp=f"2026-06-20T16:31:{2 + seconds:02d}Z",
                frame_id=f"frame-a-{frame_index}",
                object_type="car",
                attributes={
                    "color": "red",
                    "bounding_box": [0, 0, 20, 20],
                },
                zone="parking_row_a",
                confidence=0.9,
                track_id="car-12",
                source="video",
            )
        )
    for frame_index in range(2):
        seconds = 12 + frame_index * 2
        track_samples.append(
            Event(
                timestamp=f"2026-06-20T16:31:{seconds:02d}Z",
                frame_id=f"frame-b-{frame_index}",
                object_type="car",
                attributes={
                    "color": "red",
                    "bounding_box": [0, 60, 20, 80],
                },
                zone="parking_row_b",
                confidence=0.9,
                track_id="car-12",
                source="video",
            )
        )

    events = _aggregate_track_events(track_samples)

    assert [event.event_type for event in events] == [
        "first_seen",
        "became_stationary",
        "zone_change",
        "last_seen",
    ]
    assert events[0].attributes["first_seen"] == "2026-06-20T16:31:02Z"
    assert events[0].attributes["last_seen"] == "2026-06-20T16:31:10Z"
    assert events[2].attributes["first_seen"] == "2026-06-20T16:31:12Z"
    assert events[2].attributes["last_seen"] == "2026-06-20T16:31:14Z"


def test_track_reentry_after_five_minutes_is_a_new_vehicle_visit() -> None:
    track_samples = [
        Event(
            timestamp=timestamp,
            frame_id=frame_id,
            object_type="car",
            attributes={"bounding_box": [0, 0, 20, 20]},
            zone="parking_row_a",
            confidence=0.9,
            track_id="car-12",
            source="video",
        )
        for timestamp, frame_id in (
            ("2026-06-20T16:30:00Z", "frame-1"),
            ("2026-06-20T16:36:00Z", "frame-2"),
        )
    ]

    events = _aggregate_track_events(track_samples)
    repeat_alerts = [
        alert
        for alert in AlertRules().evaluate(events, {})
        if alert.rule == "repeat_vehicle"
    ]

    assert [event.event_type for event in events] == [
        "first_seen",
        "last_seen",
        "first_seen",
        "last_seen",
    ]
    assert len(repeat_alerts) == 1
    assert repeat_alerts[0].frame_ids == ("frame-1", "frame-2")


def test_mistral_captioner_sends_image_to_vision_model() -> None:
    class FakeChat:
        def __init__(self):
            self.request: dict[str, Any] = {}

        def complete(self, **request: Any) -> Any:
            self.request = request
            message = SimpleNamespace(content="A car is parked near a building.")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    chat = FakeChat()
    caption = MistralFrameCaptioner(
        client=SimpleNamespace(chat=chat)
    ).caption(np.zeros((8, 8, 3), dtype=np.uint8))

    assert caption == "A car is parked near a building."
    assert chat.request["model"] == MISTRAL_VISION_MODEL
    image_part = chat.request["messages"][0]["content"][1]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"].startswith("data:image/jpeg;base64,")


def test_gemini_captioner_sends_a_single_image_to_multimodal_model() -> None:
    class FakeModels:
        def __init__(self):
            self.request: dict[str, Any] = {}

        def generate_content(self, **request: Any) -> Any:
            self.request = request
            return SimpleNamespace(
                text="A car is moving past parked vehicles in the lot."
            )

    models = FakeModels()
    caption = GeminiFrameCaptioner(
        client=SimpleNamespace(models=models)
    ).caption(np.zeros((8, 8, 3), dtype=np.uint8))

    assert caption == "A car is moving past parked vehicles in the lot."
    assert models.request["model"] == GEMINI_MODEL
    image_part = models.request["contents"][1]
    assert image_part.inline_data.mime_type == "image/jpeg"
    assert image_part.inline_data.data


def test_video_pipeline_uses_local_captions_after_gemini_caption_failure(
    tmp_path: Path,
) -> None:
    class FailedCaptioner:
        def caption(self, image: Any) -> str:
            raise GeminiServiceError("Gemini quota is temporarily unavailable.")

    clip_path = Path(__file__).parent.parent / "data" / "video" / "person_near_vehicle.mp4"
    result = run_video_pipeline(
        video_path=clip_path,
        database_path=tmp_path / "caption-fallback.sqlite",
        detector=FakeDetector(),
        captioner=FailedCaptioner(),
        sample_interval_seconds=12,
        caption_interval_seconds=12,
        thumbnail_directory=None,
    )

    assert result.caption_error == "Gemini quota is temporarily unavailable."
    assert result.frames
    assert all(frame.caption == "Detected 1 car." for frame in result.frames)


def test_video_pipeline_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_video_pipeline(
            video_path=tmp_path / "missing.mp4",
            database_path=tmp_path / "video.sqlite",
        )
