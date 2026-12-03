"""Streamlit dashboard for the sample and uploaded video patrol pipelines."""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from src.agent import GeminiDroneSecurityAgent, OfflineDroneSecurityAgent
from src.config import GEMINI_API_KEY
from src.event_utils import format_event_log
from src.schema import Event
from src.store import SQLiteStore
from src.summarizer import GeminiVideoSummarizer, summarize_offline
from src.video_uploads import persist_uploaded_video
from src.video_pipeline import (
    DEFAULT_PATROL_START_TIME,
    DEFAULT_VIDEO_DATABASE_PATH,
    DEFAULT_VIDEO_PATH,
    DEFAULT_THUMBNAIL_DIRECTORY,
    GeminiFrameCaptioner,
    YOLOTracker,
    run_video_pipeline,
)


VIDEO_DATABASE = Path(os.getenv("DRONE_VIDEO_DATABASE", str(DEFAULT_VIDEO_DATABASE_PATH)))
VIDEO_UPLOAD_DIRECTORY = DEFAULT_VIDEO_PATH.parent / "uploads"


def _read_database(
    database_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the three dashboard collections and always close SQLite."""
    store = SQLiteStore(database_path)
    try:
        return store.query_frames(), store.query_events(), store.query_alerts()
    finally:
        store.close()


def _processed_database_key(database_path: Path) -> str:
    """Return the session-state key that marks a patrol as processed here."""
    return f"processed-patrol:{database_path.resolve()}"


def _event_from_row(row: dict[str, Any]) -> Event:
    """Build the shared event model used by the human-readable log formatter."""
    return Event(
        timestamp=row["timestamp"],
        frame_id=row["frame_id"],
        object_type=row["object_type"],
        attributes=row["attributes"],
        zone=row["zone"],
        confidence=row["confidence"],
        track_id=row["track_id"],
        source=row["source"],
        event_type=row.get("event_type", "observation"),
    )


def _format_frame_object_label(event: dict[str, Any]) -> str:
    """Display a trusted model name when present, otherwise the detector class."""
    track_number = event["track_id"].rsplit("-", 1)[-1]
    make_model = event["attributes"].get("make_model")
    object_name = make_model or f"YOLO {event['object_type']} candidate"
    return f"{object_name} #{track_number} ({event['confidence']:.2f})"


def _format_utc_time(timestamp: str) -> str:
    """Display a database timestamp in UTC for date filters."""
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _split_gemini_fallback(message: str) -> tuple[str | None, str]:
    """Separate an API warning from the local answer included after a failure."""
    if not message.startswith("Gemini unavailable:"):
        return None, message

    warning, _, fallback = message.partition("\n\n")
    _, separator, answer = fallback.partition("\n")
    return warning, answer if separator else fallback


def _format_offline_recommendations(alerts: list[dict[str, Any]]) -> str:
    """Suggest cautious next steps from deterministic alert categories."""
    recommendations = {
        "loitering": "Review the linked frames and follow the property's verification procedure.",
        "restricted_zone": "Check the linked frames and confirm whether access was authorized.",
        "repeat_vehicle": "Compare the sightings with the approved visitor or delivery schedule.",
        "vehicle_activity": "Review the linked frames to distinguish normal traffic from unusual activity.",
        "person_near_vehicle": (
            "Review the linked frames in context; brief proximity alone does not "
            "prove loitering or intent."
        ),
        "low_battery": "Check the dock and charging status before the next patrol.",
        "altitude_out_of_range": "Review the flight log and configured altitude limits before the next patrol.",
        "telemetry_gap": "Check the telemetry link; treat the gap as an unobserved interval.",
    }
    return "\n".join(
        f"- **{alert['severity'].upper()} · {alert['zone'].replace('_', ' ')}:** "
        f"{recommendations.get(alert['rule'], 'Review the linked frames and follow site procedure.')}"
        for alert in alerts
    )


def _render_alerts(
    alerts: list[dict[str, Any]], events: list[dict[str, Any]]
) -> None:
    """Show alert findings or explain the rules that did not match."""
    if not alerts:
        if not events:
            st.info("Process a video to evaluate its events and telemetry for alerts.")
            return

        st.info(
            "No configured alert condition matched this patrol. Object detections "
            "alone do not trigger alerts."
        )
        st.caption(
            "Rules check for night-time person loitering, restricted-zone entry, "
            "repeat-vehicle re-entry, person-near-vehicle activity, high vehicle "
            "activity, and telemetry safety violations."
        )
        st.caption(
            "Repeat-vehicle alerts require the same track to return after a "
            "five-minute gap or a matching license plate; separate cars and "
            "zone changes are not treated as repeat visits."
        )
        object_types = sorted({event["object_type"] for event in events})
        if object_types:
            st.caption(
                f"Indexed object types in this patrol: {', '.join(object_types)}."
            )
        return

    for alert in alerts:
        severity = alert["severity"].casefold()
        with st.container(border=True):
            st.markdown(
                f"**{severity.upper()}** · {alert['zone'].replace('_', ' ')}"
            )
            message = (
                f"{alert['reason']}  \n"
                f"{_format_utc_time(alert['timestamp'])} · "
                f"Frames: {', '.join(alert['frame_ids'])}"
            )
            if severity == "high":
                st.error(message)
            elif severity == "medium":
                st.warning(message)
            else:
                st.info(message)


def _render_indexed_frames(
    database_path: Path,
    frames: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> None:
    """Render time, object, and zone filters with any saved frame thumbnails."""
    if not frames:
        st.info("No frames are indexed for this input yet.")
        return

    frame_dates = [
        datetime.fromisoformat(frame["timestamp"].replace("Z", "+00:00")).date()
        for frame in frames
    ]
    first_date = min(frame_dates)
    last_date = max(frame_dates)
    start_column, end_column = st.columns(2)
    start_date = start_column.date_input(
        "From (UTC)",
        value=first_date,
        min_value=first_date,
        max_value=last_date,
    )
    end_date = end_column.date_input(
        "To (UTC)",
        value=last_date,
        min_value=first_date,
        max_value=last_date,
    )
    if start_date > end_date:
        st.warning("The start date must be on or before the end date.")
        return

    event_types = sorted({event["object_type"] for event in events})
    zones = sorted({frame["zone"] for frame in frames})
    filter_column, zone_column = st.columns(2)
    selected_object = filter_column.selectbox(
        "Object type", ["All objects", *event_types]
    )
    selected_zone = zone_column.selectbox("Zone", ["All zones", *zones])

    store = SQLiteStore(database_path)
    try:
        matching_frames = store.query_frames(
            start_time=f"{start_date.isoformat()}T00:00:00Z",
            end_time=f"{end_date.isoformat()}T23:59:59.999999Z",
            object_type=None if selected_object == "All objects" else selected_object,
            zone=None if selected_zone == "All zones" else selected_zone,
        )
    finally:
        store.close()

    if not matching_frames:
        st.info("No indexed frames match those filters.")
        return

    events_by_frame: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        events_by_frame.setdefault(event["frame_id"], []).append(event)

    st.caption(f"{len(matching_frames)} matching frame(s), timestamps shown in UTC")
    gallery_columns = st.columns(3)
    for frame_index, frame in enumerate(matching_frames):
        frame_events = events_by_frame.get(frame["frame_id"], [])
        with gallery_columns[frame_index % len(gallery_columns)]:
            with st.container(border=True):
                thumbnail_path = frame["thumbnail_path"]
                if thumbnail_path and Path(thumbnail_path).is_file():
                    st.image(thumbnail_path, width="stretch")
                else:
                    st.caption("No thumbnail available")
                st.markdown(
                    f"**{_format_utc_time(frame['timestamp'])}** · "
                    f"Telemetry zone: {frame['zone'].replace('_', ' ')}"
                )
                st.caption(frame["caption"] or "No frame caption.")
                if frame_events:
                    object_labels = sorted(
                        {_format_frame_object_label(event) for event in frame_events}
                    )
                    shown_labels = object_labels[:4]
                    extra_count = len(object_labels) - len(shown_labels)
                    label_text = ", ".join(shown_labels)
                    if extra_count:
                        label_text += f", +{extra_count} more"
                    st.write(label_text)
                else:
                    st.caption("No tracked objects in this frame.")


def _run_summary(database_path: Path) -> str:
    """Generate a live Gemini summary when configured, otherwise stay offline."""
    store = SQLiteStore(database_path)
    try:
        if GEMINI_API_KEY:
            return GeminiVideoSummarizer(store).summarize()
        return summarize_offline(store)
    finally:
        store.close()


def _answer_question(database_path: Path, question: str) -> str:
    """Use Gemini tools when configured, otherwise answer locally."""
    store = SQLiteStore(database_path)
    try:
        if GEMINI_API_KEY:
            return GeminiDroneSecurityAgent(store).ask(question)
        return OfflineDroneSecurityAgent(store).ask(question)
    finally:
        store.close()


def main() -> None:
    """Render the patrol dashboard and its user-triggered actions."""
    st.set_page_config(
        page_title="Drone Security Analyst",
        page_icon="🚁",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1440px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        .patrol-eyebrow {
            color: var(--primary-color);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            margin-bottom: -0.75rem;
            text-transform: uppercase;
        }
        [data-testid="stMetric"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.3);
            border-radius: 0.85rem;
            min-height: 6rem;
            padding: 0.9rem 1rem;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: inherit;
        }
        [data-testid="stMetricLabel"] {
            opacity: 0.78;
            font-weight: 600;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 0.55rem 0.55rem 0 0;
            padding: 0.6rem 0.85rem;
        }
        [data-testid="stAlert"] { border-radius: 0.75rem; }
        div.stButton > button { border-radius: 0.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="patrol-eyebrow">Property patrol intelligence</p>',
        unsafe_allow_html=True,
    )
    st.title("Drone Security Analyst")
    st.caption(
        "A searchable patrol timeline, deterministic alerts, and evidence-backed "
        "AI follow-up."
    )

    selected_input = st.sidebar.radio(
        "Patrol input",
        ("Sample drone video", "Upload a video"),
    )
    video_path: Path | None = None
    thumbnail_directory: Path | None = None
    annotated_video_path: Path | None = None
    clip_start: datetime | None = None
    if selected_input == "Sample drone video":
        database_path = VIDEO_DATABASE
        video_path = DEFAULT_VIDEO_PATH
        thumbnail_directory = DEFAULT_THUMBNAIL_DIRECTORY
        annotated_video_path = DEFAULT_VIDEO_PATH.with_name(
            f"{DEFAULT_VIDEO_PATH.stem}_annotated.mp4"
        )
        st.sidebar.caption(f"Clip: {DEFAULT_VIDEO_PATH.name}")
        if st.sidebar.button("Process sample video", type="primary"):
            with st.spinner(
                "Sampling video, tracking objects, and captioning key frames..."
                if GEMINI_API_KEY
                else "Sampling video and tracking objects with YOLO..."
            ):
                result = run_video_pipeline(
                    video_path=DEFAULT_VIDEO_PATH,
                    database_path=database_path,
                    detector=YOLOTracker(image_size=1280, confidence=0.1),
                    captioner=GeminiFrameCaptioner() if GEMINI_API_KEY else None,
                    sample_interval_seconds=0.25,
                    caption_interval_seconds=10.0,
                    default_zone="property_view",
                    thumbnail_directory=thumbnail_directory,
                    annotated_video_path=annotated_video_path,
                )
            st.session_state[_processed_database_key(database_path)] = True
            st.session_state["dashboard_notice"] = (
                f"Video processed: {len(result.frames)} frames, "
                f"{len(result.events)} track events; "
                f"{result.filtered_track_count} short track(s) filtered; "
                f"{len(result.alerts)} alert(s)."
            )
            if result.caption_error:
                st.session_state["caption_notice"] = (
                    "Gemini frame captions stopped after an API error; "
                    "detector-based captions were used for remaining frames. "
                    f"{result.caption_error}"
                )
            st.rerun()
    else:
        database_path = VIDEO_UPLOAD_DIRECTORY / "pending-upload.sqlite3"
        st.sidebar.caption(
            "Upload videos from the same camera view. Edit data/video/zones.json "
            "to match its named areas."
        )
        patrol_date = st.sidebar.date_input(
            "Patrol date (UTC)",
            value=DEFAULT_PATROL_START_TIME.date(),
        )
        patrol_time = st.sidebar.time_input(
            "Patrol start (UTC)",
            value=DEFAULT_PATROL_START_TIME.time(),
        )
        clip_start = datetime.combine(
            patrol_date,
            patrol_time,
            tzinfo=timezone.utc,
        )
        uploaded_file = st.sidebar.file_uploader(
            "Choose a video clip",
            type=["avi", "mkv", "mov", "mp4", "webm"],
        )
        if uploaded_file is not None:
            try:
                (
                    uploaded_video_path,
                    database_path,
                    thumbnail_directory,
                ) = persist_uploaded_video(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                    VIDEO_UPLOAD_DIRECTORY,
                )
            except ValueError as error:
                st.sidebar.error(str(error))
                video_path = None
            else:
                video_path = uploaded_video_path
                st.sidebar.caption(f"Clip: {uploaded_file.name}")
                if st.sidebar.button("Process uploaded video", type="primary"):
                    with st.spinner(
                        "Sampling video, tracking objects, and captioning key frames..."
                        if GEMINI_API_KEY
                        else "Sampling video and tracking objects with YOLO..."
                    ):
                        result = run_video_pipeline(
                            video_path=uploaded_video_path,
                            database_path=database_path,
                            clip_start=clip_start,
                            captioner=GeminiFrameCaptioner() if GEMINI_API_KEY else None,
                            sample_interval_seconds=2.0,
                            caption_interval_seconds=10.0,
                            thumbnail_directory=thumbnail_directory,
                        )
                    st.session_state[_processed_database_key(database_path)] = True
                    st.session_state["dashboard_notice"] = (
                        f"Video processed: {len(result.frames)} frames, "
                        f"{len(result.events)} track events; "
                        f"{result.filtered_track_count} short track(s) filtered; "
                        f"{len(result.alerts)} alert(s)."
                    )
                    if result.caption_error:
                        st.session_state["caption_notice"] = (
                            "Gemini frame captions stopped after an API error; "
                            "detector-based captions were used for remaining frames. "
                            f"{result.caption_error}"
                        )
                    st.rerun()
        else:
            st.sidebar.caption("Upload a clip to process and index its frames.")

    if "dashboard_notice" in st.session_state:
        st.success(st.session_state.pop("dashboard_notice"))
    if "caption_notice" in st.session_state:
        st.warning(st.session_state.pop("caption_notice"))
    if GEMINI_API_KEY:
        st.sidebar.caption(
            "Gemini key-frame captions, summaries and evidence-based Q&A are "
            "available on request. Alert rules remain deterministic."
        )
    else:
        st.sidebar.caption(
            "Offline mode: YOLO captions, SQLite summaries and Q&A. No LLM calls."
        )

    # A bundled or previously-created database must not make a new dashboard
    # session look as if a patrol has already run. Results become visible only
    # after the user processes that clip in this session.
    has_processed_patrol = st.session_state.get(
        _processed_database_key(database_path), False
    )
    if not has_processed_patrol or not database_path.exists():
        frames: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
    else:
        frames, events, alerts = _read_database(database_path)

    metric_frames, metric_objects, metric_alerts = st.columns(3)
    metric_frames.metric("Frames", len(frames))
    metric_objects.metric("Tracked objects", len({event["track_id"] for event in events}))
    metric_alerts.metric("Alerts", len(alerts))
    if video_path is not None:
        playback_title = (
            "Sample video playback"
            if selected_input == "Sample drone video"
            else "Uploaded video playback"
        )
        st.subheader(playback_title)
        playback_path = (
            annotated_video_path
            if has_processed_patrol
            and annotated_video_path is not None
            and annotated_video_path.is_file()
            else video_path
        )
        st.video(playback_path.read_bytes(), format="video/mp4")
        if playback_path != video_path:
            st.caption(
                "Processed playback: red boxes mark tracked people, green boxes "
                "mark vehicles, and labels show track IDs."
            )
        elif selected_input == "Sample drone video":
            st.caption(
                "Process the clip to populate the dashboard. Tracked-person and "
                "vehicle overlays are available in Indexed Frames."
            )
        else:
            st.caption(
                "Green boxes mark vehicles and red boxes mark people on sampled "
                "thumbnails in Indexed Frames."
            )
        if selected_input == "Upload a video":
            st.caption(
                "Zone rectangles scale to this clip's dimensions. Update "
                "data/video/zones.json if the camera view or property areas differ."
            )
        st.divider()

    with st.container(border=True):
        agent_heading, agent_status = st.columns([4, 1])
        with agent_heading:
            st.subheader("AI Analyst Agent")
            st.caption(
                "Ask about objects, activity, time, or location. Answers use the "
                "stored patrol evidence; alert rules remain deterministic."
            )
        with agent_status:
            if GEMINI_API_KEY:
                st.markdown("**Gemini LLM**")
                st.caption("On demand")
            else:
                st.markdown("**Offline agent**")
                st.caption("SQLite tools")

        history_key = f"chat:{database_path}"
        chat_history = st.session_state.setdefault(history_key, [])
        for message in chat_history:
            with st.chat_message(message["role"]):
                warning, answer = _split_gemini_fallback(message["content"])
                if warning:
                    st.warning(warning)
                st.write(answer)

        with st.form(key=f"analyst-form:{database_path}"):
            question = st.text_input(
                "Ask the analyst",
                placeholder="What objects were near the gate after midnight?",
                label_visibility="collapsed",
                disabled=not events,
            )
            submitted = st.form_submit_button(
                "Ask the Analyst",
                type="primary",
                disabled=not events,
            )

        if not events:
            st.info("Process a video to ask questions about its indexed evidence.")
        elif submitted:
            if not question.strip():
                st.warning("Enter a question about this patrol.")
            else:
                chat_history.append({"role": "user", "content": question.strip()})
                with st.spinner(
                    "Querying patrol records with Gemini..."
                    if GEMINI_API_KEY
                    else "Searching the local patrol database..."
                ):
                    answer = _answer_question(database_path, question.strip())
                chat_history.append({"role": "assistant", "content": answer})
                st.rerun()

    st.subheader("Rule-based alerts")
    _render_alerts(alerts, events)
    if alerts:
        recommendation_key = f"recommendations:{database_path}"
        recommendation_warning_key = f"recommendation-warning:{database_path}"
        recommendation_button = (
            "Generate AI follow-up recommendations"
            if GEMINI_API_KEY
            else "Show rule-based follow-up recommendations"
        )
        if st.button(
            recommendation_button,
            key=f"recommend:{database_path}",
        ):
            if GEMINI_API_KEY:
                with st.spinner("Reviewing stored alerts with Gemini..."):
                    response = _answer_question(
                        database_path,
                        "Review the current alerts. For each alert, briefly "
                        "explain why it matters and suggest one proportionate, "
                        "non-confrontational verification step. Use get_alerts "
                        "and only the returned alert data.",
                    )
                warning, recommendation = _split_gemini_fallback(response)
                if warning:
                    st.session_state[recommendation_warning_key] = warning
                    recommendation = _format_offline_recommendations(alerts)
                else:
                    st.session_state.pop(recommendation_warning_key, None)
                st.session_state[recommendation_key] = recommendation
            else:
                st.session_state[recommendation_key] = (
                    _format_offline_recommendations(alerts)
                )

        if recommendation_warning_key in st.session_state:
            st.warning(st.session_state[recommendation_warning_key])
        if recommendation_key in st.session_state:
            st.markdown("**Suggested follow-up**")
            st.markdown(st.session_state[recommendation_key])

    st.divider()
    live_log_tab, frames_tab, summary_tab = st.tabs(
        ["Live Log", "Indexed Frames", "Video Summary"]
    )

    with live_log_tab:
        st.subheader("Observation log")
        log_events = [
            event
            for event in events
            if event["event_type"] in ("first_seen", "zone_change", "observation")
        ]
        if log_events:
            for event in reversed(log_events):
                st.markdown(f"- {format_event_log(_event_from_row(event))}")
            st.caption(
                "Entries show one detected track/zone visit and its detector "
                "score. Colors and vehicle make/model are not inferred."
            )
        else:
            st.info("No object observations are stored for this input.")

    with frames_tab:
        st.subheader("Indexed frames")
        _render_indexed_frames(database_path, frames, events)

    with summary_tab:
        st.subheader("Patrol summary")
        summary_key = f"summary:{database_path}"
        if st.button("Generate or refresh summary", disabled=not events):
            with st.spinner(
                "Summarizing the stored event timeline with Gemini..."
                if GEMINI_API_KEY
                else "Summarizing locally from the stored event timeline..."
            ):
                st.session_state[summary_key] = _run_summary(database_path)
        if summary_key in st.session_state:
            summary_warning, summary = _split_gemini_fallback(
                st.session_state[summary_key]
            )
            if summary_warning:
                st.warning(summary_warning)
            st.write(summary)
        elif not events:
            st.info("Process a patrol before generating a summary.")
        else:
            st.caption("Generate a one-sentence summary from the stored event timeline.")


main()
