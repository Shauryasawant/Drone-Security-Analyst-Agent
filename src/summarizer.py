"""Generate one-sentence patrol summaries from stored event timelines."""

import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from src.agent import (
    MissingAPIKeyError,
    MistralServiceError,
    complete_with_retries,
    create_mistral_client,
)
from src.config import GEMINI_MODEL, MISTRAL_MODEL
from src.gemini import (
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    create_gemini_client,
    generate_content_with_retries,
)
from src.event_utils import format_event_log
from src.schema import Event
from src.store import SQLiteStore


LOGGER = logging.getLogger(__name__)
LONG_VIDEO_MINUTES = 5


def summarize_offline(store: SQLiteStore) -> str:
    """Create a factual one-sentence summary from local patrol records."""
    events = store.query_events()
    if not events:
        return "No object events are recorded for this patrol."

    object_count = len({event["track_id"] for event in events})
    zones = sorted({event["zone"].replace("_", " ") for event in events})
    zone_summary = ", ".join(zones)
    alerts = store.query_alerts()
    alert_count = len(alerts)
    alert_word = "alert" if alert_count == 1 else "alerts"
    return (
        f"The patrol recorded {len(events)} observations of {object_count} tracked "
        f"objects across {zone_summary}, with {alert_count} rule-based {alert_word}."
    )


class VideoSummarizer:
    """Summarize short timelines directly and long ones in two stages."""

    def __init__(
        self,
        store: SQLiteStore,
        client: Any | None = None,
        api_key: str | None = None,
    ):
        self.store = store
        self.client = client
        self.api_key = api_key

    def summarize(self) -> str:
        """Read stored events and return a one-sentence Mistral summary."""
        events = self.store.query_events()
        if not events:
            return "No object events are recorded for this patrol."

        timeline_by_minute: dict[str, list[str]] = defaultdict(list)
        for row in events:
            event = Event(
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
            timestamp = self._parse_timestamp(event.timestamp)
            minute = timestamp.strftime("%Y-%m-%d %H:%M UTC")
            timeline_by_minute[minute].append(format_event_log(event))

        try:
            client = self.client or create_mistral_client(self.api_key)
            if len(timeline_by_minute) > LONG_VIDEO_MINUTES:
                minute_summaries = [
                    self._summarize_text(
                        client,
                        f"Events from {minute}:\n" + "\n".join(lines),
                        "Write one short factual sentence summarizing this minute's patrol events.",
                    )
                    for minute, lines in timeline_by_minute.items()
                ]
                timeline = "\n".join(minute_summaries)
                prompt = (
                    "Write one sentence summarizing the patrol using only these "
                    f"minute summaries:\n{timeline}"
                )
                return self._summarize_text(
                    client,
                    prompt,
                    "Summarize the patrol in one sentence using only the supplied facts.",
                )

            timeline = "\n".join(
                f"{minute}: {line}"
                for minute, lines in timeline_by_minute.items()
                for line in lines
            )
            return self._summarize_text(
                client,
                timeline,
                "Write one factual sentence summarizing the patrol using only this event timeline.",
            )
        except MistralServiceError:
            LOGGER.exception("Mistral video summary request failed.")
            return "Video summary is temporarily unavailable. Please try again later."
        except MissingAPIKeyError as error:
            LOGGER.warning("%s", error)
            return "Video summary is unavailable because MISTRAL_API_KEY is not configured."

    @staticmethod
    def _parse_timestamp(value: str) -> datetime:
        """Parse an ISO-8601 timestamp and return it in UTC."""
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("Timestamps must include a timezone.")
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _summarize_text(client: Any, timeline: str, instruction: str) -> str:
        """Make a single summary request and read its text response."""
        response = complete_with_retries(
            client,
            model=MISTRAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You summarize security patrol events accurately and concisely.",
                },
                {"role": "user", "content": f"{instruction}\n\n{timeline}"},
            ],
        )
        content = response.choices[0].message.content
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


class GeminiVideoSummarizer:
    """Create a concise Gemini summary from the stored event timeline."""

    def __init__(
        self,
        store: SQLiteStore,
        client: Any | None = None,
        api_key: str | None = None,
    ):
        self.store = store
        self.client = client
        self.api_key = api_key

    def summarize(self) -> str:
        """Summarize short timelines directly and long ones hierarchically."""
        events = self.store.query_events()
        if not events:
            return "No object events are recorded for this patrol."

        timeline_by_minute: dict[str, list[str]] = defaultdict(list)
        for row in events:
            event = Event(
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
            minute = VideoSummarizer._parse_timestamp(event.timestamp).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            timeline_by_minute[minute].append(format_event_log(event))

        try:
            client = self.client or create_gemini_client(self.api_key)
            if len(timeline_by_minute) > LONG_VIDEO_MINUTES:
                minute_summaries = [
                    self._summarize_text(
                        client,
                        f"Events from {minute}:\n" + "\n".join(lines),
                        "Write one short factual sentence summarizing this minute's patrol events.",
                    )
                    for minute, lines in timeline_by_minute.items()
                ]
                minute_timeline = "\n".join(minute_summaries)
                prompt = (
                    "Write one sentence summarizing the patrol using only these "
                    f"minute summaries:\n{minute_timeline}"
                )
                return self._summarize_text(
                    client,
                    prompt,
                    "Summarize the patrol in one sentence using only the supplied facts.",
                )

            timeline = "\n".join(
                f"{minute}: {line}"
                for minute, lines in timeline_by_minute.items()
                for line in lines
            )
            return self._summarize_text(
                client,
                timeline,
                "Write one factual sentence summarizing the patrol using only this event timeline.",
            )
        except GeminiServiceError as error:
            LOGGER.warning("Gemini video summary request failed: %s", error)
            return (
                f"Gemini unavailable: {error}\n\n"
                f"Local summary:\n{summarize_offline(self.store)}"
            )
        except MissingGeminiAPIKeyError as error:
            LOGGER.warning("%s", error)
            return (
                f"Gemini unavailable: {error}\n\n"
                f"Local summary:\n{summarize_offline(self.store)}"
            )

    @staticmethod
    def _summarize_text(client: Any, timeline: str, instruction: str) -> str:
        """Request one concise summary based only on the supplied timeline."""
        response = generate_content_with_retries(
            client,
            model=GEMINI_MODEL,
            contents=f"{instruction}\n\n{timeline}",
        )
        summary = getattr(response, "text", None)
        if not isinstance(summary, str) or not summary.strip():
            raise GeminiServiceError("Gemini returned an empty summary.")
        return summary.strip()
