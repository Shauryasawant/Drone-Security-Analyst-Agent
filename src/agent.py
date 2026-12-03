"""Database-backed question answering with Mistral function calling."""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx2
from mistralai.client.errors import MistralError, NoResponseError

from google.genai import types

from src.config import GEMINI_MODEL, MISTRAL_API_KEY, MISTRAL_MODEL
from src.gemini import (
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    create_gemini_client,
    generate_content_with_retries,
)
from src.event_utils import format_event_log, summarize_objects
from src.schema import Event
from src.store import SQLiteStore


LOGGER = logging.getLogger(__name__)
MAX_TOOL_ROUNDS = 5
MAX_MISTRAL_ATTEMPTS = 3

SYSTEM_PROMPT = """You are a drone security analyst answering questions about one
property patrol. Use the provided tools before making factual claims. Base every
answer only on returned tool results. If the results do not contain the answer,
say that the patrol data does not contain it. Video events are YOLO track
candidates, not verified identities. Do not claim a vehicle make, color, intent,
or behavior unless the stored records explicitly support it."""

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "query_by_time",
            "description": "Find observed objects within an ISO-8601 time range. Omit both times to search all stored events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "Inclusive ISO-8601 start time."},
                    "end": {"type": "string", "description": "Inclusive ISO-8601 end time."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_by_object",
            "description": "Find all events for an object type, optionally matching attribute values.",
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "description": "Object type, such as truck or person."},
                    "attributes": {
                        "type": "object",
                        "description": "Optional exact attribute filters, such as color: blue.",
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["type"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_by_zone",
            "description": "Find all object events recorded in a named zone.",
            "parameters": {
                "type": "object",
                "properties": {"zone": {"type": "string"}},
                "required": ["zone"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_entries",
            "description": "Count distinct visits for an object type, track ID, or descriptive name.",
            "parameters": {
                "type": "object",
                "properties": {"object": {"type": "string"}},
                "required": ["object"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alerts",
            "description": "Return all persisted rule-based security alerts.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


class MissingAPIKeyError(RuntimeError):
    """Raised when a live Mistral request has no configured API key."""


class MistralServiceError(RuntimeError):
    """Raised when a Mistral request fails after the supported retries."""


def create_mistral_client(api_key: str | None = None) -> Any:
    """Create the official SDK client only when a live call is requested."""
    resolved_key = api_key or MISTRAL_API_KEY
    if not resolved_key:
        raise MissingAPIKeyError("Set MISTRAL_API_KEY to enable Mistral features.")

    from mistralai.client import Mistral

    return Mistral(api_key=resolved_key)


def complete_with_retries(client: Any, **request: Any) -> Any:
    """Retry transient SDK and network errors, then report a clear failure."""
    for attempt in range(MAX_MISTRAL_ATTEMPTS):
        try:
            return client.chat.complete(**request)
        except (
            MistralError,
            NoResponseError,
            httpx2.TransportError,
            TimeoutError,
            ConnectionError,
        ) as error:
            retryable = not isinstance(error, MistralError) or (
                error.status_code == 429 or error.status_code >= 500
            )
            if not retryable:
                raise MistralServiceError(
                    "Mistral rejected the request. Check the model and request settings."
                ) from error
            if attempt + 1 == MAX_MISTRAL_ATTEMPTS:
                raise MistralServiceError(
                    "Mistral did not respond after several attempts."
                ) from error
            time.sleep(2**attempt)

    raise MistralServiceError("Mistral request failed unexpectedly.")


class OfflineDroneSecurityAgent:
    """Answer common patrol questions with deterministic SQLite queries."""

    def __init__(self, store: SQLiteStore):
        self.store = store

    def ask(self, question: str) -> str:
        """Answer supported object, zone, time, count, and alert questions locally."""
        normalized_question = question.casefold()
        events = self.store.query_events()

        if self._is_make_model_question(normalized_question):
            return (
                "The stored SQLite records do not identify vehicle makes or "
                "models. Enable Gemini visual Q&A to review the indexed frames."
            )
        if "alert" in normalized_question:
            return self._format_alerts(self.store.query_alerts())
        if not events:
            return (
                "The patrol database contains no event records. "
                "Process a video before asking about its activity."
            )

        if "object" in normalized_question and any(
            word in normalized_question for word in ("what", "which", "all")
        ):
            return self._summarize_objects(events)

        object_type = self._find_object_type(normalized_question, events)
        zone = self._find_zone(normalized_question, events)
        matching_events = events
        if object_type is not None:
            matching_events = [
                event
                for event in matching_events
                if event["object_type"] == object_type
            ]
        if zone is not None:
            matching_events = [
                event for event in matching_events if event["zone"] == zone
            ]
        if "after midnight" in normalized_question:
            matching_events = [
                event
                for event in matching_events
                if int(event["timestamp"][11:13]) < 6
            ]
        requested_time = re.search(r"\b([01]\d|2[0-3]):([0-5]\d)\b", normalized_question)
        if requested_time:
            time_text = requested_time.group()
            matching_events = [
                event
                for event in matching_events
                if event["timestamp"][11:16] == time_text
            ]

        if object_type is None and zone is None and not (
            "after midnight" in normalized_question or requested_time
        ):
            return (
                "Offline Q&A supports object, zone, time, entry-count, and alert "
                "questions. Try “Show all truck events” or “Was anyone at the "
                "gate after midnight?”"
            )

        if any(word in normalized_question for word in ("count", "how many", "entries")):
            summaries = summarize_objects(
                [self._event_model(event) for event in matching_events]
            )
            total_entries = sum(item.count_entries for item in summaries.values())
            label = object_type or "matching object"
            entry_word = "entry" if total_entries == 1 else "entries"
            return f"The local event data records {total_entries} {label} {entry_word}."

        if not matching_events:
            return "The patrol database has no matching event records."

        return "\n".join(self._format_event(event) for event in matching_events)

    @staticmethod
    def _is_make_model_question(question: str) -> bool:
        """Recognize requests that need visual evidence instead of event fields."""
        asks_for_vehicle_detail = re.search(r"\b(brand|make|model)\b", question)
        mentions_vehicle = re.search(
            r"\b(car|truck|bus|motorcycle|vehicle|automobile|suv|van)s?\b",
            question,
        )
        return bool(asks_for_vehicle_detail and mentions_vehicle)

    @staticmethod
    def _find_object_type(
        question: str, events: list[dict[str, Any]]
    ) -> str | None:
        """Find a recorded object type mentioned in the question."""
        object_types = sorted({event["object_type"] for event in events})
        for object_type in object_types:
            plural = "people" if object_type == "person" else f"{object_type}s"
            if re.search(rf"\b{re.escape(object_type)}\b", question) or re.search(
                rf"\b{re.escape(plural)}\b", question
            ):
                return object_type
        return None

    @staticmethod
    def _find_zone(question: str, events: list[dict[str, Any]]) -> str | None:
        """Find a recorded zone, accepting short names such as “gate”."""
        for zone in sorted({event["zone"] for event in events}):
            readable_zone = zone.replace("_", " ")
            if readable_zone in question or (
                zone == "main_gate" and re.search(r"\bgate\b", question)
            ):
                return zone
        return None

    @staticmethod
    def _summarize_objects(events: list[dict[str, Any]]) -> str:
        """Count distinct detector tracks rather than lifecycle log rows."""
        if not events:
            return "The patrol database contains no object observations."
        tracks_by_type: dict[str, set[str]] = {}
        for event in events:
            tracks_by_type.setdefault(event["object_type"], set()).add(
                event["track_id"]
            )
        details = ", ".join(
            f"{object_type}: {len(track_ids)} tracked candidate(s)"
            for object_type, track_ids in sorted(tracks_by_type.items())
        )
        return f"Recorded YOLO candidates by type: {details}."

    def _format_event(self, row: dict[str, Any]) -> str:
        return format_event_log(self._event_model(row))

    @staticmethod
    def _event_model(row: dict[str, Any]) -> Event:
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

    @staticmethod
    def _format_alerts(alerts: list[dict[str, Any]]) -> str:
        if not alerts:
            return "The patrol database contains no alerts."
        return "\n".join(
            f"{alert['severity'].upper()}: {alert['reason']} "
            f"at {alert['zone'].replace('_', ' ')} ({alert['timestamp']})."
            for alert in alerts
        )


class DroneSecurityAgent:
    """Expose deterministic SQLite queries as tools to the Mistral model."""

    def __init__(
        self,
        store: SQLiteStore,
        client: Any | None = None,
        api_key: str | None = None,
    ):
        self.store = store
        self.client = client
        self.api_key = api_key

    def query_by_time(
        self, start: str | None = None, end: str | None = None
    ) -> list[dict[str, Any]]:
        """Return event rows in the selected time range."""
        return self.store.query_events(start_time=start, end_time=end)

    def query_by_object(
        self, object_type: str, attributes: dict[str, str] | None = None
    ) -> list[dict[str, Any]]:
        """Return events for an object type, optionally filtered by attributes."""
        events = self.store.query_events(object_type=object_type.casefold())
        if not attributes:
            return events
        return [
            event
            for event in events
            if all(
                str(event["attributes"].get(key, "")).casefold() == value.casefold()
                for key, value in attributes.items()
            )
        ]

    def query_by_zone(self, zone: str) -> list[dict[str, Any]]:
        """Return event rows in a zone."""
        return self.store.query_events(zone=zone)

    def count_entries(self, object_name: str) -> dict[str, Any]:
        """Count visits for matching object tracks using the shared summary logic."""
        name = object_name.casefold()
        matching_events = []
        for row in self.store.query_events():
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
            searchable = " ".join(
                (
                    event.object_type,
                    event.track_id,
                    str(event.attributes),
                )
            ).casefold()
            if name in searchable:
                matching_events.append(event)

        summaries = summarize_objects(matching_events)
        return {
            "object": object_name,
            "count_entries": sum(item.count_entries for item in summaries.values()),
            "tracks": [
                {
                    "track_id": summary.track_id,
                    "object_type": summary.object_type,
                    "display_name": summary.display_name,
                    "count_entries": summary.count_entries,
                    "zones_visited": list(summary.zones_visited),
                }
                for summary in summaries.values()
            ],
        }

    def get_alerts(self) -> list[dict[str, Any]]:
        """Return persisted deterministic alerts."""
        return self.store.query_alerts()

    def ask(self, question: str) -> str:
        """Answer a question by retrieving supporting facts from SQLite tools."""
        try:
            return self._ask_with_tools(question)
        except MissingAPIKeyError as error:
            LOGGER.warning("%s", error)
            return "Q&A is unavailable because MISTRAL_API_KEY is not configured."
        except MistralServiceError:
            LOGGER.exception("Mistral Q&A request failed.")
            return "Mistral is temporarily unavailable. Please try again later."

    def _local_answer_without_tool_call(self, question: str) -> str:
        """Use deterministic SQLite tools when the model skips function calling."""
        local_answer = OfflineDroneSecurityAgent(self.store).ask(question)
        return (
            "The model answered without querying the patrol database. "
            f"Local SQLite lookup:\n{local_answer}"
        )

    def _ask_with_tools(self, question: str) -> str:
        client = self.client or create_mistral_client(self.api_key)
        messages: list[Any] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        received_tool_result = False

        for _ in range(MAX_TOOL_ROUNDS):
            response = complete_with_retries(
                client,
                model=MISTRAL_MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )
            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls or []
            if not tool_calls:
                if not received_tool_result:
                    return self._local_answer_without_tool_call(question)
                return self._message_text(assistant_message.content)

            messages.append(assistant_message)
            for tool_call in tool_calls:
                arguments = self._decode_arguments(tool_call.function.arguments)
                result = self._run_tool(tool_call.function.name, arguments)
                messages.append(
                    {
                        "role": "tool",
                        "name": tool_call.function.name,
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, default=str),
                    }
                )
                received_tool_result = True

        return "I couldn't complete the database lookup. Please try a narrower question."

    def _run_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch a model-requested function to a local database query."""
        if name == "query_by_time":
            return self.query_by_time(arguments.get("start"), arguments.get("end"))
        if name == "query_by_object":
            return self.query_by_object(
                arguments["type"], arguments.get("attributes")
            )
        if name == "query_by_zone":
            return self.query_by_zone(arguments["zone"])
        if name == "count_entries":
            return self.count_entries(arguments["object"])
        if name == "get_alerts":
            return self.get_alerts()
        return {"error": f"Unknown tool: {name}"}

    @staticmethod
    def _decode_arguments(arguments: str | dict[str, Any]) -> dict[str, Any]:
        """Parse SDK tool arguments and ensure they are a JSON object."""
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        return parsed

    @staticmethod
    def _message_text(content: Any) -> str:
        """Read plain text from the SDK's supported content shapes."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text = [
                part.get("text", "")
                if isinstance(part, dict)
                else getattr(part, "text", "")
                for part in content
            ]
            return "".join(text)
        return ""


class GeminiDroneSecurityAgent(DroneSecurityAgent):
    """Answer patrol questions with Gemini and local SQLite function tools."""

    def ask(self, question: str) -> str:
        """Return a grounded answer after Gemini queries the local database."""
        try:
            if OfflineDroneSecurityAgent._is_make_model_question(
                question.casefold()
            ):
                return self._ask_about_vehicle_make_model(question)
            return self._ask_with_gemini_tools(question)
        except MissingGeminiAPIKeyError as error:
            LOGGER.warning("%s", error)
            return "Q&A is unavailable because GEMINI_API_KEY is not configured."
        except GeminiServiceError as error:
            LOGGER.warning("Gemini Q&A request failed: %s", error)
            local_answer = OfflineDroneSecurityAgent(self.store).ask(question)
            return (
                f"Gemini unavailable: {error}\n\n"
                f"Local SQLite result:\n{local_answer}"
            )

    def _ask_about_vehicle_make_model(self, question: str) -> str:
        """Ask Gemini about make/model only after retrieving indexed vehicle frames."""
        vehicle_types = {"car", "truck", "bus", "motorcycle"}
        mentioned_vehicle_types = {
            vehicle_type
            for vehicle_type in vehicle_types
            if re.search(rf"\b{vehicle_type}s?\b", question.casefold())
        }
        if mentioned_vehicle_types:
            vehicle_types = mentioned_vehicle_types
        events = [
            event
            for event in self.store.query_events()
            if event["object_type"] in vehicle_types
        ]
        if not events:
            return "The patrol database contains no vehicle observations to inspect."

        frames_by_id = {
            frame["frame_id"]: frame
            for vehicle_type in vehicle_types
            for frame in self.store.query_frames(object_type=vehicle_type)
        }
        for vehicle_type in vehicle_types:
            for frame in self.store.search_frames(vehicle_type):
                frames_by_id[frame["frame_id"]] = frame
        frames = [
            frame
            for frame in sorted(
                frames_by_id.values(),
                key=lambda item: (item["timestamp"], item["frame_id"]),
            )
            if frame["thumbnail_path"]
        ]
        image_frames = _select_visual_evidence_frames(frames)
        if not image_frames:
            return (
                "Vehicle events are recorded, but the patrol database has no "
                "saved vehicle-frame thumbnails to inspect."
            )

        prompt_lines = [
            "Answer the user's vehicle make/model question only from the attached "
            "indexed video frames. Frames are aerial views and may be too small "
            "for identification. If the make or model is not clearly supported, "
            "say that it cannot be identified confidently; never guess. If you "
            "offer a possible identification, label it tentative and explain the "
            "visible evidence briefly.",
            f"User question: {question}",
            "Attached indexed frames:",
        ]
        image_parts: list[Any] = []
        for index, frame in enumerate(image_frames, start=1):
            prompt_lines.append(
                f"{index}. {frame['timestamp']} in {frame['zone']} "
                f"(frame {frame['frame_id']})."
            )
            image_path = Path(frame["thumbnail_path"])
            if not image_path.is_file():
                return (
                    "A saved vehicle-frame thumbnail is missing. Reprocess the "
                    "video to restore visual evidence for this question."
                )
            suffix = image_path.suffix.casefold()
            mime_type = "image/png" if suffix == ".png" else "image/jpeg"
            image_parts.append(
                types.Part.from_bytes(
                    data=image_path.read_bytes(),
                    mime_type=mime_type,
                )
            )

        client = self.client or create_gemini_client(self.api_key)
        response = generate_content_with_retries(
            client,
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_text(text="\n".join(prompt_lines)),
                *image_parts,
            ],
            config=types.GenerateContentConfig(temperature=0.1),
        )
        answer = getattr(response, "text", None)
        if not isinstance(answer, str) or not answer.strip():
            return (
                "The vehicle make or model cannot be identified confidently "
                "from the saved aerial frames."
            )
        return answer.strip()

    def _ask_with_gemini_tools(self, question: str) -> str:
        client = self.client or create_gemini_client(self.api_key)
        contents: list[Any] = [
            types.Content(role="user", parts=[types.Part(text=question)])
        ]
        config = _gemini_tool_config()
        received_tool_result = False

        for _ in range(MAX_TOOL_ROUNDS):
            response = generate_content_with_retries(
                client,
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            candidates = response.candidates or []
            if not candidates or candidates[0].content is None:
                raise GeminiServiceError("Gemini returned no answer content.")

            model_content = candidates[0].content
            function_calls = [
                part.function_call
                for part in model_content.parts or []
                if part.function_call is not None
            ]
            if not function_calls:
                if not received_tool_result:
                    return self._local_answer_without_tool_call(question)
                answer = _gemini_response_text(response, model_content)
                return answer or "The patrol data did not contain a text answer."

            contents.append(model_content)
            for function_call in function_calls:
                arguments = self._decode_arguments(
                    dict(function_call.args or {})
                )
                result = self._run_tool(function_call.name, arguments)
                safe_result = json.loads(json.dumps(result, default=str))
                function_response = types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": safe_result},
                )
                contents.append(
                    types.Content(role="user", parts=[function_response])
                )
                received_tool_result = True

        return "I couldn't complete the database lookup. Please try a narrower question."


def _gemini_tool_config() -> Any:
    """Convert shared tool definitions to the official Gemini SDK types."""
    declarations = []
    for tool in TOOL_DEFINITIONS:
        function = tool["function"]
        parameters = json.loads(json.dumps(function["parameters"]))
        parameters.pop("additionalProperties", None)
        properties = parameters.get("properties", {})
        for property_schema in properties.values():
            if property_schema.get("type") == "object":
                property_schema.pop("additionalProperties", None)
        if function["name"] == "query_by_object":
            properties["attributes"]["properties"] = {
                name: {"type": "string"}
                for name in ("color", "make_model", "class_name", "description")
            }
        declarations.append(
            types.FunctionDeclaration(
                name=function["name"],
                description=function["description"],
                parameters_json_schema=parameters,
            )
        )
    return types.GenerateContentConfig(
        system_instruction=(
            SYSTEM_PROMPT
            + "\nFor questions about alerts or follow-up actions, use get_alerts. "
            "Recommendations must be proportionate, non-confrontational, and "
            "based only on returned alert details."
        ),
        tools=[types.Tool(function_declarations=declarations)],
    )


def _gemini_response_text(response: Any, content: Any) -> str:
    """Extract plain text from the official response or its candidate parts."""
    response_text = getattr(response, "text", None)
    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()
    return "".join(
        part.text
        for part in content.parts or []
        if isinstance(getattr(part, "text", None), str)
    ).strip()


def _select_visual_evidence_frames(
    frames: list[dict[str, Any]],
    maximum_frames: int = 3,
) -> list[dict[str, Any]]:
    """Choose a few frames spread across the vehicle's recorded appearances."""
    if maximum_frames <= 0:
        raise ValueError("maximum_frames must be greater than zero.")
    if len(frames) <= maximum_frames:
        return frames
    if maximum_frames == 1:
        return [frames[len(frames) // 2]]

    last_index = len(frames) - 1
    selected_indices = {
        round(index * last_index / (maximum_frames - 1))
        for index in range(maximum_frames)
    }
    return [frames[index] for index in sorted(selected_indices)]
