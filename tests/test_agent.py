"""Tests for local Q&A tools and mocked Mistral tool calling."""

import json
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import httpx2

from src.agent import (
    DroneSecurityAgent,
    GeminiDroneSecurityAgent,
    OfflineDroneSecurityAgent,
)
from src.schema import Event
from src.store import SQLiteStore


class MockChat:
    """Return queued chat responses and retain requests for assertions."""

    def __init__(self, responses: list[Any]):
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def complete(self, **request: Any) -> Any:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class MockModels:
    """Return queued Gemini responses and retain requests for assertions."""

    def __init__(self, responses: list[Any]):
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, **request: Any) -> Any:
        self.requests.append(request)
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def response(message: Any) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def gemini_response(
    text: str | None = None,
    function_call: Any | None = None,
) -> Any:
    part = SimpleNamespace(function_call=function_call, text=text)
    content = SimpleNamespace(parts=[part])
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)],
        text=text,
    )


def test_query_tools_return_database_results(patrol_database: Path) -> None:
    database_path = patrol_database
    store = SQLiteStore(database_path)
    try:
        agent = DroneSecurityAgent(store)

        timed = agent.query_by_time(
            "2026-06-19T23:00:00Z", "2026-06-19T23:59:59Z"
        )
        trucks = agent.query_by_object("truck", {"color": "BLUE"})
        gate = agent.query_by_zone("main_gate")
        count = agent.count_entries("truck")
        alerts = agent.get_alerts()

        assert [event["frame_id"] for event in timed] == [
            "frame-001",
            "frame-002",
            "frame-003",
        ]
        assert len(trucks) == 2
        assert all(event["attributes"]["color"] == "blue" for event in trucks)
        assert len(gate) == 4
        assert count["count_entries"] == 2
        assert count["tracks"][0]["track_id"] == "truck-blue-f150-01"
        assert any("restricted zone" in alert["reason"] for alert in alerts)
    finally:
        store.close()


def test_agent_calls_tool_then_uses_its_result(patrol_database: Path) -> None:
    database_path = patrol_database
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="query_by_object",
            arguments='{"type":"truck","attributes":{"color":"blue"}}',
        ),
    )
    chat = MockChat(
        [
            response(
                SimpleNamespace(content=None, tool_calls=[tool_call])
            ),
            response(
                SimpleNamespace(
                    content="The blue Ford F150 was seen entering twice.",
                    tool_calls=None,
                )
            ),
        ]
    )
    store = SQLiteStore(database_path)
    try:
        answer = DroneSecurityAgent(store, client=SimpleNamespace(chat=chat)).ask(
            "Show all truck events."
        )

        assert answer == "The blue Ford F150 was seen entering twice."
        assert chat.requests[0]["tools"]
        second_messages = chat.requests[1]["messages"]
        tool_result = json.loads(second_messages[-1]["content"])
        assert len(tool_result) == 2
        assert second_messages[-1]["role"] == "tool"
    finally:
        store.close()


def test_agent_does_not_answer_without_a_tool_result(tmp_path: Path) -> None:
    chat = MockChat(
        [response(SimpleNamespace(content="There was a visitor.", tool_calls=None))]
    )
    store = SQLiteStore(tmp_path / "empty.sqlite")
    try:
        answer = DroneSecurityAgent(store, client=SimpleNamespace(chat=chat)).ask(
            "Was there a visitor?"
        )
        assert "Local SQLite lookup:" in answer
        assert "no event records" in answer
    finally:
        store.close()


def test_agent_shows_graceful_message_after_transient_errors(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr("src.agent.time.sleep", lambda _: None)
    chat = MockChat(
        [
            httpx2.ConnectError("network unavailable"),
            httpx2.ConnectError("network unavailable"),
            httpx2.ConnectError("network unavailable"),
        ]
    )
    store = SQLiteStore(tmp_path / "empty.sqlite")
    try:
        answer = DroneSecurityAgent(store, client=SimpleNamespace(chat=chat)).ask(
            "What happened?"
        )
        assert answer == "Mistral is temporarily unavailable. Please try again later."
        assert len(chat.requests) == 3
    finally:
        store.close()


def test_gemini_agent_calls_sqlite_tool_before_answering(
    patrol_database: Path,
) -> None:
    database_path = patrol_database
    function_call = SimpleNamespace(
        name="query_by_object",
        args={"type": "truck", "attributes": {"color": "blue"}},
    )
    models = MockModels(
        [
            gemini_response(function_call=function_call),
            gemini_response("The blue Ford F150 entered twice."),
        ]
    )
    store = SQLiteStore(database_path)
    try:
        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("Show all blue truck events.")

        assert answer == "The blue Ford F150 entered twice."
        assert models.requests[0]["model"] == "gemini-3.5-flash-lite"
        declarations = models.requests[0]["config"].tools[0].function_declarations
        assert {item.name for item in declarations} >= {
            "query_by_object",
            "get_alerts",
        }
        object_query = next(
            item for item in declarations if item.name == "query_by_object"
        )
        assert "color" in object_query.parameters_json_schema["properties"][
            "attributes"
        ]["properties"]
        tool_result = models.requests[1]["contents"][-1]
        assert tool_result.role == "user"
        assert len(tool_result.parts[0].function_response.response["result"]) == 2
    finally:
        store.close()


def test_gemini_agent_falls_back_to_local_lookup_if_it_skips_tools(
    tmp_path: Path,
) -> None:
    models = MockModels([gemini_response("A person was at the gate.")])
    store = SQLiteStore(tmp_path / "empty.sqlite")
    try:
        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("Was anyone at the gate?")

        assert "Local SQLite lookup:" in answer
        assert "no event records" in answer
        assert "A person was at the gate." not in answer
    finally:
        store.close()


def test_gemini_agent_answers_from_local_records_if_it_skips_tools(
    patrol_database: Path,
) -> None:
    models = MockModels([gemini_response("I don't know.")])
    store = SQLiteStore(patrol_database)
    try:
        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("What objects were in the video?")

        assert "Local SQLite lookup:" in answer
        assert "truck: 1 tracked candidate(s)" in answer
        assert "person: 2 tracked candidate(s)" in answer
    finally:
        store.close()


def test_gemini_agent_uses_indexed_vehicle_images_for_make_model_question(
    tmp_path: Path,
) -> None:
    thumbnail = tmp_path / "car-frame.jpg"
    thumbnail.write_bytes(b"mocked jpeg bytes")
    models = MockModels(
        [
            gemini_response(
                "The make and model cannot be identified confidently from this "
                "aerial frame."
            )
        ]
    )
    store = SQLiteStore(tmp_path / "visual-agent.sqlite")
    try:
        store.add_frame(
            "car-frame-001",
            "2026-06-20T12:00:00Z",
            "driveway",
            "Detected 1 car.",
            str(thumbnail),
        )
        store.add_event(
            Event(
                timestamp="2026-06-20T12:00:00Z",
                frame_id="car-frame-001",
                object_type="car",
                attributes={"class_name": "car"},
                zone="driveway",
                confidence=0.9,
                track_id="car-1",
                source="video",
            )
        )

        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("Can you identify the car brand and model?")

        assert "cannot be identified confidently" in answer
        assert len(models.requests) == 1
        request = models.requests[0]
        assert "car brand and model" in request["contents"][0].text
        assert "never guess" in request["contents"][0].text
        assert "car-frame-001" in request["contents"][0].text
        assert len(request["contents"]) == 2
        assert request["contents"][1].inline_data.data == b"mocked jpeg bytes"
    finally:
        store.close()


def test_offline_agent_does_not_invent_vehicle_make_or_model(
    patrol_database: Path,
) -> None:
    store = SQLiteStore(patrol_database)
    try:
        answer = OfflineDroneSecurityAgent(store).ask("What brand is the truck?")

        assert "do not identify vehicle makes or models" in answer
    finally:
        store.close()


def test_gemini_agent_handles_rate_limits_after_retries(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from google.genai.errors import APIError

    monkeypatch.setattr("src.gemini.time.sleep", lambda _: None)
    models = MockModels([APIError(429, {}), APIError(429, {}), APIError(429, {})])
    store = SQLiteStore(tmp_path / "empty.sqlite")
    try:
        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("What happened?")

        assert "Gemini rate limit or free-tier quota" in answer
        assert "Local SQLite result:" in answer
        assert "no event records" in answer
        assert len(models.requests) == 3
    finally:
        store.close()


def test_gemini_agent_shows_provider_detail_for_bad_request(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from google.genai.errors import APIError

    monkeypatch.setattr("src.gemini.GEMINI_API_KEY", "sensitive-test-key")
    models = MockModels(
        [
            APIError(
                400,
                {
                    "error": {
                        "message": (
                            "Function response role must be user; "
                            "provided key sensitive-test-key."
                        )
                    }
                },
            )
        ]
    )
    store = SQLiteStore(tmp_path / "empty.sqlite")
    try:
        answer = GeminiDroneSecurityAgent(
            store, client=SimpleNamespace(models=models)
        ).ask("What happened?")

        assert "Gemini rejected the request (HTTP 400)" in answer
        assert "Function response role must be user;" in answer
        assert "sensitive-test-key" not in answer
        assert "[redacted]" in answer
        assert "Local SQLite result:" in answer
    finally:
        store.close()
