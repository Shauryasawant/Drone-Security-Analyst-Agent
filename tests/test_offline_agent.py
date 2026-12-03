"""Tests for local question answering that does not call an LLM."""

from pathlib import Path

from src.agent import OfflineDroneSecurityAgent
from src.store import SQLiteStore


def test_offline_agent_answers_object_and_after_midnight_questions(
    patrol_database: Path,
) -> None:
    store = SQLiteStore(patrol_database)
    try:
        agent = OfflineDroneSecurityAgent(store)

        truck_answer = agent.ask("Show all truck events.")
        gate_answer = agent.ask("Was anyone at the gate after midnight?")
        object_answer = agent.ask("What objects were in the video?")

        assert truck_answer.count("Blue Ford F150 detected") == 2
        assert (
            "YOLO person candidate #01 detected at main gate, "
            "00:01:00 (detector score 0.95)."
            in gate_answer
        )
        assert "23:58" not in gate_answer
        assert "truck:" in object_answer
        assert "person:" in object_answer
    finally:
        store.close()
