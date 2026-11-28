"""Saved agent state: safe package versions and restricted loading."""
import asyncio
from dataclasses import dataclass
from importlib.metadata import version

import pytest

from agent.runtime import ToolExecutionRecord
from storage.checkpoint import CheckpointStorage


@dataclass
class NotAllowed:
    command: str


def numbers(text: str) -> tuple:
    return tuple(int(part) for part in text.split(".")[:3])


@pytest.mark.parametrize("package,minimum", [
    ("langgraph", "1.0.10"),
    ("langgraph-checkpoint", "4.1.1"),
    ("langgraph-checkpoint-sqlite", "3.1.2"),
    ("langchain-core", "1.2.22"),
])
def test_packages_are_past_the_known_advisories(package, minimum):
    assert numbers(version(package)) >= numbers(minimum)


def round_trip(tmp_path, value):
    async def run():
        storage = CheckpointStorage(tmp_path / "ck.db")
        saver = await storage.get_or_create_saver()
        try:
            return saver.serde.loads_typed(saver.serde.dumps_typed(value))
        finally:
            await storage.close()

    return asyncio.run(run())


def test_tool_records_survive_a_round_trip(tmp_path):
    record = ToolExecutionRecord(round_index=1, tool_name="calculate", arguments={"expression": "6*7"},
                                 result={"success": True, "result": 42}, duration_sec=0.01)
    loaded = round_trip(tmp_path, {"tool_records": [record]})
    assert loaded["tool_records"] == [record]


def test_unlisted_types_are_not_rebuilt_from_the_database(tmp_path):
    loaded = round_trip(tmp_path, {"payload": NotAllowed("rm -rf")})
    assert not isinstance(loaded["payload"], NotAllowed)
