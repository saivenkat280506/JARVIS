"""Tests for the agentic desktop tools, memory and bridge origin guard."""
import pytest
from fastapi.testclient import TestClient

from agent.persona import build_greeting, build_system_prompt
from agent.tool_registry import create_default_registry
from storage.memory import MemoryStore
from tools import jarvis_tools, system


def test_memory_add_dedupe_and_forget(tmp_path):
    store = MemoryStore(tmp_path / "memory.json")
    assert store.add("I take my coffee black")
    assert not store.add("i take my coffee BLACK")
    with pytest.raises(ValueError):
        store.forget("a")
    assert store.forget("coffee") == ["I take my coffee black"]
    assert store.all() == []


def test_corrupt_memory_file_is_preserved(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text("not json")
    assert MemoryStore(path).all() == []
    assert path.with_suffix(".corrupt.json").read_text() == "not json"


@pytest.mark.parametrize("name", ["", "../Terminal", "-n", "a;rm -rf", "/bin/sh"])
def test_open_application_rejects_unsafe_names(name, monkeypatch):
    monkeypatch.setattr(system, "_run", lambda *a, **k: pytest.fail("must not execute"))
    assert not system.open_application(name)["success"]


def test_protocol_runs_only_permitted_actions(monkeypatch):
    calls = []
    monkeypatch.setitem(jarvis_tools.PROTOCOL_ACTIONS, "stop_music",
                        lambda: calls.append("stop") or {"success": True})
    monkeypatch.setattr(jarvis_tools, "load_protocols", lambda: {
        "test": [{"action": "shell"}, {"action": "stop_music"}]})
    result = jarvis_tools.run_protocol("Test protocol")
    assert calls == ["stop"]
    assert not result["success"]
    assert [s["success"] for s in result["steps"]] == [False, True]


def test_registry_extension_is_idempotent():
    registry = jarvis_tools.register_jarvis_tools(create_default_registry())
    jarvis_tools.register_jarvis_tools(registry)
    assert {"run_protocol", "open_application", "remember", "daily_briefing"} <= set(registry.list_tools())
    assert not registry.execute("set_volume", {"level": 500})["success"]


def test_persona_prompt_and_greeting():
    assert "likes jazz" in build_system_prompt(["likes jazz"])
    greeting = build_greeting({"battery_percent": 12, "charging": False}, 1)
    assert "charger" in greeting and "1 pending reminder." in greeting


def test_bridge_blocks_foreign_origins():
    from bridge import app

    client = TestClient(app)
    assert client.get("/api/vitals", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/vitals", headers={"Origin": "http://localhost.evil.example"}).status_code == 403
    assert client.get("/api/vitals", headers={"Origin": "tauri://localhost"}).status_code == 200
