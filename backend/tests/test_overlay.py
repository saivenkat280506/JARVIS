"""The on-screen effects of computer use: what is shown, and when it stops."""
from __future__ import annotations

import asyncio
import json

import pytest

from agent import brain, operator
from tools import hands, overlay as overlay_module
from tools.overlay import Overlay, key_symbols

from tests.test_screen import NOTES, FakeHands, NoModel, NoTasks, Plan, click


class Pipe:
    """Stands in for the overlay process and keeps what it was told."""

    def __init__(self):
        self.messages = []
        self.stdin = self

    def write(self, line):
        self.messages.append(json.loads(line))

    def flush(self):
        pass

    def poll(self):
        return None

    def close(self):
        pass

    def wait(self, timeout=None):
        return 0

    def actions(self):
        return [m["do"] for m in self.messages]


@pytest.fixture
def screen(monkeypatch, tmp_path):
    pipe = Pipe()
    monkeypatch.setattr(overlay_module.settings, "data_dir", tmp_path)
    monkeypatch.setattr(overlay_module.overlay, "_spawn", lambda: pipe)
    monkeypatch.setattr(overlay_module.overlay, "_process", None)
    monkeypatch.setattr(overlay_module.overlay, "active", False)
    return pipe


def test_nothing_is_shown_outside_a_task(screen):
    shown = overlay_module.overlay
    shown.move(1, 2)
    shown.press()
    shown.typing("late")
    shown.end("done")
    assert screen.messages == []


def test_a_step_finishing_after_a_stop_does_not_relight_the_screen(screen):
    shown = overlay_module.overlay
    shown.begin("Notes")
    shown.end("stopped")
    shown.press()
    shown.status("still going")
    assert screen.actions() == ["begin", "end"]


def test_the_cursor_takes_longer_to_travel_further(screen):
    shown = overlay_module.overlay
    shown.begin("Notes")
    shown.move(0, 0)
    near, far = shown.move(20, 0), shown.move(1500, 800)
    assert 0.25 <= near < far <= 0.7


def test_a_click_is_shown_then_made(screen, monkeypatch):
    fake = FakeHands(monkeypatch, [dict(item, w=40, h=20) for item in NOTES])
    overlay_module.overlay.begin("Notes")
    assert hands.click("New Note")["success"]
    assert screen.actions() == ["begin", "status", "move", "press"]
    move = screen.messages[2]
    assert (move["x"], move["y"], move["w"], move["h"]) == (50, 60, 40, 20) and move["text"] == "Clicking New Note"
    # The helper waits for the cursor to arrive, watching for the user's mouse.
    assert fake.did("click")[0]["travel"] == move["duration"]


def test_a_click_still_pauses_when_nothing_can_be_shown(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    assert hands.click("New Note")["success"] and fake.did("click")[0]["travel"] >= 0.25


def test_chosen_colour_is_remembered_and_checked(screen):
    assert overlay_module.preferences() == {"color": "cyan", "edge": True}
    overlay_module.save_preferences("purple", False)
    assert overlay_module.preferences() == {"color": "purple", "edge": False}
    overlay_module.overlay.begin()
    assert screen.messages[0]["color"] == "purple" and screen.messages[0]["edge"] is False
    with pytest.raises(ValueError):
        overlay_module.save_preferences("tartan")


def test_keys_are_shown_as_on_a_menu():
    assert key_symbols("cmd+n") == "⌘N" and key_symbols("cmd+shift+4") == "⌘⇧4" and key_symbols("return") == "⏎"


def _agent(tmp_path, model):
    from storage.conversation import ConversationStorage

    return brain.Brain(model, lambda: None, lambda **k: None, ConversationStorage(tmp_path / "c.db"), NoTasks(),
                       None, [], [], "")


def _turn(agent, text, conv):
    async def run():
        return [event async for event in agent.respond(text, conv)]
    return asyncio.run(run())


@pytest.fixture
def no_waiting(monkeypatch):
    async def instantly(seconds):
        return None
    monkeypatch.setattr(operator.asyncio, "sleep", instantly)


def _states(events):
    return [e["state"] for e in events if e["type"] == "control"]


def test_a_task_lights_the_screen_and_puts_it_out(screen, monkeypatch, tmp_path, no_waiting):
    FakeHands(monkeypatch, NOTES)
    agent = _agent(tmp_path, Plan(click("New Note")))

    async def run():
        spec = {"goal": "make a note", "app": "Notes"}
        return [event async for event in agent._operate("make a note", "o1", "make a note", resume=spec)]

    events = asyncio.run(run())
    assert _states(events) == ["start", "step", "done"]
    # The screen stays lit afterwards, waiting for the next spoken step.
    assert screen.actions()[0] == "begin" and screen.messages[-1] == {**screen.messages[-1], "do": "end", "state": "ready"}


def test_a_risky_step_leaves_the_screen_waiting(screen, monkeypatch, tmp_path, no_waiting):
    FakeHands(monkeypatch, NOTES)
    agent = _agent(tmp_path, NoModel())
    events = _turn(agent, "click Delete in Notes", "o2")
    assert _states(events)[-1] == "waiting" and screen.messages[-1]["state"] == "waiting"
    cancelled = _turn(agent, "cancel", "o2")
    assert "Cancelled" in " ".join(e.get("text", "") for e in cancelled)
    assert screen.messages[-1]["state"] == "hide"


def test_interrupting_a_task_puts_the_screen_out(screen, monkeypatch, tmp_path, no_waiting):
    FakeHands(monkeypatch, NOTES)
    agent = _agent(tmp_path, Plan(click("New Note"), click("Item 1")))

    async def run():
        turn = agent._operate("make a note", "o3", "make a note", resume={"goal": "make a note", "app": "Notes"})
        async for event in turn:
            if event["type"] == "control" and event["state"] == "step":
                break
        await turn.aclose()

    asyncio.run(run())
    assert screen.messages[-1]["do"] == "end" and screen.messages[-1]["state"] == "stopped"
    assert not overlay_module.overlay.active


@pytest.mark.parametrize("answer", ["Jarvis confirm", "Jarvis, confirm.", "jarvis confirm", "confirm"])
def test_the_confirmation_works_however_it_is_typed(screen, monkeypatch, tmp_path, no_waiting, answer):
    fake = FakeHands(monkeypatch, NOTES)
    agent = _agent(tmp_path, NoModel())
    _turn(agent, "click Delete in Notes", answer)
    assert fake.did("click") == []
    _turn(agent, answer, answer)
    assert len(fake.did("click")) == 1 and screen.messages[-1]["state"] == "done"
