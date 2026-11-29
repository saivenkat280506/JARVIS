"""Ways things went wrong: acting after "stop", stealing focus, sending and misreading."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from agent import brain, live
from tools import browsing, hands, overlay as overlay_module

from tests.test_live import APPS, CHROME, link, match, spoken, steps  # noqa: F401
from tests.test_overlay import _agent, _turn, screen  # noqa: F401
from tests.test_screen import NOTES, FakeHands, NoModel


@pytest.fixture(autouse=True)
def no_task_left_over():
    token = hands._my_task.set(None)
    yield
    hands._my_task.reset(token)


# --- stop means stop -------------------------------------------------------------

def test_a_stopped_task_can_do_nothing_more(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    ticket = hands.claim()
    assert hands.click("New Note")["success"]
    hands.halt(ticket)
    for attempt in (lambda: hands.click("New Note"), lambda: hands.type_words("hello"),
                    lambda: hands.press_keys("cmd+t"), lambda: hands.scroll("down")):
        assert attempt()["code"] == "stopped"
    assert len(fake.did("click")) == 1 and not fake.did("type") and not fake.did("key")


def test_an_old_task_ending_late_does_not_stop_the_new_one():
    old = hands.claim()
    hands.claim()
    hands.halt(old)
    assert not hands.stopped()


def test_cancelling_a_turn_stops_the_steps_still_running_in_the_background(screen, monkeypatch, tmp_path):
    """The worker thread cannot be cancelled, so what it tries next must be refused."""
    fake = FakeHands(monkeypatch, NOTES)
    started, release, outcome = threading.Event(), threading.Event(), []

    def slow_search(query, app):
        started.set()
        release.wait(5)                                       # "stop" arrives here
        outcome.append(hands.press_keys("return", "Notes"))
        return {"success": True}

    monkeypatch.setattr(browsing, "search", slow_search)
    live.start("stop", CHROME)
    agent = _agent(tmp_path, NoModel())

    async def run():
        async def drain():
            async for _ in agent.respond("search something", "stop"):
                pass
        turn = asyncio.ensure_future(drain())
        while not started.is_set():
            await asyncio.sleep(0.01)
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        release.set()
        while not outcome:
            await asyncio.sleep(0.01)

    asyncio.run(run())
    assert outcome[0]["code"] == "stopped" and not fake.did("key")


def test_a_long_command_is_killed_when_stopped(monkeypatch):
    killed = []

    class Slow:
        def __init__(self, *args, **kwargs):
            pass

        def communicate(self, timeout=None):
            if killed:
                return ("", None)
            raise hands.subprocess.TimeoutExpired("hands", timeout)

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(hands, "helper_path", lambda: "helper")
    monkeypatch.setattr(hands.subprocess, "Popen", Slow)
    ticket = hands.claim()
    hands.halt(ticket)
    with pytest.raises(hands.HandsError) as caught:
        hands._helper("type", text="a long letter")
    assert caught.value.code == "stopped" and killed


# --- the user's focus ------------------------------------------------------------

def test_waiting_for_a_page_never_pulls_the_browser_forward(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    opened = []
    monkeypatch.setattr(hands.subprocess, "run", lambda args, **k: opened.append(args))
    # Someone has switched away: the window exists but is not in front.
    monkeypatch.setattr(hands, "_helper", lambda command, **p: (
        {"success": True, "trusted": True} if command == "status" else
        {"success": True, "front_pid": 99, "windows": [{"app": CHROME, "pid": 7}]} if command == "windows" else
        fake.calls.append((command, p)) or {"success": True, "title": "Figma"}))
    assert hands.observe(CHROME, quiet=True)["code"] == "not_front"
    assert hands.glide(CHROME, "down", [1.0, 1.0], True)["code"] == "not_front"
    assert hands.front_title(CHROME) == "Figma" and opened == []


# --- sending is the user's -------------------------------------------------------

def _chrome(monkeypatch, title, field):
    fake = FakeHands(monkeypatch, NOTES)
    window = {"app": CHROME, "pid": 7, "id": 1, "x": 0, "y": 0, "width": 800, "height": 600}
    monkeypatch.setattr(hands, "target", lambda app="": window)
    monkeypatch.setattr(hands, "front_title", lambda app: title)
    inner = hands._helper

    def helper(command, **payload):
        if command == "focused":
            return {"success": True, "focused": field}
        return inner(command, **payload)

    monkeypatch.setattr(hands, "_helper", helper)
    return fake


MESSAGE_BOX = {"role": "AXTextArea", "label": "Type a message"}


@pytest.mark.parametrize("title", ["WhatsApp - Google Chrome", "Inbox (3) - someone - Gmail", "general | Slack"])
def test_return_never_sends_a_message_on_the_web(monkeypatch, title):
    fake = _chrome(monkeypatch, title, MESSAGE_BOX)
    for keys in ("return", "cmd+return"):
        assert not hands.press_keys(keys, CHROME)["success"]
    assert not fake.did("key") and hands.risk_of(CHROME, "Send") == "refuse"


ADDRESS_BAR = {"role": "AXTextField", "label": "Address and search bar"}


@pytest.mark.parametrize("title,field", [
    ("WhatsApp - Google Chrome", ADDRESS_BAR),
    ("Google - Google Chrome", {"role": "AXTextArea", "label": "Search", "web": True}),
    ("Figma - Google Chrome", {"role": "AXTextField", "label": "", "search": True, "web": True}),
])
def test_return_still_searches_and_navigates(monkeypatch, title, field):
    fake = _chrome(monkeypatch, title, field)
    assert hands.press_keys("return", CHROME)["success"] and fake.did("key")


def test_a_button_is_not_called_navigation_because_the_site_name_is_inside_another(monkeypatch):
    items = [link("Pay now", "https://www.paypal.com/checkout", 10)]
    monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": items})
    monkeypatch.setattr(hands, "front_title", lambda app: "PayPal")
    monkeypatch.setattr(hands, "click_item", lambda *a: pytest.fail("paid without asking"))
    assert browsing.open_result("pay", CHROME)["requires_confirmation"]


def test_a_numbered_link_on_an_ordinary_page_is_still_checked(monkeypatch):
    items = [link("Delete my account for good", "https://shop.example.com/delete", 10)]
    monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": items})
    monkeypatch.setattr(hands, "front_title", lambda app: "Your settings")
    monkeypatch.setattr(hands, "click_item", lambda *a: pytest.fail("deleted without asking"))
    assert browsing.open_result("", CHROME, 1)["requires_confirmation"]


# --- not every sentence is a step ------------------------------------------------

@pytest.mark.parametrize("said", [
    "pick a number between 1 and 10", "choose a good movie for me", "choose between tea and coffee",
    "go", "pause", "open my linkedin profile", "go to my github profile", "open my profile",
])
def test_ordinary_requests_are_not_taken_for_steps(said):
    assert steps(said) is None


@pytest.mark.parametrize("said", [
    "closest pharmacy", "opening hours of the museum", "openai latest model", "pick a number", "type of triangles",
])
def test_questions_are_not_reported_as_misheard(said):
    assert not live.looks_like_command(said)


@pytest.mark.parametrize("said", ["open my linkedin profile", "open my profile"])
def test_asking_for_a_web_profile_does_not_start_computer_mode(said):
    step = live.profile_step(said)
    assert step is None or step.get("loose")


@pytest.mark.parametrize("name,app", [("calculate", ""), ("musics", ""), ("music", "Music"), ("chrome", CHROME)])
def test_only_an_exact_name_quits_an_app_when_no_tab_matches(monkeypatch, name, app):
    monkeypatch.setattr(brain.router, "installed_apps", lambda fresh=False: APPS + ["Music"])
    assert brain._named_app(name) == app


# --- the local API ---------------------------------------------------------------

@pytest.mark.parametrize("host,status", [
    ("127.0.0.1:8765", 200), ("localhost:8765", 200), ("attacker.example:8765", 403),
    ("127.0.0.1.attacker.example", 403),
])
def test_only_this_machines_own_names_reach_the_api(host, status):
    from fastapi.testclient import TestClient

    import bridge

    assert TestClient(bridge.app).get("/api/control", headers={"host": host}).status_code == status


def test_clearing_the_chat_ends_computer_mode(screen):
    from fastapi.testclient import TestClient

    import bridge

    live.start("clear-me", CHROME)
    TestClient(bridge.app).post("/api/clear", params={"conversation_id": "clear-me"})
    assert live.current("clear-me") is None and screen.messages == []


def test_a_preview_cannot_hijack_a_running_task(screen):
    shown = overlay_module.overlay
    shown.begin(CHROME)
    assert not shown.demo() and shown.active


# --- found by review -------------------------------------------------------------

@pytest.mark.parametrize("title,field", [
    ("Checkout - Some Shop", {"role": "AXTextField", "label": "Card holder", "web": True}),
    ("Messaging | LinkedIn", MESSAGE_BOX),
    ("", MESSAGE_BOX),                                           # the title cannot be read
    ("Sign up", {"role": "AXTextField", "label": "Email address", "web": True}),
])
def test_return_anywhere_else_on_the_web_waits_for_a_yes(monkeypatch, title, field):
    fake = _chrome(monkeypatch, title, field)
    asked = hands.press_keys("return", CHROME)
    assert asked["requires_confirmation"] and not fake.did("key")
    assert hands.press_keys("return", CHROME, approved=True)["success"] and fake.did("key")


def test_a_web_forms_email_address_is_not_the_address_bar():
    assert not hands.is_search_field({"label": "Email address", "web": True})
    assert hands.is_search_field({"label": "Address and search bar"})
    assert hands.is_search_field({"label": "Search or start a new chat", "web": True})


@pytest.mark.parametrize("keys", ["cmd+v", "a", "7", "space", "shift+a"])
def test_keys_cannot_type_into_a_password_field(monkeypatch, keys):
    fake = _chrome(monkeypatch, "Sign in", {"role": "AXTextField", "secure": True, "label": "Password", "web": True})
    assert not hands.press_keys(keys, CHROME)["success"] and not fake.did("key")


def test_other_shortcuts_still_work_beside_a_password_field(monkeypatch):
    fake = _chrome(monkeypatch, "Sign in", {"role": "AXTextField", "secure": True, "label": "Password"})
    assert hands.press_keys("cmd+t", CHROME)["success"] and hands.press_keys("tab", CHROME)["success"]


def test_a_click_forgets_that_words_were_waiting_to_be_searched(monkeypatch):
    monkeypatch.setattr(hands, "click", lambda **kwargs: {"success": True})
    session = live.Session(CHROME, pending_search=True)
    brain._perform({"do": "click", "label": "Add a comment"}, session)
    assert not session.pending_search


def test_return_is_not_pressed_once_the_cursor_has_left_the_search_box(monkeypatch):
    pressed = []
    monkeypatch.setattr(hands, "focused_field", lambda app: MESSAGE_BOX)
    monkeypatch.setattr(browsing, "submit", lambda app: pressed.append(app) or {"success": True})
    monkeypatch.setattr(browsing, "open_result", lambda *a, **k: {"success": True, "message": "Opened."})
    brain._perform({"do": "result", "name": "pricing"}, live.Session(CHROME, pending_search=True))
    assert pressed == []


@pytest.mark.parametrize("said,expected", [
    ("type salt and enter", ["type"]),
    ("type I will call you, wait", ["type"]),
    ("type open the window and close the door", ["type"]),
    ("type figma and press enter", ["type", "submit"]),
    ("type figma and then open figma website", ["type", "result"]),
])
def test_dictated_words_stay_whole(said, expected):
    assert [step["do"] for step in steps(said)] == expected


@pytest.mark.parametrize("said", ["open downloads", "open my reminders", "close the app", "close chrome",
                                  "close everything"])
def test_requests_about_this_mac_are_not_taken_for_the_page(said):
    found = steps(said, searched=True)
    assert found is None or found[0]["do"] not in ("result", "close_tab")


def test_a_tab_is_matched_by_whole_words():
    tabs = [{"role": "AXRadioButton", "label": "Apple - Store", "web": False},
            {"role": "AXRadioButton", "label": "Figma: design", "web": False},
            {"role": "AXRadioButton", "label": "YouTube", "web": False}]
    assert browsing._tabs("app", tabs) == []
    assert [t["label"] for t in browsing._tabs("figma", tabs) + browsing._tabs("you tube", tabs)] == [
        "Figma: design", "YouTube"]


def test_a_stop_while_looking_again_opens_nothing(monkeypatch):
    opened = []
    ticket = hands.claim()
    looks = iter([{"success": True, "items": [link("Figma", "https://www.figma.com/", 10)]}])

    def observe(app="", quiet=False):
        try:
            return next(looks)
        except StopIteration:
            hands.halt(ticket)                       # "stop" arrives during the second look
            return {"success": False, "code": "stopped", "error": "Stopped."}

    monkeypatch.setattr(hands, "observe", observe)
    monkeypatch.setattr(hands, "front_title", lambda app: "figma - Google Search")
    monkeypatch.setattr(hands, "click_item", lambda *a: {"success": True})
    monkeypatch.setattr(browsing, "_left_page", lambda *a, **k: False)
    monkeypatch.setattr(browsing.browser, "open_website", lambda url: opened.append(url) or {"success": True})
    assert browsing.open_result("figma", CHROME)["code"] == "stopped" and opened == []


def test_a_click_is_told_to_stand_down_rather_than_killed(monkeypatch):
    seen = {}

    class Click:
        def __init__(self, args, **kwargs):
            seen["marker"] = Path(json.loads(args[2])["cancel"])
            self.rounds = 0

        def communicate(self, timeout=None):
            self.rounds += 1
            if self.rounds == 1:
                raise hands.subprocess.TimeoutExpired("hands", timeout)
            seen["told"] = seen["marker"].exists()
            return ('{"success": false, "error": "Stopped.", "code": "stopped"}', None)

        def kill(self):
            seen["killed"] = True

    monkeypatch.setattr(hands, "helper_path", lambda: "helper")
    monkeypatch.setattr(hands.subprocess, "Popen", Click)
    hands.halt(hands.claim())
    with pytest.raises(hands.HandsError):
        hands._helper("click", x=1, y=1, pid=1)
    assert seen["told"] and "killed" not in seen and not seen["marker"].exists()


def test_stop_does_not_wait_for_the_helper_to_compile(screen, monkeypatch):
    building, finish = threading.Event(), threading.Event()

    def slow_build():
        building.set()
        finish.wait(5)
        return "helper"

    monkeypatch.delenv("JARVIS_OVERLAY", raising=False)
    monkeypatch.setattr(hands, "helper_path", slow_build)
    shown = overlay_module.overlay
    starting = threading.Thread(target=shown.begin, args=(CHROME,))
    starting.start()
    building.wait(2)
    before = time.perf_counter()
    shown.end("stopped")
    assert time.perf_counter() - before < 0.5
    finish.set()
    starting.join(2)


def test_a_slow_scroll_gives_way_only_once_it_has_started(screen, monkeypatch, tmp_path):
    from tests.test_live import Browser, _scrolling

    Browser(monkeypatch)
    _scrolling(monkeypatch, [{"success": True, "moved": False}] * 2)
    live.start("y", CHROME)
    events = _turn(_agent(tmp_path, NoModel()), "open new tab, scroll slowly", "y")
    order = [("yields", e["yields"]) if e.get("state") == "start" else e.get("text", "") for e in events
             if e["type"] == "control" and e["state"] in ("start", "step")]
    assert order[0] == ("yields", False) and order.index(("yields", True)) > 1
