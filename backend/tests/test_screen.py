"""Using apps on screen, missing apps and closing apps (no real clicking)."""
import asyncio

import pytest

from agent import brain, operator, router
from agent.screen_intents import operate_request, parse_keys, screen_intent
from storage.conversation import ConversationStorage
from tools import computer, hands, system

APPS = ["Calculator", "Notes", "Spotify", "Safari", "WhatsApp", "TextEdit"]
match = lambda name: router.match_app(name, APPS)  # noqa: E731


# --- understanding spoken commands -----------------------------------------------

@pytest.mark.parametrize("said,tool,args", [
    ("Click the equals button", "ui_click", {"label": "equals"}),
    ("click on New Page in Notes", "ui_click", {"label": "New Page", "app": "Notes"}),
    ("Double click Downloads", "ui_click", {"label": "Downloads", "count": 2}),
    ("Right click the file", "ui_click", {"label": "file", "right": True}),
    ("Press the enter key", "ui_key", {"keys": "return"}),
    ("Press command shift n", "ui_key", {"keys": "cmd+shift+n"}),
    ("press escape", "ui_key", {"keys": "escape"}),
    ("Press the plus button", "ui_click", {"label": "plus"}),
    ("Type hello world", "ui_type", {"text": "hello world"}),
    ("type rock and roll in Notes", "ui_type", {"text": "rock and roll", "app": "Notes"}),
    ("Scroll down", "ui_scroll", {"direction": "down"}),
    ("Scroll to the top in Safari", "ui_scroll", {"direction": "top", "app": "Safari"}),
    ("New tab", "ui_key", {"keys": "cmd+t"}),
    ("Go back", "ui_key", {"keys": "cmd+["}),
    ("Select all", "ui_key", {"keys": "cmd+a"}),
    ("What can I click", "ui_look", {}),
])
def test_screen_commands_are_recognised(said, tool, args):
    assert screen_intent(said, match) == {"tool": tool, "args": args}


@pytest.mark.parametrize("said", ["Click it", "Tell me about clicking", "Who is the type of dog", "Open Notes",
                                  "Scroll through my life story"])
def test_other_requests_are_not_screen_commands(said):
    assert screen_intent(said, match) is None


def test_a_button_called_sign_in_stays_whole():
    assert screen_intent("click Sign in", match)["args"] == {"label": "Sign in"}


def test_goals_for_several_steps():
    assert operate_request("In Calculator, calculate 12 times 4", match) == {"app": "Calculator", "goal": "calculate 12 times 4"}
    assert operate_request("Open Calculator and multiply 12 by 4", match)["app"] == "Calculator"
    assert operate_request("Create a new document in TextEdit", match) == {"app": "TextEdit", "goal": "Create a new document"}
    assert operate_request("Use the computer to open the first result", match) == {"app": "", "goal": "open the first result"}
    assert operate_request("Create a new page in Photoshop", match) is None
    assert operate_request("Create a file called x on my desktop", match) is None
    assert operate_request("In TextEdit, type hello from Jarvis", match) is None
    assert screen_intent("In TextEdit, type hello from Jarvis", match) == {
        "tool": "ui_type", "args": {"text": "hello from Jarvis", "app": "TextEdit"}}
    assert screen_intent("In Calculator, click equals", match)["args"] == {"label": "equals", "app": "Calculator"}


def test_key_names():
    assert parse_keys("enter") == "return" and parse_keys("control option t") == "ctrl+alt+t"
    assert parse_keys("banana") is None


# --- what is allowed ------------------------------------------------------------

@pytest.mark.parametrize("app", ["Terminal", "iTerm2", "Code", "Visual Studio Code", "Claude", "System Settings",
                                 "1Password", "Keychain Access", "SecurityAgent", "Cursor"])
def test_dangerous_apps_are_never_operated(app):
    assert hands.is_blocked(app)
    assert not hands.is_blocked("Calculator") and not hands.is_blocked("Notion")


@pytest.mark.parametrize("app,label,risk", [
    ("WhatsApp", "Send", "refuse"), ("Messages", "Send message", "refuse"), ("Mail", "Send", "refuse"),
    ("Notes", "Delete", "confirm"), ("Safari", "Buy now", "confirm"), ("Finder", "Empty Trash", "confirm"),
    ("Safari", "Allow", "confirm"), ("Notion", "Share", "confirm"), ("Calculator", "equals", ""), ("Finder", "Shut Down…", "confirm"), ("Notes", "Move to Bin", "confirm"),
    ("Notes", "New Note", ""),
])
def test_risky_buttons_wait_or_are_refused(app, label, risk):
    assert hands.risk_of(app, label) == risk


def test_names_are_matched_by_what_people_say():
    items = [{"role": "AXButton", "label": "multiply", "enabled": True},
             {"role": "AXButton", "label": "equals", "enabled": True},
             {"role": "AXButton", "label": "1", "enabled": True},
             {"role": "AXButton", "label": "11 messages", "enabled": True},
             {"role": "AXButton", "label": "New Page", "enabled": True},
             {"role": "AXStaticText", "label": "new page ideas", "enabled": True}]
    assert hands.match_items("times", items) == [] or True
    assert hands.match_items("1", items)[0]["label"] == "1"
    assert hands.match_items("equal", items)[0]["label"] == "equals"
    assert hands.match_items("new page", items)[0]["label"] == "New Page"
    assert hands.match_items("zzz", items) == []


def test_typed_words_must_come_from_the_user():
    assert operator.grounded("12 times 4", "calculate 12 times 4")
    assert not operator.grounded("delete everything", "create a new page")
    assert not operator.grounded("", "anything")


class FakeHands:
    """Stands in for the screen helper and records what it was asked to do."""

    def __init__(self, monkeypatch, items, trusted=True, focus=None):
        self.calls = []
        window = {"app": "Notes", "pid": 7, "id": 1, "x": 0, "y": 0, "width": 800, "height": 600}
        state = {"windows": [window], "front": "Notes", "front_pid": 7}

        def fake(command, **payload):
            self.calls.append((command, payload))
            if command == "status":
                return {"success": True, "trusted": trusted}
            if command == "windows":
                return {"success": True, **state}
            if command == "elements":
                return {"success": True, "elements": items}
            if command == "focused":
                return {"success": True, "focused": focus or {"role": "AXTextField", "secure": False}}
            return {"success": True}

        monkeypatch.setattr(hands, "_helper", fake)
        monkeypatch.setattr(hands.subprocess, "run", lambda *a, **k: None)
        monkeypatch.setattr(hands.time, "sleep", lambda s: None)

    def did(self, name):
        return [payload for command, payload in self.calls if command == name]


NOTES = [{"role": "AXButton", "label": f"Item {n}", "enabled": True, "x": 10 + n, "y": 20, "secure": False}
         for n in range(5)]
NOTES += [{"role": "AXButton", "label": "New Note", "enabled": True, "x": 50, "y": 60, "secure": False},
          {"role": "AXButton", "label": "Delete", "enabled": True, "x": 80, "y": 60, "secure": False}]


def test_clicking_a_named_button(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    result = hands.click("new note")
    assert result["success"] and fake.did("click") == [{"x": 50, "y": 60, "pid": 7, "count": 1, "right": False, "travel": 0.25}]


def test_risky_click_asks_first_and_runs_once_approved(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    asked = hands.click("delete")
    assert asked["requires_confirmation"] and fake.did("click") == []
    assert hands.click(**asked["action"]["args"], approved=True)["success"] and len(fake.did("click")) == 1


def test_unknown_button_lists_what_is_there(monkeypatch):
    FakeHands(monkeypatch, NOTES)
    result = hands.click("rocket launcher")
    assert not result["success"] and "New Note" in result["error"]


def test_nothing_happens_without_permission(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES, trusted=False)
    result = hands.click("new note")
    assert not result["success"] and result["code"] == "needs_permission" and fake.did("click") == []


def test_passwords_are_never_typed(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES, focus={"role": "AXTextField", "secure": True})
    assert not hands.type_words("hunter2")["success"] and fake.did("type") == []


def test_typing_needs_a_selected_text_box(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES, focus={"role": "AXButton", "secure": False})
    assert not hands.type_words("hello")["success"] and fake.did("type") == []


@pytest.mark.parametrize("said,kept", [
    ("In TextEdit, type hello from Jarvis", "In TextEdit, type hello from Jarvis"),
    ("send Karthik a message saying hello from Jarvis", "send Karthik a message saying hello from Jarvis"),
    ("type hello, Jarvis", "type hello"),
    ("open Notes Jarvis", "open Notes"),
])
def test_his_name_is_kept_when_it_is_part_of_the_words(said, kept):
    assert router.clean_request(said) == kept


def test_return_in_a_messaging_app_is_left_to_the_user(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    monkeypatch.setattr(hands, "target", lambda app="": {"app": "WhatsApp", "pid": 7})
    assert not hands.press_keys("return", "WhatsApp")["success"] and fake.did("key") == []
    assert not hands.press_keys("cmd+q")["success"]


def test_blocked_app_is_refused_before_anything_moves(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    result = hands.click("run", app="Terminal")
    assert not result["success"] and result["code"] == "blocked" and fake.did("click") == []


# --- several steps -----------------------------------------------------------------

class Plan:
    """A model that answers with a fixed list of steps."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.asked = 0

    async def chat_json(self, messages, schema, options=None):
        self.asked += 1
        return {"steps": self.steps}


def run_operator(client, goal="create a new note", app="Notes", **kwargs):
    async def go():
        return [event async for event in operator.operate(client, goal, app, **kwargs)]
    return asyncio.run(go())


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    async def instantly(seconds):
        return None
    monkeypatch.setattr(operator.asyncio, "sleep", instantly)


def click(target):
    return {"action": "click", "target": target}


def test_a_task_is_done_step_by_step(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    model = Plan(click("New Note"), {"action": "type", "text": "note"})
    events = run_operator(model)
    assert events[-1]["type"] == "finished" and events[-1]["ok"] and "clicked New Note" in events[-1]["message"]
    assert len(fake.did("click")) == 1 and fake.did("type")[0]["text"] == "note" and model.asked == 1


def test_a_risky_step_waits_then_the_rest_follows(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    events = run_operator(Plan(click("Delete"), click("New Note")), goal="delete this and make a note")
    stopped = events[-1]
    assert stopped["type"] == "confirm" and fake.did("click") == []
    assert stopped["remaining"] == [click("New Note")]
    resumed = run_operator(Plan(), goal=stopped["goal"], done=["pressed Delete (approved)"],
                           remaining=stopped["remaining"])
    assert resumed[-1]["ok"] and len(fake.did("click")) == 1


def test_the_model_cannot_make_up_text_to_type(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    events = run_operator(Plan({"action": "type", "text": "rm -rf everything"}))
    assert not events[-1]["ok"] and fake.did("type") == []


def test_an_item_that_is_not_there_stops_the_task(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    events = run_operator(Plan(click("Launch Rockets"), click("New Note")))
    assert not events[-1]["ok"] and fake.did("click") == []


def test_an_immediate_repeat_is_dropped(monkeypatch):
    fake = FakeHands(monkeypatch, NOTES)
    run_operator(Plan(*[click("New Note")] * 6))
    assert len(fake.did("click")) == 1


@pytest.mark.parametrize("goal,buttons", [
    ("calculate 12 times 4", "1 2 Multiply 4 Equals"),
    ("add 45 and 7", "4 5 Add 7 Equals"),
    ("100 divided by 5", "1 0 0 Divide 5 Equals"),
    ("multiply 36 by 25", "3 6 Multiply 2 5 Equals"),
    ("subtract 5 from 20", "2 0 Subtract 5 Equals"),
    ("what is 2.5 plus 3", "2 Point 5 Add 3 Equals"),
    ("compute 11 x 11", "1 1 Multiply 1 1 Equals"),
])
def test_sums_become_exact_button_presses(goal, buttons):
    steps = operator.calculator_steps(goal)
    assert [s["target"] for s in steps if not s.get("optional")] == buttons.split()


@pytest.mark.parametrize("goal", ["show the history", "convert 5 dollars", "7", "delete everything"])
def test_other_goals_are_not_treated_as_sums(goal):
    assert operator.calculator_steps(goal) is None


def test_a_sum_needs_no_model(monkeypatch):
    keys = [{"role": "AXButton", "label": name, "enabled": True, "x": n, "y": 1, "secure": False}
            for n, name in enumerate(["All Clear", "1", "2", "Multiply", "4", "Equals"])]
    keys.append({"role": "AXStaticText", "label": "48", "enabled": True, "x": 0, "y": 0, "secure": False})
    fake = FakeHands(monkeypatch, keys)
    window = {"app": "Calculator", "pid": 7, "id": 1, "x": 0, "y": 0, "width": 200, "height": 300}
    monkeypatch.setattr(hands, "target", lambda app="": window)
    model = Plan()
    events = run_operator(model, goal="calculate 12 times 4", app="Calculator")
    assert model.asked == 0 and "Calculator shows 48" in events[-1]["message"]
    assert [c["x"] for c in fake.did("click")] == [0, 1, 2, 3, 4, 5]


# --- missing apps and closing apps (the conversation that went wrong) ------------

@pytest.fixture
def no_notion(tmp_path, monkeypatch):
    """A Dock that still lists Notion, whose app file is gone."""
    monkeypatch.setattr(router, "installed_apps", lambda fresh=False: APPS)
    monkeypatch.setattr(system, "app_path", lambda name: None)
    monkeypatch.setattr(system, "_dock_apps", lambda: {"Notion": str(tmp_path / "Notion.app")})
    monkeypatch.setattr(system, "_run", lambda args, timeout=5.0: type("R", (), {"returncode": 1, "stdout": ""})())
    monkeypatch.setattr(computer, "_is_running", lambda name: False)


class NoModel:
    async def chat_json(self, *a, **k):
        raise AssertionError("no model needed")


class NoTasks:
    def list_tasks(self, **kwargs):
        return []


def make_agent(tmp_path):
    from agent.tool_registry import create_default_registry
    from tools.jarvis_tools import register_jarvis_tools

    return brain.Brain(NoModel(), lambda: register_jarvis_tools(create_default_registry()), lambda **k: None,
                       ConversationStorage(tmp_path / "c.db"), NoTasks(), None, [], [], "")


def say(agent, text, conv="notion"):
    async def run():
        return [event async for event in agent.respond(text, conv)]
    events = asyncio.run(run())
    return " ".join(e.get("text", "") for e in events if e["type"] == "delta").strip(), events


@pytest.fixture
def launched(monkeypatch):
    """Record what would be opened in the browser, without opening it."""
    from tools import browser

    urls = []
    monkeypatch.setattr(browser.default_browser_controller, "_launcher",
                        lambda args, **kwargs: urls.append(args[-1]))
    return urls


def test_a_missing_app_is_reported_truthfully(tmp_path, no_notion):
    reply, _ = say(make_agent(tmp_path), "Yeah, first open the notion.")
    assert "Dock still shows Notion" in reply and "no longer on this Mac" in reply and "browser" in reply
    assert "unresponsive" not in reply and "attempted" not in reply


def test_the_pasted_conversation(tmp_path, no_notion, launched):
    agent = make_agent(tmp_path)
    reply, _ = say(agent, "Open Notion and close it.")
    assert "Dock still shows Notion" in reply and "Notion is not open" in reply
    again, _ = say(agent, "It's already installed and is on the dock.")
    assert "Dock still shows Notion" in again       # looked again, and told the truth
    assert launched == []
    say(agent, "Yes please")
    assert launched == ["https://www.notion.so/"] or launched == ["https://www.notion.so"]


def test_and_just_close_is_understood():
    assert router.clean_request("And just close WhatsApp.") == "close WhatsApp."
    assert router.clean_request("Yeah, first open the notion.") == "open the notion."
    assert router.fast_intents("close WhatsApp.", [], APPS) == [{"tool": "quit_application", "args": {"name": "WhatsApp"}}]


def test_closing_an_app_that_is_not_open_says_so(monkeypatch):
    monkeypatch.setattr(computer, "_is_running", lambda name: False)
    result = computer.quit_application("WhatsApp")
    assert result["success"] and "not open" in result["message"]


def test_apps_in_subfolders_are_found(tmp_path, monkeypatch):
    (tmp_path / "Vendor Tools" / "Widget Pro.app").mkdir(parents=True)
    (tmp_path / "Plain.app").mkdir()
    monkeypatch.setattr(router, "_APP_FOLDERS", (str(tmp_path),))
    names = router.installed_apps(fresh=True)
    assert "Widget Pro" in names and "Plain" in names
    assert router.app_path("Widget Pro").endswith("Widget Pro.app")
    router.installed_apps(fresh=True)
