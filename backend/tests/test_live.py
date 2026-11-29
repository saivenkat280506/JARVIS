"""Computer mode: separate spoken steps that build on one another."""
from __future__ import annotations

import asyncio
import time

import pytest

from agent import brain, live, router
from tools import browsing, hands, overlay as overlay_module

from tests.test_overlay import _agent, _turn, screen  # noqa: F401
from tests.test_screen import NoModel

CHROME = "Google Chrome"
APPS = ["Google Chrome", "WhatsApp", "Calculator", "TextEdit"]


def match(name):
    return next((a for a in APPS if a.lower() == name.strip().lower()), None)


def steps(text, **state):
    return live.parse(text, live.Session(state.pop("app", CHROME), **state), match)


@pytest.mark.parametrize("said,state,expected", [
    ("type figma", {}, {"do": "type", "text": "figma"}),
    ("Type Figma.", {}, {"do": "type", "text": "Figma"}),
    ("open figma website", {"pending_search": True}, {"do": "result", "name": "figma"}),
    ("open the Figma website", {"searched": True}, {"do": "result", "name": "figma"}),
    ("open figma", {"searched": True}, {"do": "result", "name": "figma"}),
    ("click on the first result", {"searched": True}, {"do": "result", "name": "", "position": 1}),
    ("scroll page slowly till end", {}, {"do": "scroll", "direction": "down", "slow": True}),
    ("Scroll the page slowly till the end.", {}, {"do": "scroll", "direction": "down", "slow": True}),
    ("scroll slowly to the top", {}, {"do": "scroll", "direction": "up", "slow": True}),
    ("keep scrolling", {}, {"do": "scroll", "direction": "down", "slow": True}),
    ("scroll down", {}, {"do": "scroll", "direction": "down", "slow": False}),
    ("scroll to the bottom", {}, {"do": "scroll", "direction": "bottom", "slow": False}),
    ("open new tab", {}, {"do": "key", "keys": "cmd+t"}),
    ("Now open a new tab", {}, {"do": "key", "keys": "cmd+t"}),
    ("close figma", {}, {"do": "close_tab", "name": "figma", "explicit": False}),
    ("close the figma tab", {}, {"do": "close_tab", "name": "figma", "explicit": True}),
    ("close this tab", {}, {"do": "key", "keys": "cmd+w"}),
    ("close it", {}, {"do": "key", "keys": "cmd+w"}),
    ("Close this time.", {}, {"do": "key", "keys": "cmd+w"}),
    ("Open a new time.", {}, {"do": "key", "keys": "cmd+t"}),
    ("Tite Figma", {}, {"do": "type", "text": "Figma"}),
    ("search what is peltier effect", {}, {"do": "search", "query": "what is peltier effect"}),
    ("Search for the Peltier effect.", {}, {"do": "search", "query": "the Peltier effect"}),
    ("search how to open a bank account", {}, {"do": "search", "query": "how to open a bank account"}),
    ("press enter", {}, {"do": "submit"}),
    ("go back", {}, {"do": "key", "keys": "cmd+["}),
    ("stop scrolling", {}, {"do": "stop"}),
    ("open YouTube", {}, {"do": "site", "name": "youtube", "url": router.website_for("youtube")}),
])
def test_a_step_is_understood_in_context(said, state, expected):
    assert steps(said, **state) == [expected]


@pytest.mark.parametrize("said,state", [
    ("what is the peltier effect", {}),
    ("what time is it", {}),
    ("tell me a joke", {}),
    ("open WhatsApp", {}),
    ("open the downloads folder", {"searched": True}),
    ("search for pdf files in my downloads", {}),
    ("search youtube for lo-fi music", {}),
    ("search the latest news", {"app": "TextEdit"}),
    ("remind me to call mom in 5 minutes", {}),
])
def test_other_requests_are_left_alone(said, state):
    assert steps(said, **state) is None


def test_words_to_type_are_not_cut_at_and():
    assert steps("type salt and pepper") == [{"do": "type", "text": "salt and pepper"}]


def test_two_steps_in_one_breath():
    assert [s["do"] for s in steps("open new tab, search what is peltier effect")] == ["key", "search"]
    assert [s["do"] for s in steps("type figma and then open figma website")] == ["type", "result"]


@pytest.mark.parametrize("said,mode", [
    ("start computer mode", "on"), ("computer mode", "on"), ("continuous mode on", "on"),
    ("stop computer mode", "off"), ("that's all", "off"), ("exit continuous mode", "off"), ("stop", ""),
])
def test_the_mode_is_switched_by_name(said, mode):
    assert live.mode_command(said) == mode


def test_the_mode_lapses_when_quiet(monkeypatch):
    live.start("c", CHROME)
    later = live.time.monotonic() + live.LIFETIME + 1
    monkeypatch.setattr(live.time, "monotonic", lambda: later)
    assert live.current("c") is None


# --- results and tabs -------------------------------------------------------------

def link(label, url, y):
    return {"role": "AXLink", "label": label, "url": url, "web": True, "x": 100, "y": y, "enabled": True}


RESULTS = [
    link("Images", "https://www.google.com/search?q=figma&tbm=isch", 90),
    link("Sponsored Figma alternative", "https://www.googleadservices.com/pagead/aclk?x=1", 150),
    link("Figma - Wikipedia", "https://en.wikipedia.org/wiki/Figma", 200),
    link("Figma downloads Figma", "https://www.figma.com/downloads/", 260),
    link("Figma: The Collaborative Interface Design Tool", "https://www.figma.com/", 320),
]


def test_the_named_sites_front_page_is_chosen():
    assert browsing.pick_result("figma", RESULTS)["url"] == "https://www.figma.com/"
    assert browsing.pick_result("wikipedia", RESULTS)["url"].startswith("https://en.wikipedia.org")


def test_results_are_counted_from_the_top():
    assert browsing.pick_result("", RESULTS, 1)["url"].startswith("https://en.wikipedia.org")
    assert browsing.pick_result("", RESULTS, 2)["url"].startswith("https://www.figma.com")
    assert browsing.pick_result("", RESULTS, 5) is None


def test_a_lookalike_address_does_not_pass_for_the_site():
    fake = [link("Free stuff", "https://figma.example-offers.com/win", 100),
            link("Figma", "https://www.figma.com/", 300)]
    assert browsing.pick_result("figma", fake)["url"] == "https://www.figma.com/"


class Page:
    """A results page that may or may not respond to a click."""

    def __init__(self, monkeypatch, responds_on):
        self.title, self.clicks, self.opened = "figma - Google Search", 0, []

        def click(item, app):
            self.clicks += 1
            if self.clicks == responds_on:
                self.title = "Figma"
            return {"success": True}

        monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": RESULTS})
        monkeypatch.setattr(hands, "front_title", lambda app: self.title)
        monkeypatch.setattr(hands, "click_item", click)
        monkeypatch.setattr(browsing.browser, "open_website",
                            lambda url: self.opened.append(url) or {"success": True})
        monkeypatch.setattr(browsing, "wait_until_ready", lambda *a, **k: None)
        clock = iter(range(0, 100000, 3))
        monkeypatch.setattr(browsing.time, "monotonic", lambda: next(clock))
        monkeypatch.setattr(browsing.time, "sleep", lambda s: None)


@pytest.mark.parametrize("responds_on,clicks,opened", [(1, 1, 0), (2, 2, 0), (99, 2, 1)])
def test_a_result_counts_as_opened_only_once_the_page_changes(monkeypatch, responds_on, clicks, opened):
    page = Page(monkeypatch, responds_on)
    assert browsing.open_result("figma", CHROME)["success"]
    assert page.clicks == clicks and page.opened == ["https://www.figma.com/"] * opened


def tab(label, x):
    return {"role": "AXRadioButton", "label": label, "web": False, "x": x, "y": 56, "enabled": True}


def test_the_newest_tab_of_that_name_is_closed_and_you_stay_where_you_were(monkeypatch):
    strip = [tab("Figma: old", 100), tab("Figma: new", 300), tab("Inbox", 500), tab("New Tab", 700)]
    state = {"title": "New Tab - Google Chrome", "clicked": []}

    def click(item, app):
        state["clicked"].append(item["label"])
        state["title"] = f"{item['label']} - Google Chrome"
        return {"success": True}

    def keys(combo, app, **options):
        strip.pop(1)
        state["title"] = "Inbox - Google Chrome"      # the neighbour comes forward
        return {"success": True}

    monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": list(strip)})
    monkeypatch.setattr(hands, "front_title", lambda app: state["title"])
    monkeypatch.setattr(hands, "click_item", click)
    monkeypatch.setattr(hands, "press_keys", keys)
    monkeypatch.setattr(browsing.time, "sleep", lambda s: None)
    assert browsing.close_tab("figma", CHROME)["success"]
    assert state["clicked"] == ["Figma: new", "New Tab"]


def test_an_unanswered_folder_permission_does_not_freeze_the_app_list(monkeypatch, tmp_path):
    release = router.threading.Event()
    real = router.Path.glob

    def glob(self, pattern):
        if self == tmp_path:
            release.wait(5)          # macOS holds the read until the user answers
        return real(self, pattern)

    monkeypatch.setattr(router.Path, "glob", glob)
    monkeypatch.setattr(router, "_GUARDED_FOLDERS", (str(tmp_path),))
    started = time.perf_counter()
    assert router._apps_in(str(tmp_path)) == [] and time.perf_counter() - started < 2
    release.set()


# --- whole turns ------------------------------------------------------------------

class Browser:
    """Stands in for the browser, recording what computer mode asked of it."""

    def __init__(self, monkeypatch):
        self.log = []

        def record(name, result=None):
            def run(*args, **kwargs):
                self.log.append((name, args[0] if args else None))
                return result or {"success": True, "message": f"{name} done."}
            return run

        monkeypatch.setattr(browsing, "default_browser", lambda: CHROME)
        monkeypatch.setattr(browsing, "wait_until_ready", lambda *a, **k: None)
        monkeypatch.setattr(browsing, "search", record("search"))
        monkeypatch.setattr(browsing, "submit", record("submit"))
        monkeypatch.setattr(browsing, "type_text", record("type", {"success": True, "search_box": True,
                                                                  "message": "Typed."}))
        monkeypatch.setattr(browsing, "open_result", record("result"))
        monkeypatch.setattr(browsing, "close_tab", record("close_tab"))
        monkeypatch.setattr(hands, "press_keys", record("keys"))
        monkeypatch.setattr(hands, "focused_field",
                            lambda app: {"role": "AXTextField", "label": "Address and search bar"})
        monkeypatch.setattr(brain, "browser_open", record("open"))
        monkeypatch.setattr(router, "installed_apps", lambda fresh=False: APPS)


def spoken(events):
    return " ".join(e["text"] for e in events if e["type"] == "delta" and not e.get("quiet")).strip()


def test_the_figma_walk_through_one_step_at_a_time(screen, monkeypatch, tmp_path):
    browser = Browser(monkeypatch)
    live.start("walk", CHROME)
    agent = _agent(tmp_path, NoModel())
    for said in ("open google", "type figma", "open figma website", "open new tab", "close figma",
                 "search what is peltier effect"):
        events = _turn(agent, said, "walk")
        assert spoken(events) == "", said          # quiet when it works, so listening carries on
        assert events[-2]["type"] == "control" or any(e["type"] == "control" for e in events), said
    assert [name for name, _ in browser.log] == ["open", "type", "submit", "result", "keys", "close_tab", "search"]
    assert browser.log[-1] == ("search", "what is peltier effect")
    assert screen.messages[-1]["state"] == "ready" and live.current("walk")


def test_a_failed_step_is_spoken_and_the_mode_stays_on(screen, monkeypatch, tmp_path):
    Browser(monkeypatch)
    monkeypatch.setattr(browsing, "search", lambda *a: {"success": False, "error": "Chrome is not in front."})
    live.start("f", CHROME)
    events = _turn(_agent(tmp_path, NoModel()), "search something", "f")
    assert "not in front" in spoken(events) and live.current("f")


def test_thats_all_ends_the_mode(screen, monkeypatch, tmp_path):
    Browser(monkeypatch)
    live.start("e", CHROME)
    events = _turn(_agent(tmp_path, NoModel()), "that's all", "e")
    assert "off" in spoken(events) and live.current("e") is None
    assert {"type": "mode", "continuous": False, "app": ""} in events


def _scrolling(monkeypatch, results):
    calls = {"glide": [], "released": []}
    answers = iter(results)
    monkeypatch.setattr(hands, "pointer_home", lambda: [5.0, 6.0])

    def glide(app, direction, home, continuing):
        calls["glide"].append(continuing)
        time.sleep(0.02)          # the real one takes a couple of seconds
        return next(answers)

    monkeypatch.setattr(hands, "glide", glide)
    monkeypatch.setattr(hands, "release_pointer", lambda home: calls["released"].append(home))
    return calls


def test_slow_scrolling_runs_to_the_end_of_the_page(screen, monkeypatch, tmp_path):
    moved, paused = {"success": True, "moved": True}, {"success": True, "moved": False}
    # One pause while more of the page loads is not the end of it; two in a row are.
    calls = _scrolling(monkeypatch, [moved, paused, moved, paused, paused])
    live.start("s", CHROME)
    events = _turn(_agent(tmp_path, NoModel()), "scroll page slowly till end", "s")
    assert calls["glide"] == [False, True, True, True, True] and calls["released"] == [[5.0, 6.0]]
    assert any(e.get("yields") for e in events if e["type"] == "control")
    assert any("end of the page" in e.get("text", "") for e in events)


def test_moving_the_mouse_keeps_the_pointer_with_the_user(screen, monkeypatch, tmp_path):
    calls = _scrolling(monkeypatch, [{"success": False, "code": "taken_over", "error": "You moved the mouse."}])
    live.start("m", CHROME)
    _turn(_agent(tmp_path, NoModel()), "keep scrolling", "m")
    assert calls["released"] == []


def test_a_new_command_stops_the_scroll_and_returns_the_pointer(screen, monkeypatch, tmp_path):
    calls = _scrolling(monkeypatch, [{"success": True, "moved": True}] * 20)
    live.start("n", CHROME)
    agent = _agent(tmp_path, NoModel())

    async def run():
        turn = agent.respond("keep scrolling", "n")
        async for event in turn:
            if event.get("state") == "step":
                break
        task = asyncio.ensure_future(turn.__anext__())
        while len(calls["glide"]) < 2:
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await turn.aclose()

    asyncio.run(run())
    assert calls["released"] == [[5.0, 6.0]] and len(calls["glide"]) < 20


def test_an_overtaken_task_cannot_end_the_newer_one(screen):
    shown = overlay_module.overlay
    old = shown.begin(CHROME)
    shown.begin(CHROME)
    shown.end("stopped", ticket=old)
    assert shown.active and screen.actions() == ["begin", "begin"]


def test_opening_a_website_starts_the_mode(screen, monkeypatch, tmp_path):
    Browser(monkeypatch)
    from tools import browser

    monkeypatch.setattr(browser.default_browser_controller, "_launcher", lambda *a, **k: None)
    from agent.tool_registry import create_default_registry
    from tools.jarvis_tools import register_jarvis_tools

    agent = _agent(tmp_path, NoModel())
    agent.registry_factory = lambda: register_jarvis_tools(create_default_registry())
    events = _turn(agent, "open google.com", "start")
    assert live.current("start").app == CHROME
    assert {"type": "mode", "continuous": True, "app": CHROME} in events


# --- choosing by name, however it was heard ---------------------------------------

PROFILES = ["Arjun Mehta", "Work", "Sunil Varma", "Library"]


def card(name, x, y):
    return {"role": "AXButton", "label": f"Open {name} profile", "web": True, "x": x, "y": y, "enabled": True}


CHOOSER = [card(name, 100 + 200 * (i % 2), 200 + 200 * (i // 2)) for i, name in enumerate(PROFILES)]
CHOOSER.append({"role": "AXButton", "label": "More actions for Sunil Varma", "web": True, "x": 9, "y": 9})


@pytest.fixture
def chooser(monkeypatch):
    clicked = []
    monkeypatch.setattr(browsing, "default_browser", lambda: CHROME)
    monkeypatch.setattr(browsing, "wait_until_ready", lambda *a, **k: None)
    monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": CHOOSER})
    monkeypatch.setattr(hands, "click_item",
                        lambda item, app: clicked.append(item["label"]) or {"success": True})
    return clicked


@pytest.mark.parametrize("heard", ["Sunil Varma", "sunil", "Sooneel Burma", "Sonilvarm"])
def test_a_name_heard_by_ear_still_finds_the_profile(chooser, heard):
    assert browsing.choose(heard, CHROME, kind="profile")["success"]
    assert chooser == ["Open Sunil Varma profile"]


def test_an_unclear_name_is_asked_about_and_nothing_is_clicked(chooser):
    result = browsing.choose("Zebra", CHROME, kind="profile")
    assert not result["success"] and chooser == [] and result["choices"] == PROFILES
    assert "Sunil Varma" in result["error"]


def test_profiles_are_counted_in_reading_order(chooser):
    browsing.choose("", CHROME, 2, "profile")
    browsing.choose("", CHROME, -1, "profile")
    assert chooser == ["Open Work profile", "Open Library profile"]


@pytest.mark.parametrize("said,name,position", [
    ("Select Sunil Varma profile.", "Sunil Varma", 0), ("open the work profile", "work", 0),
    ("Select a profile.", "", 0), ("choose the second profile", "", 2),
])
def test_ways_of_asking_for_a_profile(said, name, position):
    step = live.profile_step(said)
    assert (step["do"], step["kind"], step["name"], step["position"]) == ("choose", "profile", name, position)
    assert bool(step.get("loose")) == said.startswith("open")


@pytest.mark.parametrize("said", ["open my account", "create a new profile", "what is a profile"])
def test_not_every_mention_of_a_profile_is_a_choice(said):
    assert live.profile_step(said) is None


def test_which_one_can_be_answered_with_just_the_name(screen, chooser, tmp_path):
    agent = _agent(tmp_path, NoModel())
    asked = _turn(agent, "select a profile", "p")          # no mode yet: asking starts it
    assert "Which profile?" in spoken(asked) and chooser == []
    assert live.screen_names() == PROFILES                 # recognition is told to expect these
    _turn(agent, "Sunil Varma", "p")
    assert chooser == ["Open Sunil Varma profile"]


def test_a_risky_button_is_still_asked_about_when_chosen_by_ear(monkeypatch):
    items = [{"role": "AXButton", "label": "Delete", "web": True, "x": 1, "y": 1, "enabled": True}]
    monkeypatch.setattr(hands, "observe", lambda app="", quiet=False: {"success": True, "items": items})
    monkeypatch.setattr(hands, "click_item", lambda item, app: pytest.fail("clicked without asking"))
    assert browsing.choose("delight", CHROME)["requires_confirmation"]


@pytest.mark.parametrize("garbled", ["OpenCrow and Time. Figma.", "Select that thingy over there maybe"])
def test_a_misheard_step_is_not_searched_for(screen, chooser, tmp_path, garbled):
    live.start("g", CHROME)
    events = _turn(_agent(tmp_path, NoModel()), garbled, "g")
    assert "could not turn it into a step" in spoken(events) or "cannot see" in spoken(events)
    assert not any(e["type"] == "sources" for e in events) and chooser == []


def test_recognition_is_told_the_command_words_and_the_names_on_screen():
    import bridge

    live.start("h", CHROME).names = ["Priya Raman"]
    hint = bridge._speech_vocabulary()
    assert hint.endswith("new tab, select Priya Raman, profile.")
