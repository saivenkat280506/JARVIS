"""Search that works out what is being looked for before looking."""
import pytest

from agent import brain, live, router, search_intents
from tests.test_understanding import APPS, decide
from tests.understanding_cases import SEARCH
from tools import messaging


@pytest.mark.parametrize("said,expected,previous", SEARCH, ids=[c[0] for c in SEARCH])
def test_search_requests_are_understood_by_the_rules(tmp_path, monkeypatch, said, expected, previous):
    monkeypatch.setattr(router, "installed_apps", lambda *a, **k: APPS)
    assert decide(tmp_path, said, previous) in expected.split("|")


def resolve(text, contacts=()):
    return search_intents.search_intent(text, lambda name: router.match_app(name, APPS), router.website_for,
                                        contacts)


def test_contact_search_reads_no_number_unless_asked():
    assert resolve("Find Meera in my contacts") == {"tool": "find_contact", "args": {"name": "Meera", "number": False}}
    assert resolve("look up Meera's number")["args"] == {"name": "Meera", "number": True}


def test_saved_contact_names_are_recognised_when_given():
    assert resolve("find meera", contacts=["Meera Iyer"])["tool"] == "find_contact"
    assert resolve("find meera") is None


def test_files_stay_with_the_file_rules():
    assert resolve("Find my resume") is None
    assert router.fast_intents("Find my resume", [], APPS)[0]["tool"] == "search_files"


def test_find_and_open_opens_the_newest_match():
    assert router.fast_intents("find and open my project report", [], APPS) == [
        {"tool": "open_file", "args": {"query": "project report"}}]
    assert router.fast_intents("look for the budget sheet in documents and open it", [], APPS) == [
        {"tool": "open_file", "args": {"query": "budget sheet", "folder": "documents"}}]


def test_topics_are_left_to_the_web():
    for said in ("search for the best budget headphones", "look up how tides work", "find out who won"):
        assert resolve(said) is None


def test_contact_details_are_spoken_carefully(monkeypatch):
    monkeypatch.setattr(messaging, "saved_contacts", lambda: {"Meera Iyer": "+91 90000 00003"})
    monkeypatch.setattr(messaging, "_address_book", lambda name: pytest.fail("saved contacts come first"))
    found = messaging.find_contact("Meera")
    assert found["success"] and "Meera Iyer" in found["message"] and "90000" not in found["message"]
    assert "+91 90000 00003" in messaging.find_contact("Meera", number=True)["message"]


def test_unknown_contact(monkeypatch):
    monkeypatch.setattr(messaging, "saved_contacts", lambda: {})
    monkeypatch.setattr(messaging, "_address_book", lambda name: [])
    assert not messaging.find_contact("Zoltan")["success"]


def test_app_search_says_whether_it_is_installed():
    match = lambda name: router.match_app(name, APPS)  # noqa: E731
    assert search_intents.found_app("notes", match)["message"].startswith("Notes is installed")
    assert not search_intents.found_app("Photoshop", match)["success"]


def test_computer_mode_searches_the_browser_but_not_for_contacts_or_files(monkeypatch):
    monkeypatch.setattr(router, "installed_apps", lambda *a, **k: APPS)
    session = live.Session("Safari")
    match = lambda name: router.match_app(name, APPS)  # noqa: E731
    assert live.parse("search for running shoes", session, match) == [{"do": "search", "query": "running shoes"}]
    assert live.parse("search for Meera in my contacts", session, match) is None
    assert live.parse("search for my resume in downloads", session, match) is None


def test_contact_search_runs_off_the_event_loop(tmp_path, monkeypatch):
    import asyncio

    from storage.conversation import ConversationStorage

    monkeypatch.setattr(router, "installed_apps", lambda *a, **k: APPS)
    calls = []
    monkeypatch.setitem(brain._LOCAL_TOOLS, "find_contact",
                        lambda name, number=False: calls.append((name, number)) or
                        {"success": True, "message": "I found Meera Iyer in your contacts."})

    class NoTasks:
        def list_tasks(self, **kwargs):
            return []

    agent = brain.Brain(None, lambda: None, lambda **k: None, ConversationStorage(tmp_path / "c.db"), NoTasks(),
                        None, [], [], "")

    async def run():
        return [e async for e in agent.respond("Find Meera in my contacts", "s")]

    events = asyncio.run(run())
    assert calls == [("Meera", False)]
    assert "I found Meera Iyer" in "".join(e.get("text", "") for e in events if e["type"] == "delta")


def test_weather_news_and_other_web_questions_stay_on_the_web():
    apps = APPS + ["Weather", "News", "Music", "Maps", "Photos", "Stocks", "Calendar"]
    for said in ("look up the weather", "search the news", "search for music", "look up the helpline number",
                 "find the phone number of the nearest hospital", "search Maps"):
        calls = router.fast_intents(said, [], apps) or []
        assert not any(c["tool"] in ("find_app", "find_contact") for c in calls), said
    assert router.classify("look up the weather") == "weather"
    assert router.fast_intents("find Maps", [], apps) == [{"tool": "find_app", "args": {"name": "Maps"}}]


@pytest.mark.parametrize("said", ["search for a good note taking app", "find the best app", "look up the Photoshop app",
                                  "find an app that edits video", "search for the Note app"])
def test_only_an_exactly_named_app_is_looked_for_on_the_mac(said):
    assert resolve(said) is None


@pytest.mark.parametrize("said", ["find and open Spotify", "find and open the Notes app",
                                  "look for Calculator and open it"])
def test_find_and_open_an_installed_app(said):
    apps = APPS + ["Spotify", "Notes", "Calculator"]
    assert router.fast_intents(said, [], apps)[0]["tool"] == "open_application"


def test_find_and_open_my_file_stays_a_file():
    assert router.fast_intents("find and open my notes", [], APPS + ["Notes"])[0]["tool"] == "open_file"


@pytest.mark.parametrize("said,web", [("look up Amazon's contact details", True), ("find Apple's phone number", True),
                                      ("find Meera in my contacts", False), ("find my doctor's number", False)])
def test_an_unknown_organisation_is_looked_up_on_the_web(tmp_path, monkeypatch, said, web):
    import asyncio

    from storage.conversation import ConversationStorage

    monkeypatch.setattr(router, "installed_apps", lambda *a, **k: APPS)
    monkeypatch.setattr(messaging, "saved_contacts", lambda: {})
    monkeypatch.setattr(messaging, "_address_book", lambda name: [])

    class NoTasks:
        def list_tasks(self, **kwargs):
            return []

    agent = brain.Brain(None, lambda: None, lambda **k: None, ConversationStorage(tmp_path / "c.db"), NoTasks(),
                        None, [], [], "")
    searched = []

    async def search(request, conv, said=""):
        searched.append(request)
        yield {"type": "route", "route": "search"}

    monkeypatch.setattr(agent, "_search", search)

    async def run():
        return [e async for e in agent.respond(said, "s")]

    asyncio.run(run())
    assert bool(searched) is web
