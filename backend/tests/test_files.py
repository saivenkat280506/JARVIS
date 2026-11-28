"""File abilities: what is recognised, and what is never allowed (temporary home)."""
import asyncio
import os
import subprocess

import pytest

from agent import brain, router
from agent.file_intents import compose_request, file_intent
from storage.conversation import ConversationStorage
from tools import files


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    for name in ("Desktop", "Documents", "Downloads"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(files, "_home", lambda: root)
    files._last_results.clear()
    return root


@pytest.fixture
def opened(monkeypatch):
    """Record calls to /usr/bin/open instead of making them."""
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args[1:])
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(files.subprocess, "run", fake_run)
    return calls


# --- creating ----------------------------------------------------------------

def test_creating_never_overwrites(home):
    first = files.create_file("notes", "one", "desktop")
    second = files.create_file("notes", "two", "desktop")
    assert (home / "Desktop/notes.txt").read_text() == "one\n"
    assert (home / "Desktop/notes 2.txt").read_text() == "two\n"
    assert first["success"] and second["success"]


def test_names_cannot_escape_the_folder(home):
    result = files.create_file("../../.ssh/authorized_keys", "x", "desktop")
    assert result["success"]
    assert all(p.parent == home / "Desktop" for p in (home / "Desktop").iterdir())
    assert not (home / ".ssh").exists()
    assert not result["path"].rsplit("/", 1)[1].startswith(".")


@pytest.mark.parametrize("name", ["run.command", "run.sh", "agent.plist", "setup.pkg", "tool.scpt", "x.app"])
def test_runnable_types_are_not_written(home, name):
    assert not files.create_file(name, "echo hi", "desktop")["success"]
    assert list((home / "Desktop").iterdir()) == []


@pytest.mark.parametrize("folder", ["pictures", "library", "/etc", "..", "applications"])
def test_files_are_written_only_in_the_three_folders(home, folder):
    assert not files.create_file("a.txt", "x", folder)["success"]
    assert not files.create_folder("a", folder)["success"]


def test_created_files_are_not_executable(home):
    path = files.create_file("script.py", "print(1)", "documents")["path"]
    assert not os.access(path, os.X_OK)


def test_creating_a_folder(home):
    assert files.create_folder("College Projects", "desktop")["success"]
    assert (home / "Desktop/College Projects").is_dir()
    assert not files.create_folder("Evil.app", "desktop")["success"]


# --- opening -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["go.command", "install.pkg", "disk.dmg", "link.webloc", "noext"])
def test_anything_that_could_run_is_only_shown(home, opened, name):
    path = home / "Downloads" / name
    path.write_text("x")
    result = files.open_path(path)
    assert result["success"] and opened == [["-R", str(path.resolve())]]


def test_executable_file_is_only_shown(home, opened):
    path = home / "Downloads" / "picture.png"
    path.write_text("x")
    path.chmod(0o755)
    files.open_path(path)
    assert opened[0][0] == "-R"


def test_code_opens_in_a_text_editor(home, opened):
    path = home / "Desktop" / "main.py"
    path.write_text("print(1)")
    files.open_path(path)
    assert opened == [["-t", str(path.resolve())]]


def test_links_out_of_the_home_folder_are_refused(home, opened, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    link = home / "Desktop" / "innocent.txt"
    link.symlink_to(outside)
    assert not files.open_path(link)["success"] and opened == []


def test_listing_remembers_what_can_be_opened(home, opened):
    (home / "Desktop" / "a.txt").write_text("a")
    (home / "Desktop" / ".hidden").write_text("h")
    listed = files.list_folder("desktop")
    assert listed["count"] == 1 and files.open_result(1)["success"]
    assert not files.open_result(7)["success"]


def test_search_text_cannot_alter_the_spotlight_query(home, monkeypatch):
    queries = []

    def fake_run(args, **kwargs):
        queries.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(files.subprocess, "run", fake_run)
    files.search_files('report" || kMDItemFSName == "*', "", "")
    assert queries[0][1] == "-onlyin" and queries[0][2] == str(home)
    assert '||' not in queries[0][3] and 'report' in queries[0][3]
    assert queries[0][3].count('"') % 2 == 0


def test_search_hides_system_and_hidden_places(home, monkeypatch):
    found = [home / "Documents/cv.pdf", home / "Library/cv.pdf", home / ".cache/cv.pdf",
             home / "code/node_modules/cv.pdf", home / "Desktop/Some.app/cv.pdf"]
    monkeypatch.setattr(files.subprocess, "run", lambda args, **k: subprocess.CompletedProcess(
        args, 0, "\n".join(map(str, found)), ""))
    result = files.search_files("cv")
    assert [f["name"] for f in result["files"]] == ["cv.pdf"] and result["count"] == 1


# --- understanding file requests ------------------------------------------------

@pytest.mark.parametrize("said,tool,args", [
    ("Create a file called shopping list on my desktop", "create_file",
     {"name": "shopping list", "folder": "desktop"}),
    ("create a file called todo with buy milk and call the bank for me", "create_file",
     {"name": "todo", "content": "buy milk and call the bank for me", "folder": "desktop"}),
    ("Make a new text file named ideas in documents", "create_file", {"name": "ideas.txt", "folder": "documents"}),
    ("Make a new folder named Invoices in my documents", "create_folder",
     {"name": "Invoices", "folder": "documents"}),
    ("Search for PDF files in my downloads", "search_files", {"kind": "pdf", "folder": "downloads"}),
    ("Find files named invoice", "search_files", {"query": "invoice"}),
    ("Where is my project report", "search_files", {"query": "project report"}),
    ("Search my Mac for the budget spreadsheet", "search_files", {"query": "budget", "kind": "spreadsheet"}),
    ("Find the images I downloaded today", "search_files",
     {"kind": "image", "folder": "downloads", "when": "today"}),
    ("Show me my recent files", "search_files", {"when": "recent"}),
    ("Show me the files on my desktop", "list_folder", {"folder": "desktop"}),
    ("What's in my downloads folder", "list_folder", {"folder": "downloads"}),
    ("Open the second one", "open_result", {"position": 2}),
    ("Show it in Finder", "reveal_result", {"position": 1}),
    ("Open it in Finder", "reveal_result", {"position": 1}),
    ("Open my resume", "open_file", {"query": "resume"}),
])
def test_file_requests_are_recognised(said, tool, args):
    assert file_intent(said) == {"tool": tool, "args": args}


@pytest.mark.parametrize("said", [
    "Find the best laptops for students", "Search for the score of the match", "Where is the Eiffel Tower",
    "Find out about file systems", "Open Notes", "Open my downloads folder", "What is in a black hole",
    "Show me the latest iPhone", "Where is my phone", "Open it",
])
def test_other_requests_are_not_mistaken_for_files(said):
    assert file_intent(said) is None


def test_writing_requests_are_composed_not_copied():
    assert compose_request("Create a python file that prints ten primes")["name"] == "ten primes.py"
    spec = compose_request("Write a poem about rain and save it to a file in documents")
    assert spec["folder"] == "documents" and spec["name"].endswith(".txt")
    assert compose_request("Create a file with a list of ten fruits")
    assert compose_request("Create a file called todo with buy milk") is None
    assert compose_request("Write a poem about rain") is None


# --- through the voice brain ------------------------------------------------------

class Writer:
    async def stream_chat(self, messages, **kwargs):
        for piece in ("```\n", "Rain falls ", "softly.\n", "```"):
            yield piece

    async def chat_json(self, *args, **kwargs):
        raise AssertionError("these requests need no decision from the model")


class NoTasks:
    def list_tasks(self, **kwargs):
        return []


def say(agent, text, conv="c"):
    async def run():
        return [event async for event in agent.respond(text, conv)]
    events = asyncio.run(run())
    return "".join(e.get("text", "") for e in events if e["type"] == "delta").strip(), events


@pytest.fixture
def agent(tmp_path):
    from agent.tool_registry import create_default_registry
    from tools.jarvis_tools import register_jarvis_tools

    return brain.Brain(Writer(), lambda: register_jarvis_tools(create_default_registry()), lambda **k: None,
                       ConversationStorage(tmp_path / "c.db"), NoTasks(), None, [], [], "")


def test_composed_file_is_saved_without_fences(home, agent):
    reply, _ = say(agent, "Write a poem about rain and save it to a file on my desktop")
    saved = list((home / "Desktop").iterdir())
    assert len(saved) == 1 and saved[0].read_text() == "Rain falls softly.\n"
    assert "Created" in reply


def test_make_a_file_then_open_it(home, opened, agent):
    say(agent, "Create a file called wishlist on my desktop")
    reply, _ = say(agent, "Open it")
    assert opened == [["-t", str((home / "Desktop/wishlist.txt").resolve())]] and "wishlist" in reply


def test_say_that_again_repeats_the_last_reply(agent):
    first, _ = say(agent, "Tell me a joke")
    again, _ = say(agent, "Sorry, say that again")
    assert first and again == first


def test_another_joke_is_a_different_joke(agent):
    first, _ = say(agent, "Tell me a joke")
    second, _ = say(agent, "Another one")
    assert second and second != first


def test_tool_list_offers_file_abilities():
    from agent.tool_registry import create_default_registry
    from tools.jarvis_tools import register_jarvis_tools

    registry = register_jarvis_tools(create_default_registry())
    for name in ("search_files", "open_file", "create_file", "create_folder"):
        assert registry.get(name)
    assert registry.get("find_files") is None
