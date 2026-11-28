"""Requests the rules alone must decide correctly, with the model unavailable.

The full score, including the model's decisions, comes from
scripts/eval_understanding.py.
"""
import asyncio

import pytest

from agent import brain, router
from storage.conversation import ConversationStorage
from tests.understanding_cases import COMPUTER, CORE

APPS = ["Calculator", "Notes", "Spotify", "Google Chrome", "Visual Studio Code", "Safari", "WhatsApp"]


class NeedsModel(Exception):
    pass


class NoModel:
    async def chat_json(self, *args, **kwargs):
        raise NeedsModel


class NoTasks:
    def list_tasks(self, **kwargs):
        return []


def decide(tmp_path, said, previous):
    chosen = []
    store = ConversationStorage(tmp_path / "c.db")
    instance = brain.Brain(NoModel(), lambda: None, lambda **k: None, store, NoTasks(), None, [], ["workshop"], "")
    for kind in ("instant", "act", "chat", "search", "news", "weather", "compose", "operate"):
        async def handler(request, conv, said="", *args, kind=kind, calls=None, **kwargs):
            if kind == "instant":
                found = calls or router.fast_intents(request, ["workshop"], APPS) or []
                chosen.extend(c["tool"] for c in found)
            else:
                chosen.append(kind)
            yield {"type": "route", "route": kind}
        setattr(instance, f"_{kind}", handler)

    async def run():
        async for _ in instance.respond(said, "c"):
            pass

    if previous:
        store.append_turn("c", [{"role": "user", "content": previous[0]},
                                {"role": "assistant", "content": previous[1]}])
        brain._topic_turns["c"] = 1
        brain._last_route["c"] = "files" if previous[0].startswith("Find") else "search"
    else:
        brain._last_route.pop("c", None)
    asyncio.run(run())
    return chosen[0] if chosen else "nothing"


# Without the model a few follow-ups and unclear phrasings cannot be placed.
_RULES_ONLY = [case for case in CORE + COMPUTER if case[2] is None]


@pytest.mark.parametrize("said,expected,previous", _RULES_ONLY, ids=[c[0] for c in _RULES_ONLY])
def test_clear_requests(tmp_path, monkeypatch, said, expected, previous):
    monkeypatch.setattr(router, "installed_apps", lambda: APPS)
    got = decide(tmp_path, said, previous)
    # When the model is needed and fails, a factual question is still searched.
    assert got in expected.split("|")


@pytest.mark.parametrize("spoken,cleaned", [
    ("Okay, leave that. Can you just tell me about Elon Musk?", "tell me about Elon Musk?"),
    ("What is the time, JARVIS?", "What is the time?"),
    ("Hey Jarvis can you open Notes", "open Notes"),
    ("Okay, I want like how the government works", "tell me how the government works"),
    ("Who is Jarvis", "Who is Jarvis"),
    ("Tell me about Jarvis", "Tell me about Jarvis"),
])
def test_stage_setting_and_his_name_are_dropped(spoken, cleaned):
    assert router.clean_request(spoken) == cleaned
