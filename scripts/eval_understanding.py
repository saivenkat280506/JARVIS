#!/usr/bin/env python3
"""Score how well JARVIS decides what to do with a spoken request.

Runs the real decision code with the local model. Nothing is executed: every
handler is replaced by one that only records what was chosen.

    .venv/bin/python scripts/eval_understanding.py [--set core|computer|fresh|unseen|search|all] [--misses]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("DATABASE_PATH", tempfile.mkdtemp() + "/eval.db")

from agent import brain, router  # noqa: E402
from agent.ollama_client import OllamaClient  # noqa: E402
from storage.conversation import ConversationStorage  # noqa: E402
from tests.understanding_cases import COMPUTER, CORE, FRESH, SEARCH, UNSEEN  # noqa: E402

APPS = ["Calculator", "Notes", "Spotify", "Google Chrome", "Visual Studio Code", "Safari", "WhatsApp"]


class NoTasks:
    def list_tasks(self, **kwargs):
        return []


def recording_brain(client, store, chosen):
    instance = brain.Brain(client, lambda: None, lambda **k: None, store, NoTasks(), None, [], ["workshop"], "")

    def recorder(kind):
        async def handler(request, conv, said="", *args, calls=None, **kwargs):
            if kind == "instant":
                found = calls or router.fast_intents(request, ["workshop"], APPS) or []
                chosen.extend(c["tool"] for c in found)
            else:
                chosen.append(kind)
            yield {"type": "route", "route": kind}
        return handler

    for kind in ("instant", "act", "chat", "search", "news", "weather", "compose", "operate"):
        setattr(instance, f"_{kind}", recorder(kind))
    return instance


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("core", "computer", "fresh", "unseen", "search", "all"), default="all")
    parser.add_argument("--misses", action="store_true")
    args = parser.parse_args()
    router.installed_apps = lambda: APPS
    client = OllamaClient()
    store = ConversationStorage(Path(tempfile.mkdtemp(), "c.db"))
    sets = {"core": CORE, "computer": COMPUTER, "fresh": FRESH, "unseen": UNSEEN, "search": SEARCH}
    for name, cases in sets.items():
        if args.set not in (name, "all"):
            continue
        right, misses, times = 0, [], []
        for number, (said, expected, previous) in enumerate(cases):
            conv, chosen = f"{name}-{number}", []
            if previous:
                store.append_turn(conv, [{"role": "user", "content": previous[0]},
                                         {"role": "assistant", "content": previous[1]}])
                brain._topic_turns[conv] = 1
                brain._last_route[conv] = ("files" if previous[0].startswith("Find") else
                                           "joke" if "joke" in previous[0].lower() else "search")
            started = time.perf_counter()
            async for _ in recording_brain(client, store, chosen).respond(said, conv):
                pass
            times.append(time.perf_counter() - started)
            got = chosen[0] if chosen else "nothing"
            if got in expected.split("|"):
                right += 1
            else:
                misses.append(f"  {said!r}: wanted {expected}, got {got}")
        slow = [t for t in times if t > 0.2]
        print(f"{name}: {right}/{len(cases)} = {100 * right / len(cases):.0f}% | needed the model for "
              f"{len(slow)} | model decision average {sum(slow) / max(1, len(slow)):.2f}s")
        if args.misses:
            print("\n".join(misses))


if __name__ == "__main__":
    asyncio.run(main())
