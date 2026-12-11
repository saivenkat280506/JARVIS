"""Spoken questions about what JARVIS remembers, answered from memory without the model.

A question is only claimed when memory can answer it; otherwise it goes on to
the normal routing, so "what's my battery" or a question about something never
mentioned still works as before.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from storage import memory

Call = Dict[str, Any]


def _call(tool: str, **args: Any) -> Call:
    return {"tool": tool, "args": args}


def memory_intent(text: str, facts: List[str]) -> Optional[Call]:
    """recall_memory or forget_memory, when the request is one and memory can act on it."""
    t = " ".join(text.split()).strip().rstrip(".!?").strip()
    lower = t.lower()
    if re.fullmatch(r"(?:what|tell me what) (?:do |else do )?you (?:know|remember) about me|"
                    r"what (?:have i told you|do you have on me)|what(?:'s| is) in your memory|"
                    r"what do you remember", lower):
        return _call("recall_memory", about="me") if facts else None
    found = re.fullmatch(r"who(?:'s| is) (?P<name>[^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*)?) to me", t, re.I)
    if found and memory.relation_of(found.group("name"), facts):
        return _call("recall_memory", person=found.group("name"))
    found = re.fullmatch(r"who(?:'s| is) my (?P<rel>[a-z][a-z ]{1,40})", lower)
    if found and memory.person_for(found.group("rel"), facts):
        return _call("recall_memory", relation=found.group("rel"))
    found = re.fullmatch(r"(?:what|where)(?:'s| is| are) my (?P<what>[a-z][a-z ]{1,40})|"
                         r"where do i live|what(?:'s| is) my home ?town", lower)
    if found:
        thing = found.group("what") or "home city"
        if _mine(thing, facts):
            return _call("recall_memory", mine=thing)
        return None
    found = re.fullmatch(r"(?:what|tell me what)(?:'s| is) (?P<whose>[a-z][\w-]*(?: [a-z][\w-]*)?'s [a-z ]{2,30})", lower)
    if found:
        for fact in reversed(facts):
            if fact.lower().startswith(found.group("whose") + " is "):
                return _call("recall_memory", exact=fact)
    found = re.fullmatch(r"(?:please )?forget (?:that |about |the fact that )?(?P<what>.{3,80})", lower)
    if found and found.group("what") not in ("it", "that", "about it", "about that", "this", "everything"):
        if memory.matching(facts, found.group("what")) or _mine(re.sub(r"^my ", "", found.group("what")), facts):
            return _call("forget_memory", phrase=found.group("what"))
    return None


def _mine(thing: str, facts: List[str]) -> Optional[str]:
    """The latest fact about "my <thing>"."""
    thing = " ".join(thing.lower().split())
    if re.fullmatch(r"(?:home ?(?:city|town)?|city|address)", thing):
        wanted = "home"
    else:
        wanted = f"my {thing}"
    for fact in reversed(facts):
        if memory.slot(fact) == wanted:
            return fact
    for fact in reversed(facts):
        if re.search(rf"\bmy {re.escape(thing)}\b", fact, re.I):
            return fact
    return None


def recall(facts: List[str], about: str = "", person: str = "", relation: str = "", mine: str = "",
           exact: str = "") -> Dict[str, Any]:
    """A spoken answer from memory."""
    if exact:
        return {"success": True, "message": memory.spoken(exact)}
    if about:
        if not facts:
            return {"success": True, "message": "I have nothing about you in memory yet."}
        chosen = memory.relevant(facts, "", recent=8)
        more = len(facts) - len(chosen)
        tail = f" And {more} more things." if more > 0 else ""
        return {"success": True, "message": " ".join(memory.spoken(f) for f in chosen) + tail}
    if person:
        rel = memory.relation_of(person, facts)
        if rel:
            return {"success": True, "message": f"{person.strip().title()} is your {rel}."}
        return {"success": False, "error": f"You have not told me who {person} is."}
    if relation:
        name = memory.person_for(relation, facts)
        if name:
            return {"success": True, "message": f"Your {relation} is {name}."}
        return {"success": False, "error": f"You have not told me who your {relation} is."}
    if mine and (fact := _mine(mine, facts)):
        return {"success": True, "message": memory.spoken(fact)}
    return {"success": False, "error": "I do not have that in memory."}


def forget(store: Any, phrase: str) -> Dict[str, Any]:
    matches = store.forget_about(phrase)
    if not matches:
        return {"success": False, "error": "Nothing in memory matches that."}
    said = " ".join(memory.spoken(f) for f in matches[:5])
    if len(matches) > 1:
        return {"success": False, "matches": matches,
                "error": f"{len(matches)} things match, so I deleted nothing: {said} Tell me which one, in full."}
    return {"success": True, "forgotten": matches, "message": f"Forgotten: {said}"}
