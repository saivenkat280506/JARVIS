"""What "search", "find" and "look up" mean, decided before anything is searched.

The same words can mean a file on this Mac, an installed app, someone in the
contacts, a website, or a question for the web. Rules decide, and only claim a
request when the wording makes it clear; everything else is left to the normal
routing, which answers topics and questions from the web.

Nothing here touches the disk or the network except reading the small saved
contacts file, so it is safe to run on every request.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, Optional

from agent.file_intents import file_intent

Call = Dict[str, Any]

_VERB = re.compile(r"^(?:search(?: for)?|find(?! out\b)(?: me)?|look up|lookup|look for|locate)\s+(?P<what>.+)$", re.I)
_CONTACT_WORDS = r"(?:contacts?(?: app| list| book)?|address book|phone ?book)"
_SITE_WORDS = r"(?:website|web site|site|homepage|home page|web page)"
_IN_FOLDER = re.compile(r"\s+(?:in|inside|on|from|under) (?:my |the )?(desktop|documents|downloads|pictures|movies|music)"
                        r"(?: folder)?$")
_DOMAIN = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|in|ai|dev|co|app|edu|gov)", re.I)


def _call(tool: str, **args: Any) -> Call:
    return {"tool": tool, "args": args}


def _original(source: str, part: str) -> str:
    found = re.search(re.escape(part), source, re.I)
    return found.group(0) if found else part


def _contact(what: str) -> Optional[tuple]:
    """(name, wants_number) when the words ask for someone in the contacts."""
    lower = what.lower()
    for pattern in (
        # A number is someone's only when said so: "the helpline number" is a web question.
        rf"(?:for )?(?P<name>my [a-z]+(?: [a-z]+)?|[^\W\d_][\w-]*(?: [^\W\d_][\w-]*)?)(?:'s|s') "
        rf"(?P<number>(?:phone |mobile |whatsapp )?number|contact(?: details| info)?)",
        rf"(?:for )?(?P<name>.+?) (?:in|on|from) (?:my |the )?{_CONTACT_WORDS}",
        rf"(?:my |the )?{_CONTACT_WORDS} for (?P<name>.+)",
        r"(?:the |a )?contact (?:named |called |for )?(?P<name>.+)",
        r"(?:the )?(?:phone |mobile )?number of (?P<name>my [a-z]+(?: [a-z]+)?)",
    ):
        found = re.fullmatch(pattern, lower)
        if found:
            name = re.sub(r"^(?:my|the) ", "", found.group("name")).strip()
            if name and len(name.split()) <= 3 and name not in ("me", "my", "it", "that", "a", "the"):
                return name, bool(re.search(r"\bnumber\b", lower))
    return None


_DESCRIBING = set("what which who whose how why where when that for to with like best good free better new any some "
                  "is are can".split())


def exact_app(name: str, match_app: Callable[[str], Optional[str]]) -> Optional[str]:
    """The installed app only if this is its name or a known short name, not merely close to it."""
    from agent.router import _ALIASES  # imported here: the router imports this module

    words = name.lower().split()
    if not words or len(words) > 3 or _DESCRIBING & set(words):
        return None
    app = match_app(name)
    squash = lambda value: re.sub(r"[ .]", "", value.lower())  # noqa: E731
    if app and (squash(app) == squash(name) or _ALIASES.get(" ".join(words)) == app):
        return app
    return None


def may_be_public(text: str) -> bool:
    """"Find Apple's phone number" may mean a company: unlike "in my contacts" or "my doctor's number"."""
    found = _VERB.match(" ".join(text.split()).rstrip(".!? "))
    if not found:
        return False
    what = re.sub(r"^(?:for )", "", found.group("what").strip().lower())
    return bool(re.fullmatch(r"(?!my )[\w-]+(?: [\w-]+)?(?:'s|s') (?:(?:phone |mobile |whatsapp )?number|"
                             r"contact(?: details| info)?)", what))


def search_intent(text: str, match_app: Callable[[str], Optional[str]],
                  website_for: Callable[[str], Optional[str]],
                  contacts: Iterable[str] = ()) -> Optional[Call]:
    """The tool a search-like request clearly means, or None to leave it to normal routing.

    Order: files (the existing rules), contacts, apps, websites. A topic or a
    question returns None and is looked up on the web as before.
    """
    original = " ".join(text.split()).rstrip(".!? ")
    found = _VERB.match(original)
    if not found:
        return None
    what = found.group("what").strip()
    lower = what.lower()
    if file_intent(original):
        return None                      # the file rules already understand it
    if person := _contact(what):
        return _call("find_contact", name=_original(what, person[0]), number=person[1])
    app_words = re.fullmatch(r"(?:for )?(?:the |an? )?(?P<name>.+?) (?:app|application)(?: on (?:my|this|the) "
                             r"(?:mac|computer|laptop))?|(?:for )?(?:the |an? )?app (?:called |named )?(?P<other>.+)",
                             lower)
    if app_words:
        name = app_words.group("name") or app_words.group("other")
        if app := exact_app(name, match_app):
            return _call("find_app", name=app)
        return None                      # a description, or an app this Mac does not have
    site = re.fullmatch(rf"(?:for )?(?:the )?(?P<name>.+?)(?:'s)? (?:official )?{_SITE_WORDS}", lower)
    if site and (url := website_for(site.group("name"))):
        return _call("open_website", url=url)
    if re.search(r"\b(?:youtube|google)\b", lower):
        return None                      # handled as a site search elsewhere
    # "Find my tax return in documents": a named folder can only mean files.
    place = _IN_FOLDER.search(lower)
    if place and re.match(r"(?:for )?(?:my|the|a|an|all|any|some)\b", lower):
        query = re.sub(r"^(?:for )?(?:my|the|a|an|all|any|some)\s+", "", lower[:place.start()]).strip()
        if query:
            return _call("search_files", query=query, kind="", folder=place.group(1), when="")
    if domain := _DOMAIN.fullmatch(re.sub(r"^(?:for |the )+", "", lower)):
        return _call("open_website", url=domain.group(0))
    bare = re.sub(r"^(?:for |the |my )+", "", lower).strip()
    # A bare name is an app only for "find" and "look for": "search Maps" is still a web search.
    finding = re.match(r"(?:find|look for|locate)\b", original, re.I)
    if finding and bare and (app := match_app(bare)) and app.lower() == bare:
        return _call("find_app", name=app)
    known = {name.lower(): name for name in contacts}
    if bare in known or (bare and any(n.split()[0] == bare for n in known)):
        return _call("find_contact", name=_original(what, bare), number=False)
    return None


def explicit_local(text: str) -> bool:
    """A file or contact search that must not be typed into a browser's search box."""
    original = " ".join(text.split()).rstrip(".!? ")
    found = _VERB.match(original)
    if not found:
        return False
    return bool(_contact(found.group("what")) or file_intent(original))


def found_app(name: str, match_app: Callable[[str], Optional[str]]) -> Dict[str, Any]:
    """Whether an app is installed, said plainly."""
    app = match_app(name)
    if app:
        return {"success": True, "app": app, "message": f"{app} is installed. Say open {app} to start it."}
    return {"success": False, "error": f"I do not see an app called {name} on this Mac."}
