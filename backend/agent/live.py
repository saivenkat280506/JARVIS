"""Computer mode: a run of spoken steps, each understood in the light of the last.

"Open Google", "type Figma", "open the Figma website", "scroll slowly to the
end", "close Figma" arrive one at a time. While the mode is on, JARVIS remembers
which app he is working in, so no step has to name it. It starts by itself when
a website is opened or the screen is used, and ends on "that's all" or after a
few quiet minutes. Nothing here uses the model, so each step is immediate.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent import router
from agent.file_intents import file_intent
from agent.screen_intents import screen_intent
from agent.search_intents import explicit_local
from tools import hands

Action = Dict[str, Any]
MatchApp = Callable[[str], Optional[str]]

LIFETIME = 180.0
_ORDINALS = {"first": 1, "top": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "last": -1}
_PROFILE = re.compile(r"(?P<verb>select|choose|pick|open|use|switch to|go to|click(?: on)?) "
                      r"(?:(?:the|my|a|an|any|one) )?(?:(?P<name>.+?)(?:'s)? )??(?P<chrome>chrome )?"
                      r"profiles?(?: named (?P<named>.+))?", re.I)
# A step's opening word, or "open"/"close" run into the next by a mishearing ("opencrow").
_COMMAND_START = re.compile(r"(?:open|close|select|click|type(?! of\b)|scroll|press)\b|"
                            r"(?:open|close)(?!ing|ed|er|est|ly|ness|ai\b|s\b)[a-z]{3,}", re.I)
# "Choose a good film for me" is a question for JARVIS, not something on screen.
_NOT_ON_SCREEN = re.compile(r"(?:a|an|some|any|between|from|me|one of|whichever|what|which)\b|.*\bfor (?:me|us)\b", re.I)
_MODE_ON = re.compile(r"(?:(?:start|enter|begin|turn on|enable|switch (?:to|on)|go (?:in)?to) (?:the )?)?"
                      r"(?:computer|continuous|control)(?: control| computer)? mode(?: on)?", re.I)
_MODE_OFF = re.compile(
    r"(?:(?:stop|exit|end|leave|quit|turn off|disable|close) (?:the )?(?:computer|continuous|control)(?: control| computer)? mode"
    r"|(?:computer|continuous|control) mode off|that(?:'s| is| will be) (?:all|it)(?: for now)?"
    r"|(?:i'm|i am|we're|we are) (?:done|finished)(?: here| now)?)", re.I)


@dataclass
class Session:
    app: str
    searched: bool = False       # the page in front shows results that were asked for
    pending_search: bool = False  # words sit in a search box, not yet submitted
    expires: float = field(default_factory=lambda: time.monotonic() + LIFETIME)
    choices: List[str] = field(default_factory=list)   # names just offered, awaiting one
    names: List[str] = field(default_factory=list)     # what is on screen, to help recognition

    @property
    def browsing(self) -> bool:
        return hands.is_browser(self.app)

    def touch(self) -> None:
        self.expires = time.monotonic() + LIFETIME


_sessions: Dict[str, Session] = {}


def current(conv: str) -> Optional[Session]:
    session = _sessions.get(conv)
    if session and time.monotonic() >= session.expires:
        _sessions.pop(conv, None)
        return None
    return session


def start(conv: str, app: str) -> Session:
    """Begin the mode, or move it to another app."""
    session = current(conv)
    if session is None or session.app.lower() != app.lower():
        session = _sessions[conv] = Session(app)
    session.touch()
    return session


def end(conv: str) -> bool:
    return _sessions.pop(conv, None) is not None


def screen_names() -> List[str]:
    """Names seen on screen in any running mode, which the user is likely to say next."""
    found: List[str] = []
    for conv in list(_sessions):
        if session := current(conv):
            found += session.choices + session.names
    return list(dict.fromkeys(found))


def profile_step(text: str) -> Optional[Action]:
    """"Select the Work profile" or "select a profile".

    "Loose" marks wording such as "open ... profile", which may also mean a link on
    the page; "select" and "Chrome profile" can only mean the chooser.
    """
    found = _PROFILE.fullmatch(" ".join(text.split()).strip(" .!?,"))
    if not found:
        return None
    loose = found.group("verb").lower() not in ("select", "choose", "pick") and not found.group("chrome")
    name = (found.group("named") or found.group("name") or "").strip()
    # "Open my LinkedIn profile" is about the website.
    if name.lower() == "new" or router.website_for(name):
        return None
    position = _ORDINALS.get(name.lower(), 0)
    if position or name.lower() in ("a", "the", "my", "chrome", "other", "different", "another"):
        name = ""
    if loose and not name and not position:
        return None
    step: Action = {"do": "choose", "kind": "profile", "name": name, "position": position}
    return {**step, "loose": True} if loose else step


def looks_like_command(text: str) -> bool:
    """Meant as a step, whether or not it was understood."""
    return bool(_COMMAND_START.match(text.strip())) and not text.strip().endswith("?")


def mode_command(text: str) -> str:
    """"on", "off" or ""."""
    t = text.strip().rstrip(".!? ")
    if _MODE_OFF.fullmatch(t):
        return "off"
    return "on" if _MODE_ON.fullmatch(t) else ""


def _scroll(t: str) -> Optional[Action]:
    found = re.fullmatch(r"(?:(?:keep|start|continue|begin) )?(?:(?:slowly|gently) )?scroll(?:ing)?(?P<rest>(?: .+)?)", t)
    if not found:
        return None
    rest = found.group("rest")
    allowed = (r"(?: (?:the|this|a|my|page|website|webpage|site|screen|down|downwards|up|upwards|slowly|slow|gently|"
               r"smoothly|all|way|continuously|till|until|to|end|bottom|top|of|it|please|more|again|bit|little))*")
    if not re.fullmatch(allowed, rest):
        return None
    words = set(t.split())
    up = bool(words & {"up", "upwards", "top"}) and not words & {"down", "bottom"}
    slow = bool(words & {"slowly", "slow", "gently", "smoothly", "continuously", "keep", "continue", "till", "until"})
    if not slow and words & {"top", "bottom", "end"}:
        return {"do": "scroll", "direction": "top" if up else "bottom", "slow": False}
    return {"do": "scroll", "direction": "up" if up else "down", "slow": slow}


def _one(text: str, session: Session, match_app: MatchApp) -> Optional[Action]:
    original = " ".join(text.split()).strip(" .!?,")
    original = re.sub(r"^(?:(?:and|then|now|next|after that|also|okay|ok|so)[\s,]+)+", "", original, flags=re.I)
    t = original.lower()
    if not t:
        return None
    browsing = session.browsing
    if session.choices:
        # The answer to "which one?": a position, or one of the names.
        reply = re.sub(r"^(?:(?:select|choose|pick|open|use) )?(?:the )?| (?:one|profile)$", "", t)
        if reply in _ORDINALS:
            return {"do": "choose", "kind": "profile", "name": "", "position": _ORDINALS[reply]}
        if len(reply.split()) <= 4 and router.closest_name(reply, session.choices):
            return {"do": "choose", "kind": "profile", "name": reply, "position": 0}
    if browsing and (profile := profile_step(original)):
        return profile
    if re.fullmatch(r"(?:stop|halt|cancel|wait|enough)(?: (?:scrolling|it|that|there|now|the scroll(?:ing)?))?", t):
        return {"do": "stop"}
    if scroll := _scroll(t):
        return scroll
    if re.fullmatch(r"(?:(?:press|hit|tap) (?:the )?)?(?:enter|return)(?: key)?|search(?: it| that| now)|"
                    r"submit(?: it| that| now)?", t):
        return {"do": "submit"}
    # "Tab" is often recognised as "time" or "tap", and "type" as "tite".
    if browsing and re.fullmatch(r"(?:(?:open|create|make|start) )?(?:a |an |one )?new (?:tab|tap|time)", t) \
            or re.fullmatch(r"(?:(?:open|create|make|start) )?(?:a |an |one )?new tab", t):
        return {"do": "key", "keys": "cmd+t"}
    if browsing and re.fullmatch(r"close (?:it|this|that|this one|that one)(?: now)?", t):
        return {"do": "key", "keys": "cmd+w"}        # the tab: never the whole browser
    if re.fullmatch(r"close (?:this |the |that |the current |current )?tab", t) \
            or browsing and re.fullmatch(r"close (?:this |that |the current |current )(?:tap|time)", t):
        return {"do": "key", "keys": "cmd+w"}
    if found := re.fullmatch(r"(?:type|tite|tight)(?: in| out)? (.+)", original, re.I):
        words = found.group(1).strip(" \"'“”")
        if words.lower().startswith("of ") or re.search(r"\b(?:in|into) [\w ]+$", words) and \
                screen_intent(original, match_app) and "app" in screen_intent(original, match_app)["args"]:
            return None
        return {"do": "type", "text": words}

    if browsing:
        ordinal = "|".join(_ORDINALS)
        if found := re.fullmatch(rf"(?:open|click(?: on)?|go to|visit|select|choose) (?:the )?({ordinal}) "
                                 r"(?:search )?(?:result|link|website|site|one|page)", t):
            return {"do": "result", "name": "", "position": _ORDINALS[found.group(1)]}
        if found := re.fullmatch(r"(?:search(?: google| the web)?(?: for| about)?|google|look up) (.+)", t):
            query = original[found.start(1):]
            # Files on this Mac and YouTube have their own handling.
            if file_intent(original) or explicit_local(original) or re.search(r"\bon youtube$|^youtube\b", query, re.I):
                return None
            return {"do": "search", "query": query}
        if found := re.fullmatch(r"(?:close|shut) (?:the |my )?(.+?)(?P<tab> (?:tab|website|site|page))?", t):
            name = found.group(1)
            if name in ("it", "this", "that", "window", "this window", "the window", "browser", "app", "this app",
                        "everything", "all", "all tabs") or match_app(name) == session.app \
                    or name in session.app.lower().split():     # "close chrome" means the app
                return None
            return {"do": "close_tab", "name": name, "explicit": bool(found.group("tab"))}
        if found := re.fullmatch(r"(?P<verb>open(?: up)?|go to|visit|click(?: on)?|select|choose) (?:the |that )?"
                                 r"(?P<name>.+?)(?P<kind> (?:official )?(?:website|web site|site|webpage|page|link|result))?", t):
            name, kind = found.group("name"), found.group("kind")
            site = router.website_for(name)
            app = match_app(name)
            if not kind and found.group("verb").startswith(("open", "go to")):
                # "Open downloads" and "open my reminders" are not links on the page.
                own = router.fast_intents(original, [])
                if found.group("name").startswith("my ") or (
                        own and own[0]["tool"] not in ("open_application", "open_website")):
                    return None
                if app and not (session.searched or session.pending_search):
                    return None                       # an app on this Mac
                if app and app.lower() == name:
                    return None
                if session.searched or session.pending_search:
                    return None if re.search(r"\b(?:folder|settings|file)\b", name) else {"do": "result", "name": name}
                return {"do": "site", "name": name, "url": site} if site else None
            if kind or session.searched or session.pending_search:
                if kind and site and not (session.searched or session.pending_search):
                    return {"do": "site", "name": name, "url": site}
                if kind:
                    return {"do": "result", "name": name}

    choosing = re.fullmatch(r"(?:select|choose|pick) (?:the |on )?(.+?)(?: button| option| link)?", original, re.I)
    if call := screen_intent(original, match_app):
        tool, args = call["tool"], dict(call["args"])
        if "app" in args:
            return None                               # it names another app, so handle it normally
        if tool == "ui_key":
            return {"do": "key", "keys": args["keys"]}
        if tool == "ui_click":
            if browsing and (session.searched or session.pending_search):
                return {"do": "result", "name": args["label"], "click": args}
            return {"do": "click", **args}
    if (choosing and choosing.group(1).lower() not in ("it", "that", "this", "one", "something")
            and len(choosing.group(1).split()) <= 5 and not _NOT_ON_SCREEN.match(choosing.group(1))):
        return {"do": "choose", "kind": "", "name": choosing.group(1), "position": 0}
    return None


def parse(text: str, session: Session, match_app: MatchApp = router.match_app) -> Optional[List[Action]]:
    """The steps in one utterance, or None if it is not (only) about the screen."""
    boundary = r"\s*(?:[,;.]\s+(?:and\s+)?(?:then\s+)?|\band then\b|\bthen\b|\band\b)\s*"
    if re.match(r"\W*(?:type|tite)\b", text, re.I):
        # Dictated words are kept whole. Only an unmistakable next step ends them.
        boundary = (r"\s*[,;.]?\s*(?:\band then\b|\bthen\b)\s+(?=(?:open|press|hit|click|scroll|close|search)\b)"
                    r"|\s*[,;.]?\s*\band\s+(?=(?:press|hit) (?:enter|return)\W*$)")
    parts = [p for p in re.split(boundary, text.strip(), flags=re.I) if p.strip()]
    if len(parts) > 1:
        steps, imagined = [], Session(session.app, session.searched, session.pending_search)
        for part in parts:
            step = _one(part, imagined, match_app)
            if step is None:
                break
            # Later parts are read as if the earlier ones have happened.
            imagined.pending_search = imagined.pending_search or step["do"] == "type"
            imagined.searched = imagined.searched or step["do"] in ("search", "submit")
            steps.append(step)
        if len(steps) == len(parts):
            return steps
    step = _one(text, session, match_app)
    return [step] if step else None
