"""Recognising spoken requests to use an app on screen, without the model."""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional, Tuple

Call = Dict[str, Any]
MatchApp = Callable[[str], Optional[str]]

_KEY_NAMES = {"enter": "return", "return": "return", "escape": "escape", "esc": "escape", "tab": "tab",
              "space": "space", "spacebar": "space", "space bar": "space", "delete": "delete",
              "backspace": "delete", "up": "up", "down": "down", "left": "left", "right": "right",
              "up arrow": "up", "down arrow": "down", "left arrow": "left", "right arrow": "right"}
_MODIFIERS = {"command": "cmd", "cmd": "cmd", "control": "ctrl", "ctrl": "ctrl", "option": "alt",
              "alt": "alt", "shift": "shift"}
_SHORTCUTS = (
    (r"(?:open )?(?:a )?new tab", "cmd+t"), (r"close (?:this |the )?(?:tab|window)", "cmd+w"),
    (r"go back", "cmd+["), (r"go forward", "cmd+]"), (r"select all(?: of it| the text)?", "cmd+a"),
    (r"copy(?: that| this| it)?", "cmd+c"), (r"paste(?: that| this| it)?(?: here)?", "cmd+v"),
    (r"undo(?: that)?", "cmd+z"), (r"redo(?: that)?", "cmd+shift+z"),
    (r"save (?:this|it|the file|the document)", "cmd+s"), (r"(?:refresh|reload)(?: the page| this(?: page)?)?", "cmd+r"),
    (r"minimi[sz]e(?: this| the)?(?: window)?", "cmd+m"), (r"(?:open )?(?:a )?new window", "cmd+n"),
    (r"zoom in", "cmd+="), (r"zoom out", "cmd+-"),
)
_PART = r"(?: (?:button|tab|link|icon|option|menu item|menu|field|box|key))"
_GOAL_VERBS = (r"(?:click|create|make|add|search|find|open|go|select|type|write|compute|calculate|multiply|divide|"
               r"show|start|switch|turn|play|check|set|choose|new)")


def parse_keys(spoken: str) -> Optional[str]:
    """"command shift n" becomes cmd+shift+n."""
    words = re.sub(r"[+\-](?=\w)", " ", spoken.lower()).split()
    modifiers = []
    while words and words[0] in _MODIFIERS:
        modifiers.append(_MODIFIERS[words.pop(0)])
    rest = " ".join(words)
    key = _KEY_NAMES.get(rest) or (rest if re.fullmatch(r"[a-z0-9\[\],./=\-]", rest) else None)
    return "+".join(dict.fromkeys(modifiers + [key])) if key else None


def _call(tool: str, **args: Any) -> Call:
    return {"tool": tool, "args": {k: v for k, v in args.items() if v not in ("", None, False)}}


def _split_app(text: str, match_app: MatchApp) -> Tuple[str, str]:
    """Separate a trailing "in Calculator", but keep "click Sign in" whole."""
    found = re.match(r"^(.*\S) (?:in|on|inside|within) (?:the )?([\w .+-]+?)(?: app| window)?$", text, re.I)
    if found and (app := match_app(found.group(2))):
        return found.group(1), app
    return text, ""


def screen_intent(text: str, match_app: MatchApp) -> Optional[Call]:
    """One click, key press, typing or scrolling request."""
    original = " ".join(text.split()).rstrip(".!? ")
    # "In TextEdit, type hello" names the app first.
    app = ""
    leading = re.match(r"^(?:in|on|inside) (?:the )?([\w .+-]+?)(?: app)?\s*(?:,\s*| )"
                       r"((?:click|double|right|press|hit|type|scroll|select all)\b.*)$", original, re.I)
    if leading and (found_app := match_app(leading.group(1))):
        app, bare = found_app, leading.group(2)
    else:
        bare, app = _split_app(original, match_app)
    t = bare.lower()
    for pattern, keys in _SHORTCUTS:
        if re.fullmatch(pattern, t):
            return _call("ui_key", keys=keys, app=app)
    if found := re.fullmatch(r"scroll(?: the (?:page|screen))?(?: all the way)? "
                             r"(down|up|to the top|to the bottom)(?: (?:a bit|a little|more|again|please))*", t):
        return _call("ui_scroll", direction=found.group(1).split()[-1], app=app)
    if re.fullmatch(r"what can (?:i|you) (?:click|press)(?: here| on (?:this |the )?screen)?|"
                    r"what buttons (?:are there|can you see|do you see)(?: here| on (?:this |the )?screen)?", t):
        return _call("ui_look", app=app)
    if found := re.fullmatch(r"(?:press|hit|tap)(?: on)?(?: the)? (.+?)", t):
        rest = re.sub(rf"{_PART}$", "", found.group(1))
        if keys := parse_keys(rest):
            return _call("ui_key", keys=keys, app=app)
    found = (re.fullmatch(rf"(?P<verb>double[ -]?click|right[ -]?click|click)(?: on)?(?: the)? (?P<label>.+?){_PART}?", bare, re.I)
             or re.fullmatch(rf"(?P<verb>press|tap|hit|select)(?: on)?(?: the)? (?P<label>.+?){_PART}", bare, re.I))
    if found:
        label = found.group("label").strip(" \"'“”")
        if label.lower() in ("it", "that", "this", "here", "there", "something") or len(label) > 60:
            return None
        verb = found.group("verb").lower()
        return _call("ui_click", label=label, app=app, count=2 if verb.startswith("double") else None,
                     right=verb.startswith("right"))
    if found := re.fullmatch(r"type(?: in| out)? (?P<words>.+)", bare, re.I):
        words = found.group("words").strip(" \"'“”")
        if not words.lower().startswith("of "):
            return _call("ui_type", text=words, app=app)
    return None


def operate_request(text: str, match_app: MatchApp) -> Optional[Dict[str, str]]:
    """A goal that needs several steps inside an app: {"app", "goal"}."""
    t = " ".join(text.split()).rstrip(".!? ")
    # A single click, key press or typing needs no planning, wherever the app is named.
    if not re.search(r"\b(?:and|then)\b", t, re.I) and screen_intent(t, match_app):
        return None
    if found := re.match(r"^(?:use|control) (?:the |my )?(?:computer|mouse|cursor|screen) (?:to|and) (?P<goal>.+)$", t, re.I):
        goal, app = _split_app(found.group("goal"), match_app)
        return {"app": app, "goal": goal}
    patterns = (
        rf"^(?:in|on|inside|using|use) (?:the )?(?P<app>[\w .+-]+?)(?: app)?(?:\s*,| and| to)? (?P<goal>{_GOAL_VERBS}\b.+)$",
        r"^(?:open|go to|launch) (?:the )?(?P<app>[\w .+-]+?)(?: app)?\s*(?:,|\band\b|\bthen\b)\s*(?:then )?"
        r"(?P<goal>(?:click|create|make|add|search for|select|compute|calculate|multiply|divide|choose|start a)\b.+)$",
        r"^(?P<goal>(?:create|add|search for|select|start|choose|play)\b(?!.*\b(?:reminder|note|file|folder|music)\b).+?)"
        r" (?:in|on|inside) (?:the )?(?P<app>[\w .+-]+?)(?: app)?$",
    )
    for pattern in patterns:
        found = re.match(pattern, t, re.I)
        if found and (app := match_app(found.group("app").strip())):
            return {"app": app, "goal": found.group("goal").strip()}
    return None
