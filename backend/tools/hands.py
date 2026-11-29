"""Using apps on screen: finding buttons, moving the pointer, clicking and typing.

The Swift helper in hands/ does the physical work and tools/overlay.py shows it on
screen. This module decides what is allowed:
- terminals, code editors, password managers, system settings, permission
  prompts and AI assistants are never touched;
- sending in messaging apps is always left to the user;
- anything that sends, deletes, buys, installs or grants waits for a spoken
  confirmation;
- nothing is typed into password fields, and typing never presses Return.
"""
from __future__ import annotations

import contextvars
import difflib
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.router import app_path, match_app
from config.settings import settings
from tools.overlay import overlay

logger = logging.getLogger(__name__)

_SOURCE_DIR = Path(__file__).resolve().parents[1] / "hands"
_build_lock = threading.Lock()

# Work on screen happens in worker threads, which cannot be cancelled. Each task
# therefore takes a ticket, and a task whose ticket is out of date may do no more.
_task_lock = threading.Lock()
_current_task = 0
_my_task: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("jarvis_screen_task", default=None)

# Apps where a wrong click could run commands, expose secrets or grant access.
_BLOCKED = (
    "terminal", "iterm", "warp", "ghostty", "kitty", "alacritty", "hyper", "script editor", "code",
    "visual studio code", "cursor", "windsurf", "antigravity", "xcode", "opencode", "claude", "codex",
    "keychain access", "passwords", "1password", "bitwarden", "lastpass", "dashlane", "system settings",
    "system preferences", "disk utility", "securityagent", "usernotificationcenter", "loginwindow",
    "coreautha", "universalaccessauthwarn", "automator", "shortcuts",
)
_BROWSERS = ("google chrome", "safari", "arc", "dia", "zen", "firefox", "microsoft edge", "brave browser",
             "chromium", "vivaldi", "opera")
_NOT_TARGETS = {"jarvis", "j.a.r.v.i.s.", "dock", "window server", "control center", "notification center",
                "spotlight", "wallpaper", "textinputmenuagent"}
_MESSAGING = ("whatsapp", "messages", "mail", "slack", "discord", "telegram", "signal", "microsoft teams",
              "outlook")
_RISKY = re.compile(
    r"\b(?:send|delete|remove|erase|trash|discard|pay|buy|purchase|order|checkout|check out|subscribe|"
    r"unsubscribe|confirm|submit|post|publish|share|invite|sign out|log ?out|install|uninstall|allow|"
    r"authori[sz]e|grant|agree|accept|transfer|reset|format|empty|replace|overwrite|don'?t save|leave|"
    r"block|report|call|donate|withdraw|shut ?down|restart|force quit|sleep|move to (?:bin|trash)|revert)\b",
    re.I)
_MESSAGING_SITES = re.compile(r"\b(?:whatsapp|gmail|inbox|messenger|telegram|discord|slack|outlook|"
                              r"microsoft teams|signal|instagram)\b", re.I)
_SEARCH_PAGE = re.compile(r"Google Search|[-–] Bing\b|DuckDuckGo")
_SENDING = re.compile(r"\b(?:send|post|call)\b", re.I)
_ROLE_WORDS = {"AXButton": "button", "AXLink": "link", "AXTextField": "field", "AXTextArea": "text area",
               "AXCheckBox": "checkbox", "AXMenuItem": "menu item", "AXMenuBarItem": "menu"}
_ROLE_RANK = {"AXButton": 0, "AXLink": 1, "AXMenuBarItem": 2, "AXTextField": 2, "AXTextArea": 2,
              "AXCheckBox": 2, "AXRadioButton": 2, "AXPopUpButton": 2, "AXRow": 3, "AXCell": 3,
              "AXMenuItem": 4, "AXStaticText": 5}
# How people name calculator keys and the like.
_SPOKEN = {"plus": "add", "minus": "subtract", "times": "multiply", "multiplied by": "multiply",
           "divided by": "divide", "equal": "equals", "=": "equals", "+": "add", "×": "multiply",
           "−": "subtract", "÷": "divide", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
           "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
PERMISSION_HELP = ("I need permission to use the pointer. In the window I have opened, under Privacy and "
                   "Security, Accessibility, switch on JARVIS, then ask me again.")


class HandsError(Exception):
    def __init__(self, message: str, code: str = "failed") -> None:
        super().__init__(message)
        self.code = code


def claim() -> int:
    """Start a screen task. Any earlier one can no longer act."""
    global _current_task
    with _task_lock:
        _current_task += 1
        ticket = _current_task
    _my_task.set(ticket)
    return ticket


def halt(ticket: Optional[int] = None) -> None:
    """Stop the screen task holding this ticket, or whichever is running."""
    global _current_task
    with _task_lock:
        if ticket is None or ticket == _current_task:
            _current_task += 1


def stopped() -> bool:
    """Whether the task this code is working for has been stopped or overtaken."""
    mine = _my_task.get()
    return mine is not None and mine != _current_task


def _check_still_wanted() -> None:
    if stopped():
        raise HandsError("Stopped.", "stopped")


def helper_path() -> Path:
    """Compile the helper when it is missing or its source has changed."""
    sources = sorted(_SOURCE_DIR.glob("*.swift"))
    digest = hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()[:12]
    target = settings.data_dir / "bin" / f"jarvis-hands-{digest}"
    with _build_lock:
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        try:
            res = subprocess.run(["/usr/bin/xcrun", "swiftc", "-O", "-swift-version", "5", *map(str, sources),
                                  "-o", str(partial)], capture_output=True, text=True, timeout=240, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HandsError("I could not build my screen helper.") from exc
        if res.returncode != 0:
            logger.error("Building the screen helper failed: %s", res.stderr[-2000:])
            raise HandsError("I could not build my screen helper. It needs Apple's Command Line Tools.")
        partial.rename(target)
    return target


def _helper(command: str, **payload: Any) -> Dict[str, Any]:
    binary = helper_path()
    # Typing and gliding can be cut off part way. A click is told to stand down instead,
    # as killing it could leave the mouse button held.
    interruptible = command == "type" or (command == "glide" and payload.get("seconds", 0) > 0)
    marker = (Path(tempfile.gettempdir()) / f"jarvis-stop-{os.getpid()}-{threading.get_ident()}"
              if command in ("click", "scroll") else None)
    if marker:
        marker.unlink(missing_ok=True)
        payload["cancel"] = str(marker)
    try:
        process = subprocess.Popen([str(binary), command, json.dumps(payload)], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True)
        deadline = time.monotonic() + 25
        while True:
            try:
                output = process.communicate(timeout=0.1)[0]
                break
            except subprocess.TimeoutExpired:
                if marker and stopped():
                    marker.touch()
                if (interruptible and stopped()) or time.monotonic() > deadline:
                    process.kill()
                    process.communicate()
                    _check_still_wanted()
                    raise
        data = json.loads(output)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Screen helper %s failed: %s", command, exc)
        raise HandsError("My screen helper did not respond.") from exc
    finally:
        if marker:
            marker.unlink(missing_ok=True)
    if not data.get("success"):
        raise HandsError(data.get("error") or "That did not work.", data.get("code") or "failed")
    return data


def _act(command: str, **payload: Any) -> Dict[str, Any]:
    """Anything that touches the screen, refused once the task is no longer wanted."""
    _check_still_wanted()
    return _helper(command, **payload)


def _require_permission() -> None:
    if _helper("status").get("trusted"):
        return
    _helper("status", prompt=True)
    subprocess.run(["/usr/bin/open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"],
                   capture_output=True, timeout=10, check=False)
    raise HandsError(PERMISSION_HELP, "needs_permission")


def is_blocked(app: str) -> bool:
    name = app.strip().lower()
    return any(name == b or (len(b) > 4 and name.startswith(b)) for b in _BLOCKED)


def is_browser(app: str) -> bool:
    return app.strip().lower() in _BROWSERS


def is_messaging(app: str) -> bool:
    return app.strip().lower().lstrip("‎") in _MESSAGING


def _clean_app(name: str) -> str:
    return name.replace("‎", "").strip()


def _front_window(app: str = "") -> Optional[Dict[str, Any]]:
    for window in _helper("windows")["windows"]:
        name = _clean_app(window["app"])
        if app:
            if name.lower() == app.lower():
                return window
        elif name.lower() not in _NOT_TARGETS:
            return window
    return None


def _window_of(app: str, front: bool = False) -> Dict[str, Any]:
    """The app's window as things stand, without bringing anything forward."""
    state = _helper("windows")
    window = next((w for w in state["windows"] if _clean_app(w["app"]).lower() == app.lower()), None)
    if front and (not window or state["front_pid"] != window["pid"]):
        raise HandsError(f"{app} is no longer in front, so I stopped.", "not_front")
    if not window:
        raise HandsError(f"{app} has no window open.")
    return {**window, "app": app}


def target(app: str = "") -> Dict[str, Any]:
    """The window to work in, brought to the front."""
    _check_still_wanted()           # a stopped task must not pull the user back
    wanted = _clean_app(app)
    if wanted:
        wanted = match_app(wanted) or wanted
    else:
        # The frontmost window that is not JARVIS: what the user was just using.
        found = _front_window()
        if not found:
            raise HandsError("I do not see an app window to work in. Ask me to open one.")
        wanted = _clean_app(found["app"])
    if is_blocked(wanted) or wanted.lower() in _NOT_TARGETS:
        raise HandsError(f"I do not operate {wanted}: that one is yours alone.", "blocked")
    path = app_path(wanted)
    subprocess.run(["/usr/bin/open", path] if path else ["/usr/bin/open", "-a", wanted],
                   capture_output=True, timeout=10, check=False)
    for _ in range(20):
        state = _helper("windows")
        window = next((w for w in state["windows"] if _clean_app(w["app"]).lower() == wanted.lower()), None)
        if window and state["front_pid"] == window["pid"]:
            return {**window, "app": wanted}
        time.sleep(0.25)
    raise HandsError(f"I could not bring {wanted} to the front.")


def _words(text: str) -> str:
    text = " ".join(re.findall(r"[\w+×÷−=]+", text.lower()))
    return _SPOKEN.get(text, text)


def match_items(wanted: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Items that the spoken name could mean, best first."""
    target_words = _words(wanted)
    if not target_words:
        return []
    scored = []
    for item in items:
        name = _words(item.get("label", ""))
        if not name or not item.get("enabled", True):
            continue
        if name == target_words:
            score = 1.0
        elif len(target_words) < 3:
            continue  # a digit or two letters must match exactly
        elif re.search(rf"\b{re.escape(target_words)}\b", name):
            score = 0.9 - min(0.1, (len(name) - len(target_words)) / 500)
        elif set(target_words.split()) <= set(name.split()):
            score = 0.82
        else:
            score = difflib.SequenceMatcher(None, target_words, name).ratio()
            if score < 0.78:
                continue
            score *= 0.9
        scored.append((-score, _ROLE_RANK.get(item.get("role", ""), 6), len(name), len(scored), item))
    return [entry[-1] for entry in sorted(scored, key=lambda e: e[:4])]


def _read_picture(window: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Text visible in the window, for apps that do not describe their buttons."""
    with tempfile.TemporaryDirectory() as folder:
        picture = Path(folder) / "window.png"
        subprocess.run(["/usr/sbin/screencapture", "-x", "-o", "-l", str(window["id"]), str(picture)],
                       capture_output=True, timeout=15, check=False)
        if not picture.is_file():
            return []
        lines = _helper("ocr", path=str(picture))["lines"]
    return [{"role": "text", "label": line["label"], "enabled": True, "secure": False,
             "x": window["x"] + line["cx"] * window["width"], "y": window["y"] + line["cy"] * window["height"],
             "w": line.get("w", 0) * window["width"], "h": line.get("h", 0) * window["height"]}
            for line in lines]


def look(app: str = "", quiet: bool = False) -> Dict[str, Any]:
    """The window and everything in it that can be named."""
    _require_permission()
    # A quiet look is a follow-up: if the user has moved elsewhere, leave them there.
    window = _window_of(app, front=True) if quiet and app else target(app)
    if not quiet:
        overlay.status(f"Looking at {window['app']}", window["app"])
    items = _helper("elements", pid=window["pid"], browser=is_browser(window["app"]))["elements"]
    # The Apple menu restarts and logs out the Mac, so it is not offered at all.
    items = [i for i in items if not (i["role"] == "AXMenuBarItem" and i["label"] == "Apple")]
    if sum(1 for i in items if i["role"] != "AXMenuBarItem" and i["label"]) < 4:
        items += _read_picture(window)
    return {"window": window, "items": items}


def is_address_bar(field: Dict[str, Any]) -> bool:
    """The browser's own bar, not a web form's "Email address"."""
    return not field.get("web") and bool(re.search(r"address|search", field.get("label", ""), re.I))


def is_search_field(field: Dict[str, Any]) -> bool:
    """Whether Return here only searches or goes somewhere."""
    return bool(field.get("search") or is_address_bar(field)
                or re.match(r"search\b", field.get("label", ""), re.I))


def on_messaging_page(app: str) -> bool:
    """Whether the browser is showing a site where Return or a button sends a message."""
    if not is_browser(app):
        return False
    title = front_title(app)
    return bool(title) and not _SEARCH_PAGE.search(title) and bool(_MESSAGING_SITES.search(title))


def risk_of(app: str, label: str) -> str:
    """"refuse", "confirm" or "" for pressing something with this name."""
    if _SENDING.search(label) and (is_messaging(app) or on_messaging_page(app)):
        return "refuse"
    return "confirm" if _RISKY.search(label) else ""


def _press(window: Dict[str, Any], item: Dict[str, Any], label: str, count: int = 1, right: bool = False) -> None:
    """Take JARVIS's cursor to an item, then click it."""
    travel = overlay.move(item["x"], item["y"], item.get("w", 0), item.get("h", 0),
                          text=f"Clicking {label}", app=window["app"])
    _act("click", x=item["x"], y=item["y"], pid=window["pid"], count=count, right=right, travel=travel)
    overlay.press(count)


def _guarded(function):
    def run(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        try:
            return function(*args, **kwargs)
        except HandsError as exc:
            return {"success": False, "error": str(exc), "code": exc.code}
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Screen action failed: %s", exc)
            return {"success": False, "error": "macOS did not respond in time."}
    run.__name__ = function.__name__
    return run


@_guarded
def click(label: str, app: str = "", count: int = 1, right: bool = False,
          approved: bool = False) -> Dict[str, Any]:
    seen = look(app)
    window, items = seen["window"], seen["items"]
    name = window["app"]
    found = match_items(label, items)
    if not found and not any(i["role"] == "text" for i in items):
        found = match_items(label, _read_picture(window))
    if not found:
        names = list(dict.fromkeys(i["label"] for i in items
                                   if i["label"] and i["role"] in ("AXButton", "AXLink", "text")))[:6]
        seen_text = f" I can see: {', '.join(names)}." if names else ""
        return {"success": False, "error": f"I cannot find {label} in {name}.{seen_text}"}
    item = found[0]
    shown = item["label"] or label
    # Judged by both names, so "click it" on a Delete button is still caught.
    risk = max((risk_of(name, shown), risk_of(name, label)), key=("", "confirm", "refuse").index)
    if risk == "refuse":
        return {"success": False, "error": f"I leave sending to you. The {shown} button in {name} is yours to press."}
    if risk == "confirm" and not approved:
        return {"success": False, "requires_confirmation": True,
                "error": f"Pressing {shown} in {name} may not be reversible.",
                "action": {"tool": "ui_click", "args": {"label": shown, "app": name, "count": count, "right": right}}}
    _press(window, item, shown, count, right)
    verb = "Right-clicked" if right else "Double-clicked" if count == 2 else "Clicked"
    return {"success": True, "message": f"{verb} {shown} in {name}.", "label": shown, "app": name}


@_guarded
def type_words(text: str, app: str = "", in_place: bool = False) -> Dict[str, Any]:
    words = " ".join("".join(c if c.isprintable() else " " for c in text).split())[:500]
    if not words:
        return {"success": False, "error": "There is nothing to type."}
    _require_permission()
    # Part way through a step, a user who has switched apps is left where they are.
    window = _window_of(app, front=True) if in_place and app else target(app)
    field = _helper("focused", pid=window["pid"])["focused"]
    if field.get("secure"):
        return {"success": False, "error": "I never type into password fields."}
    # Loose keystrokes outside a text box act as shortcuts, which can do harm.
    if field.get("role") not in ("AXTextField", "AXTextArea", "AXComboBox"):
        return {"success": False, "error": f"No text box is selected in {window['app']}. "
                                           "Ask me to click the box first."}
    overlay.typing(words)
    _act("type", text=words, pid=window["pid"])
    return {"success": True, "message": f"Typed {words} into {window['app']}.", "app": window["app"]}


@_guarded
def press_keys(keys: str, app: str = "", approved: bool = False, in_place: bool = False) -> Dict[str, Any]:
    parts = keys.lower().split("+")
    key, modifiers = parts[-1], set(parts[:-1])
    if "cmd" in modifiers and key == "q":
        return {"success": False, "error": "Ask me to close the app instead."}
    if "ctrl" in modifiers and "cmd" in modifiers:
        return {"success": False, "error": "I do not use that shortcut."}
    _require_permission()
    window = _window_of(app, front=True) if in_place and app else target(app)
    name = window["app"]
    # Keys that put characters in a box are typing, and passwords are never typed.
    writes = (not modifiers - {"shift"} and (len(key) == 1 or key == "space")) or (key == "v" and "cmd" in modifiers)
    if writes and _helper("focused", pid=window["pid"])["focused"].get("secure"):
        return {"success": False, "error": "I never type into password fields."}
    if key == "return" and is_messaging(name):
        return {"success": False, "error": f"I leave sending to you. Press Return in {name} yourself."}
    if key == "return" and is_browser(name):
        # Searching and going to an address are fine. Anywhere else on the web, Return
        # may send a message or submit an order.
        if not is_search_field(_helper("focused", pid=window["pid"])["focused"]):
            if on_messaging_page(name):
                return {"success": False, "error": "I leave sending to you. Press Return yourself."}
            if not approved:
                return {"success": False, "requires_confirmation": True,
                        "error": f"Pressing Return here in {name} may send or submit something.",
                        "action": {"tool": "ui_key", "args": {"keys": keys, "app": name}}}
    destructive = key == "delete" and bool(modifiers)
    if destructive and not approved:
        return {"success": False, "requires_confirmation": True, "error": f"That shortcut can delete things in {name}.",
                "action": {"tool": "ui_key", "args": {"keys": keys, "app": name}}}
    overlay.keys(keys)
    _act("key", keys=keys, pid=window["pid"])
    return {"success": True, "message": f"Pressed {keys.replace('cmd', 'command').replace('+', ' ')} in {name}.",
            "app": name}


@_guarded
def scroll(direction: str = "down", app: str = "") -> Dict[str, Any]:
    _require_permission()
    window = target(app)
    lines = {"down": -16, "up": 16, "bottom": -400, "top": 400}.get(direction)
    if lines is None:
        return {"success": False, "error": "I can scroll up, down, to the top or to the bottom."}
    x, y = window["x"] + window["width"] / 2, window["y"] + window["height"] / 2
    travel = overlay.move(x, y, app=window["app"])
    overlay.scroll(direction)
    _act("scroll", x=x, y=y, pid=window["pid"], lines=lines, travel=travel)
    return {"success": True, "message": f"Scrolled {direction} in {window['app']}.", "app": window["app"]}


@_guarded
def describe(app: str = "") -> Dict[str, Any]:
    seen = look(app)
    names = list(dict.fromkeys(i["label"] for i in seen["items"]
                               if i["label"] and i["role"] in ("AXButton", "AXLink", "AXTextField", "text")))
    if not names:
        return {"success": False, "error": f"{seen['window']['app']} does not name its buttons."}
    return {"success": True, "app": seen["window"]["app"],
            "message": f"In {seen['window']['app']} I can click: {', '.join(names[:12])}."}


@_guarded
def observe(app: str = "", quiet: bool = False) -> Dict[str, Any]:
    """What is on screen now, for a task of several steps."""
    return {"success": True, **look(app, quiet)}


@_guarded
def glide(app: str, direction: str, home: List[float], continuing: bool, seconds: float = 2.5) -> Dict[str, Any]:
    """Scroll smoothly for a moment, leaving the pointer over the page for the next call.

    "moved" is False when nothing shifted: the page has ended, or is still loading more.
    """
    _require_permission()
    # Part way through, a user who has switched apps is not pulled back.
    window = _window_of(app, front=True) if continuing else target(app)
    travel = 0.0
    if not continuing:
        travel = overlay.move(window["x"] + window["width"] / 2, window["y"] + window["height"] / 2, app=window["app"])
    overlay.scroll(direction)        # each part, so the screen stays lit through a long page
    result = _act("glide", pid=window["pid"], direction=direction, seconds=seconds, keep=True, travel=travel,
                  home=home, continuing=continuing)
    return {"success": True, "moved": result.get("moved", False), "app": window["app"]}


def pointer_home() -> Optional[List[float]]:
    """Where the user's pointer is now, to be returned there later."""
    try:
        return _helper("pointer").get("home")
    except HandsError:
        return None


def release_pointer(home: Optional[List[float]]) -> None:
    """Hand the pointer back after scrolling; a scroll still running then stops itself."""
    if not home:
        return
    try:
        _helper("glide", pid=0, seconds=0, home=home)
    except HandsError as exc:
        logger.warning("Could not return the pointer: %s", exc)


@_guarded
def click_item(item: Dict[str, Any], app: str) -> Dict[str, Any]:
    """Click something returned by observe()."""
    window = target(app)
    _press(window, item, item.get("label") or "the field")
    return {"success": True, "message": f"Clicked {item.get('label') or 'the field'} in {app}.", "app": app}


def warm_up() -> None:
    """Build the helper ahead of the first request."""
    try:
        helper_path()
    except HandsError as exc:
        logger.warning("Screen control is unavailable: %s", exc)


def front_title(app: str) -> str:
    """The title of the app's front window, or nothing if that cannot be told."""
    try:
        return _helper("title", pid=_window_of(app)["pid"]).get("title", "")
    except HandsError:
        return ""


def focused_field(app: str) -> Dict[str, Any]:
    """What kind of field has the keyboard, or nothing if that cannot be told."""
    try:
        return _helper("focused", pid=target(app)["pid"])["focused"]
    except HandsError:
        return {}


def read_display(app: str) -> str:
    """The number an app such as Calculator is showing."""
    try:
        items = _helper("elements", pid=target(app)["pid"])["elements"]
    except HandsError:
        return ""
    numbers = [i["label"] for i in items if i.get("role") == "AXStaticText"
               and re.fullmatch(r"[\u200e\u200f\u2212-]?[\d,.\u200e\u200f ]+(?:e-?\d+)?", i.get("label", ""))]
    return numbers[-1].replace("\u200e", "").replace("\u200f", "").strip() if numbers else ""
