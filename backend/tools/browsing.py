"""Getting about in a web browser: searching, opening results, tabs and typing.

Everything goes through tools/hands.py, so its limits apply here too: nothing is
typed into a password field, and anything risky still waits for the user.
"""
from __future__ import annotations

import logging
import plistlib
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from agent import router
from tools import browser, hands

logger = logging.getLogger(__name__)

_BUNDLES = {"com.google.chrome": "Google Chrome", "com.apple.safari": "Safari",
            "company.thebrowser.browser": "Arc", "company.thebrowser.dia": "Dia", "app.zen-browser.zen": "Zen",
            "org.mozilla.firefox": "Firefox", "com.microsoft.edgemac": "Microsoft Edge",
            "com.brave.browser": "Brave Browser"}
_FIELDS = ("AXTextField", "AXTextArea", "AXComboBox")
_RESULTS_PAGE = re.compile(r"Google Search|[-–] Bing\b|DuckDuckGo")
_LAUNCH_SETTINGS = "Library/Preferences/com.apple.LaunchServices/com.apple.launchservices.secure.plist"


def default_browser() -> str:
    try:
        with open(Path.home() / _LAUNCH_SETTINGS, "rb") as handle:
            handlers = plistlib.load(handle).get("LSHandlers", [])
    except (OSError, plistlib.InvalidFileException, ValueError):
        handlers = []
    for handler in handlers:
        if handler.get("LSHandlerURLScheme") == "https":
            return _BUNDLES.get(str(handler.get("LSHandlerRoleAll", "")).lower(), "Safari")
    return "Safari"


def _page_state(items: List[Dict[str, Any]]) -> List[tuple]:
    return [(i.get("label"), i.get("url"), round(i.get("y", 0) / 8)) for i in items if i.get("web")]


def _snapshot(app: str) -> Optional[List[tuple]]:
    seen = hands.observe(app, quiet=True)
    return _page_state(seen["items"]) if seen["success"] else None


def wait_until_ready(app: str, timeout: float = 7.0, before: Optional[List[tuple]] = None) -> None:
    """Return once the page has stopped changing, or after a few seconds regardless.

    "before" is the page being left: it stays on screen for a moment and must not
    be taken for the new one.
    """
    deadline = time.monotonic() + timeout
    previous: Optional[List[tuple]] = None
    time.sleep(0.8)
    while time.monotonic() < deadline and not hands.stopped():
        seen = hands.observe(app, quiet=True)
        if not seen["success"]:
            if seen.get("code") != "not_front":
                return
            time.sleep(0.5)       # a browser just asked to open may not be in front yet
            continue
        current = _page_state(seen["items"])
        if current and current == previous and current != before:
            return
        previous = current
        time.sleep(0.5)


def _left_page(app: str, title: str, timeout: float = 5.0) -> bool:
    """Whether the browser has moved on from the page with this title."""
    deadline = time.monotonic() + timeout
    while not hands.stopped():
        now = hands.front_title(app)
        if now and now != title:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.4)
    return False


def _send(app: str, approved: bool = False) -> Dict[str, Any]:
    """Press Return and wait for the page it leads to."""
    before, title = _snapshot(app), hands.front_title(app)
    result = hands.press_keys("return", app, approved=approved, in_place=True)
    if result["success"]:
        _left_page(app, title)
        wait_until_ready(app, before=before)
    return result


def _chain(*steps: Any) -> Dict[str, Any]:
    """Run steps in order, stopping at the first that fails."""
    result: Dict[str, Any] = {"success": True}
    for step in steps:
        result = step()
        if not result.get("success"):
            break
    return result


def search(query: str, app: str) -> Dict[str, Any]:
    """Search from the address bar, as a person would."""
    # After the first key the browser is not pulled forward again, and the Return goes
    # to the address bar that was just filled, which only searches.
    result = _chain(lambda: hands.press_keys("cmd+l", app), lambda: hands.type_words(query, app, in_place=True),
                    lambda: _send(app, approved=True))
    if not result["success"]:
        return result
    return {"success": True, "message": f"Searched for {query}."}


def type_text(words: str, app: str) -> Dict[str, Any]:
    """Type into the page: its selected box, else its search box, else the address bar."""
    field = hands.focused_field(app)
    in_address_bar = field.get("role") in _FIELDS and hands.is_address_bar(field)
    if field.get("role") not in _FIELDS or in_address_bar:
        seen = hands.observe(app)
        if not seen["success"]:
            return seen
        box = next((i for i in seen["items"] if i.get("web") and i.get("role") in _FIELDS
                    and "search" in i.get("label", "").lower() and not i.get("secure")), None)
        if box or not in_address_bar:
            ready = hands.click_item(box, app) if box else hands.press_keys("cmd+l", app)
            if not ready["success"]:
                return ready
            time.sleep(0.3)
    result = hands.type_words(words, app, in_place=True)
    if result["success"]:
        # Only a search box may later have Return pressed for it.
        result["search_box"] = hands.is_search_field(hands.focused_field(app))
    return result


def submit(app: str) -> Dict[str, Any]:
    """Return as the user asked for it. Outside a search box it still waits for a yes."""
    return _send(app) if hands.is_browser(app) else hands.press_keys("return", app)


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _host(item: Dict[str, Any]) -> str:
    return (urlsplit(item.get("url", "")).hostname or "").lower()


def pick_result(name: str, items: List[Dict[str, Any]], position: int = 0) -> Optional[Dict[str, Any]]:
    """The link on a page that the spoken name, or "the second result", means."""
    links = [i for i in items if i.get("web") and i.get("role") == "AXLink" and i.get("url", "").startswith("http")
             and i.get("enabled", True)]
    outside = [i for i in links if not re.search(r"(?:^|\.)(?:google|gstatic|googleadservices|bing)\.", _host(i))]
    if position:
        # Result headings are the long links, one per site, read from the top.
        seen, results = set(), []
        for item in sorted(outside, key=lambda i: i.get("y", 0)):
            if len(item.get("label", "")) > 12 and _host(item) not in seen:
                seen.add(_host(item))
                results.append(item)
        return results[position - 1] if position <= len(results) else None
    wanted = _plain(name)
    if not wanted:
        return None
    pool = links if wanted == "google" else outside
    by_site = [i for i in pool if wanted in [_plain(part) for part in _host(i).split(".")]]
    by_site = by_site or [i for i in pool if len(wanted) > 3 and wanted in _plain(_host(i))]
    if by_site:
        # The front page before anything deeper, then the highest on screen.
        return min(by_site, key=lambda i: (len([p for p in urlsplit(i["url"]).path.split("/") if p]), i.get("y", 0)))
    named = hands.match_items(name, [i for i in items if i.get("web") and i.get("role") in ("AXLink", "AXButton")])
    return named[0] if named else None


def open_result(name: str, app: str, position: int = 0, approved: bool = False) -> Dict[str, Any]:
    item = _find_result(name, app, position)
    if isinstance(item, dict) and item.get("success") is False:
        return item
    if item is None:
        return {"success": False, "not_found": True, "error": f"I do not see a {name or 'result'} link on this page."}
    label = item.get("label") or name
    wanted = _plain(name)
    # Going to the site that was named, or to a numbered search result, is only navigation.
    # Anything else is judged by what the button or link says.
    by_site = bool(wanted) and wanted in [_plain(part) for part in _host(item).split(".")]
    from_results = bool(position) and bool(_RESULTS_PAGE.search(hands.front_title(app)))
    safe = item.get("role") == "AXLink" and bool(item.get("url")) and (by_site or from_results)
    if not safe:
        risk = hands.risk_of(app, label)
        if risk == "refuse":
            return {"success": False, "error": f"I leave sending to you: {label} is yours to press."}
        if risk and not approved:
            return {"success": False, "requires_confirmation": True,
                    "error": f"Pressing {label} may not be reversible.",
                    "action": {"tool": "ui_click", "args": {"label": label, "app": app}}}
        # Pressed once only: a second press of a button could do its work twice.
        result = hands.click_item(item, app)
        if not result["success"]:
            return result
        wait_until_ready(app)
        return {"success": True, "message": f"Clicked {label}."}
    # A page still settling can slide the link away from the click, so check it led somewhere.
    direct = False
    for attempt in range(2):
        title = hands.front_title(app)
        result = hands.click_item(item, app)
        if not result["success"]:
            return result
        if not title or _left_page(app, title):
            break
        again = _find_result(name, app, position) if attempt == 0 else None
        # Looking again takes a moment, in which the user may say stop or move elsewhere.
        if hands.stopped():
            return {"success": False, "code": "stopped", "error": "Stopped."}
        if again and again.get("success") is False:
            return again
        if not again:
            logger.info("A result did not respond to clicks; opening its address instead")
            result = browser.open_website(item["url"])
            if not result.get("success"):
                return {"success": False, "error": "I could not open that link."}
            direct = True
            break
        item = again
    wait_until_ready(app)
    how = ", straight from its address as the click did nothing" if direct else ""
    return {"success": True, "message": f"Opened {_host(item) or label}{how}."}


def _find_result(name: str, app: str, position: int) -> Optional[Dict[str, Any]]:
    """The link asked for, looking again while results arrive. A failed look is returned as it is."""
    for attempt in range(4):
        seen = hands.observe(app, quiet=attempt > 0)
        if not seen["success"]:
            return seen
        if item := pick_result(name, seen["items"], position):
            return item
        if attempt < 3:
            time.sleep(1.2)
    return None


_PROFILE_BUTTON = re.compile(r"open (.+) profile", re.I)


def _listed(names: List[str]) -> str:
    return ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else "".join(names)


def choose(name: str, app: str, position: int = 0, kind: str = "", approved: bool = False) -> Dict[str, Any]:
    """Pick something on screen by name, however the name was heard. "profile" is Chrome's chooser."""
    seen = hands.observe(app)
    if not seen["success"]:
        return seen
    items = [i for i in seen["items"] if i.get("enabled", True) and i.get("label")]
    if kind == "profile":
        cards = sorted(((m.group(1), i) for i in items if (m := _PROFILE_BUTTON.fullmatch(i["label"]))),
                       key=lambda card: (round(card[1].get("y", 0) / 40), card[1].get("x", 0)))
        if not cards:
            return {"success": False, "no_chooser": True, "error": f"{app} is not asking for a profile just now."}
        names = [card[0] for card in cards]
        if position:
            index = len(names) - 1 if position == -1 else position - 1
            picked = names[index] if 0 <= index < len(names) else None
        else:
            picked = router.closest_name(name, names)
        if picked is None:
            lead = f"I am not sure which you meant by {name}." if name else "Which profile?"
            return {"success": False, "choices": names, "names": names,
                    "error": f"{lead} I can see {_listed(names)}."}
        result = hands.click_item(dict(cards)[picked], app)
        if not result["success"]:
            return result
        wait_until_ready(app)
        return {"success": True, "message": f"Opened the {picked} profile."}
    found = hands.match_items(name, items)
    if not found:
        clickable = [i for i in items if i.get("role") in ("AXButton", "AXLink", "AXRadioButton", "AXMenuItem")]
        heard = router.closest_name(name, list(dict.fromkeys(i["label"] for i in clickable)))
        found = [i for i in clickable if i["label"] == heard]
    if not found:
        return {"success": False, "error": f"I cannot see {name} in {app}."}
    label = found[0]["label"]
    # Judged by what it is really called, so a near-miss cannot slip past a risky button.
    risk = hands.risk_of(app, label)
    if risk == "refuse":
        return {"success": False, "error": f"I leave sending to you: {label} is yours to press."}
    if risk == "confirm" and not approved:
        return {"success": False, "requires_confirmation": True, "error": f"Pressing {label} may not be reversible.",
                "action": {"tool": "ui_click", "args": {"label": label, "app": app}}}
    result = hands.click_item(found[0], app)
    if not result["success"]:
        return result
    return {"success": True, "message": f"Selected {label}."}


def _named(name: str, title: str) -> bool:
    """Whether a title has this name as whole words: "app" is not in "Apple"."""
    wanted = _plain(name)
    phrase = r"\b" + r"\W+".join(map(re.escape, re.findall(r"\w+", name))) + r"\b"
    return bool(wanted) and (any(_plain(word) == wanted for word in title.split())
                             or bool(re.search(phrase, title, re.I)))


def _tabs(name: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [i for i in items if not i.get("web") and i.get("role") == "AXRadioButton"
            and _named(name, i.get("label", ""))]


def close_tab(name: str, app: str) -> Dict[str, Any]:
    """Close the newest tab with this name, then go back to the tab that was in front."""
    seen = hands.observe(app)
    if not seen["success"]:
        return seen
    tabs = sorted(_tabs(name, seen["items"]), key=lambda i: (i.get("y", 0), i.get("x", 0)))
    if not tabs:
        return {"success": False, "no_tab": True, "error": f"I see no {name} tab in {app}."}
    was = hands.front_title(app)
    chosen = _chain(lambda: hands.click_item(tabs[-1], app))
    if not chosen["success"]:
        return chosen
    time.sleep(0.4)
    # Be sure the right tab came forward before closing whatever is in front.
    title = hands.front_title(app)
    if title and not _named(name, title):
        return {"success": False, "error": f"I could not switch to the {name} tab, so I closed nothing."}
    closed = hands.press_keys("cmd+w", app, in_place=True)
    if not closed["success"]:
        return closed
    if was and not _named(name, was):
        _return_to(was, app)      # the next step belongs where the user was
    return {"success": True, "message": f"Closed the {name} tab."}


def _return_to(title: str, app: str) -> None:
    time.sleep(0.5)
    if hands.front_title(app) == title:
        return
    seen = hands.observe(app, quiet=True)
    if not seen["success"]:
        return
    for item in reversed(seen["items"]):
        label = item.get("label", "")
        if not item.get("web") and item.get("role") == "AXRadioButton" and label and title.startswith(label):
            hands.click_item(item, app)
            return
