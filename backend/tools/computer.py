"""Controlling apps on the Mac.

User text is always passed to AppleScript as an argument, never pasted into the
script itself. Some actions need Automation or Accessibility permission.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from tools.system import set_volume

_APP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .&+_-]{0,63}$")
_PROTECTED = {"finder", "jarvis", "j.a.r.v.i.s."}
_TERMINALS = {"terminal", "iterm", "iterm2", "warp", "ghostty", "kitty", "alacritty", "hyper",
              "script editor", "opencode"}


def _osascript(lines: List[str], *args: str, language: str = "AppleScript") -> subprocess.CompletedProcess:
    command = ["/usr/bin/osascript", "-l", language]
    for line in lines:
        command += ["-e", line]
    return subprocess.run([*command, *args], capture_output=True, text=True, timeout=15, check=False)


def _outcome(res: subprocess.CompletedProcess, message: str) -> Dict[str, Any]:
    if res.returncode == 0:
        return {"success": True, "message": message}
    error = res.stderr.strip()
    if "-1743" in error or "-1719" in error or "not allowed" in error.lower():
        return {"success": False, "error": "macOS permission is needed: allow JARVIS under System Settings, "
                                           "Privacy and Security, Automation and Accessibility."}
    return {"success": False, "error": "macOS could not complete that action."}


def _run(lines: List[str], message: str, *args: str) -> Dict[str, Any]:
    try:
        return _outcome(_osascript(lines, *args), message)
    except (OSError, subprocess.SubprocessError):
        return {"success": False, "error": "macOS did not respond in time."}


def list_running_apps() -> Dict[str, Any]:
    script = [
        "ObjC.import('AppKit')",
        "const apps = $.NSWorkspace.sharedWorkspace.runningApplications.js;"
        "JSON.stringify(apps.filter(a => a.activationPolicy == 0).map(a => a.localizedName.js))",
    ]
    try:
        res = _osascript(script, language="JavaScript")
        names = sorted(json.loads(res.stdout))
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"success": False, "error": "I could not list the running apps."}
    return {"success": True, "apps": names, "message": f"Running: {', '.join(names)}."}


def _is_running(name: str) -> bool | None:
    listed = list_running_apps()
    if not listed.get("success"):
        return None
    return name.lower() in {a.replace("\u200e", "").strip().lower() for a in listed["apps"]}


def quit_application(name: str) -> Dict[str, Any]:
    """Ask an app to quit normally, so it can still prompt about unsaved work."""
    clean = name.strip()
    if not _APP_NAME.match(clean) or clean.lower() in _PROTECTED:
        return {"success": False, "error": "I will not close that."}
    if _is_running(clean) is False:
        return {"success": True, "message": f"{clean} is not open."}
    outcome = _run(["on run argv", "if application (item 1 of argv) is running then",
                    "tell application (item 1 of argv) to quit", "end if", "end run"],
                   f"Closed {clean}.", clean)
    if not outcome["success"]:
        return outcome
    for _ in range(8):
        if not _is_running(clean):
            return outcome
        time.sleep(0.25)
    return {"success": True, "message": f"I asked {clean} to close, but it is still open. "
                                        "It may be waiting for you to save something."}


def media_control(action: str) -> Dict[str, Any]:
    command = {"playpause": "playpause", "next": "next track", "previous": "previous track"}.get(action)
    if not command:
        return {"success": False, "error": "Unknown media action."}
    for player in ("Spotify", "Music"):
        check = _osascript([f'application "{player}" is running'])
        if check.stdout.strip() == "true":
            return _run([f'tell application "{player}" to {command}'], f"Done in {player}.")
    return {"success": False, "error": "Neither Spotify nor Music is running."}


def change_volume(delta: int) -> Dict[str, Any]:
    try:
        current = int(_osascript(["output volume of (get volume settings)"]).stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"success": False, "error": "I could not read the current volume."}
    return set_volume(current + max(-100, min(100, int(delta))))


def create_note(text: str) -> Dict[str, Any]:
    """A new note in Notes, typed on screen where the user can watch."""
    from tools import hands
    from tools.overlay import overlay

    words = text.strip()
    if not words:
        return {"success": False, "error": "The note is empty."}
    ticket, result = overlay.begin("Notes", "Writing your note"), {"success": False}
    try:
        result = hands.press_keys("cmd+n", app="Notes")
        if result.get("success"):
            time.sleep(0.8)                  # the new note takes a moment to accept typing
            result = hands.type_words(words, app="Notes", in_place=True)
    finally:
        overlay.end("done" if result.get("success") else "stopped", ticket=ticket)
    if result.get("success"):
        return {"success": True, "message": "I have typed your note in Notes."}
    return result


def set_dark_mode(enabled: bool) -> Dict[str, Any]:
    value = "true" if enabled else "false"
    return _run([f'tell application "System Events" to tell appearance preferences to set dark mode to {value}'],
                f"{'Dark' if enabled else 'Light'} mode is on.")


def open_folder(name: str) -> Dict[str, Any]:
    folders = {n.lower(): Path.home() / n for n in ("Downloads", "Documents", "Desktop", "Pictures")}
    path = folders.get(name.strip().lower())
    if path is None:
        return {"success": False, "error": "I can open Downloads, Documents, Desktop or Pictures."}
    res = subprocess.run(["/usr/bin/open", str(path)], capture_output=True, text=True, timeout=10, check=False)
    return _outcome(res, f"Opened {path.name}.")


def type_text(text: str, app: str) -> Dict[str, Any]:
    """Type into a named app. Never presses Return and never types into a terminal."""
    target = app.strip()
    if not _APP_NAME.match(target) or target.lower() in _TERMINALS | _PROTECTED:
        return {"success": False, "error": "I will not type into that app."}
    clean = " ".join("".join(c if c.isprintable() else " " for c in text).split())[:500]
    if not clean:
        return {"success": False, "error": "There is nothing to type."}
    return _run(["on run argv", "tell application (item 1 of argv) to activate", "delay 0.6",
                 'tell application "System Events"',
                 "if name of first application process whose frontmost is true is in "
                 '{"Terminal", "iTerm2"} then error "not allowed"',
                 "keystroke (item 2 of argv)", "end tell", "end run"],
                f"Typed it into {target}.", target, clean)
