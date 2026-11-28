"""Controlling apps on the Mac.

User text is always passed to AppleScript as an argument, never pasted into the
script itself. Some actions need Automation or Accessibility permission.
"""
from __future__ import annotations

import html
import json
import re
import subprocess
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


def quit_application(name: str) -> Dict[str, Any]:
    """Ask an app to quit normally, so it can still prompt about unsaved work."""
    clean = name.strip()
    if not _APP_NAME.match(clean) or clean.lower() in _PROTECTED:
        return {"success": False, "error": "I will not close that."}
    return _run(["on run argv", "if application (item 1 of argv) is running then",
                 "tell application (item 1 of argv) to quit", "end if", "end run"],
                f"Closed {clean}.", clean)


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
    body = html.escape(text.strip()).replace("\n", "<br>")
    if not body:
        return {"success": False, "error": "The note is empty."}
    return _run(["on run argv", 'tell application "Notes" to make new note with properties {body:item 1 of argv}',
                 "end run"], "Noted.", body)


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


def find_files(query: str) -> Dict[str, Any]:
    """Spotlight search by file name inside the home folder. Names only."""
    clean = query.strip()
    if len(clean) < 2 or clean.startswith("-"):
        return {"success": False, "error": "Give me at least part of the file name."}
    try:
        res = subprocess.run(["/usr/bin/mdfind", "-onlyin", str(Path.home()), "-name", clean],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return {"success": False, "error": "Spotlight did not respond."}
    found = [Path(p) for p in res.stdout.splitlines()
             if "/Library/" not in p and "/node_modules/" not in p and "/." not in p]
    return {"success": True, "count": len(found),
            "files": [f"{p.name} in {p.parent.name}" for p in found[:8]]}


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
