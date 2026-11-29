"""Showing on screen what JARVIS is doing while it uses the Mac.

The overlay is the screen helper left running (`jarvis-hands overlay`): lit
screen edges, JARVIS's cursor, brackets round the next target and a status bar.
It only draws, so every call here is best effort. If it cannot be shown, the
task still goes ahead.

A task runs between begin() and end(). Anything reported outside that is
ignored, so a step still finishing after an interruption cannot relight the
screen.
"""
from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import threading
from typing import Any, Dict, Optional, Tuple

from config.settings import settings

logger = logging.getLogger(__name__)

COLOURS = ("cyan", "blue", "purple", "green", "orange", "red", "yellow", "black")
_DEFAULTS: Dict[str, Any] = {"color": "cyan", "edge": True}
_KEY_SYMBOLS = {"cmd": "⌘", "shift": "⇧", "alt": "⌥", "ctrl": "⌃", "return": "⏎", "tab": "⇥", "escape": "esc",
                "delete": "⌫", "up": "↑", "down": "↓", "left": "←", "right": "→"}
# The shortest pause before a click, in which moving the mouse still stops it.
_MIN_TRAVEL = 0.25


def _preference_file():
    return settings.data_dir / "overlay.json"


def preferences() -> Dict[str, Any]:
    try:
        saved = json.loads(_preference_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    colour = saved.get("color")
    return {"color": colour if colour in COLOURS else _DEFAULTS["color"],
            "edge": bool(saved.get("edge", _DEFAULTS["edge"]))}


def save_preferences(color: Optional[str] = None, edge: Optional[bool] = None) -> Dict[str, Any]:
    chosen = preferences()
    if color is not None:
        if color not in COLOURS:
            raise ValueError("Unknown cursor colour.")
        chosen["color"] = color
    if edge is not None:
        chosen["edge"] = bool(edge)
    _preference_file().parent.mkdir(parents=True, exist_ok=True)
    _preference_file().write_text(json.dumps(chosen), encoding="utf-8")
    return chosen


def key_symbols(keys: str) -> str:
    """"cmd+n" as it is printed on a menu: ⌘N."""
    return "".join(_KEY_SYMBOLS.get(part, part.upper() if len(part) == 1 else part)
                   for part in keys.lower().split("+"))


class Overlay:
    def __init__(self) -> None:
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._at: Optional[Tuple[float, float]] = None
        self.active = False
        self._task = 0

    # -- the process ----------------------------------------------------------
    def _spawn(self) -> Optional[subprocess.Popen]:
        if os.environ.get("JARVIS_OVERLAY") == "off":
            return None
        from tools import hands

        try:
            return subprocess.Popen([str(hands.helper_path()), "overlay"], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except (OSError, hands.HandsError) as exc:
            logger.warning("The screen overlay is unavailable: %s", exc)
            return None

    def _prepare(self) -> None:
        """Build the helper before taking the lock: compiling takes long, and stop must not wait."""
        if os.environ.get("JARVIS_OVERLAY") == "off" or (self._process and self._process.poll() is None):
            return
        from tools import hands

        try:
            hands.helper_path()
        except (OSError, hands.HandsError) as exc:
            logger.warning("The screen overlay is unavailable: %s", exc)

    def _send(self, action: str, start: bool = True, **payload: Any) -> bool:
        line = json.dumps({"do": action, **preferences(), **payload}) + "\n"
        with self._lock:
            for _ in range(2):  # once more if the last one has died
                if self._process is None or self._process.poll() is not None:
                    self._process = self._spawn() if start else None
                if self._process is None:
                    return False
                try:
                    self._process.stdin.write(line)
                    self._process.stdin.flush()
                    return True
                except (OSError, ValueError):
                    self._process = None
        return False

    # -- a task ---------------------------------------------------------------
    def begin(self, app: str = "", text: str = "Getting ready") -> int:
        """Returns a ticket, so a task that has been overtaken cannot end the newer one."""
        self._prepare()
        with self._lock:
            if not self.active:
                self._at = None
            self.active = True
            self._task += 1
            self._send("begin", title=app, text=text)
            return self._task

    def status(self, text: str, app: str = "") -> None:
        with self._lock:
            if self.active:
                self._send("status", text=text, **({"title": app} if app else {}))

    def move(self, x: float, y: float, w: float = 0, h: float = 0, text: str = "", app: str = "") -> float:
        """Send the cursor somewhere. Returns how long it will take to arrive."""
        with self._lock:
            if not self.active:
                return _MIN_TRAVEL
            if self._at is None:
                duration = 0.55
            else:
                duration = min(0.7, max(_MIN_TRAVEL, 0.24 + math.dist(self._at, (x, y)) / 2200))
            self._at = (x, y)
            shown = self._send("move", x=x, y=y, w=w, h=h, duration=round(duration, 3), text=text,
                               **({"title": app} if app else {}))
            return duration if shown else _MIN_TRAVEL

    def press(self, count: int = 1) -> None:
        with self._lock:
            if self.active:
                self._send("press", count=count)

    def typing(self, words: str) -> None:
        with self._lock:
            if self.active:
                short = words if len(words) <= 48 else words[:47] + "…"
                self._send("type", text=f"Typing “{short}”")

    def keys(self, combo: str) -> None:
        with self._lock:
            if self.active:
                shown = key_symbols(combo)
                self._send("key", keys=shown, text=f"Pressing {shown}")

    def scroll(self, direction: str) -> None:
        with self._lock:
            if self.active:
                self._send("scroll", direction=direction, text=f"Scrolling {direction}")

    def end(self, state: str = "done", text: str = "", ticket: Optional[int] = None) -> None:
        """state: done, ready, waiting, stopped or hide."""
        with self._lock:
            if ticket is not None and ticket != self._task:
                return
            self.active = False
            short = text if len(text) <= 62 else text[:61] + "…"
            self._send("end", start=False, state=state, **({"text": short} if short else {}))

    def demo(self) -> bool:
        """A rehearsal that clicks nothing. Refused while a real task is on screen."""
        self._prepare()
        with self._lock:
            if self.active:
                return False
            return self._send("demo")

    def close(self) -> None:
        with self._lock:
            process, self._process, self.active = self._process, None, False
        if process is None:
            return
        try:
            process.stdin.close()  # the overlay leaves when its input ends
            process.wait(timeout=2)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            process.kill()


overlay = Overlay()
