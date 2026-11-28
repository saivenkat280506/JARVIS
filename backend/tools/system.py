"""Safe macOS system tools: vitals, launching applications and output volume.

Every command uses a fixed argument list (never a shell), and every
model-supplied value is validated before it reaches the operating system.
"""
from __future__ import annotations

import os
import platform
import plistlib
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse
from typing import Any, Dict, Optional

from agent.router import app_path, installed_apps, match_app, website_for

_APP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .&+_-]{0,63}$")


def _run(args: list, timeout: float = 5.0) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def _battery() -> Dict[str, Any]:
    try:
        out = _run(["/usr/bin/pmset", "-g", "batt"], timeout=2.0).stdout
    except (OSError, subprocess.SubprocessError):
        return {"percent": None, "charging": None}
    match = re.search(r"(\d+)%;\s*([^;]+);", out)
    if not match:
        return {"percent": None, "charging": None}
    return {"percent": int(match.group(1)), "charging": "AC Power" in out}


def _memory_percent() -> Optional[int]:
    try:
        out = _run(["/usr/bin/vm_stat"], timeout=2.0).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        used_pages = sum(
            int(re.search(rf"{label}:\s+(\d+)", out).group(1))
            for label in ("Pages active", "Pages wired down", "Pages occupied by compressor")
        )
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(100 * used_pages * page / total)
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
        return None


def get_system_status() -> Dict[str, Any]:
    """Report battery, processor load, memory and free disk space."""
    battery = _battery()
    disk = shutil.disk_usage(os.path.expanduser("~"))
    try:
        cpu = min(100, round(100 * os.getloadavg()[0] / (os.cpu_count() or 1)))
    except OSError:
        cpu = None
    return {
        "battery_percent": battery["percent"],
        "charging": battery["charging"],
        "cpu_load_percent": cpu,
        "memory_used_percent": _memory_percent(),
        "disk_free_gb": round(disk.free / 1e9),
        "machine": f"{platform.system()} {platform.machine()}",
    }


def _dock_apps() -> Dict[str, str]:
    """Names and locations of the apps pinned in the Dock."""
    try:
        out = subprocess.run(["/usr/bin/defaults", "export", "com.apple.dock", "-"], capture_output=True,
                             timeout=5.0, check=False).stdout
        tiles = plistlib.loads(out).get("persistent-apps", [])
    except (OSError, ValueError, subprocess.SubprocessError, plistlib.InvalidFileException):
        return {}
    found = {}
    for tile in tiles:
        data = tile.get("tile-data", {})
        url = data.get("file-data", {}).get("_CFURLString", "")
        if data.get("file-label") and url:
            found[data["file-label"]] = unquote(urlparse(url).path).rstrip("/")
    return found


def _missing(name: str) -> Dict[str, Any]:
    """Why an app cannot be opened, in words that are certainly true."""
    pinned = next((path for label, path in _dock_apps().items() if label.lower() == name.lower()), None)
    if pinned and not Path(pinned).exists():
        reason = (f"The Dock still shows {name}, but the app itself is no longer on this Mac: "
                  f"nothing is at {pinned}.")
    else:
        reason = f"I cannot find an app called {name} on this Mac."
    website = website_for(name)
    offer = (f" Say yes and I will open {name} in your browser, or reinstall the app." if website
             else " If it is under another name, say that name.")
    return {"success": False, "error": reason + offer, "missing": name, "website": website}


def open_application(name: str) -> Dict[str, Any]:
    """Launch (or focus) an installed macOS application by name."""
    clean = name.strip()
    if not _APP_NAME.match(clean):
        return {"success": False, "error": "That is not a valid application name."}
    clean = match_app(clean) or match_app(clean, installed_apps(fresh=True)) or clean
    path = app_path(clean)
    try:
        res = _run(["/usr/bin/open", path] if path else ["/usr/bin/open", "-a", clean], timeout=10.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"success": False, "error": f"Could not launch '{clean}': {exc}"}
    if res.returncode != 0:
        return _missing(clean)
    return {"success": True, "message": f"Opened {clean}."}


def set_volume(level: int) -> Dict[str, Any]:
    """Set the macOS output volume from 0 to 100."""
    safe = max(0, min(100, int(level)))
    try:
        res = _run(["/usr/bin/osascript", "-e", f"set volume output volume {safe}"])
    except (OSError, subprocess.SubprocessError) as exc:
        return {"success": False, "error": f"Could not change the volume: {exc}"}
    if res.returncode != 0:
        return {"success": False, "error": "macOS refused the volume change."}
    return {"success": True, "message": f"Volume set to {safe} percent.", "level": safe}


def lock_screen() -> Dict[str, Any]:
    """Put the display to sleep, which locks the Mac if it requires a password on wake."""
    try:
        res = _run(["/usr/bin/pmset", "displaysleepnow"])
    except (OSError, subprocess.SubprocessError) as exc:
        return {"success": False, "error": f"Could not sleep the display: {exc}"}
    if res.returncode != 0:
        return {"success": False, "error": "macOS refused to sleep the display."}
    return {"success": True, "message": "Display put to sleep."}
