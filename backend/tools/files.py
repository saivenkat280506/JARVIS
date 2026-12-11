"""Finding, listing, creating and opening the user's files.

Safety rules, which hold however the request arrives:
- new files and folders go only inside Desktop, Documents or Downloads;
- nothing is ever overwritten, moved or deleted;
- only plain text and source file types can be written, never made executable;
- anything that could run when opened is shown in Finder instead of opened.
"""
from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

FOLDERS = ("desktop", "documents", "downloads", "pictures", "movies", "music")
_WRITABLE_FOLDERS = ("desktop", "documents", "downloads")
TEXT_TYPES = {"txt", "md", "csv", "json", "py", "js", "ts", "html", "css", "java", "c", "cpp",
              "h", "swift", "rs", "go", "sql", "yaml", "yml", "xml", "log"}
# Types that run code, install software or redirect somewhere when opened.
_UNSAFE_TO_OPEN = {
    "app", "command", "sh", "bash", "zsh", "csh", "tool", "terminal", "pkg", "mpkg", "dmg", "iso",
    "scpt", "scptd", "applescript", "workflow", "action", "jar", "py", "pyw", "pyc", "rb", "pl",
    "php", "exe", "bat", "webloc", "inetloc", "fileloc", "url", "shortcut", "mobileconfig",
    "configprofile", "plugin", "prefpane", "qlgenerator", "saver", "kext", "wflow", "osax", "js",
}
_MAX_CONTENT = 100_000
_KIND_QUERIES = {
    "pdf": 'kMDItemContentTypeTree == "com.adobe.pdf"',
    "image": 'kMDItemContentTypeTree == "public.image"',
    "video": 'kMDItemContentTypeTree == "public.movie"',
    "audio": 'kMDItemContentTypeTree == "public.audio"',
    "presentation": 'kMDItemContentTypeTree == "public.presentation"',
    "spreadsheet": 'kMDItemContentTypeTree == "public.spreadsheet"',
    "folder": 'kMDItemContentType == "public.folder"',
    "document": '(kMDItemContentTypeTree == "public.composite-content" || kMDItemContentTypeTree == "public.text")',
}
_SKIP_PARTS = {"Library", "node_modules", "__pycache__", "venv", "site-packages", "target", "build", "dist"}
# The files most recently listed, so "open the first one" has a meaning.
_last_results: List[Path] = []


def _home() -> Path:
    return Path.home()


def _folder(name: str) -> Optional[Path]:
    key = (name or "").strip().lower().removesuffix(" folder")
    return _home() / key.capitalize() if key in FOLDERS else None


def _place(path: Path) -> str:
    """Where something is, as one would say it."""
    parent = path.parent
    return "your home folder" if parent == _home() else parent.name


def _clean_name(name: str) -> str:
    name = re.sub(r"[\x00-\x1f/\\:]+", " ", name or "")
    return " ".join(name.split()).strip(" .\"'“”")[:100]


def _visible(path: Path) -> bool:
    try:
        parts = path.relative_to(_home()).parts
    except ValueError:
        return False
    return bool(parts) and not any(p.startswith(".") or p in _SKIP_PARTS or p.endswith(".app")
                                   for p in parts[:-1]) and not parts[-1].startswith(".")


def _modified(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _describe(paths: List[Path]) -> List[Dict[str, str]]:
    return [{"name": p.name, "folder": _place(p), "path": str(p),
             "modified": datetime.fromtimestamp(_modified(p)).strftime("%d %b %Y")} for p in paths]


def _spotlight(query: str, root: Path) -> Optional[List[Path]]:
    try:
        res = subprocess.run(["/usr/bin/mdfind", "-onlyin", str(root), query],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return [p for p in (Path(line) for line in res.stdout.splitlines()[:4000]) if _visible(p)]


def search_files(query: str = "", kind: str = "", folder: str = "", when: str = "") -> Dict[str, Any]:
    """Search by name (then by contents), type, folder and age, newest first."""
    root = _folder(folder) if folder else _home()
    if root is None:
        return {"success": False, "error": "I can search Desktop, Documents, Downloads, Pictures, Movies or Music."}
    words = [w for w in re.findall(r"[^\W_]+(?:[.'-][^\W_]+)*", query or "") if len(w) > 1 or w.isdigit()][:6]
    words = [w.replace("'", "") for w in words]
    filters = []
    if kind:
        if kind not in _KIND_QUERIES:
            return {"success": False, "error": "I do not know that kind of file."}
        filters.append(_KIND_QUERIES[kind])
    if when:
        days = {"today": 0, "yesterday": 1, "week": 7, "month": 30, "recent": 14}.get(when)
        if days is None:
            return {"success": False, "error": "I can narrow by today, yesterday, this week or this month."}
        filters.append(f"(kMDItemFSContentChangeDate >= $time.today(-{days}) || kMDItemDateAdded >= $time.today(-{days}))")
    if not words and not filters:
        return {"success": False, "error": "Tell me part of the name, or the kind of file."}
    if not words and not when:
        filters.append("kMDItemFSContentChangeDate >= $time.today(-365)")

    named = [f'kMDItemFSName == "*{w}*"cd' for w in words]
    found = _spotlight(" && ".join(named + filters), root)
    if found is None:
        return {"success": False, "error": "Spotlight did not respond."}
    by_contents = False
    if not found and words:
        inside = [f'kMDItemTextContent == "{w}*"cd' for w in words]
        found = _spotlight(" && ".join(inside + filters), root) or []
        by_contents = bool(found)
    found.sort(key=_modified, reverse=True)
    _last_results[:] = found[:10]
    return {"success": True, "count": len(found), "by_contents": by_contents, "files": _describe(found[:8])}


def list_folder(folder: str = "desktop") -> Dict[str, Any]:
    root = _folder(folder)
    if root is None:
        return {"success": False, "error": "I can list Desktop, Documents, Downloads, Pictures, Movies or Music."}
    try:
        entries = [p for p in root.iterdir() if not p.name.startswith(".")]
    except PermissionError:
        return {"success": False, "error": f"macOS permission is needed: allow JARVIS to access your {root.name} "
                                           "folder under System Settings, Privacy and Security, Files and Folders."}
    except OSError:
        return {"success": False, "error": f"I could not read your {root.name} folder."}
    entries.sort(key=_modified, reverse=True)
    _last_results[:] = entries[:10]
    return {"success": True, "folder": root.name, "count": len(entries), "files": _describe(entries[:8])}


def _free_path(path: Path) -> Path:
    """The path itself, or a numbered neighbour if it is taken."""
    for number in range(1, 100):
        candidate = path if number == 1 else path.with_name(f"{path.stem} {number}{path.suffix}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise FileExistsError(path.name)


def create_file(name: str = "", content: str = "", folder: str = "desktop") -> Dict[str, Any]:
    root = _folder(folder or "desktop")
    if root is None or root.name.lower() not in _WRITABLE_FOLDERS:
        return {"success": False, "error": "I create files only on the Desktop, in Documents or in Downloads."}
    clean = _clean_name(name) or "Untitled"
    stem, dot, suffix = clean.rpartition(".")
    if not (dot and stem and re.fullmatch(r"[A-Za-z0-9]{1,8}", suffix)):
        stem, suffix = clean, "txt"
    if suffix.lower() not in TEXT_TYPES:
        return {"success": False, "error": f"I only write text and source files, not .{suffix} files."}
    if len(content) > _MAX_CONTENT:
        return {"success": False, "error": "That is too much text for one file."}
    try:
        path = _free_path(root / f"{stem}.{suffix.lower()}")
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(content if not content or content.endswith("\n") else content + "\n")
    except PermissionError:
        return {"success": False, "error": f"macOS permission is needed: allow JARVIS to access your {root.name} folder."}
    except OSError:
        return {"success": False, "error": "I could not create that file."}
    _last_results[:] = [path]
    return {"success": True, "path": str(path), "message": f"Created {path.name} in your {root.name} folder."}


def create_folder(name: str, folder: str = "desktop") -> Dict[str, Any]:
    root = _folder(folder or "desktop")
    if root is None or root.name.lower() not in _WRITABLE_FOLDERS:
        return {"success": False, "error": "I create folders only on the Desktop, in Documents or in Downloads."}
    clean = _clean_name(name) or "New Folder"
    if clean.lower().endswith(".app"):
        return {"success": False, "error": "I will not create that."}
    try:
        path = _free_path(root / clean)
        path.mkdir()
    except OSError:
        return {"success": False, "error": "I could not create that folder."}
    _last_results[:] = [path]
    shown = " It is showing in Finder." if reveal_path(path)["success"] else ""
    return {"success": True, "path": str(path),
            "message": f"Created the folder {path.name} in your {root.name} folder.{shown}"}


def _open(args: List[str], message: str) -> Dict[str, Any]:
    try:
        res = subprocess.run(["/usr/bin/open", *args], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return {"success": False, "error": "macOS did not respond."}
    if res.returncode != 0:
        return {"success": False, "error": "macOS could not open that."}
    return {"success": True, "message": message}


def reveal_path(path: Path) -> Dict[str, Any]:
    return _open(["-R", str(path)], f"Showing {path.name} in Finder.")


def open_path(path: Path) -> Dict[str, Any]:
    """Open a file safely: text in an editor, anything runnable only shown."""
    try:
        real = path.resolve(strict=True)
    except OSError:
        return {"success": False, "error": "That file is no longer there."}
    if not (_visible(path) and real.is_relative_to(_home().resolve())):
        return {"success": False, "error": "I only open files in your home folder."}
    suffix = real.suffix.lower().lstrip(".")
    if real.is_dir() and not suffix:
        return _open([str(real)], f"Opening {path.name}.")
    if suffix in TEXT_TYPES - {"html", "xml"}:
        return _open(["-t", str(real)], f"Opening {path.name} in your text editor.")
    if suffix in _UNSAFE_TO_OPEN or real.is_dir() or not suffix or os.access(real, os.X_OK):
        shown = reveal_path(real)
        if shown["success"]:
            shown["message"] = f"{path.name} could run code, so I have only shown it in Finder."
        return shown
    return _open([str(real)], f"Opening {path.name}.")


def _result(position: int) -> Optional[Path]:
    if not _last_results:
        return None
    if position == -1:
        return _last_results[-1]
    return _last_results[position - 1] if 1 <= position <= len(_last_results) else None


def open_result(position: int = 1) -> Dict[str, Any]:
    path = _result(position)
    if path is None:
        return {"success": False, "error": "I have no file by that number. Ask me to find it first."}
    return open_path(path)


def reveal_result(position: int = 1) -> Dict[str, Any]:
    path = _result(position)
    if path is None:
        return {"success": False, "error": "I have no file by that number. Ask me to find it first."}
    return reveal_path(path)


def open_file(query: str, folder: str = "") -> Dict[str, Any]:
    """Find a file by name and open the most recent match."""
    found = search_files(query=query, folder=folder)
    if not found.get("success"):
        return found
    if not found["files"]:
        return {"success": False, "error": f"I found no file matching {query}."}
    if found["by_contents"]:
        return {"success": False, "error": f"No file is named {query}, though {found['count']} mention it. "
                                           "Say open the first one if that is what you meant."}
    outcome = open_path(_last_results[0])
    if outcome["success"] and found["count"] > 1:
        outcome["message"] += f" It is the newest of {found['count']} matches."
    return outcome
