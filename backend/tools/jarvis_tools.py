"""Agentic tools layered on the default registry for the desktop Command Deck.

Adds Mac control, long-term memory, a daily briefing and multi-step
"protocols". Protocols may only call the safe actions listed in
PROTOCOL_ACTIONS, so an edited protocols file cannot run arbitrary commands.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List

from pydantic import BaseModel, ConfigDict, Field

from agent.tool_registry import NoArgs, ToolDefinition, ToolRegistry
from config.settings import settings
from storage.action_ledger import RetrySafety
from storage.memory import default_memory_store
from storage.reminders import default_reminder_storage
from tools.browser import open_website
from tools.music import pause_music, play_music, stop_music
from tools.computer import (
    change_volume, create_note, list_running_apps, media_control,
    open_folder, quit_application, set_dark_mode, type_text,
)
from tools.files import create_file, create_folder, open_file, search_files
from tools.messaging import whatsapp_message
from tools.vision import look_at_screen, look_through_camera
from tools.system import get_system_status, lock_screen, open_application, set_volume

logger = logging.getLogger(__name__)

PROTOCOL_ACTIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "open_application": open_application,
    "open_website": open_website,
    "set_volume": set_volume,
    "lock_screen": lock_screen,
    "play_music": play_music,
    "pause_music": pause_music,
    "stop_music": stop_music,
}

DEFAULT_PROTOCOLS: Dict[str, List[Dict[str, Any]]] = {
    "workshop": [
        {"action": "set_volume", "args": {"level": 55}},
        {"action": "play_music"},
    ],
    "focus": [
        {"action": "stop_music"},
        {"action": "set_volume", "args": {"level": 20}},
        {"action": "open_application", "args": {"name": "Notes"}},
    ],
    "clean slate": [
        {"action": "stop_music"},
        {"action": "set_volume", "args": {"level": 35}},
    ],
}


def load_protocols() -> Dict[str, List[Dict[str, Any]]]:
    """Built-in protocols, overridden or extended by data/protocols.json."""
    protocols = dict(DEFAULT_PROTOCOLS)
    path = settings.data_dir / "protocols.json"
    if path.is_file():
        try:
            custom = json.loads(path.read_text(encoding="utf-8"))
            for name, steps in custom.items():
                if isinstance(steps, list):
                    protocols[name.strip().lower()] = steps
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("Ignoring unreadable protocols file %s: %s", path, exc)
    return protocols


def run_protocol(name: str) -> Dict[str, Any]:
    """Execute every step of a named protocol and report each outcome."""
    protocols = load_protocols()
    key = name.strip().lower().removesuffix(" protocol").strip()
    if key not in protocols:
        return {"success": False, "error": f"No protocol named '{key}'.",
                "available": sorted(protocols)}
    steps = []
    for step in protocols[key]:
        action = step.get("action") if isinstance(step, dict) else None
        handler = PROTOCOL_ACTIONS.get(action)
        if handler is None:
            steps.append({"action": action, "success": False, "error": "Action not permitted."})
            continue
        try:
            outcome = handler(**(step.get("args") or {}))
            steps.append({"action": action, "args": step.get("args") or {},
                          "success": bool(outcome.get("success")),
                          "error": outcome.get("error")})
        except Exception as exc:  # one broken step must not abort the rest
            steps.append({"action": action, "success": False, "error": str(exc)})
    ok = bool(steps) and all(s["success"] for s in steps)
    return {"success": ok, "protocol": key, "steps": steps}


def remember(fact: str) -> Dict[str, Any]:
    try:
        outcome = default_memory_store.update(fact)
    except ValueError as exc:      # nothing to keep, or a secret that must not be kept
        return {"success": False, "error": str(exc)}
    if not outcome["added"]:
        return {"success": True, "message": "I already knew that."}
    if outcome["replaced"]:
        return {"success": True, "message": "Updated. I have replaced what I knew before.",
                "replaced": outcome["replaced"]}
    return {"success": True, "message": "Remembered."}


def recall() -> Dict[str, Any]:
    return {"success": True, "facts": [f["fact"] for f in default_memory_store.all()]}


def forget(keyword: str) -> Dict[str, Any]:
    removed = default_memory_store.forget(keyword)
    if not removed:
        return {"success": False, "error": "Nothing in memory matches that."}
    if len(removed) > 1:
        return {"success": False, "matches": removed,
                "error": f"Several facts match, so nothing was deleted: {'; '.join(removed[:5])}"}
    return {"success": True, "forgotten": removed}


def daily_briefing() -> Dict[str, Any]:
    pending = default_reminder_storage.list_reminders(status="pending")
    return {
        "success": True,
        "system": get_system_status(),
        "pending_reminders": [
            {"text": r.text, "due_at": r.due_at} for r in pending[:5]
        ],
        "reminder_count": len(pending),
    }


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppArgs(_Args):
    name: str = Field(..., min_length=1, max_length=64)


class VolumeArgs(_Args):
    level: int = Field(..., ge=0, le=100)


class ProtocolArgs(_Args):
    name: str = Field(..., min_length=1, max_length=64)


class DeltaArgs(_Args):
    delta: int = Field(..., ge=-100, le=100)


class MediaArgs(_Args):
    action: str = Field(..., pattern="^(playpause|next|previous)$")


class NoteArgs(_Args):
    text: str = Field(..., min_length=1, max_length=2000)


class DarkArgs(_Args):
    enabled: bool


class FolderArgs(_Args):
    name: str = Field(..., min_length=1, max_length=20)


class FindArgs(_Args):
    query: str = Field("", max_length=100)
    kind: str = Field("", max_length=20)
    folder: str = Field("", max_length=20)
    when: str = Field("", max_length=10)


class CreateFileArgs(_Args):
    name: str = Field(..., min_length=1, max_length=100)
    content: str = Field("", max_length=20000)
    folder: str = Field("desktop", max_length=20)


class CreateFolderArgs(_Args):
    name: str = Field(..., min_length=1, max_length=100)
    folder: str = Field("desktop", max_length=20)


class OpenFileArgs(_Args):
    query: str = Field(..., min_length=2, max_length=100)
    folder: str = Field("", max_length=20)


class TypeArgs(_Args):
    text: str = Field(..., min_length=1, max_length=500)
    app: str = Field(..., min_length=1, max_length=64)


class MessageArgs(_Args):
    contact: str = Field(..., min_length=1, max_length=60)
    message: str = Field(..., min_length=1, max_length=1000)


class LookArgs(_Args):
    question: str = Field(..., min_length=1, max_length=300)


class RememberArgs(_Args):
    fact: str = Field(..., min_length=1, max_length=200)


class ForgetArgs(_Args):
    keyword: str = Field(..., min_length=3, max_length=100)


def register_jarvis_tools(registry: ToolRegistry) -> ToolRegistry:
    """Add the agentic desktop tools to an existing registry."""
    def schema(prop: str, kind: str, description: str) -> Dict[str, Any]:
        return {"type": "object",
                "properties": {prop: {"type": kind, "description": description}},
                "required": [prop]}

    empty = {"type": "object", "properties": {}, "required": []}
    protocol_names = ", ".join(sorted(load_protocols()))
    safe = RetrySafety.NATURALLY_IDEMPOTENT
    read = RetrySafety.READ_ONLY
    specs = [
        ("get_system_status", "Battery, CPU load, memory use and free disk space of this Mac.",
         empty, get_system_status, NoArgs, read),
        ("daily_briefing", "System status plus upcoming reminders. Use for briefings and status reports.",
         empty, daily_briefing, NoArgs, read),
        ("open_application", "Open an installed Mac application, e.g. Safari, Spotify, Notes.",
         schema("name", "string", "Application name"), open_application, AppArgs, safe),
        ("set_volume", "Set the Mac output volume.",
         schema("level", "integer", "Volume from 0 to 100"), set_volume, VolumeArgs, safe),
        ("lock_screen", "Lock the Mac by putting its display to sleep.",
         empty, lock_screen, NoArgs, safe),
        ("look_at_screen",
         "See the Mac screen right now. Use for questions about what is on screen.",
         schema("question", "string", "What to find out"), look_at_screen, LookArgs, read),
        ("look_through_camera",
         "Take one camera snapshot. Use only when asked to look at the user or their surroundings.",
         schema("question", "string", "What to find out"), look_through_camera, LookArgs, read),
        ("quit_application", "Close a running Mac app.",
         schema("name", "string", "Application name"), quit_application, AppArgs, safe),
        ("list_running_apps", "List the apps that are open now.", empty, list_running_apps, NoArgs, read),
        ("media_control", "Control Spotify or Apple Music.",
         schema("action", "string", "playpause, next or previous"), media_control, MediaArgs,
         RetrySafety.NON_IDEMPOTENT),
        ("change_volume", "Raise or lower the volume by an amount.",
         schema("delta", "integer", "Change from -100 to 100"), change_volume, DeltaArgs,
         RetrySafety.NON_IDEMPOTENT),
        ("create_note", "Write a new note in Apple Notes.",
         schema("text", "string", "Note content"), create_note, NoteArgs, RetrySafety.NON_IDEMPOTENT),
        ("set_dark_mode", "Switch macOS dark mode on or off.",
         schema("enabled", "boolean", "true for dark"), set_dark_mode, DarkArgs, safe),
        ("open_folder", "Open Downloads, Documents, Desktop or Pictures.",
         schema("name", "string", "Folder name"), open_folder, FolderArgs, safe),
        ("search_files", "Find files on this Mac by name, contents, type, folder or age.",
         {"type": "object", "properties": {
             "query": {"type": "string", "description": "Words in the file name"},
             "kind": {"type": "string", "description": "pdf, image, video, audio, document, spreadsheet, presentation or folder"},
             "folder": {"type": "string", "description": "desktop, documents or downloads"},
             "when": {"type": "string", "description": "today, yesterday, week, month or recent"}},
          "required": []}, search_files, FindArgs, read),
        ("open_file", "Find a file by name and open the newest match.",
         schema("query", "string", "Words in the file name"), open_file, OpenFileArgs, safe),
        ("create_file", "Create a new text or code file on the Desktop, in Documents or Downloads.",
         {"type": "object", "properties": {
             "name": {"type": "string", "description": "File name, such as notes.txt"},
             "content": {"type": "string", "description": "Text to put in it"},
             "folder": {"type": "string", "description": "desktop, documents or downloads"}},
          "required": ["name"]}, create_file, CreateFileArgs, RetrySafety.NON_IDEMPOTENT),
        ("create_folder", "Create a new folder on the Desktop, in Documents or Downloads.",
         {"type": "object", "properties": {
             "name": {"type": "string", "description": "Folder name"},
             "folder": {"type": "string", "description": "desktop, documents or downloads"}},
          "required": ["name"]}, create_folder, CreateFolderArgs, RetrySafety.NON_IDEMPOTENT),
        ("type_text", "Type text into an app, only when the user asks. Does not press Return.",
         {"type": "object", "properties": {
             "text": {"type": "string", "description": "Exact text to type"},
             "app": {"type": "string", "description": "App to type into"}}, "required": ["text", "app"]},
         type_text, TypeArgs, RetrySafety.NON_IDEMPOTENT),
        ("whatsapp_message",
         "Write a WhatsApp message to a contact. Use for anything on WhatsApp, never the browser. "
         "It only drafts: the user presses send.",
         {"type": "object", "properties": {
             "contact": {"type": "string", "description": "Contact name"},
             "message": {"type": "string", "description": "Message text"}},
          "required": ["contact", "message"]},
         whatsapp_message, MessageArgs, RetrySafety.NON_IDEMPOTENT),
        ("run_protocol", f"Run a named multi-step protocol. Available: {protocol_names}.",
         schema("name", "string", "Protocol name"), run_protocol, ProtocolArgs, safe),
        ("remember", "Save a lasting fact about the user when asked to remember it.",
         schema("fact", "string", "The fact, as one short sentence"), remember, RememberArgs, safe),
        ("recall", "List everything remembered about the user.", empty, recall, NoArgs, read),
        ("forget", "Delete the one remembered fact containing a keyword, only when the user asks.",
         schema("keyword", "string", "Word identifying the fact"), forget, ForgetArgs, safe),
    ]
    for name, description, params, handler, model, safety in specs:
        if registry.get(name) is None:
            registry.register(ToolDefinition(
                name=name, description=description, parameters_schema=params,
                handler=handler, args_model=model, retry_safety=safety,
            ))
    return registry
