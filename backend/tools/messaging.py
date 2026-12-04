"""WhatsApp contacts and drafts.

Nothing here presses Return or clicks Send. Sending happens only through the
spoken approval flow (agent/sending.py and hands.send_whatsapp_draft), which
reads the message back and waits for a yes.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

from agent.web import news_region
from config.settings import settings

logger = logging.getLogger(__name__)

_CONTACT = re.compile(r"^[^\W\d_][\w .'-]{0,59}$")
_COUNTRY_CODES = {"IN": "91", "US": "1", "CA": "1", "GB": "44", "AU": "61", "AE": "971", "SG": "65"}

# The name arrives as an argument and is never pasted into the script.
_FIND_CONTACTS = """
function run(argv) {
  const people = Application('Contacts').people.whose({name: {_contains: argv[0]}})();
  return JSON.stringify(people.slice(0, 50).map(p => ({
    name: p.name(), phones: p.phones().map(n => ({label: n.label() || '', value: n.value()}))
  })));
}
"""


def international_number(raw: str, region: Optional[str] = None) -> Optional[str]:
    """Digits with a country code, as WhatsApp requires, or None if unsure."""
    text = re.sub(r"[^\d+]", "", raw or "")
    if text.startswith("+"):
        number = text[1:]
    elif text.startswith("00"):
        number = text[2:]
    else:
        local = text.lstrip("0")
        code = _COUNTRY_CODES.get(region or news_region())
        if len(local) == 10 and code:
            number = code + local
        elif len(local) >= 11:
            number = local
        else:
            return None
    return number if number.isdigit() and 8 <= len(number) <= 15 else None


def saved_contacts() -> Dict[str, str]:
    """data/contacts.json, for example {"Kartik": "+91 98765 43210"}."""
    try:
        data = json.loads((settings.data_dir / "contacts.json").read_text(encoding="utf-8"))
        return {str(key): str(value) for key, value in data.items()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("Ignoring unreadable contacts.json: %s", type(exc).__name__)
        return {}


def _entries(names: List[str], book: Dict[str, str]) -> List[Dict[str, Any]]:
    return [{"name": n, "phones": [{"label": "mobile", "value": book[n]}]} for n in names]


def _saved_contacts(name: str) -> List[Dict[str, Any]]:
    book = saved_contacts()
    return _entries([key for key in book if name.lower() in key.lower()], book)


def _spelling(name: str) -> str:
    """Fold the usual ways one name gets written: Karthik/Kartik, Shaliny/Shalini."""
    text = name.lower()
    for old, new in (("th", "t"), ("ee", "i"), ("oo", "u"), ("y", "i"), ("w", "v")):
        text = text.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", text)


def _similar_saved_contacts(name: str) -> List[Dict[str, Any]]:
    """Saved names spelled a little differently from what was heard (Kartik, Karthik)."""
    book = saved_contacts()
    alike = [key for key in book
             if _spelling(name) == _spelling(key.split()[0])
             or difflib.SequenceMatcher(None, name.lower(), key.lower().split()[0]).ratio() >= 0.84]
    return _entries(alike, book)


def _address_book(name: str) -> Optional[List[Dict[str, Any]]]:
    """Matches from the Mac's Contacts app, or None if it could not be asked."""
    try:
        res = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", _FIND_CONTACTS, name],
                             capture_output=True, text=True, timeout=25, check=False)
        return json.loads(res.stdout) if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def choose_contact(name: str, people: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Narrow the matches: an exact name beats a first name, which beats a partial one."""
    wanted = name.lower()
    reachable = [p for p in people if p.get("phones")]
    for rule in (lambda n: n == wanted, lambda n: n.split()[:1] == [wanted], lambda n: True):
        found = [p for p in reachable if rule(p["name"].lower().strip())]
        if found:
            return list({p["name"]: p for p in found}.values())
    return []


def _open(target: str) -> bool:
    res = subprocess.run(["/usr/bin/open", target], capture_output=True, timeout=15, check=False)
    return res.returncode == 0


def _copy(text: str) -> bool:
    res = subprocess.run(["/usr/bin/pbcopy"], input=text.encode("utf-8"), timeout=5, check=False)
    return res.returncode == 0


def find_people(name: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Contacts this name could mean, and whether the Contacts app could not be asked."""
    people = _saved_contacts(name)
    lookup_failed = False
    if not people:
        found = _address_book(name)
        lookup_failed = found is None
        people = found or []
        # A saved near-spelling beats a loose partial match, never an exact one.
        exact = any(p["name"].lower().split()[:1] == [name.lower().split()[0]] for p in people)
        if not exact:
            people = _similar_saved_contacts(name) or people
    return choose_contact(name, people), lookup_failed


def _shown(name: str) -> str:
    return name.title() if name.islower() else name


def _best_phone(person: Dict[str, Any]) -> str:
    phones = sorted(person["phones"], key=lambda p: not re.search(r"mobile|iphone|whatsapp", p["label"], re.I))
    return phones[0]["value"]


def _strict(name: str, people: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Only people whose full name, or else first name, is exactly what was said."""
    wanted = name.lower()
    for rule in (lambda n: n == wanted, lambda n: n.split()[:1] == [wanted]):
        if found := [p for p in people if rule(" ".join(p["name"].lower().split()))]:
            return found
    return []


def _sendable(name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Whom a message may go to, who else was merely close, and whether Contacts could not be asked.

    Sending never accepts part of a name or a similar-looking one.
    """
    book = saved_contacts()
    saved = _entries(list(book), book)
    if found := _strict(name, saved):
        return found, [], False
    address = _address_book(name)
    if found := _strict(name, address or []):
        return found, [], False
    # The one allowance: the usual other spelling of a saved first name.
    if len(name.split()) == 1:
        if found := [p for p in saved if _spelling(p["name"].split()[0]) == _spelling(name)]:
            return found, [], False
    close = _saved_contacts(name) + (address or []) + _similar_saved_contacts(name)
    return [], close, address is None


def resolve_contact(contact: str) -> Dict[str, Any]:
    """Exactly one person with a usable WhatsApp number, or a reason why not. Used for sending."""
    name = " ".join(contact.split())
    if not _CONTACT.match(name):
        return {"success": False, "error": "I did not catch a contact name."}
    found, close, lookup_failed = _sendable(name)
    reachable = [p for p in found if p.get("phones")]
    # One name on two cards is one person only if both lead to the same number.
    people = list({(p["name"].lower(), international_number(_best_phone(p))): p for p in reachable}.values())
    if len(people) > 1:
        names = ", ".join(p["name"] for p in people[:4])
        return {"success": False, "error": f"I found several people: {names}. Please say the full name."}
    if not people:
        if found:
            return {"success": False,
                    "error": f"I found {_shown(found[0]['name'])}, but not a number WhatsApp can use."}
        if close:
            names = " or ".join(list(dict.fromkeys(_shown(p["name"]) for p in close))[:3])
            return {"success": False, "error": f"Did you mean {names}? Say the full name."}
        return {"success": False, "error": "I am not allowed to read your contacts yet." if lookup_failed
                else f"I found no contact called {name}."}
    number = international_number(_best_phone(people[0]))
    if not number:
        return {"success": False, "error": f"I found {_shown(people[0]['name'])}, but not a number WhatsApp can use."}
    return {"success": True, "name": _shown(people[0]["name"]), "number": number}


def find_contact(name: str, number: bool = False) -> Dict[str, Any]:
    """Say whether someone is in the contacts. The number is read out only when asked for."""
    name = " ".join(name.split())
    if not _CONTACT.match(name):
        return {"success": False, "error": "I did not catch a name."}
    matches, lookup_failed = find_people(name)
    if not matches:
        return {"success": False, "unknown": not lookup_failed,
                "error": "I am not allowed to read your contacts yet." if lookup_failed
                else f"I found no contact called {name}."}
    if len(matches) > 1:
        names = ", ".join(_shown(p["name"]) for p in matches[:4])
        return {"success": True, "count": len(matches),
                "message": f"I found {len(matches)} contacts: {names}. Say the full name for more."}
    person = matches[0]
    shown = _shown(person["name"])
    if number:
        return {"success": True, "count": 1, "message": f"{shown}'s number is {_best_phone(person)}."}
    count = len(person["phones"])
    return {"success": True, "count": 1,
            "message": f"I found {shown} in your contacts, with {count} {'number' if count == 1 else 'numbers'}. "
                       "Ask me for the number, or to message them."}


def whatsapp_message(contact: str, message: str) -> Dict[str, Any]:
    """Open WhatsApp with a message written out, ready for the user to send."""
    name, text = " ".join(contact.split()), message.strip()
    if not _CONTACT.match(name):
        return {"success": False, "error": "I did not catch a contact name."}
    if not text:
        return {"success": False, "error": "What should the message say?"}
    matches, lookup_failed = find_people(name)
    if len(matches) > 1:
        names = ", ".join(p["name"] for p in matches[:4])
        return {"success": False, "error": f"I found several people: {names}. Please say the full name."}
    try:
        if matches:
            person = matches[0]
            phones = sorted(person["phones"], key=lambda p: not re.search(r"mobile|iphone|whatsapp", p["label"], re.I))
            number = international_number(phones[0]["value"])
            if number and _open(f"whatsapp://send?phone={number}&text={quote(text)}"):
                shown = person["name"].title() if person["name"].islower() else person["name"]
                return {"success": True, "sent": False, "contact": shown,
                        "message": f"I have written “{text}” to {shown} in WhatsApp. "
                                   "Check it and press Return to send."}
        # No usable number: hand over with the text on the clipboard.
        if not (_copy(text) and _open("whatsapp://")):
            return {"success": False, "error": "I could not open WhatsApp."}
    except (OSError, subprocess.SubprocessError):
        return {"success": False, "error": "I could not open WhatsApp."}
    reason = ("I am not allowed to read your contacts yet" if lookup_failed
              else f"I found no usable number for {name}")
    return {"success": True, "sent": False,
            "message": f"{reason}. WhatsApp is open and your message is copied: "
                       "choose the chat, paste it and send."}
