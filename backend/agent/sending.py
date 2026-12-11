"""A WhatsApp message waiting for the user's yes.

JARVIS types the message into the contact's chat, reads it back, and holds it
here. The held message:
- is used once, then gone;
- lapses after 90 seconds;
- is dropped by any other request;
- can be cancelled ("cancel", "no"), which also empties the box.

The send itself (tools/hands.send_whatsapp_draft) checks again that WhatsApp
shows the same chat and that the box holds exactly the approved text.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

LIFETIME = 90.0           # long enough to cover hearing the read-back

_held: Dict[str, Dict[str, Any]] = {}

_NAME = re.compile(r"^\W*(?:(?:hey|ok|okay)[\s,]+)?j\.?a\.?r\.?v\.?i\.?s\b[\s,.!:]*", re.I)
# The same short list as PLAIN_SEND in frontend/vad.js. "OK" or "sure" is not permission to send.
# By voice the frontend passes only the short plain forms; the rest need his name or typing.
# "Conform" is how "confirm" is often heard.
_CONFIRM = r"con(?:fi|fo)rm(?:ed|s)?(?:(?:,? and)? send(?: it| that| the message)?| it| that| the message)?"
_YES = re.compile(rf"(?:(?:yes|yeah|yep)[,.]? )?(?:{_CONFIRM}|send (?:it|that|the message)(?: now)?|go ahead(?: and send(?: it)?)?)"
                  r"(?:,? please)?[\s.!]*|yes[\s.!]*", re.I)
_NO = re.compile(r"(?:no|nope|cancel(?: it| that| the message)?|don'?t(?: send(?: it)?)?|do not send(?: it)?|stop|"
                 r"never ?mind)(?:[\s,]+(?:please|thanks))?[\s.!]*", re.I)


def _plain(text: str) -> str:
    return _NAME.sub("", " ".join((text or "").split())).strip()


def is_yes(text: str) -> bool:
    return bool(_YES.fullmatch(_plain(text)))


def is_no(text: str) -> bool:
    return bool(_NO.fullmatch(_plain(text)))


def clean_text(text: str, limit: int = 400) -> str:
    """One line of printable text: a typed line break would send the message early."""
    printable = "".join(c if c.isprintable() else " " for c in (text or ""))
    words = " ".join(printable.split()).strip().strip('"“”').strip()
    return words[:limit].rstrip()


def introduction(contact: str, owner: str = "") -> str:
    """The fixed introduction. No model is involved, so it says the same thing every time."""
    first = (contact.split() or ["there"])[0]
    whose = f"{owner}'s" if owner else "my user's"
    return (f"Hello {first}, this is JARVIS, {whose} personal assistant. I run on their Mac and help with "
            f"messages, reminders and everyday tasks. They asked me to introduce myself, and this message "
            f"was sent with their approval.")


def hold(conv: str, contact: str, number: str, text: str) -> None:
    _held[conv] = {"contact": contact, "number": number, "text": text,
                   "expires": time.monotonic() + LIFETIME}


def take(conv: str) -> Optional[Dict[str, Any]]:
    """The held message, removed so it cannot be used twice. "expired" marks a lapsed one."""
    held = _held.pop(conv, None)
    if held is None:
        return None
    return {**held, "expired": time.monotonic() >= held["expires"]}


def waiting(conv: str) -> bool:
    held = _held.get(conv)
    return bool(held) and time.monotonic() < held["expires"]
