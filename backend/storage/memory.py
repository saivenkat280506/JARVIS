"""Long-term memory: short facts about the user, kept in a local JSON file.

The file stays a plain list of {"fact", "saved"} entries. On top of it:
- a fact that updates an earlier one ("I live in Pune" after "I live in Delhi")
  replaces it instead of piling up beside it;
- people are facts too: "Asha is my project partner" lets "message my project
  partner" find Asha;
- each prompt is given only the facts that bear on it, plus who the user is;
- passwords, one-time codes, card and ID numbers are never stored.
"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import settings

MAX_FACTS = 300
MAX_FACT_CHARS = 200

# Who the user is: kept in every prompt, and never pruned first.
_CORE = re.compile(
    r"^(?:my name is|call me|i(?:'m| am) called|i live in|i(?:'m| am) (?:from|based in)|i moved to|"
    r"my home(?: city| town)? is|my city is|i work (?:at|as|for|in)|i study|i(?:'m| am) a student)\b", re.I)
_SECRET = re.compile(
    r"\b(?:pass(?:word|code|phrase)s?|pwd|otps?|one[- ]time (?:code|password)|verification code|cvv|cvc|tokens?|"
    r"security code|(?:credit|debit|bank) card|card (?:number|no)|account (?:number|no)|iban|routing number|"
    r"aadhaa?r|pan (?:card|number)|passport (?:number|no)|ssn|social security|licen[cs]e (?:number|no)|api[ _-]?keys?|"
    r"secret key|private key|seed phrase|recovery (?:phrase|code)|(?:door|gate|atm)(?: \w+)? code|"
    r"wi[- ]?fi(?: \w+)? (?:key|password))\b|\b(?:ghp_|sk-)\w|"
    # A PIN the thing, not "I pin my notes".
    r"\b(?:my|the|a|an|his|her|their|our|atm|upi|sim|card|bank|phone|door|gate|debit|credit) pins?\b|"
    r"\bpins? ?(?:code|number|is|are|was|:|=|\d)|\bpin\b.*\d{3}", re.I)
_LONG_NUMBER = re.compile(r"\d(?:[ -]?\d){8,}")
# "Number" alone means a telephone; these make it an identity number.
_ID_NUMBER = re.compile(r"\b(?:id|identity|policy|customer|member(?:ship)?|employee|voter|ration|uan|pf|tax|serial|"
                        r"registration|insurance) (?:card )?number\b", re.I)
_NAME = r"[^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*)?"
_PERSON_FIRST = re.compile(rf"^(?P<name>{_NAME}) is my (?P<rel>[a-z][a-z' -]{{1,40}}?)[.!]?$", re.I)
_PERSON_LAST = re.compile(rf"^my (?P<rel>[a-z][a-z' -]{{1,40}}?) is (?:called |named )?(?P<name>{_NAME})[.!]?$", re.I)
_MY_THING = re.compile(r"^my (?P<what>[a-z][a-z' -]{1,40}?) (?:is|are|was)\b", re.I)
# Things a person has only one of, so a newer statement replaces the older one.
_SINGLE = re.compile(
    r"(?:^favou?rite [a-z ]+|(?:^| )(?:birthday|birth date|date of birth|anniversary|exams?|exam date|deadline|age|"
    r"height|weight|name|nickname|address|email(?: id| address)?|(?:phone |mobile |roll )?number|home ?(?:town|city)|"
    r"city|college|school|university|job|workplace|company|office|major|branch|semester|blood (?:group|type)))$")
# The last word of a relation that makes the named one a person.
_PEOPLE = set("friend partner lead leader mate roommate flatmate classmate teammate colleague coworker boss manager "
              "mentor guide teacher professor tutor sir madam advisor adviser supervisor brother sister mother father "
              "mom mum dad parent son daughter child wife husband spouse girlfriend boyfriend fiance fiancee uncle "
              "aunt cousin nephew niece grandmother grandfather grandma grandpa neighbour neighbor doctor dentist "
              "landlord landlady assistant client senior junior student intern buddy bestie crush guardian captain "
              "coach trainer lawyer accountant driver maid cook principal hod director dean warden didi bhaiya anna akka".split())
_NOT_A_NAME = set("this that it he she there what who today tomorrow tonight yesterday monday tuesday wednesday "
                  "thursday friday saturday sunday".split())
_STOP = set("the a an and or of to in on at for with is are was were be my me i you your it this that "
            "what who whom whose when where which how do does did have has had about from by as so just "
            "tell know remember please can could would will".split())


def is_secret(fact: str) -> bool:
    """Passwords, codes, card and ID numbers are never written down."""
    if _SECRET.search(fact):
        return True
    for found in _LONG_NUMBER.finditer(fact):
        # A phone number is kept only when called one; longer runs are cards.
        if _ID_NUMBER.search(fact) or not (re.search(r"\b(?:phone|number|mobile)\b", fact, re.I) and len(re.sub(r"\D", "", found.group(0))) <= 13):
            return True
    return False


def is_core(fact: str) -> bool:
    return bool(_CORE.match(fact.strip()))


def person(fact: str) -> Optional[tuple]:
    """("Asha", "project partner") for "Asha is my project partner" or "My project partner is Asha"."""
    text = fact.strip()
    found = _PERSON_FIRST.match(text)
    if not found:
        found = _PERSON_LAST.match(text)
        if found and not found.group("name")[0].isupper():
            found = None
    if not found or found.group("name").split()[0].lower() in _NOT_A_NAME:
        return None
    relation = " ".join(found.group("rel").lower().split())
    # "My friend in Delhi" is still a friend; "my favourite food" is nobody.
    head = re.split(r" (?:in|at|from|of) ", relation)[0].split()[-1]
    return (found.group("name"), relation) if head in _PEOPLE else None


def slot(fact: str) -> Optional[str]:
    """What the fact is about, when a newer fact on the same thing should replace it."""
    text = fact.strip().lower()
    if re.match(r"(?:i live in|i(?:'m| am) based in|i moved to|my home(?: city| town)? is|my city is)\b", text):
        return "home"
    if re.match(r"(?:my name is|call me|i(?:'m| am) called)\b", text):
        return "name"
    if re.match(r"i work (?:at|for|as|in)\b", text):
        return "work"
    if found := person(fact):
        # Keyed by the person, so a second friend joins the first instead of replacing them.
        return f"person {found[0].lower()}"
    if (found := _MY_THING.match(text)) and _SINGLE.search(found.group("what").strip()):
        return f"my {found.group('what').strip()}"
    return None


def _words(text: str) -> set:
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2 and w not in _STOP}


def relevant(facts: List[str], query: str = "", limit: int = 12, recent: int = 20) -> List[str]:
    """The facts worth putting in a prompt: who the user is, then what the request touches.

    Without a request, the most recent facts stand in for relevance.
    """
    core = [f for f in facts if is_core(f)]
    rest = [f for f in facts if not is_core(f)]
    wanted = _words(query)
    if wanted:
        scored = sorted(((len(wanted & _words(f)), i) for i, f in enumerate(rest)), reverse=True)
        chosen = {rest[i] for score, i in scored[:limit] if score > 0}
    else:
        chosen = set(rest[-recent:])
    return [f for f in facts if f in chosen or f in core]


def person_for(relation: str, facts: List[str]) -> Optional[str]:
    """The name of "my project partner", from what the user has said."""
    wanted = " ".join(relation.lower().split())
    for fact in reversed(facts):
        if (found := person(fact)) and found[1] == wanted:
            return found[0]
    return None


def relation_of(name: str, facts: List[str]) -> Optional[str]:
    wanted = name.strip().lower()
    for fact in reversed(facts):
        if (found := person(fact)) and (found[0].lower() == wanted or found[0].lower().split()[0] == wanted):
            return found[1]
    return None


def user_name(facts: List[str]) -> str:
    for fact in reversed(facts):
        found = re.match(rf"(?:my name is|call me|i(?:'m| am) called) ({_NAME})", fact.strip(), re.I)
        if found:
            return found.group(1)
    return ""


def spoken(fact: str) -> str:
    """The fact as said back to the user: "my" becomes "your"."""
    swaps = {"i": "you", "i'm": "you're", "am": "are", "my": "your", "me": "you", "mine": "yours", "myself": "yourself"}
    words = fact.strip().rstrip(".").split(" ")
    out = [swaps.get(w.lower(), w) for w in words]
    text = " ".join(out)
    return text[:1].upper() + text[1:] + "."


class MemoryStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or settings.data_dir / "memory.json"
        self._lock = threading.Lock()

    def all(self) -> List[Dict[str, str]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            # Keep the unreadable file for the user instead of overwriting it later.
            if self.path.is_file():
                os.replace(self.path, self.path.with_suffix(".corrupt.json"))
            return []
        return [f for f in data if isinstance(f, dict) and f.get("fact")]

    def _save(self, facts: List[Dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def update(self, fact: str) -> Dict[str, object]:
        """Store a fact, replacing an older one on the same subject.

        Returns {"added": bool, "replaced": [older facts]}.
        """
        clean = " ".join(fact.split())[:MAX_FACT_CHARS]
        if not clean:
            raise ValueError("There is nothing to remember.")
        if is_secret(clean):
            raise ValueError("I do not keep passwords, codes, or card and ID numbers.")
        with self._lock:
            facts = self.all()
            if any(f["fact"].lower() == clean.lower() for f in facts):
                return {"added": False, "replaced": []}
            subject = slot(clean)
            replaced = [f["fact"] for f in facts if subject and slot(f["fact"]) == subject]
            facts = [f for f in facts if f["fact"] not in replaced]
            facts.append({"fact": clean, "saved": date.today().isoformat()})
            while len(facts) > MAX_FACTS:
                # The oldest passing fact goes first; who the user is stays.
                oldest = next((i for i, f in enumerate(facts) if not is_core(f["fact"])), 0)
                facts.pop(oldest)
            self._save(facts)
        return {"added": True, "replaced": replaced}

    def add(self, fact: str) -> bool:
        """Store a fact. Returns False if it was already remembered."""
        return bool(self.update(fact)["added"])

    def forget(self, keyword: str) -> List[str]:
        """Delete the one fact containing the keyword. If several do, nothing is deleted.

        Returns every match: more than one means they were all kept.
        """
        needle = keyword.strip().lower()
        if len(needle) < 3:
            raise ValueError("Give at least three characters to identify what to forget.")
        with self._lock:
            facts = self.all()
            matches = [f["fact"] for f in facts if needle in f["fact"].lower()]
            if len(matches) == 1:
                self._save([f for f in facts if f["fact"] not in matches])
        return matches

    def forget_about(self, phrase: str) -> List[str]:
        """Forget the fact a spoken phrase points at ("my home city", "Asha").

        Every meaningful word must appear in it. Returns every match, and deletes
        only when there is exactly one.
        """
        wanted = _words(phrase)
        if not wanted:
            return []
        with self._lock:
            facts = self.all()
            subject = slot(f"{phrase} is x")
            matches = [f["fact"] for f in facts if wanted <= _words(f["fact"])
                       or (subject and slot(f["fact"]) == subject)]
            if len(matches) == 1:
                self._save([f for f in facts if f["fact"] not in matches])
        return matches


def matching(facts: List[str], phrase: str) -> List[str]:
    """Facts a phrase points at, without changing anything."""
    wanted = _words(phrase)
    return [f for f in facts if wanted and wanted <= _words(f)]


default_memory_store = MemoryStore()
