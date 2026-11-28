"""Understanding a request before any heavy model work.

Small local models are slow and unreliable at deciding what to do, so as much
as possible is decided here: repair mis-heard app names, answer simple commands
instantly, and pick a route. Only ambiguous or multi-part requests are sent to
the model to be broken into steps.
"""
from __future__ import annotations

import difflib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus


@dataclass
class Task:
    kind: str  # act | search | news | weather | chat
    text: str


Call = Dict[str, Any]  # {"tool": name, "args": {...}}

_APP_FOLDERS = ("/Applications", "/Applications/Utilities", "/System/Applications",
                "/System/Applications/Utilities", str(Path.home() / "Applications"),
                str(Path.home() / "Desktop"))
_ALIASES = {
    "chrome": "Google Chrome", "vs code": "Visual Studio Code", "vscode": "Visual Studio Code",
    "code": "Visual Studio Code", "settings": "System Settings", "system preferences": "System Settings",
    "whats app": "WhatsApp", "the calculator": "Calculator", "calc": "Calculator",
}
_app_cache: tuple = (0.0, [])


def installed_apps() -> List[str]:
    global _app_cache
    if time.monotonic() - _app_cache[0] > 60:
        names = {"Finder", "Safari"}
        for folder in _APP_FOLDERS:
            names.update(p.stem for p in Path(folder).glob("*.app"))
        _app_cache = (time.monotonic(), sorted(names))
    return _app_cache[1]


def app_path(name: str) -> Optional[str]:
    """Full path of an installed app, so ones outside /Applications open too."""
    for folder in _APP_FOLDERS:
        candidate = Path(folder) / f"{name}.app"
        if candidate.is_dir():
            return str(candidate)
    return None


def _sounds_like(name: str) -> str:
    """Consonant outline of a name: "StoryCanvas" and "sturikan was" both give strknfs."""
    text = re.sub(r"[^a-z]", "", name.lower())
    for old, new in (("ph", "f"), ("ck", "k"), ("c", "k"), ("q", "k"), ("w", "f"), ("v", "f"), ("z", "s")):
        text = text.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"(?<!^)[aeiouyh]", "", text))


def match_app(spoken: str, apps: Optional[List[str]] = None) -> Optional[str]:
    """The installed app a spoken name most plausibly means, if any."""
    apps = installed_apps() if apps is None else apps
    wanted = spoken.strip().lower().rstrip(".!?")
    wanted = re.sub(r"\s+(?:which is |that is |that's )?(?:on|in) (?:my |the )?(?:desktop|mac|computer|applications(?: folder)?)$",
                    "", wanted)
    wanted = re.sub(r"^(the|my) | (app|application|please)$", "", wanted)
    by_lower = {a.lower(): a for a in apps}
    if wanted in _ALIASES and _ALIASES[wanted] in apps:
        return _ALIASES[wanted]
    if wanted in by_lower:
        return by_lower[wanted]
    squashed = {a.lower().replace(" ", "").replace(".", ""): a for a in apps}
    key = wanted.replace(" ", "")
    if key in squashed:
        return squashed[key]
    close = difflib.get_close_matches(key, list(squashed), n=1, cutoff=0.84)
    if close:
        return squashed[close[0]]
    # Last resort for badly heard names: same consonant outline, and only one app has it.
    outline = _sounds_like(key)
    alike = [a for a in apps if _sounds_like(a) == outline] if len(outline) >= 5 else []
    return alike[0] if len(alike) == 1 else None


_LEADING_FILLER = re.compile(
    r"^(?:(?:um+|uh+|er+|hmm+|so|okay|ok|hey|well|actually|either|please|kindly)[\s,]+)+", re.I)
_POLITE = re.compile(
    r"^(?:(?:can|could|would|will) you (?:please |just )?|i (?:want|need) you to |"
    r"i(?: would|'d) like you to |go ahead and |just )+", re.I)


def clean_request(text: str) -> str:
    """Drop hesitations and politeness so commands match reliably."""
    cleaned = _LEADING_FILLER.sub("", " ".join(text.split()))
    cleaned = _POLITE.sub("", cleaned)
    cleaned = re.sub(r"[\s,]+(?:please|for me|right now)(?=[.!?]*$)", "", cleaned, flags=re.I)
    return cleaned.strip() or text.strip()


# --- Instant commands ------------------------------------------------------

_NUMBER_WORDS = {w: i * 10 for i, w in enumerate(
    "zero ten twenty thirty forty fifty sixty seventy eighty ninety hundred".split())}
_NUMBER_WORDS.update({w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())})


def _number(value: str) -> Optional[int]:
    value = value.strip()
    if value.isdigit():
        return int(value)
    return _NUMBER_WORDS.get(value)


def _call(tool: str, **args: Any) -> Call:
    return {"tool": tool, "args": args}


def _arithmetic(text: str) -> Optional[Call]:
    match = re.fullmatch(r"(?:what(?:'s| is)|calculate|how much is) (.+)", text)
    if not match:
        return None
    expr = match.group(1)
    for words, symbol in (("multiplied by", "*"), ("times", "*"), ("divided by", "/"), ("over", "/"),
                          ("plus", "+"), ("minus", "-"), (r"to the power of", "**"), ("x", "*")):
        expr = re.sub(rf"(?<=[\d\s)])\b{words}\b(?=[\s\d(])", symbol, expr)
    expr = re.sub(r"(\d)\s*x\s*(\d)", r"\1*\2", expr).replace(",", "")
    if re.fullmatch(r"[\d\s.()+\-*/]+", expr) and re.search(r"\d\s*[+\-*/]+\s*[\d(]", expr):
        return _call("calculate", expression=expr.strip())
    return None


def _single_intent(text: str, apps: List[str], protocols: List[str]) -> Optional[Call]:
    t = text.strip().rstrip(".!?").strip().lower()
    if not t:
        return None
    if re.fullmatch(r"(?:what(?:'s| is) the time|what time is it(?: now)?|tell me the time|"
                    r"what(?:'s| is) (?:the |today'?s )?date(?: today)?|what day is (?:it|today))", t):
        return _call("get_local_time")
    if re.fullmatch(r"(?:(?:what(?:'s| is)|how much is|check) (?:my |the )?battery(?: level| percentage)?"
                    r"|how much battery(?: do i have| is left)?|system status)", t):
        return _call("get_system_status")
    m = re.fullmatch(r"(?:set |change |turn )?(?:the )?volume (?:to |at )?([a-z]+|\d{1,3})(?: ?%| percent)?", t)
    if m and (level := _number(m.group(1))) is not None and level <= 100:
        return _call("set_volume", level=level)
    if re.fullmatch(r"(?:turn (?:the )?volume up|volume up|louder|increase (?:the )?volume|turn it up)", t):
        return _call("change_volume", delta=15)
    if re.fullmatch(r"(?:turn (?:the )?volume down|volume down|quieter|lower (?:the )?volume|"
                    r"decrease (?:the )?volume|turn it down)", t):
        return _call("change_volume", delta=-15)
    if re.fullmatch(r"mute(?: the (?:volume|sound|computer|mac))?", t):
        return _call("set_volume", level=0)
    for pattern, call in (
        (r"play (?:some |the |my )?music", _call("play_music")),
        (r"pause(?: the)? (?:music|song)", _call("pause_music")),
        (r"resume(?: the)? (?:music|song)", _call("resume_music")),
        (r"stop(?: the)? (?:music|song)", _call("stop_music")),
        (r"(?:next|skip)(?: the)?(?: song| track)", _call("media_control", action="next")),
        (r"previous (?:song|track)", _call("media_control", action="previous")),
        (r"lock (?:my |the )?(?:screen|computer|mac)", _call("lock_screen")),
        (r"(?:turn on|enable|switch to) dark mode", _call("set_dark_mode", enabled=True)),
        (r"(?:turn off dark mode|disable dark mode|(?:turn on|enable|switch to) light mode)",
         _call("set_dark_mode", enabled=False)),
        (r"(?:what(?:'s| is| are) (?:open|running)|(?:what|which) (?:apps|applications|programs) are "
         r"(?:open|running)(?: right now| now| on my (?:mac|computer))?|"
         r"(?:list|show)(?: me)?(?: the| my)? (?:open|running) (?:apps|applications))",
         _call("list_running_apps")),
    ):
        if re.fullmatch(pattern, t):
            return call
    m = re.fullmatch(r"(?:open|show)(?: me)?(?: my| the)? (downloads|documents|desktop|pictures)(?: folder)?", t)
    if m:
        return _call("open_folder", name=m.group(1))
    m = re.fullmatch(r"(?:run|start|activate|engage)(?: the)? (.+?) protocol", t)
    if m and m.group(1) in protocols:
        return _call("run_protocol", name=m.group(1))
    m = re.fullmatch(r"(?:search (?:on )?youtube for|play (.+?) on youtube|search for (.+?) on youtube)\s*(.*)", t)
    if m:
        query = m.group(1) or m.group(2) or m.group(3)
        if query:
            return _call("open_website", url=f"https://www.youtube.com/results?search_query={quote_plus(query)}")
    m = re.fullmatch(r"(?:google|search google for|search on google for) (.+)", t)
    if m:
        return _call("open_website", url=f"https://www.google.com/search?q={quote_plus(m.group(1))}")
    m = re.fullmatch(r"(?:open|launch|start|go to|visit) ([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|in|ai|dev))", t)
    if m:
        return _call("open_website", url=m.group(1))
    m = (re.fullmatch(r"remind me to (?P<what>.+?) (?P<when>in (?:\d+|an?|one|two|five|ten|twenty|thirty) (?:seconds?|minutes?|hours?|days?))", t)
         or re.fullmatch(r"(?P<when>in (?:\d+|an?|one|two|five|ten|twenty|thirty) (?:seconds?|minutes?|hours?|days?)),? remind me to (?P<what>.+)", t))
    if m:
        amount = m.group("when").split()[1]
        number = 1 if amount in ("a", "an") else _number(amount)
        if number is not None:
            original = re.search(re.escape(m.group("what")), text, re.I)
            what = original.group(0) if original else m.group("what")
            return _call("create_reminder", text=what[0].upper() + what[1:],
                         due_time=f"in {number} {m.group('when').split()[2]}")
    m = re.fullmatch(r"remember (?:that )?((?:i |i'm |my ).{3,180})", t)
    if m:
        return _call("remember", fact=text.strip().rstrip(".!?")[-len(m.group(1)):])
    m = re.fullmatch(r"(open|launch|start|switch to|quit|close|exit) (.+)", t)
    if m:
        app = match_app(m.group(2), apps)
        if app:
            tool = "quit_application" if m.group(1) in ("quit", "close", "exit") else "open_application"
            return _call(tool, name=app)
    return _arithmetic(t)


_STEP_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|\band then\b|\bthen\b|\band also\b|\band\b)\s*", re.I)


def fast_intents(text: str, protocols: List[str], apps: Optional[List[str]] = None) -> Optional[List[Call]]:
    """Tool calls for a request made only of simple commands, otherwise None."""
    apps = installed_apps() if apps is None else apps
    whole = _single_intent(text, apps, protocols)
    parts = [p for p in _STEP_SPLIT.split(text.rstrip(".!? ")) if p]
    if len(parts) > 1:
        calls, verb = [], ""
        for part in parts:
            call = _single_intent(part, apps, protocols)
            if call is None and verb:  # "open Notes and Calculator"
                call = _single_intent(f"{verb} {part}", apps, protocols)
            if call is None:
                return [whole] if whole else None
            found = re.match(r"(open|launch|quit|close)\b", part.strip(), re.I)
            verb = found.group(1) if found else verb
            calls.append(call)
        return calls
    return [whole] if whole else None


# --- Routing ----------------------------------------------------------------

_ACTION = re.compile(
    r"^(?:open|launch|start|quit|close|set|turn|remind|remember|forget|cancel|create|make a note|take a note|"
    r"note|type|write down|play|pause|resume|stop|run|lock|switch|mute|list|show|find (?:my |the )?files?|click)\b"
    r"|\b(?:reminders?|my screen|the screen|on screen|camera|look at|can you see|what am i holding|"
    r"do you remember|about me|my name|my (?:favourite|favorite)|running apps|my files?|briefing|status report|"
    r"(?:on|in) my (?:mac|computer|laptop)|apps? (?:are )?(?:open|running))\b", re.I)
_CHAT = re.compile(
    r"^(?:hi|hello|hey there|good (?:morning|afternoon|evening|night)|thanks?|thank you|how are you|"
    r"who are you|what can you do|tell me (?:a|another) (?:joke|story)|write|compose|draft|explain|why|"
    r"help me|give me (?:ideas|advice|a tip)|how (?:do|can|should) i|translate|summari[sz]e this|"
    r"what do you think|let'?s)\b", re.I)
_WEATHER = re.compile(r"\b(?:weather|forecast|temperature (?:in|outside|today)|will it rain|going to rain)\b", re.I)
_NEWS = re.compile(r"\b(?:news|headlines)\b", re.I)
_FRESH = re.compile(
    r"\b(?:search|look up|google|latest|newest|recent(?:ly)?|today|tonight|yesterday|this (?:week|month|year)|"
    r"current(?:ly)?|right now|price|cost of|score|results?|who won|winner|stock|release date|launched|"
    r"202[4-9]|live)\b", re.I)
_FACT = re.compile(r"^(?:who|what|when|where|which|how (?:much|many|old|tall|far|long)|is|are|was|did|does|will|has|have|tell me about)\b", re.I)
_PERSONAL = re.compile(r"\b(?:i|my|me|mine|you|your|yourself)\b", re.I)
_REFERENCE = re.compile(r"\b(?:he|she|they|it|his|her|their|its|that|those|this one|them|there|him)\b|^(?:and|also|what about|how about)\b", re.I)
_COMPOUND = re.compile(
    r"\b(?:and then|then|and also|after that)\b|\band (?:open|tell|set|search|play|remind|check|find|what|who|"
    r"how|close|quit|run|start|look)\b|\?.+\?", re.I)


def classify(text: str) -> str:
    """One of: weather, news, act, chat, search, or plan (ask the model)."""
    t = text.strip()
    if _COMPOUND.search(t):
        return "plan"
    if _WEATHER.search(t):
        return "weather"
    if _ACTION.search(t):
        return "act"
    if _NEWS.search(t):
        return "news"
    if _CHAT.search(t):
        return "chat"
    if re.match(r"^(?:search|look up|google|find out)\b", t, re.I):
        return "search"
    about_us = _PERSONAL.search(re.sub(r"\b(?:tell|show|give) me\b|\bcan you\b", "", t, flags=re.I))
    if _FRESH.search(t) and not about_us:
        return "search"
    if _FACT.search(t) and not about_us:
        return "search"
    return "plan"


def is_factual(text: str) -> bool:
    """A question about the outside world, as opposed to us or a request to write."""
    t = text.strip()
    return bool(_FACT.search(t) and not _PERSONAL.search(t) and not _CHAT.search(t)
                and not re.match(r"^(?:what|how) (?:is|does|do|are) (?:a|an)\b", t, re.I))


REWRITE_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}


def rewrite_messages(text: str, history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    context = "\n".join(f"{m['role']}: {str(m.get('content', ''))[:200]}" for m in history[-4:])
    return [
        {"role": "system", "content": "Rewrite the latest question so it makes sense on its own, "
                                      "replacing words like he, she, it or there with the names they refer to."},
        {"role": "user", "content": f"Conversation:\n{context}\n\nLatest question: {text}"},
    ]


def needs_context(text: str) -> bool:
    """Whether the request leans on earlier turns ("how old is he?")."""
    return bool(_REFERENCE.search(text))


def weather_request(text: str) -> tuple[Optional[str], bool]:
    """(city, asks_about_tomorrow) from a weather question."""
    tomorrow = bool(re.search(r"\btomorrow\b", text, re.I))
    cleaned = re.sub(r"\b(?:today|tonight|tomorrow|right now|now|currently|please|like)\b", "", text, flags=re.I)
    match = re.search(r"\b(?:in|at|for|of)\s+([A-Za-z][A-Za-z .'-]{1,40}?)\s*[?.!]*\s*$", cleaned)
    if not match or match.group(1).strip().lower() in ("the morning", "the evening", "the afternoon", "my area", "my city"):
        return None, tomorrow
    return match.group(1).strip(), tomorrow


def breakdown(text: str, protocols: List[str], apps: Optional[List[str]] = None) -> Optional[List[Task]]:
    """Split a multi-part request without the model, if every part is clear."""
    apps = installed_apps() if apps is None else apps
    parts = [clean_request(p) for p in _STEP_SPLIT.split(text.rstrip(".!? ")) if p.strip()]
    if len(parts) < 2:
        return None
    tasks = []
    for part in parts:
        if _single_intent(part, apps, protocols):
            tasks.append(Task("instant", part))
        elif classify(part) == "weather" and weather_request(part)[0]:
            tasks.append(Task("weather", part))
        elif classify(part) == "news":
            tasks.append(Task("news", part))
        elif re.match(r"(?:search(?: for)?|look up) \S+", part, re.I):
            tasks.append(Task("search", part))
        else:
            return None
    return tasks


def is_weather_followup(text: str) -> bool:
    return bool(re.fullmatch(
        r"(?:and|what about|how about)(?: the)?(?: weather)?(?: (?:for|on))? "
        r"(?:tomorrow|today|there)(?:'s)?(?: weather| forecast)?[?.! ]*", text.strip(), re.I))


def news_topic(text: str) -> str:
    topic = re.sub(r"\b(?:what(?:'s| is| are)|tell me|give me|show me|read me|search(?: for)?|look up|get|the|"
                   r"latest|recent|today'?s?|top|breaking|news|headlines|about|on|in|any|some|me|a|an)\b",
                   " ", text, flags=re.I)
    return " ".join(topic.replace("?", " ").replace(".", " ").split())


# --- Model-assisted breakdown -------------------------------------------------

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"tasks": {"type": "array", "minItems": 1, "maxItems": 4, "items": {
        "type": "object",
        "properties": {"type": {"type": "string", "enum": ["act", "search", "news", "weather", "chat"]},
                       "request": {"type": "string"}},
        "required": ["type", "request"]}}},
    "required": ["tasks"],
}

_PLAN_PROMPT = """Split the user's latest request into the fewest tasks needed, in order.
Task types:
- act: do something on the Mac (apps, volume, music, reminders, memory, notes, screen, camera)
- search: needs facts from the web, especially anything that changes over time
- news: headlines
- weather: forecast for a place
- chat: conversation, writing, explaining or timeless knowledge
Each "request" must stand on its own: replace words like he, it or there with what they refer to, \
and fix obvious speech recognition mistakes. For search tasks write a short search query. \
Do not add tasks the user did not ask for.
Today is {today}."""


def plan_messages(text: str, history: List[Dict[str, Any]], today: str) -> List[Dict[str, str]]:
    context = "\n".join(f"{m['role']}: {str(m.get('content', ''))[:200]}"
                        for m in history[-4:] if m.get("role") in ("user", "assistant") and m.get("content"))
    user = f"Earlier conversation:\n{context}\n\nLatest request: {text}" if context else f"Latest request: {text}"
    return [{"role": "system", "content": _PLAN_PROMPT.format(today=today)}, {"role": "user", "content": user}]


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def parse_plan(data: Any, original: str) -> List[Task]:
    """Validate the model's plan. Actions must be grounded in what the user said."""
    tasks: List[Task] = []
    items = data.get("tasks") if isinstance(data, dict) else None
    for item in items or []:
        if not isinstance(item, dict):
            continue
        kind, request = item.get("type"), str(item.get("request") or "").strip()[:300]
        if kind not in ("act", "search", "news", "weather", "chat") or not request:
            continue
        tasks.append(Task(kind, request))
    if len(tasks) == 1 and tasks[0].kind in ("act", "chat"):
        return [Task(tasks[0].kind, original)]
    said = _content_words(original)
    grounded = []
    for task in tasks[:4]:
        if task.kind == "act":
            words = _content_words(task.text)
            if not words or len(words & said) / len(words) < 0.5:
                continue
        grounded.append(task)
    return grounded or [Task("chat", original)]
