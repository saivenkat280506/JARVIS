"""Understanding a request before any heavy model work.

Small local models are slow and unreliable at deciding what to do, so as much
as possible is decided here: repair mis-heard app names, answer simple commands
instantly, and pick a route. Only ambiguous or multi-part requests are sent to
the model to be broken into steps.
"""
from __future__ import annotations

import difflib
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

from agent.file_intents import compose_request, file_intent  # noqa: F401 (used by brain)
from agent.screen_intents import operate_request, screen_intent
from agent.search_intents import search_intent
from storage import memory


@dataclass
class Task:
    kind: str  # act | search | news | weather | chat
    text: str


Call = Dict[str, Any]  # {"tool": name, "args": {...}}

_APP_FOLDERS = ("/Applications", "/Applications/Utilities", "/System/Applications",
                "/System/Applications/Utilities", str(Path.home() / "Applications"),
                str(Path.home() / "Desktop"), str(Path.home() / "Applications" / "Chrome Apps.localized"))
_ALIASES = {
    "chrome": "Google Chrome", "vs code": "Visual Studio Code", "vscode": "Visual Studio Code",
    "code": "Visual Studio Code", "settings": "System Settings", "system preferences": "System Settings",
    "whats app": "WhatsApp", "the calculator": "Calculator", "calc": "Calculator",
}
# Sites opened by name when no app of that name is installed.
_WEBSITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
    "github": "https://github.com", "twitter": "https://x.com", "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com", "linkedin": "https://www.linkedin.com", "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.in", "reddit": "https://www.reddit.com", "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai", "gemini": "https://gemini.google.com", "google maps": "https://maps.google.com",
    "maps website": "https://maps.google.com", "google drive": "https://drive.google.com",
    "wikipedia": "https://www.wikipedia.org", "hotstar": "https://www.hotstar.com",
    "notion": "https://www.notion.so", "spotify": "https://open.spotify.com", "figma": "https://www.figma.com",
    "slack": "https://app.slack.com", "discord": "https://discord.com/app", "telegram": "https://web.telegram.org",
    "zoom": "https://app.zoom.us", "canva": "https://www.canva.com",
}
_NOT_APP_WORDS = set("a an some file files folder folders email account door link website site page tab window "
                     "document first second third fourth fifth last one it that this them new up on in and or "
                     "bank pod".split())


def website_for(name: str) -> Optional[str]:
    return _WEBSITES.get(name.strip().lower())


def _plausible_app(spoken: str) -> Optional[str]:
    """A name that sounds like an app, even though none by that name is installed."""
    name = re.sub(r"^(?:the|my) |(?: (?:app|application|please))+$", "", spoken.strip())
    words = name.split()
    if 1 <= len(words) <= 3 and not set(words) & _NOT_APP_WORDS and re.fullmatch(r"[a-z0-9 .+&-]{2,40}", name):
        return name.title()
    return None
_app_cache: tuple = (0.0, [])
_app_paths: Dict[str, str] = {}
# Folders macOS asks permission for. Reading one stalls until the question is answered.
_GUARDED_FOLDERS = (str(Path.home() / "Desktop"),)


def _apps_in(folder: str) -> List[Path]:
    root = Path(folder)
    if folder not in _GUARDED_FOLDERS:
        # Some apps sit one folder down, such as a vendor's own folder.
        return [*root.glob("*.app"), *root.glob("[!.]*/*.app")]
    found: List[Path] = []
    # Looked at aside, so an unanswered permission question cannot freeze the assistant.
    reader = threading.Thread(target=lambda: found.extend(root.glob("*.app")), daemon=True)
    reader.start()
    reader.join(0.5)
    return [] if reader.is_alive() else found


def installed_apps(fresh: bool = False) -> List[str]:
    global _app_cache
    if fresh or time.monotonic() - _app_cache[0] > 60:
        paths: Dict[str, str] = {}
        for folder in _APP_FOLDERS:
            for found in _apps_in(folder):
                if not any(part.endswith(".app") for part in found.parts[:-1]):
                    paths.setdefault(found.stem, str(found))
        _app_paths.clear()
        _app_paths.update(paths)
        _app_cache = (time.monotonic(), sorted(set(paths) | {"Finder", "Safari"}))
    return _app_cache[1]


def app_path(name: str) -> Optional[str]:
    """Full path of an installed app, so ones outside /Applications open too."""
    for folder in _APP_FOLDERS:
        candidate = Path(folder) / f"{name}.app"
        if candidate.is_dir():
            return str(candidate)
    installed_apps()
    found = _app_paths.get(name)
    return found if found and Path(found).is_dir() else None


def _sounds_like(name: str) -> str:
    """Consonant outline of a name: "StoryCanvas" and "sturikan was" both give strknfs."""
    text = re.sub(r"[^a-z]", "", name.lower())
    for old, new in (("ph", "f"), ("ck", "k"), ("c", "k"), ("q", "k"), ("w", "f"), ("v", "f"), ("z", "s")):
        text = text.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"(?<!^)[aeiouyh]", "", text))


def closest_name(spoken: str, names: List[str]) -> Optional[str]:
    """The name on screen that was most plausibly said, however it was spelt.

    Recognition writes unfamiliar names by ear ("Sunita" as "Soon Eater"), so the
    consonant outlines are compared too. None when two are about equally likely.
    """
    said = re.sub(r"[^a-z0-9]", "", spoken.lower())
    if not said:
        return None

    def score(name: str) -> float:
        plain = re.sub(r"[^a-z0-9]", "", name.lower())
        if said == plain:
            return 2.0
        if len(said) >= 4 and (said in plain or (len(plain) >= 4 and plain in said)):
            return 1.5
        spelt = difflib.SequenceMatcher(None, said, plain).ratio()
        heard, written = _sounds_like(said), _sounds_like(plain)
        by_ear = difflib.SequenceMatcher(None, heard, written).ratio() if len(heard) >= 3 else 0.0
        return max(spelt, by_ear)

    ranked = sorted(((score(name), name) for name in names), key=lambda pair: -pair[0])
    if not ranked or ranked[0][0] < 0.7:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.1:
        return None
    return ranked[0][1]


def match_app(spoken: str, apps: Optional[List[str]] = None) -> Optional[str]:
    """The installed app a spoken name most plausibly means, if any."""
    apps = installed_apps() if apps is None else apps
    wanted = spoken.strip().lower().rstrip(".!?")
    wanted = re.sub(r"\s+(?:which is |that is |that's )?(?:on|in) (?:my |the )?(?:desktop|mac|computer|applications(?: folder)?)$",
                    "", wanted)
    wanted = re.sub(r"^(?:the|my) |(?: (?:app|application|browser|please))+$", "", wanted)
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
    r"^(?:(?:can|could|would|will) you (?:please |just )?|(?:i (?:want|need)|i(?: would|'d) like) you to |"
    r"go ahead and |just |"
    r"you (?:can|could|may|should) (?:just |now |please )?(?=(?:send|share|give|introduce|message|text|open|"
    r"close|search|find|play|create|type|click)\b))+", re.I)
# Sentences that only set the stage: "Okay, leave that. ..." or "Nice. ..."
_PREFACE = re.compile(
    r"^(?:(?:okay|ok|alright|all right|fine|good|great|nice|cool|anyway|anyways|now|so|well|no|actually|wait|"
    r"sure|yeah|yes|also|thanks|thank you|leave (?:that|it)(?: aside)?|(?:forget|skip|drop) (?:that|it|about (?:that|it))|"
    r"never ?mind(?: (?:that|it))?|that(?:'s| is) (?:fine|enough|okay|ok|good)|no problem|sorry|great now|"
    r"(?:one more|another) (?:thing|question)|next(?: question)?)\s*[,.!;:]+\s*)+(?=\S)", re.I)
_BRIDGE = re.compile(
    r"^(?:(?:and|so|now|then|just|first|also|next)[\s,]+)+(?=(?:tell|can|could|open|close|quit|launch|search|show|"
    r"give|play|find|create|click|double|right|type|scroll|press)\b)|^(?:and |so )?(?:now|so)\s+(?=(?:what|who|how|when|where)\b)",
    re.I)
_NAME = r"j\.?a\.?r\.?v\.?i\.?s"
# Addressing him by name changes nothing about the request.
_VOCATIVE_START = re.compile(
    rf"^(?:(?:hey|hi|okay|ok|hello)[\s,]+)?{_NAME}\b(?:\s*[,.!:]+\s*|\s+(?=(?:can|could|would|will|please|what|who|how|"
    r"when|where|open|close|tell|set|play|search|find|create|make|show|check|remind|turn|stop|is|are|do|"
    r"confirm|cancel|proceed|approve)\b))(?=\S)", re.I)
_DICTATION = re.compile(r"\b(?:type|write|saying|says|message|send|called|named|search)\b", re.I)
_VOCATIVE_END = re.compile(
    rf"(?:\s*,\s*{_NAME}|(?<!\bis)(?<!\babout)(?<!\bfor)(?<!\bnamed)(?<!\bcalled)(?<!\bof)(?<!\bthe)(?<!\bopen)"
    rf"(?<!\bquit)(?<!\bclose)(?<=\w)\s+{_NAME})(?=[?.!]*$)", re.I)
# "I want like how..." and "I need to know about..." are simply questions.
_HESITATION = re.compile(r"\b(want|need|mean|tell me|know) like (?=how|what|to|about|a|the)", re.I)
_WANTING = re.compile(
    r"^(?:i (?:want|need)(?: to (?:know|hear|learn))?|i(?: would|'d) like(?: to (?:know|hear|learn))?|"
    r"i (?:was wondering|wonder))(?: more)?\s+"
    r"(?=(?:how|what|who|why|when|where|about|details|information|info)\b)", re.I)


def clean_request(text: str) -> str:
    """Drop stage-setting, hesitations, his name and politeness, keeping the request."""
    cleaned = " ".join(text.split())
    for _ in range(3):
        before = cleaned
        cleaned = _LEADING_FILLER.sub("", cleaned)
        cleaned = _PREFACE.sub("", cleaned)
        cleaned = _BRIDGE.sub("", cleaned)
        cleaned = _VOCATIVE_START.sub("", cleaned)
        address = _VOCATIVE_END.search(cleaned)
        if address and (address.group(0).lstrip().startswith(",") or not _DICTATION.search(cleaned)):
            cleaned = cleaned[:address.start()] + cleaned[address.end():]
        cleaned = _POLITE.sub("", cleaned)
        cleaned = _HESITATION.sub(r"\1 ", cleaned)
        if wanting := _WANTING.match(cleaned):
            rest = cleaned[wanting.end():]
            topic = re.match(r"(?:about|details|information|info)\b(?: (?:about|on|of|regarding))?\s*", rest, re.I)
            cleaned = f"tell me about {rest[topic.end():]}" if topic else f"tell me {rest}"
        if cleaned == before:
            break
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
    if screen := screen_intent(text, lambda name: match_app(name, apps)):
        return screen
    if re.fullmatch(r"(?:(?:what(?:'s| is)|tell me) (?:the )?(?:current )?time(?: now| please)?|"
                    r"what time is it(?: now)?|(?:what(?:'s| is)|tell me) (?:the |today'?s )?date(?: today)?|"
                    r"what day is (?:it|today)|what(?:'s| is) today'?s day)", t):
        return _call("get_local_time")
    if re.fullmatch(r"(?:speak|say|read|repeat|tell) (?:it|that|this)(?: (?:out|aloud|out loud|again|once more))*"
                    r"(?: for me| to me| please)*|repeat(?: yourself| that| what you said)?(?: please| again)?|"
                    r"(?:say|come) again|pardon(?: me)?|what did you (?:just )?say|speak(?: it)? out(?: loud)?(?: for me)?", t):
        return _call("repeat_last")
    if re.fullmatch(r"(?:please )?tell me about yourself(?: please)?", t):
        return _call("introduce_self")
    if re.fullmatch(r"(?:tell(?: me)?(?: a| an| another| one more| some)? jokes?|(?:a|another|one more) joke|"
                    r"(?:tell me )?something funny|make me laugh|joke)(?: please)?", t):
        return _call("tell_joke")
    if re.fullmatch(r"(?:what|which) (?:apps|applications|programs) (?:do i have|are installed|have i got)"
                    r"(?: installed)?(?: on (?:my|this) (?:mac|computer|laptop))?|"
                    r"(?:list|show)(?: me)?(?: all)?(?: my| the)? installed (?:apps|applications)", t):
        return _call("list_installed_apps")
    if re.fullmatch(r"(?:(?:what(?:'s| is)|how much is|check) (?:my |the )?battery(?: level| percentage)?"
                    r"|how much battery(?: do i have| is left)?|system status)", t):
        return _call("get_system_status")
    m = re.fullmatch(r"(?:set |change |turn )?(?:the )?volume (?:to |at )?([a-z]+|\d{1,3})(?: ?%| percent)?", t)
    if m and (level := _number(m.group(1))) is not None and level <= 100:
        return _call("set_volume", level=level)
    if re.fullmatch(r"(?:turn (?:the )?volume up|volume up|(?:make it |a bit |little )?louder|increase (?:the )?volume|"
                    r"turn it up(?: a (?:bit|little))?)", t):
        return _call("change_volume", delta=15)
    if re.fullmatch(r"(?:turn (?:the )?volume down|volume down|(?:make it |a bit |little )?(?:quieter|softer)|"
                    r"lower (?:the )?volume|decrease (?:the )?volume|turn it down(?: a (?:bit|little))?)", t):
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
    m = re.fullmatch(r"(?:remember|note|keep in mind|don'?t forget)(?: this)?(?: that|\s*:)? "
                     r"((?:i |i'm |my |[a-z][\w'-]*(?: [a-z][\w'-]*)? is my |"
                     r"[a-z][\w]*(?: [a-z][\w]*)?'s ).{3,180})", t)
    if m:
        return _call("remember", fact=text.strip().rstrip(".!?")[-len(m.group(1)):])
    # Plain statements about who you are, or who someone is to you, are worth keeping unasked.
    stated = text.strip().rstrip(".!")
    hedged = re.search(r"\b(?:not|never|but|if|maybe|right|was|fear|hope)\b", stated, re.I)
    if not stated.endswith("?") and not hedged and (re.fullmatch(r"(?:my name is|i live in|i moved to|i work (?:at|for)) (?!not\b)[^,?]{2,60}",
                                                  stated, re.I)
                                     or (len(stated.split()) <= 8 and memory.person(stated))):
        return _call("remember", fact=stated)
    m = re.fullmatch(r"(open(?: up)?|launch|start(?: up)?|switch (?:over )?to|fire up|bring up|pull up|go to|"
                     r"take me to|quit|close|exit|shut down|shut) (.+)", t)
    if m:
        closing = m.group(1) in ("quit", "close", "exit", "shut down", "shut")
        site = re.sub(r"^(?:the|my) | (?:website|site|page|please)$", "", m.group(2))
        app = match_app(m.group(2), apps)
        # An installed app wins over a website, unless the name only roughly matches one.
        if app and (site not in _WEBSITES or app.lower() == site):
            return _call("quit_application" if closing else "open_application", name=app)
        if not closing and site in _WEBSITES:
            # Apps people also install are reported missing, with the site offered.
            if site in ("notion", "spotify", "slack", "discord", "telegram", "zoom", "figma"):
                return _call("open_application", name=site.title())
            return _call("open_website", url=_WEBSITES[site])
        # Answered truthfully here: a model asked about a missing app invents things.
        if m.group(1) in ("open", "open up", "launch", "quit", "close") and (name := _plausible_app(m.group(2))):
            return _call("quit_application" if closing else "open_application", name=name)
    return _arithmetic(t)


_STEP_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|\band then\b|\bthen\b|\band also\b|\band\b)\s*", re.I)


# --- Messages ---------------------------------------------------------------

_SAYING = r"(?:saying|that says|which says|to say|:)"
_NOT_NAMES = {"me", "us", "it", "this", "that", "these", "a", "an", "the", "my", "him", "her", "them",
              "message", "msg", "text", "email", "mail", "file", "photo", "some", "to", "on", "in",
              # Verbs that start another command: "open WhatsApp and show my chats".
              "open", "close", "quit", "play", "pause", "stop", "set", "show", "check", "read", "search",
              "find", "call", "remind", "run", "turn", "look", "tell", "web", "and", "then"}
# How speech recognition tends to write a spoken greeting.
_HOMOPHONES = {"high": "Hi", "hye": "Hi", "hai": "Hi"}


def message_intent(text: str) -> Optional[Call]:
    """A request to write to someone on WhatsApp, as a draft for the user to send."""
    t = " ".join(text.split()).rstrip(" ?")
    if re.search(r"\b(?:e-?mail|mail)\b", t, re.I):
        return None
    # "Open WhatsApp, search Asha and send hello" and "open Asha's chat and type hi" mean "send hello to Asha".
    t = re.sub(r"\b(?:search(?: for)?|find) (?P<who>[\w'-]+(?: [\w'-]+)??),? (?:and |then )+(?:send|type) (?P<what>.+)$",
               r"send \g<what> to \g<who>", t, flags=re.I) if re.search(r"\bwhats ?app\b", t, re.I) else t
    t = re.sub(r"\bopen (?P<who>[\w-]+(?: [\w-]+)??)(?:'s)? chat(?P<app> (?:on|in) whats ?app)?,? (?:and |then )+"
               r"(?:send|type) (?P<what>.+)$", r"send \g<what> to \g<who> on WhatsApp", t, flags=re.I)
    t = re.sub(r"\bsend (?:a |an )?(hi|hello|hey) (?:message|msg|text) to\b", r"send \1 to", t, flags=re.I)
    named = bool(re.search(r"\bwhats ?app\b", t, re.I))
    if named:
        # Anything before "WhatsApp" is usually a false start ("change this, open WhatsApp...").
        # "a WhatsApp message to ..." names the kind of message, not where the command starts.
        t = re.sub(r"\bwhats ?app (?=(?:message|msg|text)\b)", "", t, flags=re.I)
        t = re.sub(r"\s+(?:on|in|via|through|using) whats ?app\b", " on-wa", t, flags=re.I)
        t = re.sub(r"^(?:ping|let) .*$", lambda m: m.group(0).replace(" on-wa", ""), t, flags=re.I)
        match = re.search(r"\bwhats ?app\b[\s,]*(?:and\s+|then\s+)*(.*)", t, re.I)
        if match:
            rest = match.group(1)
            t = rest if re.match(r"(?:send|message|text)\b", rest, re.I) else f"message {rest}"
        t = t.replace(" on-wa", "").strip()
    name = r"(?P<name>[^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*){0,2}?)"
    verb = r"(?:send (?:a |an )?(?:whats ?app )?(?:message|msg|text) to|message|text)"
    patterns = [rf"^{verb} {name}\s*,?\s*{_SAYING}\s*(?P<body>.+)$",
                # A bare greeting is unambiguous even without naming the app.
                rf"^send {name} (?P<body>hi|hello|hey|high|good (?:morning|evening|night))[.!]?$",
                rf"^send (?P<body>hi|hello|hey|good (?:morning|evening|night)) to {name}[.!]?$"]
    if named:
        patterns += [
            rf"^send {name}\s*,?\s*{_SAYING}\s*(?P<body>.+)$",
            rf"^send (?P<body>.+?) to {name}[.!]?$",
            rf"^tell {name} that (?P<body>.+)$",
            rf"^let {name} know(?: that)? (?P<body>.+)$",
            rf"^ping {name}\s*,?\s*{_SAYING}\s*(?P<body>.+)$",
            rf"^(?:send(?: (?:a |an )?(?:message|msg|text) to)?|message|text) "
            r"(?P<name>[^\W\d_][\w'-]*),? (?P<body>.+)$",
        ]
    for pattern in patterns:
        found = re.match(pattern, t, re.I)
        if not found:
            continue
        who, body = found.group("name").strip(), found.group("body").strip().strip('"“” ')
        if who.lower().split()[0] in _NOT_NAMES or not body:
            continue
        body = _HOMOPHONES.get(body.lower().rstrip(".!"), body[0].upper() + body[1:])
        return _call("whatsapp_message", contact=who[0].upper() + who[1:], message=body)
    return None


_WHO = r"(?P<name>my [a-z]+(?: [a-z]+){0,3}?|[^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*){0,2}?)"
_ABOUT_WORDS = r"(?P<how>asking|about|telling|inviting|reminding|thanking|wishing|congratulating|checking)"


def send_intent(text: str) -> Optional[Call]:
    """WhatsApp messages JARVIS writes himself: his introduction, or one written from a brief.

    "Send your introduction to Asha on WhatsApp" -> whatsapp_intro.
    "Send Asha a WhatsApp message asking about the meeting" -> whatsapp_write.
    """
    t = " ".join(text.split()).rstrip(" .!?")
    t = re.sub(r"\s+(?:on|in|via|through|using|over) whats ?app\b", "", t, flags=re.I)
    if re.search(r"\b(?:e-?mail|mail)\b", t, re.I):
        return None
    found = (re.fullmatch(rf"(?:send|share|give) (?:your|an|a|the) (?:short |quick )?(?:self[- ])?introduction "
                          rf"to {_WHO}", t, re.I)
             or re.fullmatch(rf"introduce yourself to {_WHO}(?= on| in|$)", t, re.I))
    if found and found.group("name").split()[0].lower() not in _NOT_NAMES - {"my"}:
        return _call("whatsapp_intro", contact=_capitalised(found.group("name")))
    kind = r"(?:a |an )?(?:whats ?app )?(?:message|msg|text|note)"
    found = (re.fullmatch(rf"(?:send|drop) {_WHO} {kind} {_ABOUT_WORDS}\b(?P<rest>.*)", t, re.I)
             or re.fullmatch(rf"(?:send|drop) {kind} to {_WHO} {_ABOUT_WORDS}\b(?P<rest>.*)", t, re.I)
             or re.fullmatch(rf"(?:message|text|whats ?app) {_WHO} {_ABOUT_WORDS}\b(?P<rest>.*)", t, re.I))
    if found and found.group("name").split()[0].lower() not in _NOT_NAMES - {"my"} and found.group("rest").strip():
        return _call("whatsapp_write", contact=_capitalised(found.group("name")),
                     brief=f"{found.group('how').lower()}{found.group('rest')}".strip())
    return None


_THEM = r"(?:him|her|them)"
# "Then him on WhatsApp", "send it to her": the request made before, aimed by pronoun.
_AGAIN_TO_THEM = re.compile(rf"(?:(?:then|and|now|so)[\s,]+)*(?:send(?: it| that| the same)?(?: to)? )?"
                            rf"(?:to )?{_THEM}(?: (?:on|in|via) whats ?app)?", re.I)
# "I already told you": the request was understood by the user to have been made.
_ALREADY_SAID = re.compile(r"(?:(?:but|no|jarvis)[\s,]+)*i (?:have )?(?:already|just) (?:said|told|mentioned)"
                           r"(?: you| it| that| this| to you)*(?: earlier| before)?", re.I)


_MISSED = re.compile(r"\b(?:try (?:it |that )?again|retry|do (?:it|that) again|(?:don'?t|do not|can'?t|cannot) see|"
                     r"(?:not|nothing) (?:there|sent|typed|written)|(?:didn'?t|did not|haven'?t) (?:send|sent|type|write))\b", re.I)


def missed_message(text: str, failed: Call) -> bool:
    """Whether this is about a message that just failed to be typed: a retry or a complaint."""
    first = str(failed["args"].get("contact", "")).split()[:1]
    named = bool(first) and re.search(rf"\b{re.escape(first[0])}\b", text, re.I)
    return bool(_MISSED.search(text) or (named and re.search(r"\bsen[dt]\b", text, re.I)))


def message_follow_up(text: str, said_before: List[str]) -> Optional[Call]:
    """A message request completed from what the user said a moment ago.

    Only fills in who or what; the message is still typed, read back and
    approved as usual.
    """
    t = " ".join(text.split()).strip(" .!?")
    pronoun = re.search(rf"\b{_THEM}\b", t, re.I)
    again = bool(_ALREADY_SAID.fullmatch(t) or (_AGAIN_TO_THEM.fullmatch(t) and pronoun))
    if not (again or pronoun):
        return None
    for earlier in reversed(said_before[-6:]):
        cleaned = clean_request(earlier)
        call = send_intent(cleaned) or message_intent(cleaned)
        if not call:
            continue
        if again:
            return call
        # "Send your introduction to him": a new request about the same person.
        named = re.sub(rf"\b{_THEM}\b", call["args"]["contact"], t, count=1, flags=re.I)
        return send_intent(named) or message_intent(named)
    return None


def _capitalised(name: str) -> str:
    name = name.strip()
    return name if name.lower().startswith("my ") else name[0].upper() + name[1:]


def fast_intents(text: str, protocols: List[str], apps: Optional[List[str]] = None) -> Optional[List[Call]]:
    """Tool calls for a request made only of simple commands, otherwise None."""
    # Checked first, so an "and" inside a message or a file's text does not split it.
    if written := send_intent(text):
        return [written]
    if message := message_intent(text):
        return [message]
    # The installed apps are only read if the wording asks to find and open something.
    if found := file_intent(text, match_app=lambda name: match_app(name, apps)):
        return [found]
    if compose_request(text):
        return None
    apps = installed_apps() if apps is None else apps
    matcher = lambda name: match_app(name, apps)  # noqa: E731
    # "Find Asha in my contacts", "search for the Figma app", "look up the GitHub website".
    # Weather and news keep their own routes, though Weather and News are also apps.
    if not (_WEATHER.search(text) or _NEWS.search(text)) and (found := search_intent(text, matcher, website_for)):
        return [found]
    if operate_request(text, matcher):
        return None
    # Words to be typed are taken whole, "and" included.
    if re.match(r"type\b", text, re.I) and (typed := screen_intent(text, matcher)):
        return [typed]
    whole = _single_intent(text, apps, protocols)
    parts = [p for p in _STEP_SPLIT.split(text.rstrip(".!? ")) if p]
    if len(parts) > 1:
        calls, verb = [], ""
        for part in parts:
            # "Open Notes and close it": "it" is the app just named.
            pronoun = re.fullmatch(r"(close|quit|open) (?:it|that|that app|the app)[.!?]?", part.strip(), re.I)
            if pronoun and calls and "name" in calls[-1]["args"]:
                tool = "open_application" if pronoun.group(1).lower() == "open" else "quit_application"
                calls.append(_call(tool, name=calls[-1]["args"]["name"]))
                continue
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

# Asking him to do something on the Mac, or about what he knows of the user.
_ACTION = re.compile(
    r"^(?:send|message|text|open|launch|start|quit|close|set|turn|remind|remember|forget|cancel|"
    r"make (?:a |me a )?note|take a note|note|type|write down|play|pause|resume|stop|run|lock|switch|mute|"
    r"(?:show|list) (?:me )?my|find (?:my |the )?files?|click)\b"
    r"|\b(?:reminders?|my screen|the screen|on screen|(?:through|use|check|look at) (?:the |my )?camera|"
    r"can you see|what am i holding|look at (?:me|this)|whats ?app|do you remember|(?:did i|have i) (?:tell|told) you|"
    r"(?:know|remember) about me|about me\b|my name|my (?:favourite|favorite|sister|brother|mother|mom|father|dad|"
    r"friend|birthday)|running apps|my files?|briefing|status report|(?:on|in) my (?:mac|computer|laptop)|"
    r"apps? (?:are )?(?:open|running))\b", re.I)
# Requests to write or think something up.
_CREATIVE = re.compile(
    r"^(?:write(?! down)|compose|draft|translate|rephrase|rewrite|summari[sz]e|brainstorm|suggest|imagine|pretend|"
    r"help me|give me (?:some |a few |an? )?(?:ideas?|advice|tips?|suggestions?)|motivate|encourage|cheer|"
    r"tell (?:me )?(?:a|an|another|some|one more)?\s*(?:joke|story|riddle|poem)|"
    r"(?:can|shall) we (?:talk|chat)|let'?s)\b", re.I)
# Greetings, small talk and the user talking about themselves.
_SOCIAL = re.compile(
    r"^(?:hi|hello|hey there|good (?:morning|afternoon|evening|night)|thanks?|thank you|how are you|how'?s it going|"
    r"who are you|what are you|what(?:'s| is) your name|introduce yourself|what can you do|bye|goodbye|see you|"
    r"well done|good job|nice (?:one|work)|that(?:'s| was| is)\b|you(?:'re| are)|"
    r"i(?:'m| am|'ve| have|'ll| will| was| feel| felt| think| like| love| hate| just| had| can'?t| don'?t)\b|"
    r"(?:tell me|show me|give me) something (?:else|funny|interesting|new)|something else|"
    r"what do you think|do you (?:like|think|feel|want)|are you|can you (?:talk|speak|hear))\b", re.I)
_QUESTION_WORD = re.compile(r"\b(?:what|who|when|where|which|how)\b", re.I)
_THINKING = re.compile(r"^(?:why|explain|how (?:do|can|should|would) (?:i|we|you))\b", re.I)
_CHECKING = re.compile(r"\bis (?:that|this|it) (?:true|real|correct)\b", re.I)
_SEARCH_VERB = re.compile(r"^(?:search|look up|google|find out|browse|look for|find (?:me )?(?:some |more )?"
                          r"(?:information|info|details|facts|answers?)\b)\b", re.I)
# Asking to be told about someone or something in the world.
_ABOUT = re.compile(
    r"^(?:(?:please )?(?:tell|give|show|update) me (?:(?:something|anything|everything|more|a bit|a little) )?(?:about|on)\b|"
    r"(?:give me |any )?(?:details?|information|info|updates?|idea)\s+(?:about|on|of|regarding)\b|"
    r"(?:do you )?(?:know|have (?:any )?(?:idea|information|info))(?: (?:any|some)thing)?\s+(?:about|on|of)\b|"
    r"what(?:'s| is) (?:going on|happening|new|up) (?:with|in|at|on)\b|what happened\b|"
    r"(?:can you )?check what\b|tell me the (?:score|price|result|details|latest))", re.I)
_TOPIC_FACT = re.compile(
    r"\b(?:population|net worth|price|cost|capital|ceo|founder|president|prime minister|chief minister|"
    r"score|release date|specs|specifications|salary|height|age) of\b", re.I)
_WEATHER = re.compile(
    r"\b(?:weather|forecast|temperature (?:in|outside|today)|will it rain|going to rain|umbrella|raincoat|"
    r"(?:hot|cold|raining|rainy|sunny|humid|cloudy|windy) (?:outside|today|tonight|tomorrow)|"
    r"going to be (?:hot|cold|rainy|sunny|humid|cloudy|windy))\b", re.I)
_NEWS = re.compile(r"\b(?:news|headlines)\b", re.I)
_FRESH = re.compile(
    r"\b(?:search|look up|google|latest|newest|recent(?:ly)?|today|tonight|yesterday|this (?:week|month|year)|"
    r"current(?:ly)?|right now|price|cost of|score|results?|who won|winner|stock|release date|launched|"
    r"202[4-9]|live)\b", re.I)
_FACT = re.compile(r"^(?:who|what|when|where|which|how (?:much|many|old|tall|far|long|big)|is|are|was|did|does|will|has|have)\b", re.I)
_PERSONAL = re.compile(r"\b(?:i|my|me|mine|you|your|yourself)\b", re.I)
_COMPOUND = re.compile(
    r"\b(?:and then|then|and also|after that)\b|\band (?:open|tell|set|search|play|remind|check|find|what|who|"
    r"how|close|quit|run|start|look)\b|\?.+\?", re.I)


# "Do you know who..." and "tell me what..." are the question that follows.
_WRAPPER = re.compile(
    r"^(?:(?:just |please )?tell me|do you (?:happen to )?know|i (?:want|need|would like|'?d like) to know|"
    r"(?:can|could) you tell me|any idea|let me know)[\s,]+(?=(?:who|what|when|where|which|how|why|whether|if|the)\b)",
    re.I)
_HOW_TO = re.compile(r"^how (?:to|do|does|can|should|would)\b|^how (?:i|we) (?:can|could|should|do)\b", re.I)
# How-to questions about technology change often, so they are looked up.
_TECH = re.compile(r"\b(?:tokens?|api|claude|chatgpt|gemini|ollama|iphone|android|macos|mac|windows|github|"
                   r"docker|cloud|apps?|software|update|version)\b", re.I)
_NAMED = re.compile(r"(?<!^)(?<![.?!] )\b(?!I\b)[A-Z][A-Za-z]+")


def plain_question(text: str) -> str:
    return _WRAPPER.sub("", text.strip())


def _about_us(text: str) -> bool:
    """Whether the question concerns the speaker or JARVIS rather than the world."""
    rest = re.sub(r"\b(?:tell|show|give|update) me\b|\bcan you\b|\bdo you (?:know|have(?: any)? (?:idea|information))\b|"
                  r"\bi (?:heard|read|saw)\b", "", text, flags=re.I)
    return bool(_PERSONAL.search(rest))


def classify(text: str) -> str:
    """One of: weather, news, act, chat, search, or plan (ask the model)."""
    t = plain_question(text)
    wrapped = t != text.strip()
    if _COMPOUND.search(t):
        return "plan"
    if _CREATIVE.search(t):
        return "chat"
    if _WEATHER.search(t):
        return "weather"
    if _ACTION.search(t):
        return "act"
    if _CHECKING.search(t):
        return "search"
    if _HOW_TO.search(t):
        return "search" if _TECH.search(t) or _NAMED.search(t) else "chat"
    if _SOCIAL.search(t) and not (t.lower().startswith("i") and _QUESTION_WORD.search(t)):
        return "chat"
    if _NEWS.search(t):
        return "news"
    if _SEARCH_VERB.search(t):
        return "search"
    about_us = _about_us(t)
    if (_ABOUT.search(t) or _TOPIC_FACT.search(t) or _FRESH.search(t)) and not about_us:
        return "search"
    if _THINKING.search(t):
        return "chat"
    if (_FACT.search(t) or (wrapped and t.lower().startswith("the "))) and not about_us:
        return "search"
    return "plan"


def is_compound(text: str) -> bool:
    return bool(_COMPOUND.search(plain_question(text)))


# --- Asking the model which kind of request this is ---------------------------

ROUTE_SCHEMA = {"type": "object", "properties": {"type": {
    "type": "string", "enum": ["search", "chat", "act", "news", "weather"]}}, "required": ["type"]}

_ROUTE_PROMPT = """Decide how a voice assistant on a Mac should handle the user's latest request.
search: wants information about the real world: people, places, products, companies, prices, events, dates
chat: small talk, feelings, opinions, jokes, advice, writing or explaining ideas, or the user telling you \
about their own plans
act: tells the Mac to do something now (apps, sound, display, reminders, files, screen, camera), or asks \
what the assistant remembers about the user
news: asks for headlines
weather: asks about the weather or what to wear for it
If it is a factual question you could be out of date about, choose search.
Examples:
"anyone know who painted the Mona Lisa" -> search
"has that laptop maker said anything about its next model" -> search
"honestly it has been a rough week" -> chat
"come up with a name for my cat" -> chat
"I might repaint my room this weekend" -> chat
"make the display dimmer" -> act
"what have you saved about my family" -> act
"should I carry a raincoat to Pune" -> weather
"anything big in sport this morning" -> news"""


def route_messages(text: str, history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    context = "\n".join(f"{m['role']}: {str(m.get('content', ''))[:160]}" for m in history[-2:])
    user = f"Earlier conversation:\n{context}\n\nLatest request: {text}" if context else f"Latest request: {text}"
    return [{"role": "system", "content": _ROUTE_PROMPT}, {"role": "user", "content": user}]


# Short continuations of a looked-up answer: "and his wife?", "what about 2024?"
_CONTINUATION = re.compile(r"^(?:and|what about|how about|who else|what else)\b", re.I)


def continues_lookup(text: str) -> bool:
    return bool(_CONTINUATION.search(text.strip()))


def is_factual(text: str) -> bool:
    """A question about the outside world, as opposed to us or a request to write."""
    t = plain_question(text)
    if _about_us(t) or _CREATIVE.search(t) or _SOCIAL.search(t):
        return False
    if re.match(r"^(?:what|how) (?:is|does|do|are) (?:a|an)\b", t, re.I):
        return False
    return bool(_FACT.search(t) or _ABOUT.search(t) or _TOPIC_FACT.search(t))


REWRITE_SCHEMA = {"type": "object", "properties": {"question": {"type": "string", "maxLength": 200}}, "required": ["question"]}


def rewrite_messages(text: str, history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    context = "\n".join(f"{m['role']}: {str(m.get('content', ''))[:200]}" for m in history[-4:])
    return [
        {"role": "system", "content": "Rewrite the latest question so it makes sense on its own, "
                                      "replacing words like he, she, it or there with the names they refer to."},
        {"role": "user", "content": f"Conversation:\n{context}\n\nLatest question: {text}"},
    ]


# --- Is this about what we were just discussing? -------------------------------

# Wording that only makes sense with the earlier conversation in view.
_BACK_REFERENCE = re.compile(
    r"\b(?:he|she|him|his|her|hers|they|them|their|theirs|it|its|those|these|this one|that one|"
    r"the (?:former|latter|same|first one|second one|other one|last one))\b"
    r"|(?<!is )(?<!are )\bthere\b(?! (?:is|are|was|were)\b)"
    r"|^that\b|\b(?:about|of|is|was|explain|mean(?: by)?|by|with|like|say) that\b|\bthat[?.! ]*$"
    r"|^(?:and|also|but|then|what about|how about|which one|who else|what else|anything else|more|"
    r"tell me more|go on|elaborate|can you elaborate|why is that|why not|why so|how so|really)\b"
    r"|^why[?.! ]*$"
    r"|\b(?:again|instead|else|as well|more about|previous(?:ly)?|earlier|back to|"
    r"we were (?:talking|discussing)|you (?:just )?(?:said|mentioned|told|meant)|"
    r"(?:did i|i) just (?:ask|say)(?:ed)?|did i ask|last (?:answer|question|part))\b",
    re.I)
_FRAGMENT = re.compile(r"^(?:in|on|for|at|with|the|a|an|only|just|first|second|third|last|yes|no|yeah|nope|"
                       r"sure|okay|ok|go ahead|please do|do it)\b", re.I)
# "What is the population?" or "How big?" name no subject, so they lean on the last one.
_NO_SUBJECT = re.compile(
    r"^(?:(?:what(?:'s| is| are| was| were)|who(?:'s| is| are| was)|when (?:is|was)|where is) the [a-z]+"
    r"|how (?:big|old|tall|far|long|much|many))[?.! ]*$", re.I)
_EARLIER = re.compile(r"\b(?:back to|earlier|previous(?:ly)?|before that|we were (?:talking|discussing))\b", re.I)
_COMMON = set("what which when where whom whose does have will would could should about tell give show find "
              "there their them they this that these those with from into over than then your yours mine "
              "please today tomorrow latest current some more most many much very also just like know "
              "want need make time good best".split())


def _topic_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower()) if w not in _COMMON}


def is_followup(request: str, history: List[Dict[str, Any]]) -> bool:
    """Whether a request continues the last exchange, as opposed to opening a new topic."""
    if not history:
        return False
    text = request.strip()
    if _BACK_REFERENCE.search(text) or _NO_SUBJECT.search(text):
        return True
    previous_user = next((str(m.get("content", "")) for m in reversed(history) if m.get("role") == "user"), "")
    previous_reply = next((str(m.get("content", "")) for m in reversed(history) if m.get("role") == "assistant"), "")
    short = len(text.split()) <= 4
    if short and _FRAGMENT.search(text):
        return True
    # A short reply to a question JARVIS just asked.
    if previous_reply.rstrip().endswith("?") and short and not _FACT.search(text) and not _ACTION.search(text):
        return True
    names = " ".join(re.findall(r"(?<![.!?] )(?<!^)\b[A-Z][a-z]{3,}\b", previous_reply))
    return bool(_topic_words(text) & (_topic_words(previous_user) | _topic_words(names)))


def refers_further_back(request: str) -> bool:
    return bool(_EARLIER.search(request))


def is_resume(text: str) -> bool:
    """"Carry on" after an interruption."""
    return bool(re.fullmatch(
        r"(?:(?:okay|ok|yes|now)[\s,]+)?(?:please )?(?:continue|carry on|go on|keep going|resume|"
        r"as you were saying|you were saying|finish (?:that|it|what you were saying))"
        r"(?: please)?[.!? ]*", text.strip(), re.I))


_NOT_PLACE = set("tell what who how why open play stop never cancel nothing forget no yes set show give search "
                 "the a an is are can joke time news mind thanks thank you it that me i my".split())


def looks_like_place(text: str) -> bool:
    words = re.findall(r"[A-Za-z']+", re.sub(r"^(?:in|at|for)\s+", "", text.strip(), flags=re.I))
    return 0 < len(words) <= 4 and not any(w.lower() in _NOT_PLACE for w in words)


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
    if send_intent(text) or message_intent(text) or file_intent(text) or compose_request(text):
        return None
    if operate_request(text, lambda name: match_app(name, apps)):
        return None
    if spoken := separate_sentences(text):
        tasks = []
        for part in spoken:
            if _single_intent(part, apps, protocols):
                tasks.append(Task("instant", part))
                continue
            kind = classify(part)
            if kind == "plan":
                kind = "search" if is_factual(part) else "chat"
            tasks.append(Task(kind, part))
        return tasks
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


_OPENER = re.compile(r"^(?:tell|what|who|when|where|which|why|how|open|close|play|pause|set|search|look|give|"
                     r"show|remind|remember|send|explain|describe|write|can|could|is|are|do|does)\b", re.I)


def separate_sentences(text: str) -> Optional[List[str]]:
    """Several complete requests spoken in one breath, or None."""
    parts = [clean_request(p) for p in re.split(r"(?<=[?.!])\s+", text.strip()) if p.strip()]
    if len(parts) < 2 or any(len(p.split()) < 2 for p in parts):
        return None
    if not all(_OPENER.search(plain_question(p)) for p in parts):
        return None
    # "...Delhi. What is the weather there?" is one thought and must stay together.
    if any(_BACK_REFERENCE.search(p) for p in parts[1:]):
        return None
    return parts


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
- act: ONLY when the user tells you to do something on this Mac now (apps, volume, music, reminders, \
memory, notes, files, screen, camera)
- search: any question or request for information about people, places, products, companies, events or \
anything that changes over time
- news: headlines
- weather: forecast for a place
- chat: small talk, opinions, feelings, statements about the user's own plans, writing and explaining ideas
If unsure between search and chat for a factual topic, choose search. If unsure between act and \
anything else, do not choose act.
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
    if len(tasks) == 1 and tasks[0].kind == "act" and is_factual(original) and not _ACTION.search(original):
        return [Task("search", original)]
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
