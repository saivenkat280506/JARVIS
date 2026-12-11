"""Recognising spoken file requests, without the model.

A request is only claimed here when it clearly concerns the user's own files;
"find the score" or "search for laptops" must stay web searches.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional

Call = Dict[str, Any]

_FOLDER = r"(desktop|documents|downloads|pictures|movies|music)"
_IN_FOLDER = re.compile(
    rf"\s*\b(?:on|in|inside|into|to|under|from|at)(?: my| the)? {_FOLDER}(?: folder| directory)?\b", re.I)
_EXTENSIONS = {"text": "txt", "txt": "txt", "markdown": "md", "python": "py", "csv": "csv", "json": "json",
               "html": "html", "javascript": "js", "java": "java", "css": "css", "sql": "sql"}
_TYPE_WORDS = "|".join(_EXTENSIONS)
_KINDS = {"pdf": "pdf", "pdfs": "pdf", "image": "image", "images": "image", "photo": "image",
          "photos": "image", "picture": "image", "pictures": "image", "screenshot": "image",
          "screenshots": "image", "video": "video", "videos": "video", "movie": "video", "movies": "video",
          "song": "audio", "songs": "audio", "audio": "audio", "presentation": "presentation",
          "presentations": "presentation", "slides": "presentation", "spreadsheet": "spreadsheet",
          "spreadsheets": "spreadsheet", "excel": "spreadsheet", "document": "document",
          "documents": "document", "folder": "folder", "folders": "folder"}
# Things people keep as files, so "find my resume" means the Mac, not the web.
_PERSONAL_FILES = (r"resume|cv|report|assignment|project|notes?|invoice|receipt|certificate|marksheet|"
                   r"transcript|letter|proposal|thesis|budget|spreadsheet|presentation|ppt|slides|"
                   r"homework|syllabus|timetable|ticket|statement|photo|photos|pictures?|screenshots?|"
                   r"downloads?|document|documents|file|files|folder|pdf|code|script|video|videos")
_ORDINALS = {"first": 1, "1st": 1, "one": 1, "second": 2, "2nd": 2, "two": 2, "third": 3, "3rd": 3,
             "three": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}
_ORDINAL = "|".join(_ORDINALS)


def _call(tool: str, **args: Any) -> Call:
    return {"tool": tool, "args": {k: v for k, v in args.items() if v not in ("", None)}}


def _take_folder(text: str) -> tuple[str, str]:
    found = _IN_FOLDER.search(text)
    if not found:
        return text, ""
    return (text[:found.start()] + text[found.end():]).strip(), found.group(1).lower()


def _original(source: str, part: str) -> str:
    """The same words with the user's own capitals."""
    found = re.search(re.escape(part), source, re.I)
    return found.group(0) if found else part


_CREATE = re.compile(
    r"^(?:create|make|add|start|generate|set up|save|i (?:need|want))(?: me)?(?: a| an| one)?(?: new| empty| blank)?"
    rf"(?: (?P<type>{_TYPE_WORDS}))?(?: (?:text )?(?P<what>file|document|folder|directory))\b(?P<rest>.*)$", re.I)
_CONTENT = re.compile(r"\b(?:with the (?:text|content|words)|with|containing|that says|which says|saying|"
                      r"and (?:write|put|add|type)(?: in it)?)\s+(?P<body>.+?)(?:\s+in it)?$", re.I)
# Wording that asks for content to be written rather than copied.
_NEEDS_WRITING = re.compile(r"\b(?:that|which)\s+(?!says\b)\w+|\babout\b|\bfor\b|\bto (?!my |the )\w+", re.I)
_SAVE_IT = re.compile(
    r"^(?:write|compose|draft|generate|create|make|prepare)\b(?P<what>.+?)"
    r"(?:,? and (?:then )?save (?:it|that)\b.*| (?:and )?save (?:it )?(?:to|in|on|as) .*"
    r"| (?:in|into|to) (?:a |an )?(?:new )?(?:text )?(?:file|document)\b.*)$", re.I)


def compose_request(text: str) -> Optional[Dict[str, str]]:
    """"Write a poem and save it to my desktop": content for the model to write."""
    t = " ".join(text.split()).rstrip(".!? ")
    without, folder = _take_folder(t)
    name = ""
    named = re.search(r"\b(?:called|named|save (?:it|that) as|as a file called)\s+([\w .-]{1,60}?)(?=$| (?:in|on|with|that|about)\b)", without, re.I)
    if named:
        name = named.group(1).strip()
    create = _CREATE.match(without)
    wants = None
    if create and create.group("what").lower() in ("file", "document"):
        rest = create.group("rest")
        if _wants_writing(rest):
            wants = (create.group("type") or "").lower()
    elif re.match(rf"^(?:write|create|make|generate)(?: me)? (?:a |an )?(?:{_TYPE_WORDS}) (?:script|program|code|page)\b", without, re.I):
        wants = re.search(rf"\b({_TYPE_WORDS})\b", without, re.I).group(1).lower()
    elif (save := _SAVE_IT.match(t)) and re.search(r"\b(?:file|document|desktop|documents|downloads|save)\b", t, re.I):
        found = re.search(rf"\b(python|javascript|html|css|sql|markdown|csv|json)\b", save.group("what"), re.I)
        wants = found.group(1).lower() if found else ""
    if wants is None:
        return None
    extension = _EXTENSIONS.get(wants, "txt")
    if not name:
        topic = re.sub(r"^.*?\b(?:about|for|that|which|poem|story|letter|essay|list|plan)\b", "", without, flags=re.I)
        topic = re.sub(r"\b(?:and )?save\b.*$|\b(?:in|into|to) (?:a )?(?:new )?(?:text )?(?:file|document)\b.*$", "", topic, flags=re.I)
        words = [w for w in re.findall(r"[A-Za-z0-9]+", topic)
                 if w.lower() not in ("a", "an", "the", "of", "me", "my", "it", "and", "on", "about", "for",
                                      "that", "which", "prints", "print", "shows", "show")][:5]
        head = re.search(r"\b(poem|story|letter|essay|list|plan|email)\b", without, re.I)
        parts = ([head.group(1).lower()] if head else []) + [w.lower() for w in words]
        name = " ".join(parts) or "draft"
    if "." not in name:
        name = f"{name}.{extension}"
    return {"name": name, "folder": folder or "desktop", "request": t}


def _wants_writing(rest: str) -> bool:
    """"With buy milk" is the text itself; "with a list of fruits" must be written."""
    body = _CONTENT.search(rest)
    if body:
        return bool(_NEEDS_WRITING.search(rest[:body.start()])
                    or re.match(r"(?:a|an|some)\b", body.group("body"), re.I))
    return bool(_NEEDS_WRITING.search(rest))


def _creation(t: str, original: str) -> Optional[Call]:
    without, folder = _take_folder(t)
    found = _CREATE.match(without)
    if not found or _wants_writing(found.group("rest")):
        return None
    rest = found.group("rest").strip(" ,")
    content = ""
    body = _CONTENT.search(rest)
    if body:
        content = _original(original, body.group("body")).strip(" \"'“”")
        rest = rest[:body.start()].strip(" ,")
    named = re.match(r"^(?:called|named|name it|titled|by the name(?: of)?)\s+(.+)$", rest, re.I)
    name = named.group(1) if named else rest
    if name and not named and len(name.split()) > 5:
        return None
    name = _original(original, name.strip(" \"'“”")) if name else ""
    if found.group("what").lower() in ("folder", "directory"):
        return _call("create_folder", name=name or "New Folder", folder=folder or "desktop")
    extension = _EXTENSIONS.get((found.group("type") or "").lower())
    if extension and "." not in name:
        name = f"{name or 'Untitled'}.{extension}"
    return _call("create_file", name=name or "Untitled", content=content, folder=folder or "desktop")


def _listing(t: str) -> Optional[Call]:
    found = (re.fullmatch(rf"(?:show|list|read)(?: me)?(?: all)?(?: the| my)? (?:files|contents?|items|things)"
                          rf" (?:on|in|of|inside)(?: my| the)? {_FOLDER}(?: folder)?", t)
             or re.fullmatch(rf"(?:what(?:'s| is| are)|what do i have)(?: there)? (?:on|in|inside)(?: my| the)? "
                             rf"{_FOLDER}(?: folder)?", t)
             or re.fullmatch(rf"(?:show|list)(?: me)?(?: the| my)? files (?:on|in) {_FOLDER}", t))
    return _call("list_folder", folder=found.group(1)) if found else None


def _searching(t: str) -> Optional[Call]:
    opener = re.match(
        r"^(?:find|search(?: for)?|look for|locate|show(?: me)?|where(?:'s| is| are| did i (?:save|put|keep))|"
        r"get(?: me)?|search (?:my |the )?(?:mac|computer|laptop|files|system)(?: for)?|list|what(?: did i)?|"
        r"pull up|bring up|do i have)\b\s*(.*)$", t)
    if not opener:
        return None
    verb, rest = t[:opener.start(1)].strip(), opener.group(1)
    if rest.startswith("out ") or re.fullmatch(
            r"show(?: me)?(?: my| the)? (?:downloads|documents|desktop|pictures)(?: folder)?", t):
        return None
    on_mac = bool(re.search(r"\b(?:(?:on|in) (?:my|this|the) (?:mac|computer|laptop|system)|(?:my|the) (?:mac|computer|laptop))\b", t))
    rest = re.sub(r"\b(?:on|in) (?:my|this|the) (?:mac|computer|laptop|system)\b|^\s*(?:my|the) (?:mac|computer|laptop) for\b", " ", rest)
    rest, folder = _take_folder(" " + rest)
    when = ""
    for phrase, value in ((r"yesterday", "yesterday"), (r"today", "today"), (r"(?:this|last) week", "week"),
                          (r"(?:this|last) month", "month"), (r"recent(?:ly)?|latest|newest", "recent")):
        if re.search(rf"\b(?:{phrase})\b", rest):
            when, rest = value, re.sub(rf"\b(?:from |since )?(?:{phrase})(?:'s)?\b", " ", rest)
            break
    downloaded = bool(re.search(r"\b(?:i )?download(?:ed)?\b", rest))
    if downloaded:
        folder = folder or "downloads"
        rest = re.sub(r"\b(?:that |which )?(?:i )?download(?:ed)?\b", " ", rest)
    words = rest.split()
    kind = next((_KINDS[w] for w in words if w in _KINDS), "")
    file_word = any(w in ("file", "files") for w in words)
    possessive = bool(re.search(rf"\b(?:my|the|that) (?:[\w-]+ ){{0,3}}(?:{_PERSONAL_FILES})\b", rest))
    named = bool(re.search(r"\b(?:files?|folders?|documents?) (?:named|called|about|with the name)\b", rest))
    mine = verb.startswith(("find", "locate", "where", "look for")) and re.search(r"\bmy\b", rest) \
        and re.search(rf"\b(?:{_PERSONAL_FILES})\b", rest)
    claimed = (on_mac or named or file_word or mine or (folder and (kind or possessive or downloaded))
               or (kind in ("pdf", "spreadsheet", "presentation", "folder") and possessive)
               or re.search(r"\bmy (?:recent )?(?:files|downloads|screenshots|photos|documents|pdfs|videos)\b", t))
    if verb.startswith(("what", "list", "get", "do i")) and not (file_word or downloaded or folder):
        claimed = False
    if not claimed:
        return None
    query = re.sub(r"\b(?:all|any|some|the|my|a|an|that|this|me|of|for|with|files?|named|called|about|the name|"
                   r"is|are|was|were|do i have|did i (?:save|put|keep)|please|stored|saved|kept)\b", " ", rest)
    query = " ".join(w for w in query.split() if w not in _KINDS and w not in ("downloads",))
    if not (query or kind or when):
        if not folder:
            return None
        return _call("list_folder", folder=folder)
    return _call("search_files", query=query.strip(" .?"), kind=kind, folder=folder, when=when)


def _follow_up(t: str, after_listing: bool) -> Optional[Call]:
    pronoun = r"(?:it|that|that one|this|that file|this file|the file|the folder|that folder)"
    target = rf"(?:the )?(?P<which>{_ORDINAL})(?: one| file| result| folder| item)?"
    found = re.fullmatch(rf"(?:show|reveal|locate|find|open)(?: me)? (?:{target}|{pronoun}) (?:in|on) (?:the )?finder", t) \
        or re.fullmatch(rf"reveal (?:{target}|{pronoun})", t)
    if found:
        return _call("reveal_result", position=_ORDINALS.get(found.groupdict().get("which") or "first", 1))
    found = re.fullmatch(rf"open (?:up )?(?:the )?(?P<which>{_ORDINAL})(?: one| file| result| folder| item)", t) \
        or re.fullmatch(rf"open (?:up )?(?:the )?(?P<which>{_ORDINAL})", t)
    if found:
        return _call("open_result", position=_ORDINALS[found.group("which")])
    if after_listing and re.fullmatch(rf"(?:yes,? )?open (?:up )?{pronoun}", t):
        return _call("open_result", position=1)
    return None


HELLO_NOTE = ("iam jarvis, a virtual artificial intelligence system designed to perform variety of tasks and "
              "searching, computer use and send whatsapp message on your behalf, have a good day")

_OPEN_FIRST = re.compile(r"^open (?:up )?(?:the )?(?:notes|finder)(?: app)?,? (?:and |then )+", re.I)
_SHOW_AFTER = re.compile(r",? (?:and |then )+(?:show|open|display)(?: me)?(?: it| that| the (?:note|folder))?"
                         r"(?: in finder| on (?:the )?screen)?$", re.I)
_NOTE = re.compile(r"^(?:create|make|write|add|take|open)(?: me)?(?: a| an| one| the)?(?: new)? "
                   r"(?P<hello>hello(?: viewers?)? )?note\b(?! down)(?P<rest>.*)$", re.I)


def _note(original: str) -> Optional[Call]:
    """A new Apple note. "Hello note" has fixed words; text to be composed is left to the model."""
    found = _NOTE.match(original)
    if not found:
        return None
    rest = found.group("rest").strip(" ,:")
    rest = re.sub(r"^(?:in|on) (?:the )?notes(?: app)?\b[ ,:]*", "", rest, flags=re.I)
    if found.group("hello") and not rest:
        return _call("create_note", text=HELLO_NOTE)
    if re.fullmatch(r"(?:called |named |titled |saying |that says )?hello(?: viewers?| note)?", rest, re.I):
        return _call("create_note", text=HELLO_NOTE)
    if not rest:
        return _call("create_note", text="New note")
    said = re.match(r"^(?:saying|that says|which says|with(?: the)?(?: text| words)?|called|named|titled|to|that) (.+)$",
                    rest, re.I)
    if not said or re.match(r"(?:a|an|some) ", said.group(1), re.I):
        return None
    return _call("create_note", text=said.group(1).strip(" \"'“”"))


def file_intent(text: str, after_listing: bool = False,
                match_app: Optional[Callable[[str], Optional[str]]] = None) -> Optional[Call]:
    """The file action a request clearly asks for, or None."""
    original = " ".join(text.split()).rstrip(".!? ")
    original = _OPEN_FIRST.sub("", original)
    if _NOTE.match(_SHOW_AFTER.sub("", original)):  # only a note request; "find X and open it" must keep its tail
        original = _SHOW_AFTER.sub("", original)
    if note := _note(original):
        return note
    t = original.lower()
    if follow := _follow_up(t, after_listing):
        return follow
    # "Find and open my resume", "locate the budget sheet and open it": the newest match is opened.
    both = (re.fullmatch(r"(?:find|search for|look for|locate|get) and open (?:up )?(?P<name>.+)", t)
            or re.fullmatch(r"(?:find|search for|look for|locate) (?P<name>.+?) and open (?:it|that|that one)(?: up)?", t))
    if both and match_app:
        from agent.search_intents import exact_app  # imported here: that module imports this one

        spoken = re.sub(r"^the | (?:app|application)$", "", both.group("name").strip())
        if app := exact_app(spoken, match_app):
            return _call("open_application", name=app)
    if both and not re.search(r"\b(?:app|application|website|site|contact)$", both.group("name")):
        name = re.sub(r"^(?:my|the|a|an) |\s*\b(?:file|document|pdf)$", "", both.group("name").strip()).strip()
        name, folder = _take_folder(name)
        if name:
            return _call("open_file", query=_original(original, name), folder=folder)
    if compose_request(original):
        return None
    if created := _creation(t, original):
        return created
    if listed := _listing(t):
        return listed
    if found := _searching(t):
        return found
    opened = re.fullmatch(
        rf"open (?:up )?(?:my |the )(?P<name>(?:[\w'-]+ ){{0,4}}?(?:resume|cv|report|assignment|invoice|"
        rf"certificate|marksheet|syllabus|timetable|thesis|proposal|pdf|spreadsheet|presentation)|[\w' -]+? file)", t)
    if opened:
        return _call("open_file", query=re.sub(r"\s*\b(?:file|pdf)$", "", opened.group("name")) or opened.group("name"))
    return None
