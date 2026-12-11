"""Streams one conversational turn as events, choosing the fastest safe path.

instant   simple commands run straight away, with no model call
weather   forecast service, no model call
search    web evidence summarised by a model that has NO tools, so text on a web
          page cannot call a tool while it is being read
chat      streamed straight from the model
act       the existing tool-using agent, with its approval and ledger safeguards
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from agent import live, memory_intents, router, search_intents, sending, web
from agent.file_intents import file_intent
from agent.operator import operate
from agent.persona import build_chat_prompt, build_research_prompt
from config.settings import settings
from storage import memory as remembered
from storage.memory import default_memory_store
from storage.tasks import TaskStatus
from tools import browsing, files, hands, messaging
from tools.overlay import overlay

logger = logging.getLogger(__name__)

Event = Dict[str, Any]

_FAILURE = "I'm afraid that step failed. The details are in my log."
# Conversations where we asked "which city?" and are waiting for the answer.
_awaiting_city: Dict[str, bool] = {}
# The place last asked about, so "and tomorrow?" keeps meaning the same city.
_last_city: Dict[str, str] = {}
_last_route: Dict[str, str] = {}
_failed_messages: Dict[str, tuple] = {}      # conversation -> (the message request, when it failed)
# How many stored turns belong to the topic now being discussed.
_topic_turns: Dict[str, int] = {}
# The prompt and partial answer of a reply that was cut off while being written.
_unfinished: Dict[str, tuple] = {}
# Agent runs keep going if the user interrupts, so an action is never cut in half.
_running_actions: set = set()

# Told verbatim: a small model repeats itself and sometimes refuses.
_JOKES = (
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "Why don't scientists trust atoms? Because they make up everything.",
    "I told my computer I needed a break, and it froze.",
    "Why did the scarecrow win an award? He was outstanding in his field.",
    "There are ten kinds of people: those who understand binary, and those who do not.",
    "Why did the developer go broke? He used up all his cache.",
    "I would tell you a UDP joke, but you might not get it.",
    "Why was the maths book unhappy? It had too many problems.",
    "What do you call a fish with no eyes? A fsh.",
    "Why don't skeletons argue? They haven't the stomach for it.",
    "I asked the librarian for a book on paranoia. She whispered that it was right behind me.",
    "Why did the bicycle fall over? It was two tired.",
    "Parallel lines have so much in common. A pity they will never meet.",
    "Why did the coffee file a police report? It got mugged.",
    "A SQL query walks into a bar, approaches two tables and asks, may I join you?",
)
_jokes_told: List[str] = []
# A screen action waiting for a yes, and an app that turned out not to be installed.
_pending_ui: Dict[str, Dict[str, Any]] = {}
_missing_app: Dict[str, tuple] = {}
_last_app: Dict[str, str] = {}
_CONFIRM_SECONDS = 60
_SCROLL_SEGMENTS = 48      # about two minutes of slow scrolling
_YES = re.compile(r"(?:(?:yes|yeah|yep|sure|ok|okay)[,. ]*)?(?:yes|yeah|yep|confirm(?:ed)?|proceed|go ahead|do it|"
                  r"approve(?:d)?)(?: please)?[.! ]*", re.I)
_NO = re.compile(r"(?:no|nope|cancel(?: that| it)?|don'?t(?: do it)?|stop|never ?mind)[.! ]*", re.I)
_WEB_YES = re.compile(
    r"(?:(?:yes|yeah|sure|ok|okay)(?: please)?[,. ]*)?(?:yes|yeah|sure|ok|okay|please do|do it|go ahead|"
    r"open it|(?:open )?(?:it )?(?:in|on) (?:the |my )?(?:browser|web(?:site)?))(?: please)?[.! ]*", re.I)
_SAYS_INSTALLED = re.compile(r"\b(?:installed|(?:on|in) (?:the |my )?dock|i (?:do )?have (?:it|that|the app)|"
                             r"it(?:'s| is) there)\b", re.I)
_SCREEN_TOOLS = {"ui_click", "ui_type", "ui_key", "ui_scroll", "ui_look"}
# Spoken WhatsApp requests: typed into the chat, read back, and sent only on a yes.
_MESSAGE_TOOLS = {"whatsapp_message", "whatsapp_intro", "whatsapp_write"}
_FILE_TOOLS = {"search_files", "list_folder", "open_result", "reveal_result", "open_file",
               "create_file", "create_folder"}
# Instant actions only the voice path needs, so they stay out of the agent's tool list.
_LOCAL_TOOLS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "list_folder": files.list_folder,
    "open_result": files.open_result,
    "reveal_result": files.reveal_result,
    "list_installed_apps": lambda: {"success": True, "apps": router.installed_apps()},
    "find_contact": messaging.find_contact,
    "find_app": lambda name: search_intents.found_app(name, router.match_app),
    "ui_click": hands.click,
    "ui_type": hands.type_words,
    "ui_key": hands.press_keys,
    "ui_scroll": hands.scroll,
    "ui_look": hands.describe,
}


_ABOUT_ME = ("I am JARVIS, your assistant on this Mac. I can open apps and files, search the web, "
             "use the screen, set reminders, remember things for you, and send WhatsApp messages you approve.")


def _tell_joke() -> str:
    if len(_jokes_told) >= len(_JOKES):
        _jokes_told.clear()
    joke = random.choice([j for j in _JOKES if j not in _jokes_told])
    _jokes_told.append(joke)
    return joke


def _spoken_files(items: List[Dict[str, str]], limit: int = 4) -> str:
    listed = [f"{lead} {item['name'].replace('_', ' ')}, in {item['folder']}."
              for lead, item in zip(("First:", "Second:", "Third:", "Fourth:"), items[:limit])]
    return " ".join(listed)


def _say(text: str, quiet: bool = False) -> Event:
    """A piece of the reply. A quiet one is shown but not spoken, so listening carries on."""
    event: Event = {"type": "delta", "text": text + " "}
    if quiet:
        event["quiet"] = True
    return event


def _close_screen(state: str, text: str = "", conv: str = "", ticket: Optional[int] = None) -> Event:
    """End a stretch of computer use, on screen and in the app. state: done, waiting or stopped."""
    # In computer mode the screen stays lit, awaiting the next step.
    lit = "ready" if state == "done" and conv and live.current(conv) else state
    overlay.end(lit, text, ticket)
    return {"type": "control", "state": state, "text": text}


def _mode(conv: str) -> Event:
    session = live.current(conv)
    return {"type": "mode", "continuous": bool(session), "app": session.app if session else ""}


def _return_pointer(home: List[float]) -> None:
    time.sleep(0.3)      # long enough for the scroll being stopped to have ended
    hands.release_pointer(home)


def _named_app(name: str) -> str:
    """The app with exactly this name or nickname. Quitting on a likeness could lose work."""
    app = router.match_app(name)
    plain = name.strip().lower()
    return app if app and (app.lower() == plain or router._ALIASES.get(plain) == app) else ""


def _perform(step: Dict[str, Any], session: live.Session) -> Dict[str, Any]:
    """One computer-mode step. Runs in a worker thread."""
    app, action = session.app, step["do"]
    session.choices = []      # whatever was offered, this step moves on from it
    if action in ("choose", "click", "close_tab") or (action == "key" and step["keys"] != "return"):
        session.pending_search = False      # the cursor may have left the search box
    if action == "choose":
        result = browsing.choose(step.get("name", ""), app, step.get("position", 0), step.get("kind", ""))
        if result.get("no_chooser") and step.get("loose"):
            result = browsing.choose(f"{step['name']} profile".strip(), app)
        session.choices = result.get("choices", [])
        session.names = result.get("names", session.names)
    elif action == "search":
        result = browsing.search(step["query"], app)
        if result["success"]:
            session.searched, session.pending_search = True, False
    elif action == "type":
        session.pending_search = False
        result = browsing.type_text(step["text"], app) if session.browsing else hands.type_words(step["text"], app)
        if result["success"]:
            session.pending_search = bool(result.get("search_box"))
    elif action == "submit":
        result = browsing.submit(app)
        if result["success"]:
            session.searched, session.pending_search = session.browsing, False
    elif action == "result":
        # Return is pressed only while the search box typed into still has the cursor.
        if session.pending_search and not hands.is_search_field(hands.focused_field(app)):
            session.pending_search = False
        if session.pending_search:     # typed words are searched for before choosing a result
            sent = browsing.submit(app)
            if not sent["success"]:
                return sent
            session.searched, session.pending_search = True, False
        result = browsing.open_result(step.get("name", ""), app, step.get("position", 0))
        if result.get("not_found"):
            if click := step.get("click"):
                result = hands.click(**{**click, "app": app})
            elif site := router.website_for(step.get("name", "")):
                result = _perform({"do": "site", "name": step["name"], "url": site}, session)
        if result["success"]:
            session.searched = False
    elif action == "site":
        if hands.stopped():
            return {"success": False, "code": "stopped", "error": "Stopped."}
        session.app = browser = browsing.default_browser()
        result = browser_open(step["url"])
        if result["success"]:
            session.searched = session.pending_search = False
            browsing.wait_until_ready(browser)
            result = {"success": True, "message": f"Opened {step['name']}."}
    elif action == "key":
        result = hands.press_keys(step["keys"], app)
        if result["success"] and step["keys"] == "cmd+t":
            session.searched = session.pending_search = False
            result = {**result, "message": "Opened a new tab."}
        elif result["success"] and step["keys"] == "cmd+w":
            result = {**result, "message": "Closed the tab."}
    elif action == "close_tab":
        result = browsing.close_tab(step["name"], app)
        if result["success"]:
            session.searched = session.pending_search = False
    elif action == "click":
        result = hands.click(**{**{k: v for k, v in step.items() if k != "do"}, "app": app})
    else:
        result = hands.scroll(step.get("direction", "down"), app)
    return result


def browser_open(url: str) -> Dict[str, Any]:
    from tools import browser

    result = browser.open_website(url)
    return result if result.get("success") else {"success": False, "error": result.get("error") or "That did not open."}


def describe_result(tool: str, args: Dict[str, Any], result: Dict[str, Any]) -> str:
    """A short spoken confirmation for an instant command."""
    title = settings.user_title
    payload = result.get("result")
    if isinstance(payload, dict):
        ok = result.get("success") and payload.get("success", True) is not False
    else:
        ok = result.get("success")
    if not ok:
        error = (payload.get("error") if isinstance(payload, dict) else None) or result.get("error")
        # These errors are already whole sentences meant for the user.
        if error and (tool in _SCREEN_TOOLS or (isinstance(payload, dict) and payload.get("missing"))):
            return str(error)
        return f"I could not do that, {title}. {error or ''}".strip()
    if tool == "search_files":
        count = payload["count"]
        if not count:
            return f"I found nothing matching that, {title}."
        inside = " that mention it" if payload.get("by_contents") else ""
        found = f"I found {count} {'item' if count == 1 else 'items'}{inside}. {_spoken_files(payload['files'])}"
        return f"{found} Say open the first one, or show it in Finder."
    if tool == "list_folder":
        count = payload["count"]
        if not count:
            return f"Your {payload['folder']} folder is empty."
        names = ", ".join(i["name"].replace("_", " ") for i in payload["files"][:5])
        return (f"Your {payload['folder']} folder has {count} {'item' if count == 1 else 'items'}. "
                f"The most recent: {names}.")
    if tool == "list_installed_apps":
        apps = payload["apps"]
        return f"You have {len(apps)} apps installed, including {', '.join(apps[:12])}. Ask me to open any of them."
    if tool == "get_local_time":
        return f"It is {payload['readable_time'][:5].lstrip('0')} {payload['readable_time'][-2:]} on {payload['readable_date']}."
    if tool == "calculate":
        value = int(payload) if isinstance(payload, float) and payload.is_integer() else round(payload, 6)
        return f"That makes {value}."
    if tool == "get_system_status":
        power = payload.get("battery_percent")
        charging = " and charging" if payload.get("charging") else ""
        return (f"Battery is at {power} percent{charging}. Processor load {payload.get('cpu_load_percent')} percent, "
                f"memory {payload.get('memory_used_percent')} percent, with {payload.get('disk_free_gb')} gigabytes free.")
    if tool == "create_reminder":
        return f"I will remind you to {args['text'][0].lower() + args['text'][1:]} {args['due_time']}."
    fixed = {
        # Read back, so a fact saved unasked (or misheard) never goes in silently.
        "remember": ((str(payload["message"]) if isinstance(payload, dict) and payload.get("replaced")
                      else f"Noted, {title}.") + f" {remembered.spoken(args.get('fact', ''))}"),
        "open_application": str(payload.get("message", "")).replace("Opened", "Opening") if isinstance(payload, dict) else "Opening it.",
        "play_music": "Playing your music.",
        "pause_music": "Music paused.",
        "resume_music": "Resuming.",
        "stop_music": "Music stopped.",
        "open_website": "It's on your screen.",
        "lock_screen": "Locking up.",
        "run_protocol": f"The {args.get('name')} protocol is complete.",
        "open_folder": f"Opening your {args.get('name')} folder.",
    }
    if tool in fixed:
        return fixed[tool]
    if isinstance(payload, dict) and payload.get("message"):
        return str(payload["message"])
    return f"Done, {title}."


class Brain:
    def __init__(self, client: Any, registry_factory: Callable[[], Any],
                 runtime_factory: Callable[..., Any], conversations: Any, tasks: Any,
                 approvals: Any, facts: List[str], protocols: List[str],
                 system_prompt: str, memory: Any = None) -> None:
        self.client = client
        self.memory = memory or default_memory_store
        self.registry_factory = registry_factory
        self.runtime_factory = runtime_factory
        self.conversations = conversations
        self.tasks = tasks
        self.approvals = approvals
        self.facts = facts
        self.protocols = protocols
        self.system_prompt = system_prompt
        # Earlier turns this request may see. Empty when it opens a new topic.
        self.context: List[Dict[str, Any]] = []

    # -- helpers ------------------------------------------------------------
    def _history(self, conv: str) -> List[Dict[str, Any]]:
        history = self.conversations.get_bounded_history(conversation_id=conv, max_turns=4, max_chars=3000)
        return [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")]

    def _select_context(self, request: str, conv: str, heard: Optional[str]) -> None:
        """Share history only with requests that continue it."""
        recent = self._history(conv)
        if heard is not None and recent and recent[-1]["role"] == "assistant":
            # The user cut the last reply off: they only know what they heard.
            recent[-1] = {"role": "assistant", "content": f"{heard.strip()} (interrupted here)"}
        if not router.is_followup(request, recent):
            self.context = []
            _topic_turns[conv] = 0
            return
        turns = 4 if router.refers_further_back(request) else max(1, _topic_turns.get(conv, 4))
        starts = [i for i, m in enumerate(recent) if m["role"] == "user"]
        self.context = recent[starts[-min(turns, len(starts))]:] if starts else recent

    def _remember_turn(self, conv: str, user: str, reply: str) -> None:
        if reply.strip():
            _topic_turns[conv] = _topic_turns.get(conv, 0) + 1
            self.conversations.append_turn(conv, [
                {"role": "user", "content": user}, {"role": "assistant", "content": reply.strip()}])

    def _approval_waiting(self, conv: str) -> bool:
        for task in self.tasks.list_tasks(status=TaskStatus.WAITING_FOR_APPROVAL, conversation_id=conv, limit=5):
            action_id = task.metadata.get("pending_action_id")
            action = self.approvals.get_pending_action(action_id) if action_id else None
            if action and not action.is_expired() and action.status.value == "pending":
                return True
        return False

    def _home_city(self) -> Optional[str]:
        for fact in reversed(self.facts):
            match = re.search(r"\b(?:live[sd]? in|based in|moved to|home(?: city| town)? is|city is|from)\s+([A-Z][A-Za-z .'-]+?)(?:[.,]|$)", fact)
            if match:
                return match.group(1).strip()
        return None

    # -- the turn -------------------------------------------------------------
    async def respond(self, text: str, conv: str, heard: Optional[str] = None) -> AsyncIterator[Event]:
        # A message waiting to be sent is used by this reply or not at all.
        held = sending.take(conv)
        if held and not sending.is_yes(text) and not sending.is_no(text):
            logger.warning("A waiting message was dropped unsent by the reply %r", text[:60])
        if held and sending.is_yes(text):
            async for event in self._send_held(held, conv, text):
                yield event
            return
        if held and sending.is_no(text):
            async for event in self._cancel_held(held, conv, text):
                yield event
            return

        if self._approval_waiting(conv):
            self.context = self._history(conv)
            async for event in self._act(text, conv):
                yield event
            return

        request = router.clean_request(text)

        pending = _pending_ui.pop(conv, None)
        if pending and not _YES.fullmatch(request):
            overlay.end("hide")
        if pending and time.monotonic() < pending["expires"]:
            if _YES.fullmatch(request):
                async for event in self._confirmed(pending, conv, text):
                    yield event
                return
            if _NO.fullmatch(request):
                reply = f"Cancelled, {settings.user_title}."
                self._remember_turn(conv, text, reply)
                yield _say(reply)
                return

        if call := memory_intents.memory_intent(request, self.facts):
            self.context = []
            async for event in self._instant(request, conv, text, calls=[call]):
                yield event
            return
        # "Message my project partner" names whoever the user said that is.
        request = self._with_people(request)

        mode = live.mode_command(request)
        if mode == "on" or (mode == "off" and live.current(conv)):
            async for event in self._switch_mode(mode, conv, text):
                yield event
            return
        profile = live.profile_step(request)
        if live.current(conv) is None and profile and not profile.get("loose"):
            live.start(conv, browsing.default_browser())      # choosing a profile is a step on screen
        if (session := live.current(conv)) and (steps := live.parse(request, session)):
            self.context = []
            async for event in self._live(steps, conv, text, session):
                yield event
            return

        # Left to the model, "I don't see the message" gets a made-up answer.
        failed = _failed_messages.pop(conv, None)
        if failed and time.monotonic() - failed[1] < 180 and router.missed_message(request, failed[0]) \
                and not router.message_intent(request) and not router.send_intent(request):
            yield _say("That message was not typed or sent. Trying again.")
            async for event in self._message(failed[0], conv, text):
                yield event
            return

        said_before = [m["content"] for m in self._history(conv) if m["role"] == "user"]
        if message := router.message_follow_up(request, said_before):
            self.context = []
            async for event in self._message(message, conv, text):
                yield event
            return

        if follow := self._app_follow_up(request, conv):
            self.context = []
            async for event in self._instant(request, conv, text, calls=[follow]):
                yield event
            return

        if router.is_resume(request):
            async for event in self._resume(conv, text, heard):
                yield event
            return

        if _awaiting_city.pop(conv, False) and router.looks_like_place(request):
            city = re.sub(r"^(?:in|at|for)\s+", "", request.rstrip(".!?"), flags=re.I)
            async for event in self._weather(f"weather in {city}", conv, text):
                yield event
            return

        if _last_route.get(conv) == "message" and sending.is_yes(text):
            reply = f"Nothing is waiting to be sent, {settings.user_title}. Ask me to write the message again."
            self._remember_turn(conv, text, reply)
            yield _say(reply)
            return

        if _last_route.get(conv) == "joke" and re.fullmatch(
                r"(?:(?:yes|please),? )?(?:another|one more|more|next)(?: one)?(?: please)?[?.! ]*", request, re.I):
            self.context = []
            async for event in self._instant(request, conv, text, calls=[{"tool": "tell_joke", "args": {}}]):
                yield event
            return

        # "Open it" only means a file straight after one was listed or made.
        if _last_route.get(conv) == "files" and (found := file_intent(request, after_listing=True, match_app=router.match_app)):
            self.context = []
            async for event in self._instant(request, conv, text, calls=[found]):
                yield event
            return

        if _last_route.get(conv) == "weather" and router.is_weather_followup(request):
            async for event in self._weather(request, conv, text, followup=True):
                yield event
            return

        self._select_context(request, conv, heard)

        tasks = None
        if router.operate_request(request, router.match_app):
            tasks = [router.Task("operate", request)]
        elif router.fast_intents(request, self.protocols):
            tasks = [router.Task("instant", request)]
        if tasks is None or (tasks[0].kind == "instant" and len(router.fast_intents(request, self.protocols)) == 1):
            tasks = router.breakdown(request, self.protocols) or tasks
        if tasks is None and router.compose_request(request):
            tasks = [router.Task("compose", request)]

        if tasks is None and live.current(conv) and live.looks_like_command(request):
            # A step that was not understood must not turn into a web search for its words.
            reply = f"I heard “{request.rstrip('.!')}” and could not turn it into a step. Please say it again."
            self._remember_turn(conv, text, reply)
            yield _say(reply)
            return

        if tasks is None:
            route = router.classify(request)
            wants_search = route == "search"
            if route == "search" and self.context:
                tasks = [router.Task("search", await self._standalone(request, conv))]
            elif self.context and _last_route.get(conv) == "search" and router.continues_lookup(request):
                tasks = [router.Task("search", await self._standalone(request, conv))]
            elif route == "plan" and not router.is_compound(request):
                yield {"type": "status", "text": "Thinking it through"}
                tasks = [await self._decide(request, conv)]
            elif route == "plan":
                yield {"type": "status", "text": "Thinking it through"}
                tasks = await self._plan(request, conv)
                # A factual follow-up must be looked up, not answered from stale memory.
                if len(tasks) == 1 and tasks[0].kind == "chat" and (wants_search or router.is_factual(request)):
                    tasks = [router.Task("search", await self._standalone(request, conv))]
            else:
                tasks = [router.Task(route, request)]

        if len(tasks) > 1:
            yield {"type": "plan", "steps": [{"kind": t.kind, "text": t.text} for t in tasks]}

        shared = self.context
        for number, task in enumerate(tasks, 1):
            if len(tasks) > 1:
                # Each part of a multi-part request only sees history it refers to.
                self.context = shared if router.is_followup(task.text, shared) else []
            if len(tasks) > 1:
                yield {"type": "step", "number": number}
            handler = {"instant": self._instant, "act": self._act, "chat": self._chat,
                       "weather": self._weather, "search": self._search, "news": self._news,
                       "compose": self._compose, "operate": self._operate}[task.kind]
            # A single task is stored in the user's own words, not the planner's.
            said = text if len(tasks) == 1 else task.text
            try:
                async for event in handler(task.text, conv, said):
                    yield event
                    if event.get("type") == "approval":
                        return  # later steps wait until the user decides
            except Exception:
                logger.exception("Step failed (%s)", task.kind)
                yield _say(_FAILURE)

    async def _instant(self, request: str, conv: str, said: str,
                       calls: Optional[List[router.Call]] = None) -> AsyncIterator[Event]:
        calls = calls or router.fast_intents(request, self.protocols) or []
        if len(calls) == 1 and calls[0]["tool"] in _MESSAGE_TOOLS:
            async for event in self._message(calls[0], conv, said):
                yield event
            return
        looked_up = None
        if len(calls) == 1 and calls[0]["tool"] == "find_contact" and search_intents.may_be_public(request):
            # "Find Apple's phone number": with no such contact, it is a question for the web.
            looked_up = await asyncio.to_thread(_LOCAL_TOOLS["find_contact"], **calls[0]["args"])
            if looked_up.get("unknown"):
                async for event in self._search(request, conv, said):
                    yield event
                return
        yield {"type": "route", "route": "instant"}
        tools = {c["tool"] for c in calls}
        if tools == {"repeat_last"}:
            last = next((m["content"] for m in reversed(self._history(conv)) if m["role"] == "assistant"), "")
            yield _say(last or f"I have not said anything yet, {settings.user_title}.")
            return
        if tools == {"introduce_self"}:
            # Fixed words: asked about itself, the small model recites its instructions.
            self._remember_turn(conv, said, _ABOUT_ME)
            yield _say(_ABOUT_ME)
            return
        if tools == {"tell_joke"}:
            joke = _tell_joke()
            _last_route[conv] = "joke"
            self._remember_turn(conv, said, joke)
            yield _say(joke)
            return
        _last_route[conv] = "files" if tools & _FILE_TOOLS else "instant"
        registry, replies, opened = None, [], ""
        on_screen = False
        working_in = ""       # where computer mode should carry on
        task = ticket = None
        try:
            for call in calls:
                # "Open Notes and type hello": the typing belongs in the app just opened.
                if call["tool"] in _SCREEN_TOOLS and opened and "app" not in call["args"]:
                    call = {"tool": call["tool"], "args": {**call["args"], "app": opened}}
                if call["tool"] in _SCREEN_TOOLS and not on_screen:
                    on_screen = True
                    task = hands.claim()
                    ticket = await asyncio.to_thread(overlay.begin, call["args"].get("app", ""))
                    yield {"type": "control", "state": "start", "app": call["args"].get("app", "")}
                if local := self._own_tools().get(call["tool"]) or _LOCAL_TOOLS.get(call["tool"]):
                    payload = looked_up or await asyncio.to_thread(local, **call["args"])
                    result = {"success": payload.get("success"), "result": payload, "error": payload.get("error")}
                else:
                    registry = registry or self.registry_factory()
                    result = await registry.execute_async(call["tool"], call["args"])
                payload = result.get("result")
                ok = bool(result.get("success")) and not (isinstance(payload, dict) and payload.get("success") is False)
                yield {"type": "tool", "tool": call["tool"], "args": call["args"], "ok": ok}
                reply = describe_result(call["tool"], call["args"], result)
                details = payload if isinstance(payload, dict) else {}
                if call["tool"] in ("open_application", "quit_application"):
                    _last_app[conv] = call["args"]["name"]
                    opened = call["args"]["name"] if ok and call["tool"] == "open_application" else ""
                if details.get("missing"):
                    _missing_app[conv] = (details["missing"], details.get("website"))
                if ok and call["tool"] == "open_website":
                    working_in = browsing.default_browser()
                elif ok and call["tool"] in _SCREEN_TOOLS - {"ui_look"}:
                    working_in = details.get("app") or call["args"].get("app", "")
                elif opened and (live.current(conv) or hands.is_browser(opened)):
                    working_in = opened
                if details.get("requires_confirmation"):
                    replies.append(self._ask(conv, details["action"], reply))
                    self._remember_turn(conv, said, " ".join(replies))
                    if on_screen:
                        on_screen = False
                        yield _close_screen("waiting", ticket=ticket)
                    yield _say(replies[-1])
                    yield {"type": "approval"}
                    return
                if call["tool"] == "open_application" and ok and call["args"]["name"].lower() not in request.lower():
                    yield {"type": "corrected", "text": f"Heard as {call['args']['name']}"}
                replies.append(reply)
                if call["tool"] in _SCREEN_TOOLS:
                    yield {"type": "control", "state": "step", "text": reply, "ok": ok}
                yield _say(reply)
                # Later screen steps assume this one worked.
                if call["tool"] in _SCREEN_TOOLS and not ok:
                    on_screen = False
                    yield _close_screen("stopped", ticket=ticket)
                    break
            if working_in:
                live.start(conv, working_in)
                yield _mode(conv)
            if on_screen:
                on_screen = False
                yield _close_screen("done", conv=conv, ticket=ticket)
        finally:
            if on_screen:  # interrupted part way
                hands.halt(task)
                overlay.end("stopped", ticket=ticket)
        self._remember_turn(conv, said, " ".join(replies))

    def _own_tools(self) -> Dict[str, Callable[..., Dict[str, Any]]]:
        """Instant actions that answer from this user's memory."""
        return {"recall_memory": lambda **args: memory_intents.recall(self.facts, **args),
                "forget_memory": lambda phrase: memory_intents.forget(self.memory, phrase)}

    def _with_people(self, request: str) -> str:
        """Put the name in place of "my project partner" in a message request."""
        if not self.facts or not re.search(r"\b(?:message|text|send|tell|whats ?app|ping|let|introduc\w*)\b",
                                           request, re.I):
            return request
        for found in re.finditer(r"\bmy ((?:[a-z]+ ){0,3}[a-z]+)", request, re.I):
            words = found.group(1).split()
            for size in range(len(words), 0, -1):
                relation = " ".join(words[:size])
                if name := remembered.person_for(relation, self.facts):
                    candidate = request[:found.start()] + name + request[found.start(1) + len(relation):]
                    # Only where the relation is who the message goes to: never in its words,
                    # and never in a question that would send the name to a web search.
                    call = router.send_intent(candidate) or router.message_intent(candidate)
                    if call and call["args"].get("contact", "").lower() == name.lower():
                        return candidate
                    return request
        return request

    async def _write_message(self, name: str, brief: str) -> str:
        """A short message written by the model from the user's brief. Shown in full before sending."""
        messages = [
            {"role": "system", "content": f"You write one short WhatsApp message that the user will send to {name}. "
                                          "Write it in the user's own voice, in one to three plain sentences. "
                                          "Reply with only the message: no quotation marks, no placeholders in "
                                          "brackets, no signature and no explanation."},
            {"role": "user", "content": f"Write a message to {name}, {brief}."},
        ]
        try:
            pieces = [piece async for piece in self.client.stream_chat(messages, options={"num_predict": 160})]
        except Exception:
            logger.warning("Could not write the message", exc_info=True)
            return ""
        text = "".join(pieces).split("</think>")[-1]
        # A placeholder such as [your name] means the model did not finish the job.
        return "" if re.search(r"[\[\]{}<>]", text) else text

    async def _message(self, call: router.Call, conv: str, said: str) -> AsyncIterator[Event]:
        """Type a WhatsApp message into the contact's chat, read it back and wait for a yes."""
        yield {"type": "route", "route": "act"}
        _last_route[conv] = "message"
        title = settings.user_title
        tool, args = call["tool"], call["args"]
        contact = str(args.get("contact", "")).strip()
        if contact.lower().startswith("my "):
            reply = (f"I do not know who your {contact[3:]} is yet, {title}. "
                     f"Tell me their name, and I will remember it.")
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        yield {"type": "status", "text": f"Finding {contact}"}
        found = await asyncio.to_thread(messaging.resolve_contact, contact)
        if not found.get("success"):
            reply = found.get("error") or f"I could not find {contact}."
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        name, number = found["name"], found["number"]
        if tool == "whatsapp_intro":
            text = sending.introduction(name, remembered.user_name(self.facts))
        elif tool == "whatsapp_write":
            yield {"type": "status", "text": f"Writing to {name}"}
            text = await self._write_message(name, str(args.get("brief", "")))
        else:
            text = str(args.get("message", ""))
        text = sending.clean_text(text)
        if not text:
            reply = f"I could not write that message properly, {title}, so I have not typed anything."
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        task, ticket, on_screen = hands.claim(), None, True
        try:
            ticket = await asyncio.to_thread(overlay.begin, hands.WHATSAPP, f"Writing to {name}")
            yield {"type": "control", "state": "start", "app": hands.WHATSAPP}
            result = await asyncio.to_thread(hands.prepare_whatsapp_draft, name, number, text)
            ok = bool(result.get("success"))
            yield {"type": "tool", "tool": "whatsapp_draft", "args": {"contact": name}, "ok": ok}
            on_screen = False
            if not ok:
                _failed_messages[conv] = (call, time.monotonic())
                reply = result.get("error") or "I could not type the message. Nothing was sent."
                yield _close_screen("stopped", reply, ticket=ticket)
                self._remember_turn(conv, said, reply)
                yield _say(reply)
                return
            typed = result["draft"]
            sending.hold(conv, name, number, typed)
            yield _close_screen("waiting", ticket=ticket)
        finally:
            if on_screen:  # interrupted part way
                hands.halt(task)
                overlay.end("stopped", ticket=ticket)
        # Never "send it" or "yes" here: the microphone would hear it as an answer.
        # Said first, so it is never heard as part of the message.
        note = "I replaced an unsent draft that was there. " if result.get("replaced_draft") else ""
        reply = f"{note}I have written this to {name} in WhatsApp: {typed} Shall I send this?"
        self._remember_turn(conv, said, reply)
        yield _say(reply)
        yield {"type": "approval", "kind": "message"}

    async def _send_held(self, held: Dict[str, Any], conv: str, said: str) -> AsyncIterator[Event]:
        """Send the one message the user has just approved, after checking it again."""
        yield {"type": "route", "route": "act"}
        _last_route[conv] = "message"
        if held["expired"]:
            reply = f"That message waited too long, so I did not send it, {settings.user_title}. Ask me again."
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        task, ticket, on_screen = hands.claim(), None, True

        def send() -> Dict[str, Any]:
            # Recorded in the worker thread, which runs on even if the reply is interrupted.
            try:
                outcome = hands.send_whatsapp_draft(held["contact"], held["number"], held["text"])
            except Exception:
                logger.warning("Sending failed", exc_info=True)
                outcome = {"success": False, "error": hands.UNCONFIRMED}
            said_back = outcome.get("message") if outcome.get("success") else outcome.get("error")
            self._remember_turn(conv, said, said_back or "Nothing was sent.")
            return outcome

        try:
            ticket = await asyncio.to_thread(overlay.begin, hands.WHATSAPP, "Sending")
            yield {"type": "control", "state": "start", "app": hands.WHATSAPP}
            result = await asyncio.to_thread(send)
            ok = bool(result.get("success"))
            reply = (result.get("message") if ok else result.get("error")) or "Nothing was sent."
            yield {"type": "tool", "tool": "whatsapp_send", "args": {"contact": held["contact"]}, "ok": ok}
            yield {"type": "control", "state": "step", "text": reply, "ok": ok}
            on_screen = False
            yield _close_screen("done" if ok else "stopped", conv=conv, ticket=ticket)
        finally:
            if on_screen:  # interrupted part way
                hands.halt(task)
                overlay.end("stopped", ticket=ticket)
        yield _say(reply)

    async def _cancel_held(self, held: Dict[str, Any], conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "act"}
        _last_route[conv] = "instant"
        cleared = {"success": False}
        if not held["expired"]:
            hands.claim()
            cleared = await asyncio.to_thread(hands.clear_whatsapp_draft, held["contact"], held["number"],
                                              held["text"])
        extra = " I have cleared the message box." if cleared.get("success") else ""
        reply = f"Cancelled, {settings.user_title}. Nothing was sent.{extra}"
        self._remember_turn(conv, said, reply)
        yield _say(reply)

    def _app_follow_up(self, request: str, conv: str) -> Optional[router.Call]:
        """Replies that only make sense after an app was just named."""
        missing = _missing_app.pop(conv, None)
        if missing:
            name, website = missing
            if website and _WEB_YES.fullmatch(request):
                return {"tool": "open_website", "args": {"url": website}}
            if _SAYS_INSTALLED.search(request):
                # Look again rather than argue.
                router.installed_apps(fresh=True)
                return {"tool": "open_application", "args": {"name": name}}
        name = _last_app.get(conv)
        if name and (found := re.fullmatch(r"(close|quit|exit|open|reopen) (?:it|that|that app|the app)(?: again)?[.! ]*",
                                           request, re.I)):
            if found.group(1).lower() in ("close", "quit", "exit"):
                return {"tool": "quit_application", "args": {"name": name}}
            if _last_route.get(conv) != "files":
                return {"tool": "open_application", "args": {"name": name}}
        return None

    def _ask(self, conv: str, action: Dict[str, Any], why: str, resume: Optional[Dict[str, Any]] = None) -> str:
        _pending_ui[conv] = {"action": action, "resume": resume, "expires": time.monotonic() + _CONFIRM_SECONDS}
        return f"{why} Say Jarvis confirm, or cancel."

    async def _confirmed(self, pending: Dict[str, Any], conv: str, said: str) -> AsyncIterator[Event]:
        """Carry out the one screen action the user has just approved."""
        yield {"type": "route", "route": "act"}
        tool, args = pending["action"]["tool"], pending["action"]["args"]
        resume = pending.get("resume")
        on_screen, task, ticket = True, hands.claim(), None
        try:
            ticket = await asyncio.to_thread(overlay.begin, args.get("app", ""), "Going ahead")
            yield {"type": "control", "state": "start", "app": args.get("app", "")}
            result = await asyncio.to_thread(_LOCAL_TOOLS[tool], **args, approved=True)
            yield {"type": "tool", "tool": tool, "args": args, "ok": bool(result["success"])}
            reply = result.get("message") or result.get("error") or "Done."
            self._remember_turn(conv, said, reply)
            yield {"type": "control", "state": "step", "text": reply, "ok": bool(result["success"])}
            on_screen = False
            if not (resume and result["success"]):
                yield _close_screen("done" if result["success"] else "stopped", conv=conv, ticket=ticket)
            yield _say(reply)
        finally:
            if on_screen:
                hands.halt(task)
                overlay.end("stopped", ticket=ticket)
        if resume and result["success"]:
            resume = {**resume, "done": [*resume["done"], f"pressed {args.get('label') or args.get('keys')} (approved)"]}
            async for event in self._operate(resume["goal"], conv, resume["goal"], resume=resume):
                yield event

    async def _operate(self, request: str, conv: str, said: str,
                       resume: Optional[Dict[str, Any]] = None) -> AsyncIterator[Event]:
        """A goal needing several visible steps inside an app."""
        spec = resume or router.operate_request(request, router.match_app)
        if not spec:
            async for event in self._act(request, conv, said):
                yield event
            return
        _last_route[conv] = "screen"
        if not resume:
            yield {"type": "route", "route": "act"}
        on_screen, task, ticket = True, hands.claim(), None
        try:
            ticket = await asyncio.to_thread(overlay.begin, spec["app"] or "")
            yield {"type": "control", "state": "start", "app": spec["app"]}
            yield {"type": "status", "text": f"Working in {spec['app'] or 'the app in front'}"}
            async for event in operate(self.client, spec["goal"], spec["app"], spec.get("done"),
                                       spec.get("remaining")):
                if event["type"] == "step":
                    yield {"type": "control", "state": "step", "text": event["text"], "ok": True}
                    yield {"type": "status", "text": event["text"]}
                    continue
                _last_app[conv] = event["app"] or spec["app"]
                on_screen = False
                if event["type"] == "confirm":
                    reply = self._ask(conv, event["action"], event["message"],
                                      {key: event[key] for key in ("goal", "app", "done", "remaining")})
                    self._remember_turn(conv, said, reply)
                    yield _close_screen("waiting", ticket=ticket)
                    yield _say(reply)
                    yield {"type": "approval"}
                    return
                if event["ok"] and (event["app"] or spec["app"]):
                    live.start(conv, event["app"] or spec["app"])
                    yield _mode(conv)
                yield _close_screen("done" if event["ok"] else "stopped", conv=conv, ticket=ticket)
                yield {"type": "tool", "tool": "operate_app", "args": {"app": event["app"]}, "ok": event["ok"]}
                self._remember_turn(conv, said, event["message"])
                yield _say(event["message"])
        finally:
            if on_screen:  # interrupted part way
                hands.halt(task)
                overlay.end("stopped", ticket=ticket)

    async def _switch_mode(self, mode: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "instant"}
        if mode == "on":
            session = live.start(conv, _last_app.get(conv) or browsing.default_browser())
            ticket = await asyncio.to_thread(overlay.begin, session.app, "Computer mode on")
            overlay.end("ready", "Listening for your first step", ticket)
            reply = f"Computer mode on, {settings.user_title}. Tell me each step."
        else:
            live.end(conv)
            overlay.end("hide")
            reply = f"Computer mode off, {settings.user_title}."
        yield _mode(conv)
        self._remember_turn(conv, said, reply)
        yield _say(reply)

    async def _slow_scroll(self, direction: str, app: str, outcome: Dict[str, Any]) -> AsyncIterator[Event]:
        """Scroll gently until the page ends. Cancelling the turn stops it at once."""
        end_of = "top" if direction == "up" else "end"
        yield {"type": "control", "state": "step", "text": f"Scrolling slowly to the {end_of}", "ok": True}
        home = await asyncio.to_thread(hands.pointer_home)
        if home is None:
            outcome.update(success=False, error="I cannot read the pointer.")
            return
        borrowed = True
        finished = False
        still = 0
        try:
            for segment in range(_SCROLL_SEGMENTS):
                result = await asyncio.to_thread(hands.glide, app, direction, home, segment > 0)
                if not result["success"]:
                    borrowed = result.get("code") != "taken_over"     # then the pointer is the user's
                    outcome.update(result)
                    finished = True
                    return
                # One still moment may only be the page loading more.
                still = 0 if result["moved"] else still + 1
                if still == 2:
                    outcome.update(success=True, message=f"Reached the {end_of} of the page.")
                    finished = True
                    return
                if session := outcome.get("session"):
                    session.touch()      # a long page must not let the mode lapse
            outcome.update(success=True, message="I have scrolled a long way, so I stopped there.")
            finished = True
        finally:
            if borrowed and finished:
                await asyncio.to_thread(hands.release_pointer, home)
            elif borrowed:
                # Interrupted: stop the scroll first, then hand the pointer back once it has
                # gone, without keeping everyone else waiting.
                hands.halt()
                asyncio.get_running_loop().run_in_executor(None, _return_pointer, home)

    async def _live(self, steps: List[Dict[str, Any]], conv: str, said: str,
                    session: live.Session) -> AsyncIterator[Event]:
        """Carry out computer-mode steps, quietly when they work."""
        yield {"type": "route", "route": "act"}
        session.touch()
        steps_to_do = [s for s in steps if s["do"] != "stop"]
        if not steps_to_do:
            hands.halt()
            overlay.end("ready", "Stopped. Listening for your next step")
            self._remember_turn(conv, said, "Stopped.")
            yield _say("Stopped.", quiet=True)
            return
        task = hands.claim()
        ticket = await asyncio.to_thread(overlay.begin, session.app)
        on_screen, done, failure = True, [], ""
        try:
            # A long scroll gives way to the next thing said; other steps finish first.
            yield {"type": "control", "state": "start", "app": session.app, "yields": False}
            for step in steps_to_do:
                if step.get("slow"):
                    # Only now does the next thing said interrupt; earlier steps finish first.
                    yield {"type": "control", "state": "start", "app": session.app, "yields": True}
                    result: Dict[str, Any] = {"session": session}
                    async for event in self._slow_scroll(step["direction"], session.app, result):
                        yield event
                else:
                    result = await asyncio.to_thread(_perform, step, session)
                if result.get("no_tab") and not step.get("explicit") and (app := _named_app(step["name"])):
                    on_screen = False
                    yield _close_screen("done", conv=conv, ticket=ticket)
                    call = {"tool": "quit_application", "args": {"name": app}}
                    async for event in self._instant(said, conv, said, calls=[call]):
                        yield event
                    return
                if result.get("requires_confirmation"):
                    reply = self._ask(conv, result["action"], result["error"])
                    self._remember_turn(conv, said, reply)
                    on_screen = False
                    yield _close_screen("waiting", ticket=ticket)
                    yield _say(reply)
                    yield {"type": "approval"}
                    return
                ok = bool(result.get("success"))
                message = result.get("message") or result.get("error") or "Done."
                yield {"type": "tool", "tool": f"computer_{step['do']}", "args": {"app": session.app}, "ok": ok}
                yield {"type": "control", "state": "step", "text": message, "ok": ok}
                if not ok:
                    failure = message
                    break
                done.append(message)
            session.touch()
            _last_app[conv] = session.app
            _last_route[conv] = "screen"
            yield _mode(conv)
            on_screen = False
            if failure:
                # Still in the mode, so the next instruction can put things right.
                overlay.end("ready", failure, ticket)
                yield {"type": "control", "state": "stopped", "text": failure}
            else:
                yield _close_screen("done", conv=conv, ticket=ticket)
        finally:
            if on_screen:  # interrupted part way
                hands.halt(task)
                overlay.end("ready", "Listening for your next step", ticket)
        reply = " ".join(done + ([failure] if failure else []))
        self._remember_turn(conv, said, reply)
        yield _say(failure, quiet=False) if failure else _say(reply, quiet=True)

    async def _compose(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        """Have the model write something, then save it as a new file."""
        yield {"type": "route", "route": "act"}
        spec = router.compose_request(request)
        if not spec:
            async for event in self._act(request, conv, said):
                yield event
            return
        yield {"type": "status", "text": f"Writing {spec['name']}"}
        messages = [
            {"role": "system", "content": "You write the contents of a file. Reply with only the file's "
                                          "content: no introduction, no explanation and no Markdown fences."},
            {"role": "user", "content": request},
        ]
        pieces = [piece async for piece in self.client.stream_chat(messages, options={"num_predict": 900})]
        content = "".join(pieces).split("</think>")[-1].strip()
        content = re.sub(r"^```[\w+-]*\n|\n?```$", "", content).strip()
        if not content:
            result = {"success": False, "error": "I had nothing to write."}
        else:
            result = await asyncio.to_thread(files.create_file, spec["name"], content, spec["folder"])
        _last_route[conv] = "files"
        yield {"type": "tool", "tool": "create_file", "args": {"name": spec["name"], "folder": spec["folder"]},
               "ok": bool(result["success"])}
        reply = (f"{result['message']} Say open it to read it." if result["success"]
                 else f"I could not save that, {settings.user_title}. {result['error']}")
        self._remember_turn(conv, said, reply)
        yield _say(reply)

    async def _decide(self, request: str, conv: str) -> router.Task:
        """Ask the model what kind of request the rules could not place."""
        try:
            data = await self.client.chat_json(
                router.route_messages(request, self.context), router.ROUTE_SCHEMA,
                options={"num_predict": 20})
            kind = data.get("type")
        except Exception:
            logger.warning("Could not decide on a route", exc_info=True)
            kind = None
        factual = router.is_factual(request)
        if kind not in ("search", "chat", "act", "news", "weather"):
            kind = "search" if factual else "chat"
        # A factual question must be looked up, not answered from stale memory.
        if kind in ("chat", "act") and factual:
            kind = "search"
        if kind == "search" and self.context:
            return router.Task("search", await self._standalone(request, conv))
        return router.Task(kind, request)

    async def _plan(self, request: str, conv: str) -> List[router.Task]:
        today = datetime.now().strftime("%A %d %B %Y")
        try:
            data = await self.client.chat_json(
                router.plan_messages(request, self.context, today), router.PLAN_SCHEMA,
                options={"num_predict": 250})
        except Exception:
            logger.warning("Planning failed; treating the request as one task", exc_info=True)
            return [router.Task("act", request)]
        return router.parse_plan(data, request)

    async def _standalone(self, request: str, conv: str) -> str:
        """Rewrite a follow-up such as "how old is he?" so it can be searched."""
        try:
            data = await self.client.chat_json(
                router.rewrite_messages(request, self.context), router.REWRITE_SCHEMA,
                options={"num_predict": 140})
            return str(data.get("question") or "").strip()[:300] or request
        except Exception:
            logger.warning("Could not rewrite a follow-up question", exc_info=True)
            return request

    async def _stream_model(self, messages: List[Dict[str, Any]], conv: str, said: str,
                            num_predict: int) -> AsyncIterator[Event]:
        spoken: List[str] = []
        finished = False
        try:
            async for piece in self.client.stream_chat(messages, options={"num_predict": num_predict}):
                spoken.append(piece)
                yield {"type": "delta", "text": piece}
            finished = True
            yield {"type": "delta", "text": " "}
        finally:
            # Keep what was said even if the user interrupted.
            if not finished and spoken:
                _unfinished[conv] = (messages, "".join(spoken))
            self._remember_turn(conv, said, "".join(spoken))

    async def _resume(self, conv: str, said: str, heard: Optional[str]) -> AsyncIterator[Event]:
        """Carry on with a reply that was interrupted. No tools are involved."""
        yield {"type": "route", "route": "resume"}
        held = _unfinished.pop(conv, None)
        if held:
            messages, partial = held
            partial = heard or partial
        else:
            history = self._history(conv)
            if len(history) < 2:
                yield _say(f"There is nothing for me to continue, {settings.user_title}.")
                return
            messages = [{"role": "system", "content": build_chat_prompt(self.facts, query=history[-2]["content"])},
                        history[-2]]
            partial = heard or history[-1]["content"]
        prompt = [*messages, {"role": "assistant", "content": partial},
                  {"role": "user", "content": "You were interrupted. Continue from exactly where you "
                                              "stopped, without repeating anything or commenting on it."}]
        async for event in self._stream_model(prompt, conv, said, 300):
            yield event

    async def _chat(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "chat"}
        _last_route[conv] = "chat"
        messages = [{"role": "system", "content": build_chat_prompt(self.facts, query=request)},
                    *self.context, {"role": "user", "content": request}]
        async for event in self._stream_model(messages, conv, said, 350):
            yield event

    async def _search(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "search"}
        _last_route[conv] = "search"
        query = re.sub(r"^(?:search(?: the web| online)?(?: for)?|look up|google|find out|(?:tell|give) me "
                       r"(?:(?:something|everything|more|a bit|information|details) )?(?:about|on))\s+", "",
                       router.plain_question(request), flags=re.I).rstrip("?.! ") or request
        yield {"type": "status", "text": f"Searching: {query}"}
        evidence, sources = await web.gather([query])
        if not evidence:
            reply = "I could not reach any search results just now. Please check the connection and try again."
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        yield {"type": "sources", "items": sources}
        yield {"type": "status", "text": f"Reading {len(sources)} sources"}
        messages = [
            {"role": "system", "content": build_research_prompt()},
            {"role": "user", "content": f"<web_results>\n{evidence}\n</web_results>\n\nQuestion: {request}"},
        ]
        async for event in self._stream_model(messages, conv, said, 260):
            yield event

    async def _news(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        """Headlines are read as published: a small model blends stories together."""
        yield {"type": "route", "route": "news"}
        _last_route[conv] = "news"
        topic = router.news_topic(request)
        yield {"type": "status", "text": f"Checking the news{f' on {topic}' if topic else ''}"}
        items = (await web.news_search(topic))[:3]
        if not items:
            reply = "I could not reach the news service just now."
        else:
            yield {"type": "sources", "items": [
                {"title": i.title, "url": i.url, "domain": i.title.rpartition(" - ")[2] or i.domain}
                for i in items]}
            headlines = [(i.title.rpartition(" - ")[0] or i.title).split(" | ")[0].rstrip(". ") for i in items]
            about = f" on {topic}" if topic else ""
            reply = f"Here are the top headlines{about}. " + " ".join(
                f"{lead} {headline}." for lead, headline in zip(("First:", "Next:", "And:"), headlines))
        self._remember_turn(conv, said, reply)
        yield _say(reply)

    async def _weather(self, request: str, conv: str, said: str,
                       followup: bool = False) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "weather"}
        _last_route[conv] = "weather"
        city, tomorrow = router.weather_request(request)
        if followup:
            city = city or _last_city.get(conv)
        city = city or self._home_city() or _last_city.get(conv)
        # The planner may drop "tomorrow" when rewording, so check the user's words too.
        tomorrow = tomorrow or "tomorrow" in said.lower()
        if not city:
            _awaiting_city[conv] = True
            reply = f"Which city, {settings.user_title}? You can also tell me to remember where you live."
            self._remember_turn(conv, said, reply)
            yield _say(reply)
            return
        yield {"type": "status", "text": f"Checking the weather in {city}"}
        result = await web.weather(city, tomorrow)
        if result.get("success"):
            _last_city[conv] = city
        reply = result.get("text") or result["error"]
        if result.get("sources"):
            yield {"type": "sources", "items": result["sources"]}
        self._remember_turn(conv, said, reply)
        yield _say(reply)

    async def _act(self, request: str, conv: str, said: str = "") -> AsyncIterator[Event]:
        yield {"type": "route", "route": "act"}
        _last_route[conv] = "act"
        yield {"type": "status", "text": "Working on it"}
        turns = sum(1 for m in self.context if m["role"] == "user")
        runtime = self.runtime_factory(client=self.client, registry=self.registry_factory(),
                                       max_rounds=8, system_prompt=self.system_prompt,
                                       max_history_turns=turns)
        run = asyncio.create_task(runtime.run(request, conversation_id=conv))
        _running_actions.add(run)
        run.add_done_callback(_running_actions.discard)
        result = await asyncio.shield(run)
        _topic_turns[conv] = _topic_turns.get(conv, 0) + 1
        needs_approval = result.status.startswith(("waiting_for_approval", "awaiting_approval"))
        for record in result.tool_records:
            payload = record.result.get("result")
            payload = payload if isinstance(payload, dict) else record.result
            needs_approval = needs_approval or bool(payload.get("requires_confirmation"))
            ok = bool(record.result.get("success")) and payload.get("success", True) is not False
            yield {"type": "tool", "tool": record.tool_name, "args": record.arguments, "ok": ok}
        reply = result.final_response.split("</think>")[-1].strip()
        if not reply:
            if needs_approval:
                reply = "That action needs your approval. Say Jarvis confirm, or cancel."
            elif result.error_message:
                logger.error("Agent run failed: %s", result.error_message)
                reply = _FAILURE
            else:
                reply = "Done."
        yield _say(reply)
        if needs_approval:
            yield {"type": "approval"}
