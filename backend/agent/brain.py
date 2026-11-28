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
import re
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from agent import router, web
from agent.persona import build_chat_prompt, build_research_prompt
from config.settings import settings
from storage.tasks import TaskStatus

logger = logging.getLogger(__name__)

Event = Dict[str, Any]

_FAILURE = "I'm afraid that step failed. The details are in my log."
# Conversations where we asked "which city?" and are waiting for the answer.
_awaiting_city: Dict[str, bool] = {}
# The place last asked about, so "and tomorrow?" keeps meaning the same city.
_last_city: Dict[str, str] = {}
_last_route: Dict[str, str] = {}
# Agent runs keep going if the user interrupts, so an action is never cut in half.
_running_actions: set = set()


def _say(text: str) -> Event:
    return {"type": "delta", "text": text + " "}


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
        return f"I could not do that, {title}. {error or ''}".strip()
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
        "remember": f"Noted, {title}.",
        "open_application": str(payload.get("message", "")).replace("Opened", "Opening") if isinstance(payload, dict) else "Opening it.",
        "quit_application": f"Closing {args.get('name')}.",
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
                 system_prompt: str) -> None:
        self.client = client
        self.registry_factory = registry_factory
        self.runtime_factory = runtime_factory
        self.conversations = conversations
        self.tasks = tasks
        self.approvals = approvals
        self.facts = facts
        self.protocols = protocols
        self.system_prompt = system_prompt

    # -- helpers ------------------------------------------------------------
    def _history(self, conv: str) -> List[Dict[str, Any]]:
        history = self.conversations.get_bounded_history(conversation_id=conv, max_turns=4, max_chars=3000)
        return [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")]

    def _remember_turn(self, conv: str, user: str, reply: str) -> None:
        if reply.strip():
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
            match = re.search(r"\b(?:live[sd]? in|based in|home(?: city| town)? is|city is|from)\s+([A-Z][A-Za-z .'-]+?)(?:[.,]|$)", fact)
            if match:
                return match.group(1).strip()
        return None

    # -- the turn -------------------------------------------------------------
    async def respond(self, text: str, conv: str) -> AsyncIterator[Event]:
        if self._approval_waiting(conv):
            async for event in self._act(text, conv):
                yield event
            return

        request = router.clean_request(text)

        if _awaiting_city.pop(conv, False) and len(request.split()) <= 5 and router.classify(request) in ("plan", "weather", "chat"):
            city = re.sub(r"^(?:in|at|for)\s+", "", request.rstrip(".!?"), flags=re.I)
            async for event in self._weather(f"weather in {city}", conv, text):
                yield event
            return

        if _last_route.get(conv) == "weather" and router.is_weather_followup(request):
            async for event in self._weather(request, conv, text, followup=True):
                yield event
            return

        tasks = None
        if router.fast_intents(request, self.protocols):
            tasks = [router.Task("instant", request)]
        if tasks is None or len(router.fast_intents(request, self.protocols)) == 1:
            tasks = router.breakdown(request, self.protocols) or tasks

        if tasks is None:
            route = router.classify(request)
            if route == "search" and router.needs_context(request) and self._history(conv):
                route = "plan"
            if route == "plan":
                yield {"type": "status", "text": "Thinking it through"}
                tasks = await self._plan(request, conv)
                # A factual follow-up must be looked up, not answered from stale memory.
                if len(tasks) == 1 and tasks[0].kind == "chat" and router.is_factual(request):
                    tasks = [router.Task("search", await self._standalone(request, conv))]
            else:
                tasks = [router.Task(route, request)]

        if len(tasks) > 1:
            yield {"type": "plan", "steps": [{"kind": t.kind, "text": t.text} for t in tasks]}

        for number, task in enumerate(tasks, 1):
            if len(tasks) > 1:
                yield {"type": "step", "number": number}
            handler = {"instant": self._instant, "act": self._act, "chat": self._chat,
                       "weather": self._weather, "search": self._search, "news": self._news}[task.kind]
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

    async def _instant(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "instant"}
        _last_route[conv] = "instant"
        registry, replies = self.registry_factory(), []
        for call in router.fast_intents(request, self.protocols) or []:
            result = await registry.execute_async(call["tool"], call["args"])
            payload = result.get("result")
            ok = bool(result.get("success")) and not (isinstance(payload, dict) and payload.get("success") is False)
            yield {"type": "tool", "tool": call["tool"], "args": call["args"], "ok": ok}
            reply = describe_result(call["tool"], call["args"], result)
            if call["tool"] == "open_application" and ok and call["args"]["name"].lower() not in request.lower():
                yield {"type": "corrected", "text": f"Heard as {call['args']['name']}"}
            replies.append(reply)
            yield _say(reply)
        self._remember_turn(conv, said, " ".join(replies))

    async def _plan(self, request: str, conv: str) -> List[router.Task]:
        today = datetime.now().strftime("%A %d %B %Y")
        try:
            data = await self.client.chat_json(
                router.plan_messages(request, self._history(conv), today), router.PLAN_SCHEMA,
                options={"num_predict": 250})
        except Exception:
            logger.warning("Planning failed; treating the request as one task", exc_info=True)
            return [router.Task("act", request)]
        return router.parse_plan(data, request)

    async def _standalone(self, request: str, conv: str) -> str:
        """Rewrite a follow-up such as "how old is he?" so it can be searched."""
        try:
            data = await self.client.chat_json(
                router.rewrite_messages(request, self._history(conv)), router.REWRITE_SCHEMA,
                options={"num_predict": 80})
            return str(data.get("question") or "").strip()[:300] or request
        except Exception:
            logger.warning("Could not rewrite a follow-up question", exc_info=True)
            return request

    async def _stream_model(self, messages: List[Dict[str, Any]], conv: str, said: str,
                            num_predict: int) -> AsyncIterator[Event]:
        spoken: List[str] = []
        try:
            async for piece in self.client.stream_chat(messages, options={"num_predict": num_predict}):
                spoken.append(piece)
                yield {"type": "delta", "text": piece}
            yield {"type": "delta", "text": " "}
        finally:
            # Keep what was said even if the user interrupted.
            self._remember_turn(conv, said, "".join(spoken))

    async def _chat(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "chat"}
        _last_route[conv] = "chat"
        messages = [{"role": "system", "content": build_chat_prompt(self.facts)},
                    *self._history(conv), {"role": "user", "content": request}]
        async for event in self._stream_model(messages, conv, said, 350):
            yield event

    async def _search(self, request: str, conv: str, said: str) -> AsyncIterator[Event]:
        yield {"type": "route", "route": "search"}
        _last_route[conv] = "search"
        query = re.sub(r"^(?:search(?: the web| online)?(?: for)?|look up|google|find out)\s+", "",
                       request, flags=re.I).rstrip("?.! ") or request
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
            {"role": "user", "content": f"Web excerpts:\n<excerpts>\n{evidence}\n</excerpts>\n\nQuestion: {request}"},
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
        runtime = self.runtime_factory(client=self.client, registry=self.registry_factory(),
                                       max_rounds=8, system_prompt=self.system_prompt)
        run = asyncio.create_task(runtime.run(request, conversation_id=conv))
        _running_actions.add(run)
        run.add_done_callback(_running_actions.discard)
        result = await asyncio.shield(run)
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
