"""FastAPI Bridge Server for JARVIS Frontend Command Deck.

Provides local REST API endpoints for telemetry, real-time agent execution,
persistent conversation history, and diagnostic status.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import logging
import platform
import re
import resource
import shutil
import subprocess
from contextlib import asynccontextmanager
import signal
import sys
import threading
import time
import queue
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Ensure backend root is in sys.path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from config.settings import settings
from agent.ollama_client import OllamaClient
from agent.runtime import AgentRuntime, create_agent_runtime
from agent.tool_registry import create_default_registry
from agent.brain import Brain
from agent.persona import build_greeting, build_system_prompt
from agent import live
from tools import hands
from tools import overlay as screen_overlay
from security.approval import default_approval_manager
from scheduler.reminder_scheduler import ReminderScheduler
from scheduler.notifications import DefaultNotificationChannel
from storage.memory import default_memory_store
from tools.jarvis_tools import load_protocols, register_jarvis_tools
from tools.system import get_system_status
from tools.messaging import saved_contacts
from tools.music import default_music_controller
from storage import (
    default_conversation_storage,
    default_task_storage,
    default_reminder_storage,
    default_action_ledger,
)

logger = logging.getLogger(__name__)

_start_time = time.time()
_system_state: str = "standby"
_latest_chat_latency_ms: Optional[float] = None
_tts_engine: Optional[Any] = None
_is_shutting_down: bool = False
_shutdown_lock: asyncio.Lock = asyncio.Lock()
_ollama_state = "starting"
_ollama_error: Optional[str] = None
_stt_engine: Optional[Any] = None
_stt_load_lock: asyncio.Lock = asyncio.Lock()
_stt_partial_engine: Optional[Any] = None
_stt_partial_lock: asyncio.Lock = asyncio.Lock()
# Words the recogniser tends to swap for everyday ones ("Claude" for "cloud").
_COMMON_TERMS = ["Claude", "ChatGPT", "Gemini", "Ollama", "Elon Musk", "LLM tokens", "WhatsApp", "YouTube"]
_tts_load_lock: asyncio.Lock = asyncio.Lock()


def _find_ollama() -> Optional[str]:
    configured = os.environ.get("OLLAMA_BIN")
    candidates = [configured] if configured else []
    candidates += ["/opt/homebrew/bin/ollama", "/usr/local/bin/ollama",
                  "/Applications/Ollama.app/Contents/Resources/ollama"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return shutil.which("ollama")


async def _prepare_ollama() -> None:
    """Verify the configured model, download it if needed, and warm it without reasoning."""
    global _ollama_state, _ollama_error
    try:
        client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model)
        for _ in range(60):
            if await client.is_available():
                break
            await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"Ollama is not responding at {settings.ollama_base_url}")

        tags = await (await client.get_client()).get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        tags.raise_for_status()
        names = [item.get("name", "") for item in tags.json().get("models", [])]
        if settings.llm_model not in names:
            ollama_bin = _find_ollama()
            if not ollama_bin:
                raise RuntimeError(f"Model {settings.llm_model} is missing and the Ollama CLI was not found")
            _ollama_state = "downloading"
            result = await asyncio.to_thread(
                subprocess.run, [ollama_bin, "pull", settings.llm_model],
                capture_output=True, text=True, timeout=1800,
            )
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout or "ollama pull failed")[-1200:])

        _ollama_state = "loading"
        response = await (await client.get_client()).post(
            f"{settings.ollama_base_url}/api/chat",
            json={"model": settings.llm_model,
                  "messages": [
                      {"role": "system", "content": build_system_prompt(
                          [f["fact"] for f in default_memory_store.all()])},
                      {"role": "user", "content": "Reply with ready."}],
                  "tools": register_jarvis_tools(create_default_registry()).get_schemas(),
                  "think": False, "stream": False, "keep_alive": "30m",
                  "options": {"num_ctx": settings.deck_num_ctx, "num_predict": 8}},
            timeout=180,
        )
        response.raise_for_status()
        await client.close()
        _ollama_state = "ready"
        _ollama_error = None
        logger.info("Ollama model %s is ready (thinking disabled)", settings.llm_model)
    except Exception as exc:
        _ollama_state = "error"
        _ollama_error = str(exc)
        logger.exception("Ollama model startup failed")


# Reminders that have come due and are waiting for the UI to announce them.
_pending_alerts: List[Dict[str, str]] = []


class _DeckNotificationChannel(DefaultNotificationChannel):
    """Show the usual macOS banner and also queue the reminder to be spoken."""

    def deliver(self, reminder):
        _pending_alerts.append({"id": reminder.id, "text": reminder.text})
        del _pending_alerts[:-20]
        return super().deliver(reminder)


async def perform_graceful_shutdown() -> Dict[str, Any]:
    """Execute clean, idempotent shutdown of all managed backend resources.

    Ensures that:
    1. Active background music playback is stopped cleanly.
    2. Active speech playback (TTS) process is released.
    3. Durable SQLite checkpoint saver connections are closed.
    4. Subsystem failures are isolated so remaining cleanup operations execute.
    5. Safe and idempotent to call multiple times without error.
    """
    global _is_shutting_down, _system_state
    async with _shutdown_lock:
        if _is_shutting_down:
            return {"status": "already_shut_down", "results": {}}
        _is_shutting_down = True
        _system_state = "shutting_down"

    results: Dict[str, str] = {}
    logger.info("Initiating graceful JARVIS backend shutdown...")

    # 1. Stop background music playback
    try:
        from tools.music import default_music_controller
        res = default_music_controller.stop()
        results["music"] = "stopped" if res.get("success") else res.get("status", "unknown")
    except Exception as exc:
        logger.warning("Error stopping music during shutdown: %s", exc)
        results["music"] = f"error: {exc}"

    # 2. Stop voice / TTS playback process
    try:
        global _tts_engine
        if _tts_engine is not None and hasattr(_tts_engine, "stop_playback"):
            _tts_engine.stop_playback()
            results["voice_tts"] = "stopped"
        else:
            results["voice_tts"] = "inactive"
    except Exception as exc:
        logger.warning("Error stopping TTS during shutdown: %s", exc)
        results["voice_tts"] = f"error: {exc}"

    # 3. Close SQLite Checkpoint storage
    try:
        from storage.checkpoint import default_checkpoint_storage
        await default_checkpoint_storage.close()
        results["checkpoints"] = "closed"
    except Exception as exc:
        logger.warning("Error closing checkpoint storage: %s", exc)
        results["checkpoints"] = f"error: {exc}"

    logger.info("JARVIS backend shutdown completed: %s", results)
    return {"status": "success", "results": results}


async def _exit_when_orphaned(parent_pid: int, interval: float = 2.0) -> None:
    """Stop the backend if the desktop app that started it is gone."""
    while os.getppid() == parent_pid:
        await asyncio.sleep(interval)
    logger.warning("The JARVIS app has gone; shutting the backend down.")
    await perform_graceful_shutdown()
    os.kill(os.getpid(), signal.SIGTERM)


async def _prepare_voice() -> None:
    """Load the voice in the background so the first spoken reply does not wait for it."""
    global _tts_engine
    try:
        async with _tts_load_lock:
            if _tts_engine is None:
                from voice.tts import TextToSpeechEngine
                _tts_engine = TextToSpeechEngine()
            await asyncio.to_thread(lambda: _tts_engine.model)
    except Exception:
        logger.warning("The voice could not be preloaded; it will be retried on first use.", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager for startup and graceful shutdown."""
    logger.info("JARVIS API Bridge initialized and listening.")
    model_task = asyncio.create_task(_prepare_ollama())
    scheduler = ReminderScheduler(channel=_DeckNotificationChannel())
    scheduler.start()
    parent = os.environ.get("JARVIS_PARENT_PID", "")
    watchdog = asyncio.create_task(_exit_when_orphaned(int(parent))) if parent.isdigit() else None
    # Under the desktop app, build the screen helper now so the first click is quick.
    helper_build = asyncio.create_task(asyncio.to_thread(hands.warm_up)) if parent.isdigit() else None
    voice_load = asyncio.create_task(_prepare_voice()) if parent.isdigit() else None
    try:
        yield
    finally:
        if voice_load and not voice_load.done():
            voice_load.cancel()
        if watchdog and not watchdog.done() and not _is_shutting_down:
            watchdog.cancel()
        await scheduler.stop()
        screen_overlay.overlay.close()
        if not model_task.done():
            model_task.cancel()
            await asyncio.gather(model_task, return_exceptions=True)
        await perform_graceful_shutdown()


app = FastAPI(
    title="JARVIS API Bridge",
    description="Operational API Bridge connecting Command Deck UI to local JARVIS Agent",
    version="3.14-PROD",
    lifespan=lifespan,
)

# Only the desktop app and local development pages may call the bridge. JARVIS can
# control this Mac, so an arbitrary website open in a browser must not reach it.
_ALLOWED_ORIGIN = r"^(tauri://localhost|https?://(tauri\.localhost|localhost|127\.0\.0\.1)(:\d+)?)$"


# A website can point its own name at this machine and read replies as if same-origin,
# sending no Origin at all, so the name it was reached by is checked as well.
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


@app.middleware("http")
async def reject_foreign_origins(request: Request, call_next):
    host = re.sub(r":\d+$", "", request.headers.get("host", "").lower())
    if host not in _ALLOWED_HOSTS:
        return JSONResponse({"detail": "Host not allowed."}, status_code=403)
    origin = request.headers.get("origin")
    if origin and not re.match(_ALLOWED_ORIGIN, origin):
        return JSONResponse({"detail": "Origin not allowed."}, status_code=403)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=_ALLOWED_ORIGIN,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Sample-Rate"],
)


@app.get("/api/vitals")
async def get_vitals():
    status = await asyncio.to_thread(get_system_status)
    status["music_playing"] = default_music_controller.get_state().value == "playing"
    return status


@app.get("/api/briefing")
async def get_briefing():
    """Spoken boot greeting plus the protocols the UI can offer."""
    status = await asyncio.to_thread(get_system_status)
    try:
        count = len(default_reminder_storage.list_reminders(status="pending"))
    except Exception:
        logger.warning("Could not read reminders for the greeting", exc_info=True)
        count = 0
    return {
        "greeting": build_greeting(status, count),
        "title": settings.user_title,
        "protocols": sorted(load_protocols()),
        "memory_count": len(default_memory_store.all()),
    }


@app.post("/api/alerts/drain")
async def drain_alerts():
    alerts = list(_pending_alerts)
    _pending_alerts.clear()
    return alerts


def get_memory_telemetry() -> Dict[str, Any]:
    """Measure real process RSS and system RAM without external dependencies."""
    proc_rss_mb: Optional[float] = None
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            proc_rss_mb = round(ru / (1024 * 1024), 1)
        else:
            proc_rss_mb = round(ru / 1024, 1)
    except Exception:
        proc_rss_mb = None

    sys_total_gb: Optional[float] = None
    sys_used_gb: Optional[float] = None
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        sys_total_gb = round(total_bytes / (1024**3), 1)
    except Exception:
        pass

    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["vm_stat"], timeout=1).decode()
            page_size = 16384
            m = re.search(r"page size of (\d+) bytes", out)
            if m:
                page_size = int(m.group(1))
            active_m = re.search(r"Pages active:\s+(\d+)", out)
            wired_m = re.search(r"Pages wired down:\s+(\d+)", out)
            if active_m and wired_m:
                active_pages = int(active_m.group(1))
                wired_pages = int(wired_m.group(1))
                occupied = (active_pages + wired_pages) * page_size
                sys_used_gb = round(occupied / (1024**3), 1)
        except Exception:
            pass

    if sys_used_gb is not None and sys_total_gb is not None:
        display = f"{sys_used_gb} GB / {sys_total_gb} GB (SYS)"
    elif proc_rss_mb is not None:
        display = f"{proc_rss_mb} MB (PROC)"
    else:
        display = "N/A"

    return {
        "process_rss_mb": proc_rss_mb,
        "system_used_gb": sys_used_gb,
        "system_total_gb": sys_total_gb,
        "display": display,
    }


def get_voice_engine_state() -> str:
    """Return genuine initialization and readiness state of the voice engine."""
    global _tts_engine
    stt_ready = _stt_engine is not None and getattr(_stt_engine, "_model", None) is not None
    tts_ready = _tts_engine is not None and getattr(_tts_engine, "_model", None) is not None
    if stt_ready and tts_ready:
        return "STT + TTS READY"
    if stt_ready or tts_ready:
        return f"{'STT' if stt_ready else 'TTS'} READY / {'TTS' if stt_ready else 'STT'} ON DEMAND"
    return "STT + TTS ON DEMAND"


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


def _speech_vocabulary() -> str:
    """Names the recogniser should expect: remembered facts and data/vocabulary.txt."""
    words: List[str] = []
    try:
        words += (settings.data_dir / "vocabulary.txt").read_text(encoding="utf-8").split("\n")
    except OSError:
        pass
    words += [name.title() for name in saved_contacts()]
    # Remembered facts rank below the names above, so the cap never crowds those out.
    for fact in default_memory_store.all():
        words += [w for w in re.findall(r"\b[A-Z][A-Za-z]{2,}\b", fact["fact"]) if w not in ("The", "User")]
    unique = list(dict.fromkeys(w.strip() for w in words if w.strip()))[:25]
    # A long prompt loses its beginning, so the most important names are listed last.
    unique.reverse()
    terms = list(dict.fromkeys(_COMMON_TERMS + unique))
    # Command words come last, where they weigh most; names now on screen join them.
    on_screen = "".join(f"{name}, " for name in live.screen_names()[:20])
    return (f"Commands for JARVIS, a desktop assistant. Topics include {', '.join(terms)}. "
            f"Commands include open, close, type, search, scroll, new tab, select {on_screen}profile.")


@app.post("/api/voice/tts_stream")
async def stream_voice(request: SpeakRequest):
    """Stream synthesised speech as raw 16-bit mono audio for the app to play."""
    global _tts_engine
    try:
        async with _tts_load_lock:
            if _tts_engine is None:
                from voice.tts import TextToSpeechEngine
                _tts_engine = TextToSpeechEngine()
            await asyncio.to_thread(lambda: _tts_engine.model)
    except Exception as exc:
        logger.exception("Local Pocket TTS failed to load")
        raise HTTPException(status_code=500, detail="The voice engine could not start.") from exc
    engine, stop, chunks = _tts_engine, threading.Event(), queue.Queue()

    def produce() -> None:
        try:
            for piece in engine.stream_pcm(request.text, stop):
                chunks.put(piece)
        except Exception:
            logger.exception("Streaming speech synthesis failed")
        finally:
            chunks.put(None)

    async def consume():
        threading.Thread(target=produce, daemon=True).start()
        try:
            while True:
                piece = await asyncio.to_thread(chunks.get)
                if piece is None:
                    break
                yield piece
        finally:
            stop.set()  # also runs when the listener interrupts

    rate = getattr(engine.model, "sample_rate", settings.tts_sample_rate)
    return StreamingResponse(consume(), media_type="application/octet-stream",
                             headers={"X-Sample-Rate": str(rate)})


@app.post("/api/voice/transcribe")
async def transcribe_voice(request: Request, partial: bool = False):
    """Decode a browser-recorded audio clip and transcribe it with local Whisper.

    Live captions (partial=true) use the fast model; finished sentences use the
    more accurate one, each behind its own lock so captions never delay a command.
    """
    global _stt_engine, _stt_partial_engine
    body = await request.body()
    if not body or len(body) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio is empty or exceeds the 25 MB limit.")
    try:
        import av
        container = av.open(io.BytesIO(body))
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=settings.stt_sample_rate)
        chunks = []
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                chunks.append(converted.to_ndarray().reshape(-1))
        container.close()
        if not chunks:
            raise ValueError("No audio samples were found in the recording.")
        samples = __import__("numpy").concatenate(chunks).astype("float32")
        async with _stt_partial_lock if partial else _stt_load_lock:
            engine = _stt_partial_engine if partial else _stt_engine
            if engine is None:
                from voice.stt import SpeechToTextEngine
                engine = SpeechToTextEngine(
                    model_name=settings.stt_model_name if partial else settings.stt_final_model)
                if partial:
                    _stt_partial_engine = engine
                else:
                    _stt_engine = engine
            engine.initial_prompt = _speech_vocabulary()
            result = await asyncio.to_thread(engine.transcribe_audio, samples, settings.stt_sample_rate)
        if result.error:
            raise RuntimeError(result.error)
        if not partial:
            # Sound levels and confidence only, never the words: enough to diagnose poor recognition.
            logger.info("STT heard %.1fs level=%.4f peak=%.2f confidence=%s words=%d in %.0f ms",
                        result.audio_duration_sec, float((samples ** 2).mean() ** 0.5),
                        float(abs(samples).max()), getattr(result, "confidence", None), len(result.text.split()),
                        result.latency_sec * 1000)
        return {"text": result.text, "duration_sec": result.audio_duration_sec,
                "latency_ms": round(result.latency_sec * 1000, 1), "is_empty": result.is_empty}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Local speech transcription failed")
        raise HTTPException(status_code=500, detail=f"Local Whisper transcription failed: {exc}") from exc


@app.post("/api/voice/speak")
async def speak_voice(request: SpeakRequest):
    """Synthesize and play speech with local Pocket TTS on the desktop."""
    global _tts_engine
    try:
        async with _tts_load_lock:
            if _tts_engine is None:
                from voice.tts import TextToSpeechEngine
                _tts_engine = TextToSpeechEngine()
            result = await asyncio.to_thread(_tts_engine.speak, request.text)
        if result.error:
            raise RuntimeError(result.error)
        return {"played": result.played, "latency_ms": round(result.latency_sec * 1000, 1),
                "duration_sec": result.audio_duration_sec}
    except Exception as exc:
        logger.exception("Local Pocket TTS synthesis failed")
        raise HTTPException(status_code=500, detail=f"Local Pocket TTS failed: {exc}") from exc


@app.post("/api/voice/stop")
async def stop_voice():
    if _tts_engine is not None:
        await asyncio.to_thread(_tts_engine.stop_playback)
    return {"stopped": True}


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    latency_ms: float
    tools_used: List[Dict[str, Any]] = []
    model: str
    status: str = "success"
    needs_approval: bool = False


@app.get("/api/diagnostics")
async def get_diagnostics():
    """Read-only system diagnostics for Command Deck telemetry.

    Exposes only bridge health, model routing, voice engine state, real measured
    latency, and actual system memory without leaking paths, secrets, or internal logs.
    """
    ollama_ready = False
    try:
        client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model)
        ollama_ready = await client.is_available()
        await client.close()
    except Exception:
        ollama_ready = False

    mem = get_memory_telemetry()
    uptime_sec = round(time.time() - _start_time, 1)

    return {
        "bridge": {
            "status": "READY",
            "port": 8765,
            "uptime_seconds": uptime_sec,
        },
        "router": {
            "provider": "Ollama",
            "model": settings.llm_model,
            "ollama_online": ollama_ready,
            "ollama_state": _ollama_state,
            "ollama_error": _ollama_error,
            "display": f"OLLAMA / {settings.llm_model.upper()}",
        },
        "voice_engine": {
            "state": get_voice_engine_state(),
        },
        "latency": {
            "latest_ms": _latest_chat_latency_ms,
            "display": f"{round(_latest_chat_latency_ms)}ms" if _latest_chat_latency_ms is not None else "N/A",
        },
        "memory": mem,
        "system_status": _system_state,
    }


@app.get("/api/status")
async def get_status():
    """Return live system telemetry, database status, and LLM availability."""
    db_exists = settings.database_path.is_file()
    db_size_kb = (settings.database_path.stat().st_size / 1024.0) if db_exists else 0.0

    # Query counts safely
    try:
        tasks = default_task_storage.list_tasks(limit=100)
        active_tasks = len([t for t in tasks if t.status.value in ("queued", "running", "waiting_for_approval")])
    except Exception:
        active_tasks = 0

    try:
        reminders = default_reminder_storage.list_reminders(status="pending")
        pending_reminders = len(reminders)
    except Exception:
        pending_reminders = 0

    try:
        convs = default_conversation_storage.list_conversations(limit=20)
        conv_count = len(convs)
    except Exception:
        conv_count = 0

    # Quick check for Ollama availability
    ollama_ready = False
    try:
        client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model)
        ollama_ready = await client.is_available()
        await client.close()
    except Exception:
        ollama_ready = False

    uptime_sec = time.time() - _start_time
    mem = get_memory_telemetry()
    voice_state = get_voice_engine_state()

    return {
        "status": "online",
        "system": f"{platform.system()} {platform.machine()}",
        "python_version": sys.version.split()[0],
        "uptime_seconds": round(uptime_sec, 1),
        "llm_model": settings.llm_model,
        "llm_provider": "Ollama",
        "router_display": f"OLLAMA / {settings.llm_model.upper()}",
        "ollama_online": ollama_ready,
        "ollama_state": _ollama_state,
        "ollama_error": _ollama_error,
        "database": {
            "name": settings.database_path.name,
            "size_kb": round(db_size_kb, 1),
            "active_tasks": active_tasks,
            "pending_reminders": pending_reminders,
            "total_conversations": conv_count,
        },
        "voice_engine_state": voice_state,
        "latest_latency_ms": _latest_chat_latency_ms,
        "memory": mem,
        "bridge": {
            "status": "READY",
            "port": 8765,
        },
        "bridge_port": 8765,
    }


@app.get("/api/history")
async def get_history(conversation_id: str = "deck_session", limit: int = 50):
    """Retrieve genuine persisted conversation messages from SQLite."""
    try:
        msgs = default_conversation_storage.get_messages(conversation_id=conversation_id, limit=limit)
        shown = [m for m in msgs if m.role in ("user", "assistant") and m.content and m.content.strip()]
        # An assistant line followed by another was a note made before a tool call.
        shown = [m for m, following in zip(shown, shown[1:] + [None])
                 if not (m.role == "assistant" and following and following.role == "assistant")]
        return [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at,
            }
            for m in shown
        ]
    except Exception:
        return []


@app.delete("/api/history")
@app.post("/api/clear")
async def clear_history(conversation_id: str = "deck_session"):
    """Clear conversation history from SQLite storage."""
    # A fresh conversation starts outside computer mode.
    if live.end(conversation_id):
        screen_overlay.overlay.end("hide")
    try:
        success = default_conversation_storage.clear_conversation(conversation_id=conversation_id)
        return {"status": "cleared", "conversation_id": conversation_id, "success": success}
    except Exception as e:
        logger.warning(f"Error clearing conversation history: {e}")
        return {"status": "error", "message": str(e)}


# Exception text can hold paths or credentials, so it goes to the log only.
_AGENT_FAILURE = "The local model could not complete that request. See the backend log for details."


@app.post("/api/chat", response_model=ChatResponse)
async def process_chat(request: ChatRequest):
    """Process a user message through the AgentRuntime or fast local tools."""
    global _latest_chat_latency_ms, _system_state
    _system_state = "processing"
    start_time = time.perf_counter()
    msg = request.message.strip()
    conv_id = request.conversation_id or "deck_session"

    tools_used = []
    response_text = ""
    used_model = settings.llm_model

    try:
        if _ollama_state != "ready":
            raise HTTPException(status_code=503, detail=f"Qwen is {_ollama_state}. {_ollama_error or 'Please wait for local model startup to finish.'}")
        # Check if Ollama is available
        client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model,
                              default_num_ctx=settings.deck_num_ctx, timeout=90.0)
        ollama_online = await client.is_available()

        if not ollama_online:
            await client.close()
            raise HTTPException(status_code=503, detail=f"Ollama model is not ready ({_ollama_state}). {_ollama_error or 'Please wait for startup to finish.'}")

        try:
            registry = register_jarvis_tools(create_default_registry())
            facts = [f["fact"] for f in default_memory_store.all()]
            runtime = create_agent_runtime(
                client=client, registry=registry, max_rounds=8,
                system_prompt=build_system_prompt(facts),
            )
            result = await runtime.run(msg, conversation_id=conv_id)
            # Never read leaked model reasoning aloud.
            response_text = result.final_response.split("</think>")[-1].strip()
            if not response_text:
                if result.status == "waiting_for_approval":
                    response_text = "A consequential action requires your approval. Please confirm or deny."
                elif result.error_message:
                    logger.error("Agent run failed: %s", result.error_message)
                    raise HTTPException(status_code=502, detail=_AGENT_FAILURE)
                else:
                    response_text = "Request processed."
            needs_approval = any(
                (rec.result.get("result") or rec.result).get("requires_confirmation")
                if isinstance(rec.result.get("result") or rec.result, dict) else False
                for rec in result.tool_records
            ) or result.status.startswith(("waiting_for_approval", "awaiting_approval"))
            for rec in result.tool_records:
                payload = rec.result.get("result") if isinstance(rec.result.get("result"), dict) else rec.result
                ok = bool(rec.result.get("success")) and payload.get("success", True) is not False
                tools_used.append({"tool": rec.tool_name, "args": rec.arguments, "ok": ok,
                                   "latency_ms": round(rec.duration_sec * 1000.0, 1)})
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Agent execution failure: %s", exc, exc_info=True)
            raise HTTPException(status_code=502, detail=_AGENT_FAILURE) from exc
        finally:
            await client.close()

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        _latest_chat_latency_ms = round(elapsed_ms, 1)

        return ChatResponse(
            response=response_text,
            conversation_id=conv_id,
            latency_ms=round(elapsed_ms, 1),
            tools_used=tools_used,
            model=used_model,
            status="success",
            needs_approval=needs_approval,
        )
    finally:
        _system_state = "standby"


_prime_task: Optional[asyncio.Task] = None


async def _prime_agent_prompt() -> None:
    """Re-read the agent prompt during idle time if the model has dropped it."""
    await asyncio.sleep(1.5)
    client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model,
                          default_num_ctx=settings.deck_num_ctx, timeout=60.0)
    try:
        await client.chat(
            messages=[{"role": "system", "content": build_system_prompt(
                [f["fact"] for f in default_memory_store.all()])},
                      {"role": "user", "content": "Ready?"}],
            tools=register_jarvis_tools(create_default_registry()).get_schemas(),
            options={"num_predict": 1},
        )
    except Exception as exc:
        logger.debug("Prompt priming skipped: %s", exc)
    finally:
        await client.close()


class StreamRequest(ChatRequest):
    # Set when the user cut the previous reply off: the part they actually heard.
    heard: Optional[str] = Field(default=None, max_length=4000)


@app.post("/api/chat/stream")
async def stream_chat(request: StreamRequest):
    """One turn as newline-delimited JSON events, so replies start immediately."""
    if _ollama_state != "ready":
        raise HTTPException(status_code=503, detail=f"The local model is {_ollama_state}. Please wait.")
    message = request.message.strip()
    conv_id = request.conversation_id or "deck_session"

    if _prime_task and not _prime_task.done():
        _prime_task.cancel()

    async def events():
        global _latest_chat_latency_ms, _system_state, _prime_task
        started = time.perf_counter()
        first: Optional[float] = None
        _system_state = "processing"
        client = OllamaClient(base_url=settings.ollama_base_url, default_model=settings.llm_model,
                              default_num_ctx=settings.deck_num_ctx, timeout=90.0)
        try:
            facts = [f["fact"] for f in default_memory_store.all()]
            brain = Brain(
                client=client,
                registry_factory=lambda: register_jarvis_tools(create_default_registry()),
                runtime_factory=create_agent_runtime,
                conversations=default_conversation_storage, tasks=default_task_storage,
                approvals=default_approval_manager, facts=facts,
                protocols=sorted(load_protocols()), system_prompt=build_system_prompt(facts),
            )
            async for event in brain.respond(message, conv_id, heard=request.heard):
                if first is None and event.get("type") == "delta":
                    first = (time.perf_counter() - started) * 1000.0
                yield json.dumps(event, default=str) + "\n"
        except Exception:
            logger.exception("Streaming turn failed")
            yield json.dumps({"type": "delta", "text": _AGENT_FAILURE}) + "\n"
        finally:
            await client.close()
            _system_state = "standby"
        total = round((time.perf_counter() - started) * 1000.0, 1)
        _latest_chat_latency_ms = round(first or total, 1)
        yield json.dumps({"type": "done", "first_ms": round(first or total), "total_ms": round(total)}) + "\n"
        _prime_task = asyncio.create_task(_prime_agent_prompt())

    return StreamingResponse(events(), media_type="application/x-ndjson")


class ControlRequest(BaseModel):
    color: Optional[str] = Field(default=None, max_length=12)
    edge: Optional[bool] = None


@app.get("/api/control")
async def get_control_style():
    """How computer use looks on screen."""
    return {**screen_overlay.preferences(), "colors": list(screen_overlay.COLOURS)}


@app.post("/api/control")
async def set_control_style(request: ControlRequest):
    try:
        return screen_overlay.save_preferences(request.color, request.edge)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/control/preview")
async def preview_control_style():
    """Play the on-screen effects without clicking or typing anything."""
    if not await asyncio.to_thread(screen_overlay.overlay.demo):
        raise HTTPException(status_code=503, detail="I cannot play the preview while I am using the screen, "
                                                    "or the overlay could not be started.")
    return {"success": True}


class OpenRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)


@app.post("/api/open")
async def open_source(request: OpenRequest):
    """Open a source link from an answer in the default browser."""
    from tools.browser import open_website
    return await asyncio.to_thread(open_website, request.url)


@app.get("/api/tasks")
async def get_tasks(limit: int = 10):
    """Retrieve persistent tasks."""
    tasks = default_task_storage.list_tasks(limit=limit)
    return [
        {
            "id": t.id,
            "description": t.description,
            "status": t.status.value,
            "created_at": t.created_at,
            "updated_at": t.updated_at,
        }
        for t in tasks
    ]


@app.get("/api/reminders")
async def get_reminders(status: str = "pending"):
    """Retrieve scheduled reminders."""
    reminders = default_reminder_storage.list_reminders(status=status)
    return [
        {
            "id": r.id,
            "text": r.reminder_text,
            "due_time": r.due_time,
            "status": r.status.value,
        }
        for r in reminders
    ]


@app.post("/api/shutdown")
async def shutdown_endpoint():
    """Trigger graceful backend shutdown from local supervisor or desktop shell.

    Executes all cleanup hooks, releases hardware and storage resources,
    and schedules graceful process termination.
    """
    res = await perform_graceful_shutdown()
    try:
        loop = asyncio.get_running_loop()
        # Allow response to be dispatched to caller before process termination
        loop.call_later(0.15, lambda: os.kill(os.getpid(), signal.SIGTERM))
    except Exception:
        pass
    return {
        "status": "shutting_down",
        "message": "JARVIS Bridge is shutting down gracefully.",
        "details": res,
    }


if __name__ == "__main__":
    import uvicorn
    print("Starting JARVIS API Bridge on http://127.0.0.1:8765 ...")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
