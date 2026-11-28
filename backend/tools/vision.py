"""Computer vision: describe the screen or a camera snapshot with the local model.

Images are captured only when a tool is called, sent only to the loopback Ollama
daemon, and deleted immediately afterwards.
"""
from __future__ import annotations

import base64
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import httpx

from config.settings import settings

_MAX_EDGE = "1280"

# Runs in a separate process so a stalled camera can be timed out and released.
_CAMERA_SCRIPT = """
import sys, av
camera = av.open("default", format="avfoundation", options={"framerate": "30", "video_size": "1280x720"})
count = 0
while True:
    try:
        frame = next(camera.decode(video=0))
    except av.BlockingIOError:
        continue
    count += 1
    if count >= 20:  # let exposure settle
        break
codec = av.CodecContext.create("mjpeg", "w")
codec.width, codec.height, codec.pix_fmt = frame.width, frame.height, "yuvj420p"
codec.time_base = __import__("fractions").Fraction(1, 30)
image = frame.reformat(format="yuvj420p")
image.pts = None
packets = list(codec.encode(image)) + list(codec.encode(None))
open(sys.argv[1], "wb").write(b"".join(bytes(p) for p in packets))
camera.close()
"""


class VisionError(Exception):
    pass


def _screen_access_granted() -> bool:
    graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    graphics.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
    if graphics.CGPreflightScreenCaptureAccess():
        return True
    graphics.CGRequestScreenCaptureAccess()  # shows the macOS prompt
    return False


def capture_screen(path: Path) -> None:
    # Without permission macOS silently returns only the wallpaper, so check first.
    if not _screen_access_granted():
        raise VisionError(
            "Screen Recording permission is needed. Allow JARVIS in System Settings, "
            "Privacy and Security, Screen Recording, then restart JARVIS."
        )
    subprocess.run(["/usr/sbin/screencapture", "-x", "-m", "-t", "jpg", str(path)],
                   check=True, capture_output=True, timeout=15)
    subprocess.run(["/usr/bin/sips", "-Z", _MAX_EDGE, str(path)],
                   check=True, capture_output=True, timeout=15)


def capture_camera(path: Path) -> None:
    try:
        subprocess.run([sys.executable, "-c", _CAMERA_SCRIPT, str(path)],
                       check=True, capture_output=True, timeout=20)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise VisionError(
            "The camera did not respond. Allow JARVIS in System Settings, "
            "Privacy and Security, Camera."
        ) from exc


async def describe_image(image: bytes, question: str) -> str:
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(f"{settings.ollama_base_url}/api/chat", json={
            "model": settings.vision_model,
            "messages": [{
                "role": "user",
                "content": f"Answer briefly, in at most three sentences, about this image: {question}",
                "images": [base64.b64encode(image).decode()],
            }],
            "think": False,
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": settings.deck_num_ctx, "temperature": 0.0, "num_predict": 220},
        })
        response.raise_for_status()
        return response.json()["message"]["content"].split("</think>")[-1].strip()


async def _look(capture, question: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="jarvis_vision_") as folder:
        path = Path(folder) / "view.jpg"
        try:
            capture(path)
            seen = await describe_image(path.read_bytes(), question)
        except VisionError as exc:
            return {"success": False, "error": str(exc)}
        except (OSError, subprocess.SubprocessError, httpx.HTTPError, KeyError, ValueError) as exc:
            return {"success": False, "error": f"I could not see that: {type(exc).__name__}"}
    if not seen:
        return {"success": False, "error": "The vision model returned nothing."}
    return {"success": True, "observation": seen}


async def look_at_screen(question: str = "What is on the screen?") -> Dict[str, Any]:
    return await _look(capture_screen, question)


async def look_through_camera(question: str = "What do you see?") -> Dict[str, Any]:
    return await _look(capture_camera, question)
