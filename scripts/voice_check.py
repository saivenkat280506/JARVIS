#!/usr/bin/env python3
"""Check speech recognition with your own voice and microphone.

You read a few sentences aloud; it shows what JARVIS heard. Recordings stay on
this Mac, in the app's data folder, so recognition can be tuned against them.

    .venv/bin/python scripts/voice_check.py
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import soundfile as sf  # noqa: E402

from config.settings import settings  # noqa: E402
from voice.stt import AudioRecorder, SpeechToTextEngine  # noqa: E402

SENTENCES = [
    "What is the time, Jarvis?",
    "Can you tell me about Elon Musk?",
    "How is the government operating in America currently?",
    "Open WhatsApp and Spotify.",
    "Create a file called shopping list on my desktop.",
    "Find my resume in the downloads folder.",
    "Who is the chief minister of Tamil Nadu?",
    "Remind me to submit the assignment tomorrow.",
]
HINT = ("Commands for JARVIS, a desktop assistant. Topics include Claude, ChatGPT, Gemini, Ollama, "
        "Elon Musk, LLM tokens, WhatsApp, YouTube.")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("whats app", "whatsapp"))


def main() -> None:
    folder = Path.home() / "Library" / "Application Support" / "JARVIS" / "data" / "voice_check"
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    recorder = AudioRecorder()
    if not recorder.is_input_available():
        sys.exit("No microphone found.")
    engine = SpeechToTextEngine(model_name=settings.stt_final_model)
    engine.initial_prompt = HINT
    print("Loading the speech model...")
    engine.load()
    right = total = 0
    for number, sentence in enumerate(SENTENCES, 1):
        input(f"\n[{number}/{len(SENTENCES)}] Press Return, then say:\n    {sentence}\n")
        audio = recorder.record_until_silence()
        if not len(audio):
            print("    (heard no speech)")
            total += len(words(sentence))
            continue
        sf.write(folder / f"{number}.wav", audio, 16000)
        result = engine.transcribe_audio(audio, 16000)
        heard = words(result.text)
        matched = sum(w in heard for w in words(sentence))
        right += matched
        total += len(words(sentence))
        level = float((audio ** 2).mean() ** 0.5)
        print(f"    heard: {result.text or '(nothing)'}")
        print(f"    {matched}/{len(words(sentence))} words, confidence {result.confidence}, level {level:.3f}")
    print(f"\nWords recognised: {right}/{total} ({100 * right // max(1, total)}%)")
    print(f"Recordings saved in {folder}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
