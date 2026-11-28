# JARVIS Frontend

This is the static HTML, CSS, and JavaScript interface served by the Tauri desktop app.
It connects to the local FastAPI bridge at `http://127.0.0.1:8765` for chat, status,
microphone transcription, and speech playback.

- Chat requests are answered by the configured local Ollama model.
- Microphone recordings are sent to the bridge and transcribed by faster-whisper.
- Replies are spoken by Pocket TTS through the host system audio output.

Run the UI through `cargo tauri dev` from the project root so the Tauri shell starts
the backend and local Ollama service with it.
