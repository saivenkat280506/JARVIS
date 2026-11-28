# JARVIS

AI-powered desktop assistant built with **Tauri (Rust)** + **Python backend** + **web frontend**.

> JARVIS — version 3.14.0

## Screenshots

### Standby
![JARVIS Standby](screenshots/01_jarvis_standby.png)

### User Voice / Shimmer
![User Voice Shimmer](screenshots/02_user_voice_shimmer.png)

### Streaming / Speaking
![Streaming Speaking](screenshots/03_jarvis_streaming_speaking.png)

### Workspace Chat Panel
![Workspace Chat Panel](screenshots/04_workspace_chat_panel.png)

## Features

- Voice input and text-to-speech output
- Sci-fi style operational workspace interface
- System telemetry and status monitoring
- Chat panel for conversational AI interactions
- Desktop notifications and scheduling
- Cross-platform Tauri desktop app (macOS, Windows, Linux)

## Tech Stack

| Layer | Technology |
|-------|------------|
| Desktop shell | [Tauri](https://tauri.app/) (Rust) |
| Backend | Python |
| Frontend | HTML / CSS / JavaScript |
| Styling | Custom sci-fi UI with Barlow, IBM Plex Mono, Michroma fonts |

## Project Structure

```
JARVIS/
├── main.py                  # CLI entrypoint
├── backend/                 # Python backend (voice, TTS, STT, automation)
├── frontend/                # Web frontend (HTML/CSS/JS UI)
├── src-tauri/               # Tauri Rust core
├── screenshots/             # UI screenshots
└── scripts/                 # Helper scripts
```

## Getting Started

### Prerequisites

- [Rust](https://rustup.rs/) and Cargo
- [Node.js](https://nodejs.org/)
- Python 3.12+
- [Ollama](https://ollama.com/download)

### Development

```bash
# Create the Python environment and install local voice/backend dependencies
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt

# Qwen 3.5 4B is the default. JARVIS starts Ollama on launch and pulls this model
# automatically if it is not already installed.
ollama pull qwen3.5:4b

# Run the Tauri dev server
cargo tauri dev
```

JARVIS uses Ollama's local API at `http://127.0.0.1:11434`, loads `qwen3.5:4b` on
startup, and disables Qwen's thinking mode for chat turns. If Ollama is installed
outside the usual macOS locations, set `OLLAMA_BIN` to its executable path. Startup
logs are written under `~/Library/Application Support/JARVIS/logs/`.

Voice input records in the desktop WebView and sends audio to local faster-whisper
(`base.en`). Voice responses use local Pocket TTS and the bundled JARVIS voice sample.
The first use may download the Whisper and Pocket TTS model files; microphone access
must be allowed for JARVIS in macOS Privacy & Security settings.

### Talking to JARVIS

- Click **HEY JARVIS** (or press Cmd+J), then say "Jarvis, give me a status report".
  While on, the microphone listens continuously; speech is transcribed locally and
  ignored unless it contains "Jarvis". Esc stops him speaking.
- "Remember that ..." / "What do you remember?" / "Forget ..." uses long-term memory.
- "Open Spotify", "Set the volume to 30", "Remind me to stretch in 20 minutes"
  (reminders are announced aloud while the app is open).
- "Run the workshop protocol". Add your own in `protocols.json` inside the data
  directory (`~/Library/Application Support/JARVIS/data/` for the desktop app):

```json
{"movie night": [
  {"action": "set_volume", "args": {"level": 70}},
  {"action": "open_application", "args": {"name": "TV"}}
]}
```

Permitted actions: `open_application`, `open_website`, `set_volume`, `play_music`,
`pause_music`, `stop_music`, `lock_screen`. Set `JARVIS_TITLE` in `backend/.env` to change how
he addresses you.

### Build

```bash
cargo tauri build
```

## License

MIT
