# JARVIS

AI-powered desktop assistant built with **Tauri (Rust)** + **Python backend** + **web frontend**.

> JARVIS — version 3.14.0

## Screenshots

### Current Console
![JARVIS Console](screenshots/01_jarvis_standby.png)

### Voice Screen
![Full-screen voice mode with the orb, the question and the spoken reply](screenshots/02_voice_screen.png)

### Cursor and Screen Effects
![Picker for eight cursor colours, screen edge lighting and an on-screen preview](screenshots/03_cursor_picker.png)

## Demos

Recorded with Recordly on macOS from the running app, with typed commands.
[Watch the full walkthrough (MP4)](docs/demos/jarvis_walkthrough.mp4).

### Web search with sources
![A question answered from the web, with source links](docs/demos/01_web_search.gif)

### Instant answers
![A calculation and a joke](docs/demos/02_instant_answers.gif)

### Computer use
![JARVIS pressing Calculator's keys with its own cursor and a live task card](docs/demos/03_computer_use.gif)

### Confirmation before risky actions
![A Delete press held for approval, then cancelled](docs/demos/04_confirm_cancel.gif)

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

- **Voice screen** opens at launch: a live orb, captions and source links. Close it
  with Esc to reach the console. It listens (LISTENING), stands by after 10 quiet
  seconds (HEARING) and wakes as soon as you speak.
- **Interrupt** by talking over him, saying "stop", pressing Space or the button.
  He pauses when he hears you, carries on if it was only his own voice, and
  otherwise stops and listens. "Stop, what's the weather?" works in one breath.
- **Change the subject freely.** An unrelated question is answered without the
  earlier conversation. Wording such as "how old is he?", "say that more simply"
  or "back to what we were discussing" brings it back, and after an interruption
  he only assumes you heard what was actually spoken.
- **"Continue"** resumes the reply you cut off, even after another question.
  Turn VOICE INTERRUPT off if he keeps pausing on loud speakers.
- Any speech counts as a command in **OPEN MIC**; choose **NAME REQUIRED** in a
  noisy room (automatic while music plays). Cmd+J turns the microphone off.
- **Live answers:** "Who won the match?", "Latest news about space", "Weather in
  Delhi". Chain steps: "Open Calculator and tell me the weather in Delhi".
- **Computer control:** open, quit and list apps and common websites, volume, music,
  dark mode, Notes, typing into an app (never presses Return), locking the screen.
  macOS asks for Automation or Accessibility permission the first time.
- **Files:** "Find my resume", "Search for PDF files in my downloads", "Show me my
  recent files", "What's on my desktop", then "open the first one" or "show it in
  Finder". "Create a file called shopping list with milk and eggs", "Make a folder
  called Semester Six", "Write a leave letter and save it to my documents". New files
  go only in Desktop, Documents or Downloads, nothing is overwritten or deleted, and
  anything that could run when opened is only shown in Finder.
- **Using apps on screen:** "Click the equals button", "Double click Downloads",
  "Press command N", "Type hello", "Scroll down", "New tab", "What can I click?", or a
  goal such as "In Calculator, calculate 12 times 4" or "Create a new document in
  TextEdit". While it works, the screen edges light up, a JARVIS cursor glides to
  each button, brackets lock onto it before the click, and a bar at the bottom says
  what is happening (green when done, amber when it needs your OK, red when it
  stopped). Your own pointer is borrowed only for a click, or held over the page during a slow
  scroll, then put
  back; moving the mouse while JARVIS's cursor is travelling stops the task. Choose
  among eight cursor colours, turn the edge light off, or preview the effects with
  the cursor button in the window's header. It reads each app's own button names (and falls back
  to reading the window's text), then asks the model to pick the next item from that
  list, one step at a time, up to ten. Needs **Accessibility** permission: System
  Settings, Privacy and Security, Accessibility, switch on JARVIS (he opens it for
  you the first time; the Screen Recording permission is used for the fallback).
  Safety limits: he never operates terminals, code editors, password managers,
  System Settings or AI assistants; never types into password fields or presses
  Return for you; never presses Send in messaging apps (the one exception is a
  WhatsApp message he has read back to you and you have approved, below); and asks for "Jarvis, confirm"
  before anything that sends, deletes, buys, installs, shares or allows. He only
  types words you said, never text read off the screen.
- **Computer mode (one step at a time):** opening a website or using the screen
  starts it, or say "computer mode". He stays listening and each thing you say acts
  on the same app, with no model in between: "Open Google", "Type Figma", "Open the
  Figma website" (or "the first result"), "Scroll slowly till the end", "Open a new
  tab", "Close Figma", "Search what is the Peltier effect", "Press enter", "Go
  back". Steps said while he is busy wait their turn; a long scroll gives way to the
  next step, and "stop" halts everything. Successful steps are shown, not spoken, so
  he can keep listening. "That's all" ends the mode, as do three quiet minutes. "Select a profile" lists
  Chrome's choices; "select the Work profile" picks one. "Close it" closes the tab.
  Outside a search box or the address bar, Return on a web page waits for "Jarvis,
  confirm", and on messaging sites it is left to you. See
  [where it can still fail](docs/FAILURE_POINTS.md).
- **WhatsApp, sent only after you approve:** "Message Kartik saying I'm on my way",
  "Tell Kartik on WhatsApp that I am coming", "Send your introduction to Kartik on
  WhatsApp" (a fixed introduction, no model), or "Send Kartik a WhatsApp message
  asking about the meeting" (the local model writes it). JARVIS finds the number,
  opens that chat by number, empties the message box, types the message, then
  **reads it back and asks "Shall I send this?"**. "Yes", "send it", "send the
  message", "go ahead" or "confirm" sends it; "cancel" or "no" drops it and empties
  the box. Anything else you say, or 90 seconds passing, drops it too. Before
  pressing Return he checks again that WhatsApp shows the same chat and that the box
  holds exactly the approved text, and refuses otherwise; afterwards he only says
  "sent" if the same chat is still open and the box has emptied. By voice, a plain
  "yes" or "send it" works for this one kind of approval, once the read-back has
  finished playing (before that, say "Jarvis, send it"); every other approval still
  needs "Jarvis, confirm". Sending needs a contact's exact full name or first name.
  An unsent draft in that chat is replaced, and he says so. Names are
  looked up in the Mac's Contacts app (allow it when asked), or in `contacts.json` in
  the data directory: `{"Kartik": "+91 98765 43210"}`, and "message my project
  partner" works once you have said "remember that Kartik is my project partner".
  Requests the tool-using agent handles itself still only draft: you press Return.
- **Vision:** "What's on my screen?" or "Look at me, what am I holding?" Needs the
  Screen Recording / Camera permission. Images stay on this Mac.
- **Names heard wrongly?** Put them one per line in `vocabulary.txt` in the data
  directory. Finished sentences use Whisper `small.en` (downloaded on first use,
  about 460 MB) and live captions use `base.en`; set `STT_FINAL_MODEL=base.en` to
  trade accuracy for speed.

### How a request is handled

| Kind | Path | Model use |
|---|---|---|
| Simple command | Run directly | None |
| Weather / headlines | Open-Meteo / Google News | None |
| Facts that change | Search, read pages, summarise | One call, **no tools** |
| Conversation | Streamed reply | One call |
| Other actions | Tool-using agent with approvals | Several calls |
| Unclear | The model first picks the kind (about half a second) | One short call |
| Multi-part | Broken into steps first | One extra call |

Searches, weather and news requests leave your Mac (DuckDuckGo, Bing as backup,
Wikipedia, Google News, Open-Meteo and the pages read). No account or key is used.
Speech, the language model and vision stay local. Small models can still mix up
details, so check the source links for anything that matters.

- "Say that again" repeats the last reply; "tell me a joke" is answered instantly.
- To check how often requests are understood, run
  `.venv/bin/python scripts/eval_understanding.py --misses`. To check speech
  recognition with your own voice, run `.venv/bin/python scripts/voice_check.py`
  (recordings stay in the data directory).
- "Remember that ..." / "What do you know about me?" / "What's my exam?" /
  "Who is Kartik to me?" / "Forget my home city" uses long-term memory. "Note that ..." and "keep in mind that ..." work too, and plain
  statements such as "My name is ...", "I live in ..." or "Kartik is my friend" are
  saved without asking. A newer fact
  on the same subject ("I moved to Pune") replaces the older one, each reply is given
  only the facts it touches plus who you are, and passwords, one-time codes, card and
  ID numbers are never stored. Forgetting deletes only when exactly one fact matches.
- "Find my tax return in documents", "find and open my cover letter", "search for the
  Notes app", "find Kartik in my contacts" (his number is only read out if you ask
  for it), "look up the GitHub website", or any other topic, which is searched on the
  web. In computer mode, "search ..." still searches the browser, except for files
  and contacts.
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
