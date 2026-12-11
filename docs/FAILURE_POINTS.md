# Where JARVIS can still fail

An audit of computer use, voice and the local API, 29 November 2026. It lists what
is **still** weak after the fixes made that day. "Tested live" below means through
the running app on one Mac with Google Chrome, using typed commands.

## Safety limits that are only as good as their word lists

| Spot | What can go wrong | Why |
|---|---|---|
| Risky buttons (`tools/hands.py`, `_RISKY`) | A button called "Continue", "Next", "Place it", or one in another language, is pressed without asking, even if it completes a purchase | Risk is judged from English words in the button's name |
| Messaging on the web (`_MESSAGING_SITES`) | A chat site not on the list is not refused outright; Return there asks for a yes first | Sites are recognised from the window title |
| Search boxes (`is_search_field`) | A box whose name starts with "Search" but sends something would have Return pressed without asking | Search boxes are recognised by name |
| Native apps | Return in a non-messaging Mac app is pressed when you ask, with no confirmation | Only browsers and messaging apps are guarded |
| Spoken approval | Anyone who says "Jarvis, confirm" within 60 seconds approves the pending action | There is no voice identification |
| Sending a WhatsApp message | For a message JARVIS has read back, a plain "yes" or "send it" from anyone in the room, after the read-back has played, sends it within 90 seconds | That one approval was made easier on purpose; the read-back and the send-time checks remain |
| WhatsApp chat check (`hands.chat_is_with`) | If the deep link fails to switch chats and another chat has exactly the same name, the check passes. If WhatsApp shows a name differently from the saved contact, or its layout puts the message box in the left 42% of the window, nothing is sent | The header must equal the full name, or be a phone number with the same last ten digits; the layout is not known for certain |
| WhatsApp send from a typed "yes" | Typing the approval brings WhatsApp back to the front before the checks | Otherwise a typed approval could never pass the "WhatsApp is in front" check |

## Memory saved without being asked

"My name is ...", "I live in ...", "I work at ..." and "Kartik is my friend" are
saved without "remember". With **OPEN MIC**, someone else or a video can say them,
and a new name or home replaces the old one. JARVIS reads every saved fact back;
"forget ..." removes it. Hedged or negative sentences are skipped by a word list.

## The local API has no password

The backend on `127.0.0.1:8765` checks the host name and the browser origin, but
**any program on this Mac**, and any web page served from `localhost` on any port,
can send it commands, including screen control. A per-launch secret shared by the
app and the backend would close this. This is the largest open risk.

## Stopping

- A click is refused up to the moment the button goes down; a single key press that
  has started finishes.
- Opening an app or website is not undone by "stop".
- "Stop" is only heard if the microphone can hear you over other sound.
- Follow-on typing and Return leave you alone if you switch apps, but a **click**
  still brings its app forward.

## Hearing

- Whisper can mishear commands and names. Hinting command words raised exact results
  from 51 to 54 of 60 **synthetic** sentences; real voice has not been measured
  (`scripts/voice_check.py` does that).
- With **OPEN MIC**, other people or a video can be taken as a step, especially in
  computer mode. **NAME REQUIRED** prevents it. Only the Music app switches it on
  automatically.
- A phrase longer than 15 seconds is cut in two.
- Commands are understood in English only.

## Browser control

- Tested live in **Chrome only**. Safari, Firefox, Arc and others are untried.
- The page is read through macOS Accessibility. A page that describes itself
  poorly, or is still loading, gives "I do not see that link".
- Chrome's profile chooser is recognised by English "Open ... profile" buttons.
- With several windows or displays, the window read can differ from the one you see,
  and a click is then refused as "covered".
- A result that ignores two clicks is opened from its address, in a **new tab**.
- Slow scrolling decides the page has ended when little moves twice in a row. Pages
  with constant animation may scroll to the two-minute limit; endless feeds always do.
- "Close X" matches whole words in a tab title and closes the right-most match.

## Computer mode

- It is held in memory: restarting the app ends it, as do three quiet minutes.
- While it is on, "search ..." goes to the browser instead of being answered aloud,
  and "close it" closes a tab. Say "that's all" to leave.
- Steps queued behind a failed step are dropped.
- Multi-step goals in other apps are planned by a small local model, which can pick
  the wrong item. Calculator sums do not use it.

## The Mac itself

- **Every rebuild drops macOS permissions**, because the app is signed ad hoc. For
  Accessibility, run `tccutil reset Accessibility com.jarvis.desktop`, restart
  JARVIS and switch it on again. A stable signing identity would end this.
- A pending folder-permission question no longer freezes the app list, but file
  features fail until it is answered.
- The screen helper is compiled on first use after a change and needs Apple's
  Command Line Tools. Old builds stay in the data folder.
- Some short helper calls still run on the server's main loop; a hung macOS call
  there delays everything for up to 25 seconds.
- If the overlay cannot start, tasks still run, **without** anything on screen to
  show it.

## Depends on other software

- Ollama stopped or the model missing: replies and planned tasks fail.
- Web search, news and weather depend on outside sites and can change or refuse.

## Not yet tested

Real voice end to end, more than one display, Safari and other browsers,
double and right clicks, reading buttons from a picture when an app names none, and
long sessions.
