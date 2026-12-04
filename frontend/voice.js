/**
 * Hands-free voice mode. Starts at launch and cycles:
 *   LISTENING  engaged, waiting for you
 *   HEARING    quiet for a while, standing by; any voice wakes it to LISTENING
 *   then PROCESSING and SPEAKING, and back to LISTENING.
 * You can talk over JARVIS: it pauses the moment it hears you, checks that it was
 * not its own voice, and either drops the reply or carries on.
 */
document.addEventListener("DOMContentLoaded", () => {
  const core = window.JarvisCore;
  const hud = window.JarvisHud;
  const { VoiceDetector, encodeWav, interpret, isEcho, isStopPhrase, isUnfinished, stripInterruption } = window.JarvisVAD;
  const $ = (id) => document.getElementById(id);
  const emit = (name, detail) => window.dispatchEvent(new CustomEvent(name, { detail }));

  const IDLE_TO_HEARING_MS = 10000;
  const ECHO_COOLDOWN_MS = 350;
  const PARTIAL_EVERY_MS = 700;
  const END_SILENCE_MS = 950;
  // While JARVIS talks, demand louder and longer sound before treating it as you.
  const QUIET = { minStart: 0.012, startRatio: 3, startFrames: 6 };
  const TALKING_OVER = { minStart: 0.035, startRatio: 4, startFrames: 9 };

  const micBtn = $("mic-btn");
  const nameBtn = $("wake-btn");
  const dock = $("voice-dock");
  const label = $("voice-label");
  const canvas = $("voice-wave");
  const heardBox = $("transcription-container");
  const heardText = $("transcription-text");

  let session = null;
  let starting = false;
  let mode = "off";
  let micLevel = 0;
  let requireName = localStorage.getItem("jarvis.requireName") === "1";
  let bargeIn = localStorage.getItem("jarvis.bargeIn") !== "0";
  const levels = new Array(64).fill(0);

  function show(next) {
    const text = {
      off: "VOICE MODE OFF",
      listening: "LISTENING",
      hearing: "HEARING · SPEAK ANY TIME",
      thinking: "PROCESSING",
      speaking: bargeIn ? "SPEAKING · TALK TO INTERRUPT" : "SPEAKING",
    }[next];
    mode = next;
    const idle = next === "listening" || next === "hearing";
    const named = requireName && idle ? `${text} · SAY “JARVIS”` : text;
    const full = core.computerApp() && next !== "off" ? `${named} · COMPUTER MODE` : named;
    if (document.body.dataset.voice !== next) document.body.dataset.voice = next;
    if (label.textContent !== full) label.textContent = full;
  }

  function draw() {
    const g = canvas.getContext("2d");
    const { width, height } = canvas;
    g.clearRect(0, 0, width, height);
    g.fillStyle = getComputedStyle(dock).color;
    const step = width / levels.length;
    levels.forEach((level, i) => {
      const idle = mode === "off" ? 0 : 0.06 + 0.04 * Math.sin(Date.now() / 220 + i / 3);
      const h = Math.max(2, Math.min(1, level * 9 + idle) * height);
      g.fillRect(i * step + 1, (height - h) / 2, step - 2, h);
    });
  }

  function addLevel(level) {
    micLevel = level;
    levels.push(level);
    levels.shift();
  }

  // partial: a quick caption. Otherwise the slower, more accurate model.
  async function transcribe(frames, sampleRate, partial = false) {
    const response = await fetch(`${core.bridgeUrl}/api/voice/transcribe?partial=${partial}`, {
      method: "POST", headers: { "Content-Type": "audio/wav" },
      body: new Blob([encodeWav(frames, sampleRate)], { type: "audio/wav" }),
      signal: AbortSignal.timeout(180000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Transcription failed");
    return (result.text || "").trim();
  }

  function caption(text, final) {
    emit("jarvis:caption", { text, final });
    heardBox.style.display = text ? "flex" : "none";
    heardText.textContent = text;
    if (final) setTimeout(() => { if (heardText.textContent === text) heardBox.style.display = "none"; }, 4000);
  }

  async function handle(current, transcript, talkedOver, moreComing) {
    const spoken = core.spokenText();
    const justSpoke = talkedOver || Date.now() - core.speechEndedAt() < 1500;
    const heard = justSpoke ? stripInterruption(transcript) : transcript;
    // "Stop" must work even when a name is otherwise required.
    const stopping = justSpoke && isStopPhrase(heard) && !spoken.toLowerCase().includes(heard.toLowerCase());
    const action = interpret(heard, {
      // While music plays, lyrics would otherwise be taken as commands.
      requireName: requireName || hud.musicPlaying(),
      expectingCommand: Date.now() < current.expectUntil,
      needsApproval: core.needsApproval(),
      // Never for words begun while JARVIS was still working or speaking.
      readBackHeard: !talkedOver && !core.isSpeaking() && core.readBackHeard(),
      expectingAnswer: core.awaitingAnswer(),
    });
    const echo = justSpoke && action.type === "command" && isEcho(transcript, spoken);
    if (!stopping && (action.type === "ignore" || echo)) {
      if (action.type === "ignore" && transcript) hud.log(`IGNORED · ${transcript.slice(0, 40)}`);
      caption("", true);
      if (talkedOver) {
        current.falseAlarms++;
        // Do not talk over the user if they are already saying something else.
        if (!moreComing()) core.resumeSpeech();
      }
      return;
    }
    current.lastActivity = Date.now();
    caption(transcript, true);
    // A step spoken while another is being carried out waits its turn.
    if (talkedOver && !core.taskRunning() && !core.computerApp()) core.interrupt();
    if (stopping || isStopPhrase(action.text)) {
      const asking = core.needsApproval();
      core.interrupt();
      // "Never mind" must also withdraw the action waiting for a yes.
      if (asking) core.submit(action.text || heard);
      hud.log("INTERRUPTED · listening");
    } else if (action.type === "name") {
      core.speak(`Yes, ${hud.title()}?`);
      current.expectUntil = Date.now() + 8000;
    } else if (action.type === "sleep") {
      stop();
      core.say(`Voice mode off, ${hud.title()}.`);
    } else if (action.type === "confirm-needs-name") {
      core.say("To approve that, please say “Jarvis, confirm”.");
    } else {
      current.expectUntil = 0;
      hud.log(`HEARD · ${action.text.slice(0, 50)}`);
      core.submit(action.text);
    }
  }

  async function open() {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    let context;
    try {
      context = new AudioContext();
      await context.audioWorklet.addModule("vad-worklet.js");
      const node = new AudioWorkletNode(context, "jarvis-frames");
      const mute = context.createGain();
      mute.gain.value = 0;
      context.createMediaStreamSource(stream).connect(node).connect(mute).connect(context.destination);
      // A natural pause should not cut a sentence in two. The early transcription
      // below runs during this wait, so the longer pause costs little time.
      const detector = new VoiceDetector({ endSilenceMs: END_SILENCE_MS });
      const current = {
        active: true, context, pending: 0, queue: Promise.resolve(), expectUntil: 0, lastActivity: Date.now(),
        deafUntil: 0, talkedOver: false, falseAlarms: 0, partial: null, partialAt: 0,
      };

      // Live captions: transcribe what has been said so far, one request at a time.
      function sendPartial() {
        const snapshot = { voiced: detector.voicedMs, done: false, text: "" };
        current.partial = snapshot;
        current.partialAt = Date.now();
        snapshot.promise = transcribe(detector.phrase.slice(), context.sampleRate, true).then((text) => {
          snapshot.done = true;
          snapshot.text = text;
          if (current.partial === snapshot && detector.speaking && !current.talkedOver) {
            caption(text, false);
            detector.o.endSilenceMs = isUnfinished(text) ? 1600 : END_SILENCE_MS;
          }
          return text;
        }).catch(() => { snapshot.done = true; return null; });
      }

      node.port.onmessage = ({ data }) => {
        if (!current.active) return;
        const now = Date.now();
        const busy = core.isBusy();
        if (!busy) current.falseAlarms = 0;
        // Stop listening over a reply that keeps triggering on itself.
        // While working on screen he says nothing, so the microphone never needs closing.
        const mayBarge = core.taskRunning() || (bargeIn && current.falseAlarms < 3);
        if (!core.isConnected() || (busy && !mayBarge && !current.talkedOver)) current.deafUntil = now + ECHO_COOLDOWN_MS;
        if (!detector.speaking && now < current.deafUntil) {
          detector.reset();
          addLevel(0);
          return;
        }
        if (!detector.speaking) Object.assign(detector.o, core.isSpeaking() ? TALKING_OVER : QUIET);

        const { level, started, ended, voicedMs, phrase } = detector.push(data);
        addLevel(level);
        $("reactor").style.setProperty("--mic-level", Math.min(1, level * 8).toFixed(2));
        if (started) {
          current.lastActivity = now;
          current.partial = null;
          current.guess = null;
          current.partialAt = now;
          current.talkedOver = core.isBusy();
          detector.o.endSilenceMs = END_SILENCE_MS;
          core.pauseSpeech();
        }
        if (detector.speaking && now - current.partialAt >= PARTIAL_EVERY_MS
            && (!current.partial || current.partial.done) && detector.voicedMs > (current.partial?.voiced || 200)) {
          sendPartial();
        }
        // A short pause usually means you have finished, so start the accurate
        // transcription now; most of its time is then hidden by the end-of-speech wait.
        if (detector.speaking && detector.silentMs >= 260 && !current.guessing
            && current.guess?.voiced !== detector.voicedMs) {
          const guess = { voiced: detector.voicedMs, tail: 0 };
          current.guess = guess;
          current.guessing = true;
          guess.promise = transcribe(detector.phrase.slice(), context.sampleRate)
            .catch(() => null)
            .finally(() => { current.guessing = false; });
        }
        // A softly spoken last word stays under the speech threshold, so also track
        // the loudest sound since the early transcription.
        if (current.guess) current.guess.tail = Math.max(current.guess.tail, level);
        if (!ended) return;
        const talkedOver = current.talkedOver;
        const guess = current.guess;
        const quietBelow = Math.max(0.006, detector.noise * 1.5);
        current.talkedOver = false;
        current.partial = null;
        current.guess = null;
        if (!phrase) {
          core.resumeSpeech();
          return;
        }
        // Keep listening while this is transcribed, so "stop... what time is it?"
        // loses nothing. Phrases are handled strictly in the order spoken.
        current.pending++;
        current.queue = current.queue.then(async () => {
          try {
            // If nothing was voiced since the early transcription, it is the answer.
            const complete = guess && guess.voiced === voicedMs && guess.tail < quietBelow;
            let heard = complete ? await guess.promise : null;
            if (heard === null) heard = await transcribe(phrase, context.sampleRate);
            if (current.active) {
              await handle(current, heard, talkedOver, () => detector.speaking || current.pending > 1);
            }
          } catch (error) {
            core.resumeSpeech();
            hud.log(`VOICE ERROR · ${error.message}`, false);
          } finally {
            current.pending--;
          }
        });
      };

      current.timer = setInterval(() => {
        if (context.state === "suspended") context.resume();
        let next;
        if (detector.speaking) {
          next = "listening";
        } else if (core.isBusy() || current.pending > 0) {
          next = core.state() === "speaking" ? "speaking" : "thinking";
          // The idle countdown starts once JARVIS has finished.
          current.lastActivity = Date.now();
        } else {
          next = Date.now() - current.lastActivity < IDLE_TO_HEARING_MS ? "listening" : "hearing";
          if (core.state() !== next) core.setState(next);
        }
        show(next);
        draw();
      }, 60);

      stream.getAudioTracks()[0].addEventListener("ended", () => {
        hud.log("MICROPHONE DISCONNECTED", false);
        stop();
      });

      current.close = () => {
        current.active = false;
        clearInterval(current.timer);
        stream.getTracks().forEach((t) => t.stop());
        context.close();
        core.resumeSpeech();
        $("reactor").style.removeProperty("--mic-level");
      };
      return current;
    } catch (error) {
      stream.getTracks().forEach((t) => t.stop());
      context?.close();
      throw error;
    }
  }

  async function start() {
    if (session || starting) return;
    starting = true;
    try {
      session = await open();
      core.setMic(true);
      // Load the accurate model now, so the first command is not kept waiting.
      // A faint hum, because the backend skips pure silence without loading anything.
      const hum = Float32Array.from({ length: 16000 }, (_, i) => 0.01 * Math.sin(i / 20));
      transcribe([hum], 16000).catch(() => {});
      hud.log("VOICE MODE ENGAGED");
    } catch (error) {
      hud.log(`MICROPHONE UNAVAILABLE · ${error.message}`, false);
      caption("Allow the microphone in System Settings › Privacy & Security, then press the mic button.", false);
      show("off");
    } finally {
      starting = false;
    }
  }

  function stop() {
    if (!session) return;
    session.close();
    session = null;
    levels.fill(0);
    micLevel = 0;
    core.setMic(false);
    core.setState("standby");
    show("off");
    draw();
    hud.log("VOICE MODE OFF");
  }

  function toggle() {
    if (session) stop();
    else start();
  }

  function showNameMode() {
    nameBtn.textContent = requireName ? "NAME REQUIRED" : "OPEN MIC";
    nameBtn.classList.toggle("on", requireName);
    nameBtn.setAttribute("aria-pressed", String(requireName));
    if (!session) show("off");
  }

  window.JarvisVoice = {
    toggle,
    isOn: () => Boolean(session),
    mode: () => mode,
    level: () => micLevel,
    bargeIn: () => bargeIn,
    setBargeIn(on) {
      bargeIn = on;
      localStorage.setItem("jarvis.bargeIn", on ? "1" : "0");
    },
  };

  // After an interruption JARVIS is all ears: no name needed for the next request.
  window.addEventListener("jarvis:interrupted", () => {
    if (!session) return;
    session.expectUntil = Date.now() + 8000;
    session.lastActivity = Date.now();
    session.deafUntil = 0;
    session.falseAlarms = 0;
  });

  micBtn.addEventListener("click", toggle);
  nameBtn.addEventListener("click", () => {
    requireName = !requireName;
    localStorage.setItem("jarvis.requireName", requireName ? "1" : "0");
    showNameMode();
  });
  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "j") {
      event.preventDefault();
      toggle();
    }
  });
  // WebKit may hold audio back until the first interaction.
  document.addEventListener("click", () => session?.context.resume());

  showNameMode();
  start();
});
