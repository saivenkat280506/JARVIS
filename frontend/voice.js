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
  const { VoiceDetector, encodeWav, interpret, isEcho, isStopPhrase, isUnfinished } = window.JarvisVAD;
  const $ = (id) => document.getElementById(id);
  const emit = (name, detail) => window.dispatchEvent(new CustomEvent(name, { detail }));

  const IDLE_TO_HEARING_MS = 10000;
  const ECHO_COOLDOWN_MS = 350;
  const PARTIAL_EVERY_MS = 700;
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
    const full = requireName && (next === "listening" || next === "hearing") ? `${text} · SAY “JARVIS”` : text;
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

  async function transcribe(frames, sampleRate) {
    const response = await fetch(`${core.bridgeUrl}/api/voice/transcribe`, {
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

  async function handle(current, heard, talkedOver) {
    const spoken = core.spokenText();
    const action = interpret(heard, {
      // While music plays, lyrics would otherwise be taken as commands.
      requireName: requireName || hud.musicPlaying(),
      expectingCommand: Date.now() < current.expectUntil,
      needsApproval: core.needsApproval(),
    });
    const justSpoke = talkedOver || Date.now() - core.speechEndedAt() < 1500;
    const stopping = isStopPhrase(action.text) && !(justSpoke && spoken.toLowerCase().includes(action.text.toLowerCase()));
    if (action.type === "ignore" || (justSpoke && !stopping && action.type === "command" && isEcho(heard, spoken))) {
      caption("", true);
      if (talkedOver) {
        current.falseAlarms++;
        core.resumeSpeech();
      }
      return;
    }
    current.lastActivity = Date.now();
    caption(heard, true);
    if (talkedOver) core.interrupt();
    if (stopping) {
      hud.log("INTERRUPTED");
    } else if (action.type === "name") {
      await core.speak(`Yes, ${hud.title()}?`);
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
      const detector = new VoiceDetector({ endSilenceMs: 750 });
      const current = {
        active: true, context, transcribing: false, expectUntil: 0, lastActivity: Date.now(),
        deafUntil: 0, talkedOver: false, falseAlarms: 0, partial: null, partialAt: 0,
      };

      // Live captions: transcribe what has been said so far, one request at a time.
      function sendPartial() {
        const snapshot = { voiced: detector.voicedMs, done: false, text: "" };
        current.partial = snapshot;
        current.partialAt = Date.now();
        snapshot.promise = transcribe(detector.phrase.slice(), context.sampleRate).then((text) => {
          snapshot.done = true;
          snapshot.text = text;
          if (current.partial === snapshot && detector.speaking && !current.talkedOver) {
            caption(text, false);
            detector.o.endSilenceMs = isUnfinished(text) ? 1500 : 750;
          }
          return text;
        }).catch(() => { snapshot.done = true; return null; });
      }

      node.port.onmessage = async ({ data }) => {
        if (!current.active) return;
        const now = Date.now();
        const busy = core.isBusy();
        if (!busy) current.falseAlarms = 0;
        // Stop listening over a reply that keeps triggering on itself.
        const mayBarge = bargeIn && current.falseAlarms < 3;
        if (!core.isConnected() || (busy && !mayBarge && !current.talkedOver)) current.deafUntil = now + ECHO_COOLDOWN_MS;
        if (!detector.speaking && (now < current.deafUntil || current.transcribing)) {
          detector.reset();
          addLevel(0);
          return;
        }
        if (current.transcribing) { addLevel(0); return; }
        if (!detector.speaking) Object.assign(detector.o, core.isSpeaking() ? TALKING_OVER : QUIET);

        const { level, started, ended, voicedMs, phrase } = detector.push(data);
        addLevel(level);
        $("reactor").style.setProperty("--mic-level", Math.min(1, level * 8).toFixed(2));
        if (started) {
          current.lastActivity = now;
          current.partial = null;
          current.partialAt = now;
          current.talkedOver = core.isBusy();
          detector.o.endSilenceMs = 750;
          core.pauseSpeech();
        }
        if (detector.speaking && now - current.partialAt >= PARTIAL_EVERY_MS
            && (!current.partial || current.partial.done) && detector.voicedMs > (current.partial?.voiced || 200)) {
          sendPartial();
        }
        if (!ended) return;
        const talkedOver = current.talkedOver;
        const snapshot = current.partial;
        current.talkedOver = false;
        current.partial = null;
        if (!phrase) {
          core.resumeSpeech();
          return;
        }
        current.transcribing = true;
        try {
          // If nothing was voiced since the last caption, it is already the answer.
          let heard = snapshot && snapshot.voiced === voicedMs ? await snapshot.promise : null;
          if (heard === null) heard = await transcribe(phrase, context.sampleRate);
          if (current.active) await handle(current, heard, talkedOver);
        } catch (error) {
          core.resumeSpeech();
          hud.log(`VOICE ERROR · ${error.message}`, false);
        } finally {
          current.transcribing = false;
        }
      };

      current.timer = setInterval(() => {
        if (context.state === "suspended") context.resume();
        let next;
        if (detector.speaking) {
          next = "listening";
        } else if (core.isBusy() || current.transcribing) {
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
