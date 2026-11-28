/**
 * JARVIS HUD layer: boot sequence, spoken greeting, live vitals, action feed,
 * one-tap protocols, spoken reminders and the hands-free "Jarvis" wake word.
 * Loaded after app.js and talks to it through window.JarvisCore.
 */
document.addEventListener("DOMContentLoaded", () => {
  const core = window.JarvisCore;
  if (!core) return;
  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function api(path, options = {}) {
    const resp = await fetch(`${core.bridgeUrl}${path}`, { signal: AbortSignal.timeout(5000), cache: "no-store", ...options });
    if (!resp.ok) throw new Error(`${path} returned ${resp.status}`);
    return resp.json();
  }

  // --- Action feed ---
  const feed = $("activity-feed");
  function log(text, ok = true) {
    const item = document.createElement("li");
    item.className = ok ? "ok" : "fail";
    item.textContent = `${new Date().toLocaleTimeString([], { hour12: false })}  ${text}`;
    feed.prepend(item);
    while (feed.children.length > 3) feed.lastChild.remove();
  }
  window.addEventListener("jarvis:tools", (event) => {
    event.detail.forEach((t) => {
      const arg = Object.values(t.args || {})[0];
      const label = t.tool.replace(/_/g, " ").toUpperCase();
      log(`${label}${arg !== undefined ? ` · ${String(arg).slice(0, 40)}` : ""}${t.ok === false ? " · FAILED" : ""}`, t.ok !== false);
    });
  });

  // --- Clock and vitals ---
  function tickClock() {
    const now = new Date();
    $("hud-time").textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
    $("hud-date").textContent = now.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" }).toUpperCase();
  }
  tickClock();
  setInterval(tickClock, 1000);

  function gauge(id, text, fill, alert) {
    const el = $(id);
    el.querySelector("b").textContent = text;
    el.querySelector("i").style.setProperty("--fill", `${fill ?? 0}%`);
    el.classList.toggle("alert", Boolean(alert));
  }

  let warnedLowPower = false;
  async function refreshVitals() {
    try {
      const v = await api("/api/vitals");
      const pct = (n) => (n === null || n === undefined ? "--" : `${n}%`);
      const low = v.battery_percent !== null && v.battery_percent <= 20 && !v.charging;
      gauge("gauge-battery", `${pct(v.battery_percent)}${v.charging ? "⚡" : ""}`, v.battery_percent, low);
      gauge("gauge-cpu", pct(v.cpu_load_percent), v.cpu_load_percent, v.cpu_load_percent >= 90);
      gauge("gauge-memory", pct(v.memory_used_percent), v.memory_used_percent, v.memory_used_percent >= 90);
      gauge("gauge-disk", `${v.disk_free_gb}G`, Math.min(100, v.disk_free_gb), v.disk_free_gb < 10);
      if (low && !warnedLowPower && booted && !core.isBusy()) {
        warnedLowPower = true;
        log("LOW POWER WARNING", false);
        core.say(`Pardon the interruption, ${title}. Power is at ${v.battery_percent} percent.`);
      }
      if (!low) warnedLowPower = false;
    } catch {
      ["battery", "cpu", "memory", "disk"].forEach((g) => gauge(`gauge-${g}`, "--", 0));
    }
  }
  setInterval(refreshVitals, 10000);

  // --- Spoken reminders ---
  const alertQueue = [];
  setInterval(async () => {
    if (!core.isConnected()) return;
    try {
      alertQueue.push(...await api("/api/alerts/drain", { method: "POST" }));
    } catch (err) {
      console.warn("Could not check reminders:", err);
    }
    if (alertQueue.length && !core.isBusy()) {
      const { text } = alertQueue.shift();
      log(`REMINDER · ${text}`);
      core.say(`A reminder, ${title}: ${text}`);
    }
  }, 4000);

  // --- Protocol chips ---
  let title = "sir";
  function renderProtocols(names) {
    const bar = $("protocol-bar");
    bar.replaceChildren();
    const chips = [["Status report", "Give me a status report."],
      ...names.map((n) => [`${n} protocol`, `Run the ${n} protocol.`])];
    chips.forEach(([label, command]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.addEventListener("click", () => core.submit(command));
      bar.appendChild(button);
    });
  }

  // --- Boot sequence ---
  const boot = $("boot");
  let booted = false;
  let skipBoot = false;
  boot.addEventListener("click", () => { skipBoot = true; boot.classList.add("done"); });

  function bootLine(text, ok = true) {
    const li = document.createElement("li");
    li.className = ok ? "ok" : "fail";
    li.textContent = text;
    $("boot-log").appendChild(li);
  }

  async function runBoot() {
    const pause = () => sleep(skipBoot ? 0 : 380);
    bootLine("Initialising arc reactor interface");
    await pause();
    let briefing = null;
    for (let attempt = 0; attempt < 8 && !briefing; attempt++) {
      try { briefing = await api("/api/briefing"); } catch { await sleep(700); }
    }
    bootLine(briefing ? "Local bridge online" : "Local bridge unreachable", Boolean(briefing));
    await pause();
    if (briefing) {
      title = briefing.title;
      renderProtocols(briefing.protocols);
      bootLine(`Memory banks loaded · ${briefing.memory_count} facts`);
      await pause();
      bootLine(`Protocols armed · ${briefing.protocols.length}`);
      await pause();
      await refreshVitals();
      // The greeting already mentions low power, so don't repeat it straight away.
      warnedLowPower = $("gauge-battery").classList.contains("alert");
      bootLine("Systems nominal");
      await sleep(skipBoot ? 0 : 700);
    } else {
      await sleep(skipBoot ? 0 : 1500);
      renderProtocols([]);
    }
    boot.classList.add("done");
    booted = true;
    if (briefing) {
      log("SYSTEMS ONLINE");
      if (!core.isBusy()) core.say(briefing.greeting);
    }
  }

  // --- Hands-free wake word ---
  // Each phrase is captured only while someone is speaking, transcribed locally,
  // and acted on only if it contains "Jarvis" (or directly follows it).
  const wakeBtn = $("wake-btn");
  const SPEECH_RMS = 0.025;
  const SILENCE_MS = 1100;
  const MAX_PHRASE_MS = 15000;
  const IDLE_RESTART_MS = 4000;
  let session = null;
  let awaitingCommandUntil = 0;

  // Whisper often mangles the name ("Jarmvis", "Hijarvas", "Jarim Vis"), so
  // compare the opening words by spelling distance instead of exact text.
  function distance(a, b) {
    let row = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      const next = [i];
      for (let j = 1; j <= b.length; j++) {
        next[j] = Math.min(next[j - 1] + 1, row[j] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
      row = next;
    }
    return row[b.length];
  }

  /** Text after the wake word, or null if the phrase was not addressed to JARVIS. */
  function afterWakeWord(heard) {
    const words = [...heard.matchAll(/[A-Za-z']+/g)];
    for (let start = 0; start < Math.min(3, words.length); start++) {
      for (const size of [1, 2]) {
        const group = words.slice(start, start + size);
        if (group.length < size) continue;
        const name = group.map((w) => w[0].toLowerCase()).join("").replace(/^(hey|hi|okay|ok)(?=j)/, "");
        if (/^j.*r.*v/.test(name) && distance(name, "jarvis") <= 2) {
          const last = group[group.length - 1];
          return heard.slice(last.index + last[0].length).replace(/^[\s,.!?:-]+/, "").trim();
        }
      }
    }
    return null;
  }

  async function handlePhrase(blob) {
    const resp = await fetch(`${core.bridgeUrl}/api/voice/transcribe`, {
      method: "POST", headers: { "Content-Type": blob.type }, body: blob, signal: AbortSignal.timeout(180000),
    });
    if (!resp.ok) throw new Error((await resp.json()).detail || "Transcription failed");
    const heard = ((await resp.json()).text || "").trim();
    if (!heard || core.isBusy()) return;
    let command = afterWakeWord(heard);
    if (command === null && Date.now() < awaitingCommandUntil) command = heard;
    if (command === null) return;
    awaitingCommandUntil = 0;
    if (command.length < 3) {
      log("WAKE WORD");
      await core.speak(`Yes, ${title}?`);
      awaitingCommandUntil = Date.now() + 8000;
      core.setState("listening");
      return;
    }
    log(`HEARD · ${command.slice(0, 50)}`);
    core.submit(command);
  }

  async function startWake() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    const context = new AudioContext();
    await context.resume();
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
    const current = { active: true };
    let recorder = null, chunks = [], startedAt = 0, lastVoice = 0, loudFrames = 0, transcribing = false;

    function finish(keep) {
      if (!recorder) return;
      const done = recorder, parts = chunks;
      recorder = null;
      done.onstop = async () => {
        if (!keep || !current.active) return;
        transcribing = true;
        try {
          await handlePhrase(new Blob(parts, { type: done.mimeType || "audio/webm" }));
        } catch (err) {
          log(`VOICE ERROR · ${err.message}`, false);
        } finally {
          transcribing = false;
        }
      };
      done.stop();
    }

    function record() {
      chunks = [];
      const parts = chunks;
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recorder.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
      recorder.start();
      startedAt = Date.now();
      lastVoice = 0;
      loudFrames = 0;
    }

    const timer = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      const rms = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
      $("reactor").style.setProperty("--mic-level", Math.min(1, rms * 8).toFixed(2));
      // Stay deaf while JARVIS is working or talking, so it never answers itself.
      if (core.isBusy() || transcribing || !core.isConnected()) { finish(false); return; }
      if (!recorder) { record(); return; }
      const now = Date.now();
      if (rms > SPEECH_RMS) { loudFrames++; lastVoice = now; }
      const spoke = loudFrames >= 3;
      if (spoke && (now - lastVoice > SILENCE_MS || now - startedAt > MAX_PHRASE_MS)) finish(true);
      else if (!spoke && now - startedAt > IDLE_RESTART_MS) finish(false);
    }, 60);

    current.stop = () => {
      current.active = false;
      clearInterval(timer);
      finish(false);
      stream.getTracks().forEach((t) => t.stop());
      context.close();
      $("reactor").style.removeProperty("--mic-level");
    };
    return current;
  }

  function showWake(on) {
    wakeBtn.textContent = `HEY JARVIS: ${on ? "ON" : "OFF"}`;
    wakeBtn.classList.toggle("on", on);
    wakeBtn.setAttribute("aria-pressed", String(on));
  }

  let toggling = false;
  async function toggleWake() {
    if (toggling) return;
    toggling = true;
    try {
      if (session) {
        session.stop();
        session = null;
        awaitingCommandUntil = 0;
      } else {
        session = await startWake();
      }
      showWake(Boolean(session));
      log(session ? "HANDS-FREE ENGAGED · say “Jarvis”" : "HANDS-FREE OFF");
    } catch (err) {
      log(`MICROPHONE UNAVAILABLE · ${err.message}`, false);
    } finally {
      toggling = false;
    }
  }
  wakeBtn.addEventListener("click", toggleWake);

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "j") {
      event.preventDefault();
      toggleWake();
    } else if (event.key === "Escape") {
      core.stopSpeech();
      skipBoot = true;
      boot.classList.add("done");
    }
  });

  // Hands-free stays off at launch: the microphone only opens when you ask for it.
  runBoot();
});
