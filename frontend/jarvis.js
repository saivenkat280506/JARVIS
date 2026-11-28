/**
 * JARVIS HUD layer: boot sequence, spoken greeting, live vitals, action feed,
 * one-tap protocols and spoken reminders. Voice mode lives in voice.js.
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

  window.addEventListener("jarvis:tools", () => refreshVitals());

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
  let musicPlaying = false;
  async function refreshVitals() {
    try {
      const v = await api("/api/vitals");
      musicPlaying = Boolean(v.music_playing);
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

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      skipBoot = true;
      boot.classList.add("done");
    }
  });

  window.JarvisHud = { log, title: () => title, musicPlaying: () => musicPlaying };

  runBoot();
});
