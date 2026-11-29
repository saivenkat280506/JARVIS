/**
 * The reactor's live parts, the computer-use lighting inside the window and the
 * cursor style picker. Loaded last; talks to the rest through window events.
 */
document.addEventListener("DOMContentLoaded", () => {
  const core = window.JarvisCore;
  const $ = (id) => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function shape(name, attributes, parent) {
    const node = document.createElementNS(SVG, name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    parent.appendChild(node);
    return node;
  }
  const polar = (radius, degrees) => {
    const angle = ((degrees - 90) * Math.PI) / 180;
    return [220 + radius * Math.cos(angle), 220 + radius * Math.sin(angle)];
  };
  const point = (radius, degrees) => polar(radius, degrees).map((n) => n.toFixed(2)).join(" ");

  // --- The ten coils round the reactor's core ---
  const svg = $("reactor-svg");
  const coils = shape("g", { class: "coils" }, svg);
  for (let i = 0; i < 10; i++) {
    const from = i * 36 + 5;
    const to = from + 26;
    shape("path", {
      d: `M ${point(75, from)} A 75 75 0 0 1 ${point(75, to)} L ${point(62, to - 1.5)} `
        + `A 62 62 0 0 0 ${point(62, from + 1.5)} Z`,
      style: `--i:${i}`,
    }, coils);
  }

  // --- A ring that moves with real sound: yours while listening, his while speaking ---
  const BARS = 72;
  const wave = shape("g", { class: "voice-ring" }, svg);
  const bars = Array.from({ length: BARS }, (_, i) => {
    const [x1, y1] = polar(195, (i * 360) / BARS);
    return shape("line", { x1, y1, x2: x1, y2: y1 }, wave);
  });
  const history = new Array(BARS / 2 + 1).fill(0);
  let quiet = true;

  function level() {
    if (core.isSpeaking()) return core.outputLevel();
    const voice = window.JarvisVoice;
    return voice?.isOn() ? voice.level() : 0;
  }

  function drawWave() {
    // Nothing to draw behind the full-screen voice view or in a hidden window.
    if (document.hidden || !$("stage").hidden) return;
    const now = Math.min(1, Math.max(0, level() - 0.004) * 7);
    history.unshift(now);
    history.pop();
    const loud = history.some((value) => value > 0.02);
    if (!loud && quiet) return;
    quiet = !loud;
    wave.classList.toggle("active", loud);
    bars.forEach((bar, i) => {
      // Mirrored: sound starts at the top and runs down both sides.
      const value = history[Math.min(i, BARS - i)];
      const [x2, y2] = polar(195 + value * 17, (i * 360) / BARS);
      bar.setAttribute("x2", x2.toFixed(2));
      bar.setAttribute("y2", y2.toFixed(2));
    });
  }
  if (!still) setInterval(drawWave, 40);

  // --- Computer use lights the window too ---
  const LINGER = { done: 1800, stopped: 2200, waiting: 14000 };
  let fade = null;
  function showControl(state) {
    clearTimeout(fade);
    if (!state) delete document.body.dataset.control;
    else document.body.dataset.control = state;
    if (LINGER[state]) fade = setTimeout(() => showControl(""), LINGER[state]);
  }
  window.addEventListener("jarvis:control", ({ detail }) => showControl(detail.state));
  window.addEventListener("jarvis:turn", () => showControl(""));
  window.addEventListener("jarvis:mode", ({ detail }) => {
    if (detail.on !== document.body.classList.contains("computer-mode")) {
      window.JarvisHud?.log(detail.on ? `COMPUTER MODE · ${detail.app.toUpperCase()}` : "COMPUTER MODE OFF");
    }
    document.body.classList.toggle("computer-mode", detail.on);
  });

  // --- Cursor style ---
  const COLOURS = {
    black: "#111111", blue: "#0654f5", purple: "#8322f5", green: "#12ac2e",
    orange: "#ff7a14", red: "#f03448", yellow: "#ffc70e", cyan: "#02cde0",
  };
  const ARROW = "M3.4 5.6C2.8 3.9 4.4 2.3 6.1 2.9L26.2 9.9c1.9.7 2 3.3.2 4.2l-8 3.7-3.9 8.2"
    + "c-.9 1.8-3.5 1.7-4.1-.2Z";
  const cursorIcon = (colour) => `<svg viewBox="0 0 30 30" aria-hidden="true"><path d="${ARROW}" fill="${colour}" `
    + `stroke="#fff" stroke-width="2.6" stroke-linejoin="round" paint-order="stroke"/></svg>`;

  const button = $("control-btn");
  const menu = $("control-menu");
  const swatches = $("cursor-swatches");
  const edge = $("edge-toggle");
  const note = $("control-note");
  let chosen = localStorage.getItem("jarvis.cursor") || "cyan";

  function paintChoice() {
    const colour = COLOURS[chosen] || COLOURS.cyan;
    document.body.style.setProperty("--cursor-colour", colour);
    // A black cursor needs a light that can be seen.
    document.body.style.setProperty("--control-light", chosen === "black" ? "#c9d6e3" : colour);
    swatches.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-checked", String(b.dataset.colour === chosen));
    });
  }

  async function request(path, body) {
    const response = await fetch(`${core.bridgeUrl}${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(60000),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Error ${response.status}`);
    return response.json();
  }

  function apply(saved) {
    if (!saved?.color) return;
    chosen = saved.color;
    edge.checked = saved.edge !== false;
    localStorage.setItem("jarvis.cursor", chosen);
    paintChoice();
  }

  async function save(change) {
    try {
      apply(await request("/api/control", change));
      note.textContent = "Saved.";
    } catch {
      note.textContent = "I could not save that. Is the backend running?";
    }
  }

  Object.entries(COLOURS).forEach(([name, colour]) => {
    const swatch = document.createElement("button");
    swatch.type = "button";
    swatch.dataset.colour = name;
    swatch.setAttribute("role", "radio");
    swatch.setAttribute("aria-label", `${name} cursor`);
    swatch.title = name[0].toUpperCase() + name.slice(1);
    swatch.innerHTML = cursorIcon(colour);
    swatch.addEventListener("click", () => {
      chosen = name;
      paintChoice();
      save({ color: name });
    });
    swatches.appendChild(swatch);
  });
  document.querySelectorAll(".control-btn .control-glyph").forEach((glyph) => {
    glyph.innerHTML = cursorIcon("var(--cursor-colour)");
  });
  paintChoice();

  // The backend may still be starting when the window opens.
  async function load(attempts = 12) {
    try {
      apply(await request("/api/control"));
    } catch {
      if (attempts > 1) setTimeout(() => load(attempts - 1), 1500);
    }
  }
  load();

  function open(show) {
    menu.hidden = !show;
    button.setAttribute("aria-expanded", String(show));
    if (show) note.textContent = "Shown while JARVIS clicks and types for you.";
  }
  button.addEventListener("click", () => open(menu.hidden));
  edge.addEventListener("change", () => save({ edge: edge.checked }));
  $("control-preview").addEventListener("click", async () => {
    note.textContent = "Starting the preview…";
    try {
      await request("/api/control/preview", {});
      note.textContent = "Playing now. Nothing is clicked or typed.";
    } catch (error) {
      note.textContent = `Preview failed: ${error.message}`;
    }
  });
  document.addEventListener("pointerdown", (event) => {
    if (!menu.hidden && !menu.contains(event.target) && !button.contains(event.target)) open(false);
  });
  // Escape closes the picker first, before it interrupts or leaves anything.
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !menu.hidden) {
      event.stopPropagation();
      open(false);
      button.focus();
    }
  }, true);
});
