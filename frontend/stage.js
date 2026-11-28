/** The full-screen voice mode: a living orb, live captions and sources. */
document.addEventListener("DOMContentLoaded", () => {
  const core = window.JarvisCore;
  const $ = (id) => document.getElementById(id);
  const stage = $("stage");
  const orb = $("orb");
  const you = $("stage-you");
  const reply = $("stage-jarvis");
  const status = $("stage-status");
  const sources = $("stage-sources");
  const micButton = $("stage-mic");
  const stopButton = $("stage-stop");
  const bargeButton = $("stage-barge");
  const voice = () => window.JarvisVoice;

  const COLOURS = {
    off: [210, 12], listening: [190, 90], hearing: [222, 55], thinking: [42, 95], speaking: [158, 75],
  };
  const LABELS = {
    off: "MIC OFF", listening: "LISTENING", hearing: "HEARING", thinking: "THINKING", speaking: "SPEAKING",
  };
  let energy = 0;
  let hue = 190;
  let frame = null;

  function currentMode() {
    const mode = voice()?.mode() || "off";
    // With the microphone off, still show what JARVIS is doing.
    if (mode === "off" && core.isBusy()) return core.isSpeaking() ? "speaking" : "thinking";
    return mode;
  }

  /** Instrument rings round the orb: turning with his state, swelling with sound. */
  function rings(g, size, t, saturation, mode) {
    const centre = size / 2;
    const still = mode === "off" || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const speed = still ? 0 : mode === "thinking" ? 1.5 : 0.22;
    const colour = (alpha) => `hsl(${hue} ${saturation}% 68% / ${alpha})`;
    g.lineCap = "butt";
    [[0.43, 0.006, [[0, 1.5], [2.2, 0.5], [3.4, 1.9]], 1, 0.55],
      [0.455, 0.002, [[0.6, 2.4], [3.9, 1.7]], -0.7, 0.4]].forEach(([radius, width, arcs, way, alpha]) => {
      g.lineWidth = size * width;
      g.strokeStyle = colour(alpha);
      arcs.forEach(([from, length]) => {
        g.beginPath();
        g.arc(centre, centre, size * (radius + energy * 0.012), from + t * speed * way, from + length + t * speed * way);
        g.stroke();
      });
    });
    g.lineWidth = Math.max(1, size * 0.002);
    for (let i = 0; i < 72; i++) {
      const angle = (i / 72) * Math.PI * 2;
      const long = i % 6 === 0;
      const inner = size * (long ? 0.472 : 0.48);
      g.strokeStyle = colour(long ? 0.5 : 0.22);
      g.beginPath();
      g.moveTo(centre + Math.cos(angle) * inner, centre + Math.sin(angle) * inner);
      g.lineTo(centre + Math.cos(angle) * size * 0.492, centre + Math.sin(angle) * size * 0.492);
      g.stroke();
    }
  }

  function paint(time) {
    frame = requestAnimationFrame(paint);
    const mode = currentMode();
    const size = Math.round(orb.clientWidth * (window.devicePixelRatio || 1));
    if (orb.width !== size) orb.width = orb.height = size;
    const g = orb.getContext("2d");
    const [targetHue, saturation] = COLOURS[mode];
    hue += (targetHue - hue) * 0.08;
    const raw = mode === "speaking" ? core.outputLevel() : voice()?.level() || 0;
    const wobble = mode === "thinking" ? 0.22 : mode === "off" ? 0 : 0.05;
    energy += (Math.max(Math.min(1, raw * 6), wobble) - energy) * 0.18;
    const t = time / 1000;
    const centre = size / 2;
    g.clearRect(0, 0, size, size);
    rings(g, size, t, saturation, mode);
    for (let layer = 3; layer >= 0; layer--) {
      const radius = size * (0.23 + layer * 0.028) * (1 + energy * 0.22) * (1 + 0.018 * Math.sin(t * 1.6 + layer));
      g.beginPath();
      for (let i = 0; i <= 120; i++) {
        const angle = (i / 120) * Math.PI * 2;
        const ripple = Math.sin(angle * 3 + t * (mode === "thinking" ? 4 : 1.4) + layer)
          + 0.6 * Math.sin(angle * 5 - t * 2.1 - layer * 2);
        const r = radius * (1 + ripple * (0.012 + energy * 0.07));
        const x = centre + Math.cos(angle) * r;
        const y = centre + Math.sin(angle) * r;
        if (i) g.lineTo(x, y);
        else g.moveTo(x, y);
      }
      g.closePath();
      if (layer === 0) {
        const fill = g.createRadialGradient(centre - radius * 0.3, centre - radius * 0.35, radius * 0.1, centre, centre, radius * 1.15);
        fill.addColorStop(0, `hsl(${hue} ${saturation}% 88%)`);
        fill.addColorStop(0.45, `hsl(${hue} ${saturation}% 58%)`);
        fill.addColorStop(1, `hsl(${hue + 28} ${saturation}% 24%)`);
        g.fillStyle = fill;
        g.shadowColor = `hsl(${hue} ${saturation}% 60%)`;
        g.shadowBlur = size * (0.05 + energy * 0.09);
        g.fill();
        g.shadowBlur = 0;
      } else {
        g.fillStyle = `hsl(${hue} ${saturation}% 60% / ${0.12 - layer * 0.025})`;
        g.fill();
      }
    }
    $("stage-state").textContent = LABELS[mode];
    const on = voice()?.isOn();
    micButton.textContent = on ? "MIC ON" : "MIC OFF";
    micButton.classList.toggle("off", !on);
    stopButton.disabled = !core.isBusy();
    bargeButton.textContent = `VOICE INTERRUPT: ${voice()?.bargeIn() ? "ON" : "OFF"}`;
  }

  function setOpen(open) {
    stage.hidden = !open;
    localStorage.setItem("jarvis.stage", open ? "1" : "0");
    cancelAnimationFrame(frame);
    if (open) frame = requestAnimationFrame(paint);
  }

  function clearReply() {
    reply.textContent = "";
    status.textContent = "";
    sources.replaceChildren();
  }

  function showReply(text) {
    reply.textContent = text;
    reply.scrollTop = reply.scrollHeight;
  }

  window.addEventListener("jarvis:caption", ({ detail }) => {
    if (!detail.text) return;
    you.textContent = detail.text;
    you.classList.toggle("partial", !detail.final);
  });
  window.addEventListener("jarvis:turn", ({ detail }) => {
    you.textContent = detail.query;
    you.classList.remove("partial");
    clearReply();
    status.textContent = "Thinking…";
  });
  window.addEventListener("jarvis:said", ({ detail }) => {
    clearReply();
    showReply(detail.text);
  });
  window.addEventListener("jarvis:event", ({ detail }) => {
    showReply(detail.reply.text);
    status.textContent = detail.reply.status;
    if (detail.type === "sources" && detail.reply.el) {
      // Reuse the console's chips; their click handlers are re-attached here.
      const originals = [...detail.reply.el.querySelectorAll(".source-chip")];
      sources.replaceChildren(...originals.map((chip) => {
        const copy = chip.cloneNode(true);
        copy.addEventListener("click", () => chip.click());
        return copy;
      }));
    }
  });
  window.addEventListener("jarvis:interrupted", () => { status.textContent = "Interrupted. Go ahead, I'm listening."; });

  $("stage-open").addEventListener("click", () => setOpen(true));
  $("stage-close").addEventListener("click", () => setOpen(false));
  micButton.addEventListener("click", () => voice()?.toggle());
  stopButton.addEventListener("click", () => core.interrupt());
  bargeButton.addEventListener("click", () => voice()?.setBargeIn(!voice().bargeIn()));

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (core.isBusy()) core.interrupt();
      else if (!stage.hidden) setOpen(false);
    } else if (event.code === "Space" && !stage.hidden && !/^(INPUT|TEXTAREA|BUTTON)$/.test(event.target.tagName)) {
      event.preventDefault();
      core.interrupt();
    }
  });

  setOpen(localStorage.getItem("jarvis.stage") !== "0");
});
