/**
 * JARVIS Operational Workspace — Client Engine
 * 
 * Features:
 *  - 180-tick Concentric SVG Arc Reactor HUD
 *  - Responsive State Machine: STANDBY, LISTENING, THINKING, SPEAKING
 *  - Inner Ring Bounces on response (clean, bar-free center)
 *  - Speech Recognition (Microphone / local faster-whisper via backend)
 *  - Speech Synthesis (Local Pocket TTS via backend)
 *  - Real-time Backend API Bridge to http://127.0.0.1:8765
 *  - Dynamic Telemetry HUD with live diagnostic telemetry
 */

document.addEventListener("DOMContentLoaded", () => {
  // --- DOM References ---
  const reactor = document.getElementById("reactor");
  const ticksGroup = document.getElementById("ticks-group");
  const centerStateText = document.getElementById("center-state-text");
  const centerSubstateText = document.getElementById("center-substate-text");
  const statusDot = document.getElementById("status-dot");
  const telemetryStatusText = document.getElementById("telemetry-status-text");
  const telemetryLatency = document.getElementById("telemetry-latency");
  const telemetryVoice = document.getElementById("telemetry-voice");
  const telemetryRouter = document.getElementById("telemetry-router");
  const telemetryMemory = document.getElementById("telemetry-memory");
  const telemetryBridge = document.getElementById("telemetry-bridge");
  
  const headerRoutingText = document.getElementById("header-routing-text");
  const headerBridgeText = document.getElementById("header-bridge-text");

  const chatScroll = document.getElementById("chat-scroll");
  const composerForm = document.getElementById("composer-form");
  const commandInput = document.getElementById("command-input");
  const sendBtn = document.getElementById("send-btn");
  const micBtn = document.getElementById("mic-btn");
  const micIconBox = document.getElementById("mic-icon-box");
  const speakerBtn = document.getElementById("speaker-btn");
  const speakerIconBox = document.getElementById("speaker-icon-box");
  const clearChatBtn = document.getElementById("clear-chat-btn");
  const voiceNote = document.getElementById("voice-note");
  const transcriptionContainer = document.getElementById("transcription-container");
  const transcriptionText = document.getElementById("transcription-text");

  // --- Configuration & State ---
  const BRIDGE_URL = "http://127.0.0.1:8765";
  let bridgeConnected = false;
  let currentState = "standby";
  let isProcessing = false;
  let approvalPending = false;
  let approvalKind = "";     // "message" for a WhatsApp message read back and waiting
  let approvalAt = 0;        // when it began waiting
  let readBackCut = false;   // its read-back was cut off, so approving needs the name
  let speakerEnabled = true;
  let latestMeasuredLatency = null;
  let lastDiagnostics = null;

  const stateSubtitles = {
    standby: "READY",
    listening: "GO AHEAD",
    hearing: "STANDING BY",
    thinking: "PROCESSING",
    speaking: "SYNTHESIZING"
  };

  // --- 1. Generate Arc Reactor 180 Precision Ticks ---
  function generateReactorTicks() {
    if (!ticksGroup) return;
    const count = 180;
    const cx = 220;
    const cy = 220;
    const outerR = 215;

    let svgHtml = "";
    for (let i = 0; i < count; i++) {
      const angle = (i * Math.PI) / 90; // 2 deg per tick
      const isMajor = (i % 15 === 0);
      const isMedium = (i % 5 === 0);
      const innerR = isMajor ? 204 : (isMedium ? 208 : 211);
      const strokeWidth = isMajor ? 1.5 : 0.7;

      const x1 = cx + Math.sin(angle) * innerR;
      const y1 = cy - Math.cos(angle) * innerR;
      const x2 = cx + Math.sin(angle) * outerR;
      const y2 = cy - Math.cos(angle) * outerR;

      svgHtml += `<line x1="${x1.toFixed(3)}" y1="${y1.toFixed(3)}" x2="${x2.toFixed(3)}" y2="${y2.toFixed(3)}" class="ring-tick" stroke-width="${strokeWidth}"></line>`;
    }
    ticksGroup.innerHTML = svgHtml;
  }
  generateReactorTicks();

  // --- 2. Live Telemetry HUD Synchronization ---
  function updateTelemetryUI() {
    if (bridgeConnected && lastDiagnostics) {
      if (telemetryBridge) telemetryBridge.textContent = "READY";
      if (headerBridgeText) {
        headerBridgeText.innerHTML = `<span style="color:var(--primary); font-weight:600;">ONLINE (PORT ${lastDiagnostics.bridge?.port || 8765})</span>`;
      }

      // Router provider & model
      const routerData = lastDiagnostics.router || {};
      const modelName = (routerData.model || lastDiagnostics.llm_model || "UNKNOWN").toUpperCase();
      const providerName = (routerData.provider || "OLLAMA").toUpperCase();
      const routerDisplay = routerData.display || `${providerName} / ${modelName}`;
      const ollamaState = routerData.ollama_state || "starting";
      if (telemetryRouter) telemetryRouter.textContent = routerDisplay;
      if (headerRoutingText) {
        headerRoutingText.textContent = ollamaState === "ready" ? `READY (${modelName})` : `${ollamaState.toUpperCase()} (${modelName})`;
      }

      // Voice engine state
      const voiceState = lastDiagnostics.voice_engine?.state || lastDiagnostics.voice_engine_state || "UNAVAILABLE";
      if (telemetryVoice) telemetryVoice.textContent = voiceState;

      // Memory metrics
      const memDisplay = lastDiagnostics.memory?.display || "N/A";
      if (telemetryMemory) telemetryMemory.textContent = memDisplay;

      // Measured latency
      if (latestMeasuredLatency !== null) {
        if (telemetryLatency) telemetryLatency.textContent = `${latestMeasuredLatency}ms`;
      } else if (lastDiagnostics.latency?.display) {
        if (telemetryLatency) telemetryLatency.textContent = lastDiagnostics.latency.display;
      } else if (lastDiagnostics.latest_latency_ms !== null && lastDiagnostics.latest_latency_ms !== undefined) {
        if (telemetryLatency) telemetryLatency.textContent = `${Math.round(lastDiagnostics.latest_latency_ms)}ms`;
      } else {
        if (telemetryLatency) telemetryLatency.textContent = "N/A";
      }

      // System lifecycle status
      if (telemetryStatusText) telemetryStatusText.textContent = currentState.toUpperCase();
      if (statusDot) statusDot.className = `status-dot ${currentState}`;
      if (centerStateText) centerStateText.textContent = currentState.toUpperCase();
      if (centerSubstateText) centerSubstateText.textContent = stateSubtitles[currentState] || "READY";
      if (reactor) {
        reactor.className = `reactor reactor-${currentState}`;
        reactor.setAttribute("data-state", currentState);
        reactor.setAttribute("aria-label", `JARVIS ${currentState}`);
      }
    } else {
      // Offline / Unreachable backend state
      if (telemetryBridge) telemetryBridge.textContent = "UNAVAILABLE";
      if (headerBridgeText) {
        headerBridgeText.innerHTML = `<span style="color:var(--destructive);">UNAVAILABLE</span>`;
      }
      if (headerRoutingText) headerRoutingText.textContent = "OFFLINE";
      if (telemetryRouter) telemetryRouter.textContent = "UNKNOWN";
      if (telemetryVoice) telemetryVoice.textContent = "UNKNOWN";
      if (telemetryMemory) telemetryMemory.textContent = "N/A";
      if (telemetryLatency) {
        telemetryLatency.textContent = latestMeasuredLatency !== null ? `${latestMeasuredLatency}ms` : "N/A";
      }
      if (statusDot) statusDot.className = "status-dot unavailable";
      if (telemetryStatusText) telemetryStatusText.textContent = "UNAVAILABLE";
      if (centerStateText) centerStateText.textContent = "OFFLINE";
      if (centerSubstateText) centerSubstateText.textContent = "BRIDGE DISCONNECTED";
      if (reactor) {
        reactor.className = "reactor reactor-standby reactor-offline";
        reactor.setAttribute("data-state", "offline");
        reactor.setAttribute("aria-label", "JARVIS offline");
      }
    }
  }

  // --- 3. State Machine Transitions ---
  function setState(state) {
    currentState = state;
    if (reactor) {
      reactor.className = `reactor reactor-${state}${!bridgeConnected ? " reactor-offline" : ""}`;
      reactor.setAttribute("data-state", state);
      reactor.setAttribute("aria-label", `JARVIS ${state}`);
    }

    if (centerStateText) centerStateText.textContent = state.toUpperCase();
    if (centerSubstateText) centerSubstateText.textContent = stateSubtitles[state] || "READY";

    if (statusDot) {
      statusDot.className = bridgeConnected ? `status-dot ${state}` : "status-dot unavailable";
    }
    if (telemetryStatusText) {
      telemetryStatusText.textContent = bridgeConnected ? state.toUpperCase() : "UNAVAILABLE";
    }

  }

  // --- 4. Speech output (streamed and interruptible, see speech.js) ---
  const player = new SpeechPlayer(BRIDGE_URL);
  player.onerror = (err) => {
    console.error("Speech output failed:", err);
    if (approvalPending) readBackCut = true;
    window.JarvisHud?.log(`VOICE OUTPUT · ${err.message}`, false);
  };

  function speakResponse(text) {
    if (speakerEnabled) {
      const chunker = new JarvisVAD.SentenceChunker((s) => player.say(s));
      chunker.push(text);
      chunker.flush();
    }
    return player.drained();
  }

  /** Stop speaking. A read-back cut short has not been heard. */
  function cutSpeech() {
    if (approvalPending && (player.active || isProcessing)) readBackCut = true;
    return player.stop();
  }

  function stopSpeech() {
    cutSpeech();
  }

  // One place decides what the reactor shows while JARVIS is busy.
  setInterval(() => {
    const speaking = player.active && !player.paused;
    const wanted = speaking ? "speaking" : isProcessing ? "thinking" : null;
    if (wanted && currentState !== wanted) setState(wanted);
    else if (!wanted && !player.active && (currentState === "speaking" || currentState === "thinking")) setState("standby");
  }, 80);

  // --- 5. Microphone button state (capture lives in voice.js) ---
  let voiceModeOn = false;

  function updateMicUI() {
    if (!micBtn) return;
    if (voiceModeOn) {
      micBtn.classList.add("active");
      micBtn.classList.remove("muted", "off");
      micBtn.setAttribute("aria-pressed", "true");
      micBtn.setAttribute("title", "Voice mode on (click to turn off)");
      if (micIconBox) {
        micIconBox.innerHTML = `
          <svg id="mic-icon" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
            <line x1="12" y1="19" x2="12" y2="22"></line>
          </svg>
        `;
      }
    } else {
      micBtn.classList.remove("active");
      micBtn.classList.add("muted");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.setAttribute("title", "Voice mode off (click to turn on)");
      if (micIconBox) {
        micIconBox.innerHTML = `
          <svg id="mic-icon" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="2" y1="2" x2="22" y2="22"></line>
            <path d="M18.89 13.23A7.12 7.12 0 0 0 19 12v-2"></path>
            <path d="M5 10v2a7 7 0 0 0 12 5"></path>
            <path d="M15 9.34V5a3 3 0 0 0-5.68-1.33"></path>
            <path d="M9 9v3a3 3 0 0 0 5.12 2.12"></path>
            <line x1="12" y1="19" x2="12" y2="22"></line>
          </svg>
        `;
      }
    }
  }

  function updateSpeakerUI() {
    if (!speakerBtn) return;
    if (speakerEnabled) {
      speakerBtn.classList.add("active");
      speakerBtn.classList.remove("muted", "off");
      speakerBtn.setAttribute("aria-pressed", "true");
      speakerBtn.setAttribute("title", "Voice output speaker: Active (Click to mute)");
      if (speakerIconBox) {
        speakerIconBox.innerHTML = `
          <svg id="speaker-icon" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
            <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
            <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
          </svg>
        `;
      }
    } else {
      speakerBtn.classList.remove("active");
      speakerBtn.classList.add("muted");
      speakerBtn.setAttribute("aria-pressed", "false");
      speakerBtn.setAttribute("title", "Voice output speaker: Muted (Click to enable)");
      if (speakerIconBox) {
        speakerIconBox.innerHTML = `
          <svg id="speaker-icon" xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
            <line x1="22" y1="9" x2="16" y2="15"></line>
            <line x1="16" y1="9" x2="22" y2="15"></line>
          </svg>
        `;
      }
    }
  }

  if (speakerBtn) {
    speakerBtn.addEventListener("click", () => {
      speakerEnabled = !speakerEnabled;
      if (!speakerEnabled) stopSpeech();
      updateSpeakerUI();
    });
  }

  // Initialize button visual states
  updateMicUI();
  updateSpeakerUI();

  // --- 6. Backend Bridge Client (Real Diagnostic Telemetry) ---
  async function checkBridgeStatus() {
    try {
      // Try /api/diagnostics first, then fall back to /api/status
      let resp = await fetch(`${BRIDGE_URL}/api/diagnostics`, {
        method: "GET",
        headers: { "Accept": "application/json" },
        cache: "no-store",
        signal: AbortSignal.timeout(2200),
      });

      if (!resp.ok) {
        resp = await fetch(`${BRIDGE_URL}/api/status`, {
          method: "GET",
          headers: { "Accept": "application/json" },
          cache: "no-store",
          signal: AbortSignal.timeout(2200),
        });
      }

      if (resp.ok) {
        const data = await resp.json();
        bridgeConnected = true;
        lastDiagnostics = data;

        if (data.latency?.latest_ms !== undefined && data.latency.latest_ms !== null) {
          latestMeasuredLatency = Math.round(data.latency.latest_ms);
        } else if (data.latest_latency_ms !== undefined && data.latest_latency_ms !== null) {
          latestMeasuredLatency = Math.round(data.latest_latency_ms);
        }

        updateTelemetryUI();
        return data;
      } else {
        throw new Error(`Status ${resp.status}`);
      }
    } catch {
      bridgeConnected = false;
      lastDiagnostics = null;
      updateTelemetryUI();
    }
    return null;
  }

  // Initial check and periodic polling (reasonable 4-second interval)
  checkBridgeStatus();
  setInterval(checkBridgeStatus, 4000);

  // --- 7. Genuine Chat Message Rendering with Timestamps ---
  let chatHistory = [];

  function formatTimestamp(timeValue) {
    if (!timeValue) {
      return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    }
    const d = new Date(timeValue);
    if (isNaN(d.getTime())) {
      return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    }
    return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function agentElement(msg, timeStr) {
    const wrap = document.createElement("div");
    wrap.className = "agent-message-wrap";
    wrap.innerHTML = `
      <div class="agent-message">
        <div class="agent-label">
          <div class="agent-avatar">
            <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M2 10v3M6 6v11M10 3v18M14 8v7M18 5v13M22 10v3"></path>
            </svg>
          </div>
          <span>JARVIS</span>
        </div>
        <div class="agent-content">
          <div class="turn-status"></div>
          <div class="control-card" hidden>
            <header><svg class="control-arrow" viewBox="0 0 30 30" aria-hidden="true"><path d="M3.4 5.6C2.8 3.9 4.4 2.3 6.1 2.9L26.2 9.9c1.9.7 2 3.3.2 4.2l-8 3.7-3.9 8.2c-.9 1.8-3.5 1.7-4.1-.2Z"/></svg><b></b><em></em></header>
            <ol></ol>
          </div>
          <p><span class="stream-text"></span></p>
          <div class="source-row"></div>
          <div class="tool-row"></div>
        </div>
      </div>
      <div class="message-timestamp agent-timestamp"></div>`;
    wrap.querySelector(".message-timestamp").textContent = timeStr;
    msg.el = wrap;
    paintAgent(msg);
    return wrap;
  }

  // Updates one reply in place while it streams in.
  function paintAgent(msg) {
    const el = msg.el;
    if (!el) return;
    const status = el.querySelector(".turn-status");
    status.textContent = msg.status || "";
    // While the screen is being used, the task card says what is happening.
    status.hidden = !msg.status || msg.control?.state === "working";
    paintControl(el.querySelector(".control-card"), msg.control);
    const text = el.querySelector(".stream-text");
    text.textContent = msg.text || msg.content || "";
    text.classList.toggle("live", Boolean(msg.streaming && (msg.text || "")));
    const sources = el.querySelector(".source-row");
    if (sources.childElementCount !== (msg.sources || []).length) {
      sources.replaceChildren(...(msg.sources || []).map((source, i) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "source-chip";
        chip.textContent = `${i + 1} · ${source.domain}`;
        chip.title = source.title;
        chip.addEventListener("click", () => openSource(source.url));
        return chip;
      }));
    }
    el.querySelector(".tool-row").innerHTML = (msg.tools || []).map((t) =>
      `<span class="tool-chip${t.ok === false ? " fail" : ""}">${escapeHtml(String(t.tool || "tool").replace(/_/g, " "))}</span>`).join("");
  }

  const CONTROL_STATES = { working: "Working", done: "Done", waiting: "Needs your OK", stopped: "Stopped" };

  /** The steps of a stretch of computer use, added one at a time so each can animate in. */
  function paintControl(card, task) {
    card.hidden = !task;
    if (!task) return;
    card.dataset.state = task.state;
    card.querySelector("b").textContent = task.app ? `Using ${task.app}` : "Using your Mac";
    card.querySelector("em").textContent = CONTROL_STATES[task.state] || "";
    const list = card.querySelector("ol");
    list.querySelector(".pending")?.remove();
    task.steps.slice(list.children.length).forEach((step) => {
      const item = document.createElement("li");
      item.className = step.ok ? "ok" : "fail";
      item.textContent = step.text;
      list.appendChild(item);
    });
    if (task.state === "working") {
      const item = document.createElement("li");
      item.className = "pending";
      item.textContent = task.steps.length ? "Next step" : "Reading the screen";
      list.appendChild(item);
    }
  }

  function trackControl(reply, event) {
    const task = reply.control || (reply.control = { app: "", steps: [], state: "working" });
    if (event.state === "step") task.steps.push({ text: event.text, ok: event.ok !== false });
    else task.state = event.state === "start" ? "working" : event.state;
    if (event.app) task.app = event.app;
    emit("jarvis:control", { state: task.state, app: task.app });
  }

  function stopControl(reply) {
    if (reply.control?.state === "working") trackControl(reply, { state: "stopped" });
  }

  function openSource(url) {
    fetch(`${BRIDGE_URL}/api/open`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
    }).catch((err) => console.warn("Could not open the source:", err));
  }

  function renderMessages(messages) {
    chatScroll.innerHTML = "";
    if (!messages || messages.length === 0) {
      chatScroll.innerHTML = `
        <div class="chat-empty-state">
          <svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
          </svg>
          <div style="font-weight: 500;">Private local workspace ready.</div>
          <div style="font-size: 11px; font-family: var(--font-mono); opacity: 0.7;">Type a message or use microphone to command JARVIS</div>
        </div>
      `;
      return;
    }

    messages.forEach(msg => {
      const timeStr = formatTimestamp(msg.created_at || msg.timestamp);
      if (msg.role === "user") {
        const wrap = document.createElement("div");
        wrap.className = "user-message-wrap";

        const bubble = document.createElement("div");
        bubble.className = "user-message";
        bubble.textContent = msg.text || msg.content;

        const stamp = document.createElement("div");
        stamp.className = "message-timestamp";
        stamp.textContent = timeStr;

        wrap.appendChild(bubble);
        wrap.appendChild(stamp);
        chatScroll.appendChild(wrap);
      } else {
        chatScroll.appendChild(agentElement(msg, timeStr));
      }
    });

    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  // Clear Chat Button Handler
  if (clearChatBtn) {
    clearChatBtn.addEventListener("click", async () => {
      interrupt();
      setMode(false);
      unsaid = null;
      heardBeforeCut = null;
      chatHistory = [];
      renderMessages([]);
      try {
        await fetch(`${BRIDGE_URL}/api/clear`, {
          method: "POST",
          signal: AbortSignal.timeout(2000),
        });
      } catch (err) {
        console.warn("Could not clear backend history:", err);
      }
    });
  }

  // Restore genuine persisted history from SQLite if available
  async function loadPersistedHistory() {
    try {
      const resp = await fetch(`${BRIDGE_URL}/api/history?conversation_id=deck_session`, {
        signal: AbortSignal.timeout(2000),
      });
      if (resp.ok) {
        const msgs = await resp.json();
        if (Array.isArray(msgs) && msgs.length > 0) {
          chatHistory = msgs.map(m => ({
            role: m.role === "assistant" ? "agent" : m.role,
            text: m.content,
            created_at: m.created_at,
          }));
          renderMessages(chatHistory);
        }
      }
    } catch {
      // Leave clean operational workspace
    }
  }

  renderMessages(chatHistory);
  loadPersistedHistory();

  // --- 8. Command Input Handlers ---
  commandInput.addEventListener("input", () => {
    sendBtn.disabled = !commandInput.value.trim();
  });

  // --- 9. A streaming, interruptible turn ---
  let currentTurn = null;
  const emit = (name, detail) => window.dispatchEvent(new CustomEvent(name, { detail }));

  // Steps spoken while an earlier one is still being carried out, in order.
  const waiting = [];
  // Computer mode: separate spoken steps that build on one another.
  let computerApp = "";
  let modeTimer = null;

  function setMode(on, app) {
    computerApp = on ? app : "";
    clearTimeout(modeTimer);
    // The backend lets the mode lapse after three quiet minutes.
    if (on) modeTimer = setTimeout(() => setMode(false), 180000);
    emit("jarvis:mode", { on, app });
  }

  // What was left unsaid, and what had been heard, when the user last cut in.
  let unsaid = null;
  let heardBeforeCut = null;

  function halt() {
    const progress = cutSpeech();
    if (currentTurn) {
      currentTurn.cancel();
      currentTurn = null;
      isProcessing = false;
    }
    return progress;
  }

  /** The user wants JARVIS to stop and listen. */
  function interrupt({ keepQueue = false } = {}) {
    if (!keepQueue) waiting.length = 0;
    const writing = Boolean(currentTurn);
    if (!writing && !player.active) return;
    const { heard, leftover } = halt();
    heardBeforeCut = heard;
    // A finished reply can be resumed from here; an unfinished one is resumed by the backend.
    unsaid = !writing && leftover.length ? { sentences: leftover, at: Date.now() } : null;
    emit("jarvis:interrupted", {});
  }

  function resumeReply(query) {
    const { sentences } = unsaid;
    unsaid = null;
    heardBeforeCut = null;
    const now = new Date().toISOString();
    const reply = { role: "agent", text: sentences.join(" "), created_at: now, finishedAt: Date.now() };
    chatHistory.push({ role: "user", text: query, created_at: now }, reply);
    renderMessages(chatHistory);
    commandInput.value = "";
    emit("jarvis:turn", { query });
    emit("jarvis:said", { text: reply.text });
    if (speakerEnabled) sentences.forEach((s) => player.say(s));
  }

  async function waitForModel(reply, signal) {
    if (!bridgeConnected) await checkBridgeStatus();
    const started = performance.now();
    while (!signal.aborted && performance.now() - started < 600000) {
      if (!bridgeConnected) throw new Error("The JARVIS backend is offline. Restart the app.");
      const state = lastDiagnostics?.router?.ollama_state || "ready";
      if (state === "ready") return;
      if (!["starting", "loading", "downloading"].includes(state)) {
        throw new Error(`The local model could not start: ${lastDiagnostics?.router?.ollama_error || state}.`);
      }
      reply.status = `Starting the local model (${state})…`;
      paintAgent(reply);
      await new Promise((r) => setTimeout(r, 1000));
      await checkBridgeStatus();
    }
  }

  async function submitCommand(query) {
    if (!query) return;
    // A step in progress is finished first; only "stop", or a long scroll, gives way.
    if (currentTurn?.task && !currentTurn.yields && !JarvisVAD.isStopPhrase(query)) {
      waiting.push(query);
      commandInput.value = "";
      sendBtn.disabled = true;
      window.JarvisHud?.log(`NEXT · ${query.slice(0, 50)}`);
      return;
    }
    if (currentTurn?.yields) {
      // Anything already waiting was said first, so it goes first.
      if (waiting.length && !JarvisVAD.isStopPhrase(query)) {
        waiting.push(query);
        query = waiting.shift();
      }
      currentTurn.wrapUp();
    }
    interrupt({ keepQueue: true });
    if (JarvisVAD.isStopPhrase(query)) waiting.length = 0;
    if (JarvisVAD.isResume(query) && unsaid && Date.now() - unsaid.at < 300000) {
      resumeReply(query);
      return;
    }
    const heard = heardBeforeCut;
    heardBeforeCut = null;

    const now = new Date().toISOString();
    const reply = { role: "agent", text: "", status: "Thinking…", streaming: true, tools: [], sources: [], created_at: now };
    chatHistory.push({ role: "user", text: query, created_at: now }, reply);
    renderMessages(chatHistory);
    commandInput.value = "";
    sendBtn.disabled = true;
    isProcessing = true;
    approvalPending = false;
    approvalKind = "";
    setState("thinking");
    emit("jarvis:turn", { query });

    const controller = new AbortController();
    const turn = {
      // In computer mode a new turn is presumed to be a step until it proves otherwise,
      // so the next thing said cannot cut it off in its first moment.
      task: Boolean(computerApp) && !JarvisVAD.isStopPhrase(query),
      yields: false,
      wrapped: false,
      // A scroll that makes way for the next step has done its job.
      wrapUp() {
        this.wrapped = true;
        if (reply.control?.state === "working") trackControl(reply, { state: "done" });
      },
      cancel() {
        controller.abort();
        reply.status = this.wrapped ? "" : "Interrupted";
        reply.streaming = false;
        stopControl(reply);
        paintAgent(reply);
      },
    };
    currentTurn = turn;
    const chunker = new JarvisVAD.SentenceChunker((sentence) => {
      if (speakerEnabled && !controller.signal.aborted) player.say(sentence);
    });
    const started = performance.now();

    function handle(event) {
      if (controller.signal.aborted) return;
      if (event.type === "delta") {
        if (!reply.text) {
          latestMeasuredLatency = Math.round(performance.now() - started);
          reply.status = "";
        }
        reply.text += event.text;
        // Successful computer steps are shown, not spoken, so the microphone stays open.
        if (!event.quiet) chunker.push(event.text);
      } else if (event.type === "status") {
        reply.status = `${event.text}…`;
        // Say something while a slow lookup runs, as a person would.
        if (event.text.startsWith("Searching") && !reply.text && !reply.filler && speakerEnabled) {
          reply.filler = true;
          player.say("Let me look that up.");
        }
      } else if (event.type === "plan") {
        reply.status = `${event.steps.length} steps: ${event.steps.map((s) => s.text).join(" → ")}`;
      } else if (event.type === "step") {
        chunker.flush();
      } else if (event.type === "tool") {
        reply.tools.push(event);
        emit("jarvis:tools", [event]);
      } else if (event.type === "control") {
        if (event.state === "start") {
          turn.task = true;
          turn.yields = Boolean(event.yields);
        }
        trackControl(reply, event);
        // Steps queued behind a failed one assumed it had worked.
        if (event.state === "stopped" && waiting.length) {
          window.JarvisHud?.log(`DROPPED ${waiting.length} QUEUED STEP(S)`, false);
          waiting.length = 0;
        }
      } else if (event.type === "route") {
        if (!["act", "instant"].includes(event.route)) turn.task = false;
      } else if (event.type === "mode") {
        setMode(event.continuous, event.app);
      } else if (event.type === "sources") {
        reply.sources = reply.sources.concat(event.items);
      } else if (event.type === "approval") {
        approvalPending = true;
        approvalKind = event.kind || "action";
        approvalAt = Date.now();
        readBackCut = false;
        waiting.length = 0;      // nothing queued may answer a question it has not heard
      } else if (event.type === "corrected") {
        window.JarvisHud?.log(event.text.toUpperCase());
      }
      paintAgent(reply);
      chatScroll.scrollTop = chatScroll.scrollHeight;
      emit("jarvis:event", { ...event, reply });
    }

    try {
      await waitForModel(reply, controller.signal);
      const response = await fetch(`${BRIDGE_URL}/api/chat/stream`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: query.slice(0, 2000), conversation_id: "deck_session",
          heard: heard === null ? null : heard.slice(-4000) }),
        signal: AbortSignal.any ? AbortSignal.any([controller.signal, AbortSignal.timeout(300000)]) : controller.signal,
      });
      if (!response.ok || !response.body) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `The backend returned ${response.status}.`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const { done, value } = await reader.read();
        pending += decoder.decode(value || new Uint8Array(0), { stream: !done });
        const lines = pending.split("\n");
        pending = lines.pop();
        lines.filter(Boolean).forEach((line) => handle(JSON.parse(line)));
        if (done) break;
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        console.warn("Turn failed:", error);
        handle({ type: "delta", text: `JARVIS could not answer: ${error.message}` });
      }
    } finally {
      if (!controller.signal.aborted) {
        chunker.flush();
        reply.streaming = false;
        reply.finishedAt = Date.now();
        reply.status = "";
        stopControl(reply);
        paintAgent(reply);
        emit("jarvis:event", { type: "end", reply });
      }
      if (currentTurn === turn) {
        currentTurn = null;
        isProcessing = false;
        updateTelemetryUI();
        sendBtn.disabled = !commandInput.value.trim();
        if (waiting.length) submitCommand(waiting.shift());
      }
    }
  }

  // Hooks used by the HUD, voice and stage layers
  window.JarvisCore = {
    bridgeUrl: BRIDGE_URL,
    submit: submitCommand,
    interrupt,
    speak: speakResponse,
    stopSpeech,
    setState,
    isBusy: () => isProcessing || player.active,
    // True while JARVIS is working on screen, when speech queues instead of interrupting.
    taskRunning: () => Boolean(currentTurn?.task),
    computerApp: () => computerApp,
    isSpeaking: () => player.active && !player.paused,
    pauseSpeech: () => player.pause(),
    resumeSpeech: () => player.resume(),
    spokenText: () => player.recentText(),
    speechEndedAt: () => player.endedAt,
    outputLevel: () => player.level(),
    state: () => currentState,
    // False, or the kind of approval waiting ("message" or "action").
    needsApproval: () => (approvalPending ? approvalKind || "action" : false),
    // True once the read-back of a waiting message has been played to its end.
    readBackHeard: () => approvalPending && !readBackCut && !player.active && player.endedAt >= approvalAt,
    // True shortly after JARVIS asked something, when a one-word reply makes sense.
    awaitingAnswer() {
      const last = chatHistory[chatHistory.length - 1];
      return Boolean(last && last.role === "agent" && /\?\s*$/.test(last.text || "")
        && Date.now() - (last.finishedAt || Date.parse(last.created_at)) < 30000);
    },
    setMic(on) {
      voiceModeOn = on;
      updateMicUI();
    },
    isConnected: () => bridgeConnected,
    say(text) {
      chatHistory.push({ role: "agent", text, created_at: new Date().toISOString() });
      renderMessages(chatHistory);
      emit("jarvis:said", { text });
      return speakResponse(text);
    },
  };

  composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitCommand(commandInput.value.trim());
  });
});
