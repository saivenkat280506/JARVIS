/**
 * Plays JARVIS's voice inside the app as it is generated. Sentences are queued,
 * each is streamed from the local voice engine and scheduled gaplessly, and the
 * whole thing can be paused or cut off instantly when you interrupt.
 */
(function (root) {
  class SpeechPlayer {
    constructor(bridge) {
      this.bridge = bridge;
      this.queue = [];
      this.sources = new Set();
      this.spoken = [];
      this.timeline = [];
      this.waiters = [];
      this.generation = 0;
      this.nextTime = 0;
      this.pumping = false;
      this.paused = false;
      this.fallback = false;
      this.ctx = null;
      this.onerror = null;
      this.endedAt = 0;
    }

    get active() {
      return this.pumping || this.queue.length > 0 || this.sources.size > 0 || this.fallback;
    }

    context() {
      if (!this.ctx) {
        this.ctx = new AudioContext();
        this.analyser = this.ctx.createAnalyser();
        this.analyser.fftSize = 512;
        this.analyser.connect(this.ctx.destination);
        this.samples = new Float32Array(this.analyser.fftSize);
      }
      return this.ctx;
    }

    /** Loudness of what is playing right now, for the orb. */
    level() {
      if (!this.analyser || !this.sources.size || this.paused) return 0;
      this.analyser.getFloatTimeDomainData(this.samples);
      return Math.sqrt(this.samples.reduce((sum, s) => sum + s * s, 0) / this.samples.length);
    }

    /** What was said lately, to recognise the microphone hearing our own voice. */
    recentText() {
      const since = Date.now() - 30000;
      this.spoken = this.spoken.filter((s) => s.at > since);
      return this.spoken.map((s) => s.text).join(" ");
    }

    say(sentence) {
      const text = String(sentence || "").trim();
      if (!/[A-Za-z0-9]/.test(text)) return;
      this.queue.push(text);
      this.pump();
    }

    drained() {
      return new Promise((resolve) => {
        if (!this.active) resolve();
        else this.waiters.push(resolve);
      });
    }

    settle() {
      if (this.active) return;
      this.timeline = [];
      this.endedAt = Date.now();
      this.waiters.splice(0).forEach((resolve) => resolve());
    }

    async pump() {
      if (this.pumping) return;
      this.pumping = true;
      const generation = this.generation;
      while (this.queue.length && generation === this.generation) {
        const text = this.queue.shift();
        this.spoken.push({ text, at: Date.now() });
        // Where this sentence starts and ends on the audio clock.
        const entry = { text, start: Infinity, end: Infinity };
        this.timeline.push(entry);
        this.current = entry;
        try {
          await this.play(text, generation);
          if (generation === this.generation) entry.end = this.nextTime;
        } catch (error) {
          if (generation === this.generation) this.onerror?.(error);
        }
      }
      if (generation === this.generation) this.pumping = false;
      this.settle();
    }

    async play(text, generation) {
      const context = this.context();
      if (context.state === "suspended" && !this.paused) {
        await Promise.race([context.resume(), new Promise((r) => setTimeout(r, 400))]);
      }
      this.abort = new AbortController();
      const request = {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.slice(0, 4000) }), signal: this.abort.signal,
      };
      if (context.state !== "running" && !this.paused) {
        // The web view is holding audio back: let the backend play it instead.
        this.fallback = true;
        try {
          await fetch(`${this.bridge}/api/voice/speak`, request);
        } finally {
          this.fallback = false;
        }
        return;
      }
      const response = await fetch(`${this.bridge}/api/voice/tts_stream`, request);
      if (!response.ok || !response.body) throw new Error("The voice engine is unavailable");
      const rate = Number(response.headers.get("X-Sample-Rate")) || 24000;
      const reader = response.body.getReader();
      let pending = new Uint8Array(0);
      const flush = (minimum) => {
        const usable = pending.length - (pending.length % 2);
        if (usable < minimum) return;
        const pcm = new Int16Array(pending.slice(0, usable).buffer);
        pending = pending.slice(usable);
        const buffer = context.createBuffer(1, pcm.length, rate);
        const channel = buffer.getChannelData(0);
        for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;
        this.schedule(buffer);
      };
      for (;;) {
        const { done, value } = await reader.read();
        if (generation !== this.generation) return;
        if (done) break;
        const joined = new Uint8Array(pending.length + value.length);
        joined.set(pending);
        joined.set(value, pending.length);
        pending = joined;
        flush(Math.round(rate * 0.12) * 2);
      }
      flush(2);
    }

    schedule(buffer) {
      const source = this.ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this.analyser);
      const at = Math.max(this.ctx.currentTime + 0.04, this.nextTime);
      if (this.current) this.current.start = Math.min(this.current.start, at);
      source.start(at);
      this.nextTime = at + buffer.duration;
      this.sources.add(source);
      source.onended = () => {
        this.sources.delete(source);
        this.settle();
      };
    }

    pause() {
      if (!this.active || this.paused) return;
      this.paused = true;
      this.ctx?.suspend();
    }

    resume() {
      if (!this.paused) return;
      this.paused = false;
      this.ctx?.resume();
    }

    /** Sentences already heard (at least in part) and those still to be finished. */
    progress() {
      const now = this.ctx?.currentTime ?? 0;
      return {
        heard: this.timeline.filter((e) => e.start < now).map((e) => e.text).join(" "),
        leftover: [...this.timeline.filter((e) => e.end > now).map((e) => e.text), ...this.queue],
      };
    }

    stop() {
      const progress = this.progress();
      this.timeline = [];
      this.generation++;
      this.abort?.abort();
      this.queue = [];
      this.sources.forEach((source) => {
        source.onended = null;
        try { source.stop(); } catch { /* already finished */ }
      });
      this.sources.clear();
      this.nextTime = 0;
      this.pumping = false;
      if (this.fallback) fetch(`${this.bridge}/api/voice/stop`, { method: "POST" }).catch(() => {});
      this.fallback = false;
      this.resume();
      this.settle();
      return progress;
    }
  }

  root.SpeechPlayer = SpeechPlayer;
})(this);
