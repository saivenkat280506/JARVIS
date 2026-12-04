/**
 * Voice activity detection and speech text helpers. No DOM access, so it can be
 * tested with Node (see scripts/test_vad.mjs).
 *
 * The detector tracks the room's noise floor, needs sustained energy to start
 * (so clicks are ignored), keeps audio from just before the start (so the first
 * syllable survives) and uses a lower threshold to end (hysteresis). The backend
 * then runs Silero VAD over each phrase, which rejects loud non-speech.
 */
(function (root) {
  const DEFAULTS = {
    frameMs: 20, preRollMs: 400, windowFrames: 10, startFrames: 6,
    endSilenceMs: 800, minVoicedMs: 250, maxPhraseMs: 15000,
    minStart: 0.012, minEnd: 0.008, startRatio: 3, endRatio: 1.8,
  };

  function rms(frame) {
    let sum = 0, mean = 0;
    for (let i = 0; i < frame.length; i++) mean += frame[i];
    mean /= frame.length || 1;
    for (let i = 0; i < frame.length; i++) sum += (frame[i] - mean) ** 2;
    return Math.sqrt(sum / (frame.length || 1));
  }

  class VoiceDetector {
    constructor(options = {}) {
      this.o = { ...DEFAULTS, ...options };
      this.noise = 0.004;
      this.reset();
    }

    reset() {
      this.speaking = false;
      this.recent = [];
      this.preRoll = [];
      this.phrase = [];
      this.levels = [];
      this.silentMs = 0;
      this.voicedMs = 0;
    }

    /** Feed one frame. Returns {level, started, phrase} where phrase is set at the end of speech. */
    push(frame) {
      const o = this.o;
      const level = rms(frame);
      const startAt = Math.max(o.minStart, this.noise * o.startRatio);
      const endAt = Math.max(o.minEnd, this.noise * o.endRatio);
      const result = { level, started: false, ended: false, voicedMs: 0, phrase: null };

      if (!this.speaking) {
        // Fall quickly to quieter rooms, rise slowly so speech is not learned as noise.
        const rate = level < this.noise ? 0.1 : level < startAt ? 0.02 : 0.002;
        this.noise += (level - this.noise) * rate;
        this.preRoll.push(frame);
        if (this.preRoll.length > o.preRollMs / o.frameMs) this.preRoll.shift();
        this.recent.push(level >= startAt);
        if (this.recent.length > o.windowFrames) this.recent.shift();
        const loud = this.recent.filter(Boolean).length;
        if (loud >= o.startFrames) {
          this.speaking = true;
          this.phrase = this.preRoll.slice();
          this.voicedMs = loud * o.frameMs;
          this.silentMs = 0;
          result.started = true;
        }
        return result;
      }

      this.phrase.push(frame);
      this.levels.push(level);
      if (level >= endAt) {
        this.silentMs = 0;
        this.voicedMs += o.frameMs;
      } else {
        this.silentMs += o.frameMs;
      }
      const tooLong = this.phrase.length * o.frameMs >= o.maxPhraseMs;
      if (this.silentMs >= o.endSilenceMs || tooLong) {
        if (tooLong) {
          // Never found silence: a fan or music started. Learn it as the new floor.
          const sorted = this.levels.slice().sort((a, b) => a - b);
          this.noise = Math.max(this.noise, sorted[Math.floor(sorted.length * 0.2)]);
        }
        result.ended = true;
        result.voicedMs = this.voicedMs;
        if (this.voicedMs >= o.minVoicedMs) result.phrase = this.phrase;
        this.reset();
      }
      return result;
    }
  }

  /** 16-bit mono WAV from an array of Float32Array frames. */
  function encodeWav(frames, sampleRate) {
    const length = frames.reduce((n, f) => n + f.length, 0);
    const view = new DataView(new ArrayBuffer(44 + length * 2));
    const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF"); view.setUint32(4, 36 + length * 2, true); text(8, "WAVE");
    text(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    text(36, "data"); view.setUint32(40, length * 2, true);
    let at = 44;
    for (const f of frames) {
      for (let i = 0; i < f.length; i++, at += 2) {
        const s = Math.max(-1, Math.min(1, f[i]));
        view.setInt16(at, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      }
    }
    return view.buffer;
  }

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

  /** Text after the wake word, or null if the phrase did not open with it. */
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

  // Phrases Whisper tends to invent from breaths and background noise.
  const NOISE_TEXT = /^(you|thank you|thanks|thanks for watching|bye|uh+|um+|hm+|mm+|ah|oh|huh|mm+[- ]?hm+|mhm+|uh[- ]huh)?[\s.!?,]*$/i;
  // Anything short that agrees, however it opens: "um yes", "so, go ahead".
  const AGREEMENT = /\b(yes|yeah|yep|sure|ok(?:ay)?|confirm(?:ed)?|proceed|approved?|go ahead|do it|send (?:it|that|this|the message))\b/i;
  const AFFIRMATIVE = /^(yes|yeah|yep|sure|ok|okay|confirm|confirmed|proceed|approve|approved|go ahead|do it|send (?:it|that|this|the message))\b/i;
  // For a message read back and waiting, a plain short answer on its own is enough.
  const PLAIN_SEND = /^(?:yes(?:,? send it)?|send (?:it|that|the message)|go ahead|confirm)[\s.!]*$/i;
  const SLEEP = /^(stop listening|go to sleep|voice mode off|turn off voice mode)[\s.!]*$/i;

  // Single words that mean something on their own. Others are usually a stray
  // fragment ("Tool.") caught from the room.
  const LONE_COMMANDS = new Set(("yes no yeah yep nope okay ok sure confirm cancel mute unmute louder quieter pause "
    + "resume stop quiet play next skip previous hello hi hey thanks help time date news weather battery status "
    + "continue why how when where who what really repeat again jarvis scroll enter back refresh halt").split(" "));
  const isFragment = (text) => {
    const found = words(text);
    return found.length === 1 && !LONE_COMMANDS.has(found[0]);
  };

  /**
   * Decide what to do with a transcript.
   * Returns {type: "ignore" | "name" | "sleep" | "confirm-needs-name" | "command", text}.
   * needsApproval is false, or the kind of approval waiting ("message" or another truthy value).
   * readBackHeard is true only for words begun after a message's read-back finished playing.
   */
  function interpret(heard, { requireName = false, expectingCommand = false, needsApproval = false, readBackHeard = false, expectingAnswer = false } = {}) {
    const text = (heard || "").trim();
    const named = afterWakeWord(text);
    if (named === "") return { type: "name", text: "" };
    if (named === null && NOISE_TEXT.test(text)) return { type: "ignore", text };
    if (named === null && requireName && !expectingCommand) return { type: "ignore", text };
    const command = named ?? text;
    // A lone unknown word is accepted only as the answer to a question.
    if (named === null && !expectingCommand && !expectingAnswer && isFragment(command)) return { type: "ignore", text };
    if (SLEEP.test(command)) return { type: "sleep", text: command };
    // A message JARVIS has just read back may be sent with a plain "yes" or "send it",
    // said as the whole reply. Every other approval still needs his name.
    if (needsApproval === "message" && readBackHeard && named === null && PLAIN_SEND.test(command)) return { type: "command", text: command };
    // Background chatter must never approve a consequential action.
    if (needsApproval && named === null && (AFFIRMATIVE.test(command)
        || (words(command).length <= 6 && AGREEMENT.test(command)))) return { type: "confirm-needs-name", text: command };
    return { type: "command", text: command };
  }

  const words = (text) => (String(text || "").toLowerCase().match(/[a-z0-9']+/g) || []);

  const pairs = (list) => list.slice(1).map((word, i) => `${list[i]} ${word}`);

  /**
   * True when a transcript is most likely the microphone hearing JARVIS itself.
   * Word order matters: a new question often reuses the same common words.
   */
  function isEcho(heard, spoken) {
    const mine = words(heard);
    if (!mine.length) return false;
    const said = words(spoken);
    if (mine.length === 1) return said.includes(mine[0]);
    const saidPairs = new Set(pairs(said));
    const myPairs = pairs(mine);
    return myPairs.filter((p) => saidPairs.has(p)).length / myPairs.length >= 0.5;
  }

  const STOP = /^(?:(?:okay|ok|no|hey|please)[\s,.!]+)*(?:(?:stop(?: it| that| talking| scrolling| typing| clicking| there| now| everything)?|cancel(?: it| that)?|halt|quiet|be quiet|shut up|enough|that's enough|wait|hold on|never ?mind)(?:[\s,.!]+|$))+(?:please|jarvis)?[\s,.!]*$/i;
  const isStopPhrase = (text) => STOP.test(String(text || "").trim());

  // "Stop, what's the weather?" is an interruption followed by the real request.
  const LEAD_IN = /^(?:(?:(?:okay|ok|no|hey)[\s,.!]+)*(?:stop(?: talking)?|wait(?: a (?:second|minute))?|hold on|one (?:second|moment)|excuse me|sorry|actually)(?:\s*[,.!]+\s*(?=\S)|\s+(?=(?:what|who|how|when|where|why|tell|can|could|search|is|are|do|does|i)\b)))+/i;
  function stripInterruption(text) {
    const original = String(text || "").trim();
    const rest = original.replace(LEAD_IN, "");
    return rest && rest !== original ? rest[0].toUpperCase() + rest.slice(1) : original;
  }

  const isResume = (text) =>
    /^(?:(?:okay|ok|yes|now)[\s,]+)?(?:please )?(?:continue|carry on|go on|keep going|resume|as you were saying|you were saying|finish (?:that|it|what you were saying))(?: please)?[.!? ]*$/i.test(String(text || "").trim());

  /** A sentence left hanging ("open notes and...") deserves a longer pause. */
  const isUnfinished = (text) =>
    /\b(and|or|but|so|to|the|a|an|of|in|on|for|with|then|um+|uh+|my|is|what|about)[\s,.…-]*$/i.test(String(text || "").trim());

  /** Turns a stream of reply text into sentences, so speech starts early. */
  class SentenceChunker {
    constructor(emit) {
      this.emit = emit;
      this.buffer = "";
      this.first = true;
    }

    push(piece) {
      this.buffer += piece;
      for (;;) {
        // A full stop counts only when followed by a space, so "3.5" stays whole.
        let match = /[.!?]["')\]]*\s+/g;
        let cut = -1, found;
        while ((found = match.exec(this.buffer))) {
          const end = found.index + found[0].length;
          const head = this.buffer.slice(0, end);
          if (head.trim().length >= 8 && !/\b(?:Mr|Mrs|Ms|Dr|St|Prof|Rs|vs|e\.g|i\.e|[A-Z])\.\s+$/.test(head)) { cut = end; break; }
        }
        // The very first clause may go out at a comma to cut the waiting time.
        if (cut < 0 && this.first && this.buffer.length > 70) {
          const comma = this.buffer.slice(25).search(/[,;:]\s/);
          if (comma >= 0) cut = 25 + comma + 2;
        }
        if (cut < 0) return;
        this.send(this.buffer.slice(0, cut));
        this.buffer = this.buffer.slice(cut);
      }
    }

    send(text) {
      if (!text.trim()) return;
      this.first = false;
      this.emit(text.trim());
    }

    flush() {
      this.send(this.buffer);
      this.buffer = "";
      this.first = true;
    }
  }

  const api = { VoiceDetector, encodeWav, afterWakeWord, interpret, rms, isEcho, isStopPhrase, isUnfinished, stripInterruption, isResume, SentenceChunker };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.JarvisVAD = api;
})(this);
