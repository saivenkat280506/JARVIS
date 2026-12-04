// Run with: node --test scripts/test_vad.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const { VoiceDetector, encodeWav, interpret } = createRequire(import.meta.url)("../frontend/vad.js");

const frame = (amp) => Float32Array.from({ length: 960 }, (_, i) => amp * Math.sin(i / 5));
function run(detector, amp, ms) {
  const phrases = [];
  let starts = 0;
  for (let t = 0; t < ms; t += 20) {
    const r = detector.push(frame(amp));
    if (r.started) starts++;
    if (r.phrase) phrases.push(r.phrase);
  }
  return { phrases, starts };
}

test("silence and clicks produce nothing", () => {
  const d = new VoiceDetector();
  assert.equal(run(d, 0.001, 3000).starts, 0);
  assert.equal(run(d, 0.5, 60).starts, 0);
  assert.equal(run(d, 0.001, 2000).phrases.length, 0);
});

test("speech is captured with pre-roll and ends on silence", () => {
  const d = new VoiceDetector();
  run(d, 0.001, 2000);
  assert.equal(run(d, 0.1, 1000).starts, 1);
  const { phrases } = run(d, 0.001, 1200);
  assert.equal(phrases.length, 1);
  const ms = phrases[0].length * 20;
  assert.ok(ms >= 2000 && ms <= 2300, `phrase length ${ms}`);
});

test("steady background noise is learned, speech above it still works", () => {
  const d = new VoiceDetector();
  run(d, 0.008, 5000);
  assert.equal(run(d, 0.008, 3000).starts, 0);
  assert.equal(run(d, 0.15, 800).starts, 1);
});

test("sudden constant noise stops triggering after one long phrase", () => {
  const d = new VoiceDetector();
  run(d, 0.001, 1000);
  run(d, 0.05, 16000);
  assert.equal(run(d, 0.05, 5000).starts, 0);
});

test("wav header matches the audio", () => {
  const view = new DataView(encodeWav([frame(0.2), frame(0.2)], 48000));
  assert.equal(view.byteLength, 44 + 3840);
  assert.equal(view.getUint32(24, true), 48000);
});

test("transcripts are interpreted safely", () => {
  assert.equal(interpret("Thank you.").type, "ignore");
  assert.equal(interpret("Mm-hmm.").type, "ignore");
  assert.equal(interpret("open notes").type, "command");
  assert.equal(interpret("open notes", { requireName: true }).type, "ignore");
  assert.equal(interpret("Jarmvis, open notes", { requireName: true }).text, "open notes");
  assert.equal(interpret("Jarvis").type, "name");
  assert.equal(interpret("Jarvis, stop listening.").type, "sleep");
  assert.equal(interpret("yes, do it", { needsApproval: true }).type, "confirm-needs-name");
  // Filler in front must not let a bystander approve.
  for (const said of ["um yes", "So, go ahead.", "please do it", "Great, confirm"]) {
    assert.equal(interpret(said, { needsApproval: true }).type, "confirm-needs-name", said);
  }
  assert.equal(interpret("what is the time", { needsApproval: true }).type, "command");
  assert.equal(interpret("Jarvis, confirm", { needsApproval: true }).type, "command");
});

const { isEcho, isStopPhrase, isUnfinished, SentenceChunker } = createRequire(import.meta.url)("../frontend/vad.js");

test("stray single words are ignored unless they answer a question", () => {
  assert.equal(interpret("Tool.").type, "ignore");
  assert.equal(interpret("Hyderabad", { expectingAnswer: true }).type, "command");
  assert.equal(interpret("Pause.").type, "command");
  assert.equal(interpret("Jarvis, Spotify").type, "command");
});

test("our own voice is recognised as echo", () => {
  const said = "The president of the United States is Donald Trump.";
  assert.equal(isEcho("president of the United States", said), true);
  assert.equal(isEcho("open the calculator", said), false);
  assert.equal(isStopPhrase("Stop."), true);
  assert.equal(isStopPhrase("stop the music"), false);
  assert.equal(isStopPhrase("Stop scrolling."), true);
  for (const said of ["Stop that.", "Stop now", "Cancel", "Cancel that.", "Halt.", "Stop typing", "Stop clicking", "Never mind."]) {
    assert.equal(isStopPhrase(said), true, said);
  }
  assert.equal(isStopPhrase("cancel my 5pm reminder"), false);
  assert.equal(isUnfinished("open notes and"), true);
  assert.equal(isUnfinished("open notes"), false);
});

test("replies are cut into sentences as they stream", () => {
  const out = [];
  const chunker = new SentenceChunker((s) => out.push(s));
  for (const piece of ["It costs 3.", "5 dollars today. Mr. ", "Stark approves", ". Done"]) chunker.push(piece);
  chunker.flush();
  assert.deepEqual(out, ["It costs 3.5 dollars today.", "Mr. Stark approves.", "Done"]);
});

test("detector reports the end of a sound even when too short to keep", () => {
  const d = new VoiceDetector({ minVoicedMs: 500 });
  run(d, 0.001, 1000);
  run(d, 0.2, 200);
  let ended = null;
  for (let t = 0; t < 1200 && !ended; t += 20) { const r = d.push(frame(0.001)); if (r.ended) ended = r; }
  assert.ok(ended && ended.phrase === null);
});

const { stripInterruption, isResume } = createRequire(import.meta.url)("../frontend/vad.js");

test("a new question that reuses common words is not mistaken for echo", () => {
  const said = "The sky is blue because the air scatters the light of the sun. What a sight it is.";
  assert.equal(isEcho("what is the time", said), false);
  assert.equal(isEcho("is the light of the sun", said), true);
  assert.equal(isEcho("scatters", said), true);
});

test("interrupting words are separated from the request", () => {
  assert.equal(stripInterruption("Stop. What's the weather?"), "What's the weather?");
  assert.equal(stripInterruption("Okay wait, actually, open notes"), "Open notes");
  assert.equal(stripInterruption("hold on what time is it"), "What time is it");
  assert.equal(stripInterruption("Stop the music"), "Stop the music");
  assert.equal(stripInterruption("Stop."), "Stop.");
  for (const phrase of ["Okay, stop.", "No no, wait wait", "Stop stop"]) assert.equal(isStopPhrase(phrase), true, phrase);
  assert.equal(isStopPhrase("stop the timer"), false);
  assert.equal(isResume("Okay, continue."), true);
  assert.equal(isResume("go on"), true);
  assert.equal(isResume("resume the music"), false);
});

test("a message read back may be sent with a plain yes, other approvals still need the name", () => {
  // Sending words need the name for every other approval.
  for (const said of ["send it", "Send the message.", "send that", "yes, send it"]) {
    assert.equal(interpret(said, { needsApproval: true }).type, "confirm-needs-name", said);
    assert.equal(interpret(said, { needsApproval: "action" }).type, "confirm-needs-name", said);
  }
  for (const said of ["yes", "Yes.", "send it", "Send the message.", "send that", "go ahead", "Confirm.", "yes send it"]) {
    assert.equal(interpret(said, { needsApproval: "message", readBackHeard: true }).type, "command", said);
    // While the read-back is still playing, only the name approves.
    assert.equal(interpret(said, { needsApproval: "message" }).type, "confirm-needs-name", said);
    assert.equal(interpret(`Jarvis, ${said}`, { needsApproval: "message" }).type, "command", said);
  }
  // Only a short answer said on its own: filler or extra words still need the name.
  for (const said of ["um yes", "yes do it now", "So, go ahead.", "okay send it then", "ok", "sure", "yeah", "do it"]) {
    assert.equal(interpret(said, { needsApproval: "message", readBackHeard: true }).type, "confirm-needs-name", said);
  }
  assert.equal(interpret("Jarvis, yes", { needsApproval: "message" }).type, "command");
  assert.equal(interpret("Jarvis, send it", { needsApproval: "action" }).type, "command");
  assert.equal(interpret("Jarvis, send it", { needsApproval: "action" }).text, "send it");
  assert.equal(interpret("yes", { needsApproval: "message", requireName: true }).type, "ignore");
});

test("a sentence is not cut after a currency or example abbreviation", () => {
  const said = [];
  const chunker = new SentenceChunker((text) => said.push(text));
  chunker.push("The ticket costs Rs. 450 today. ");
  assert.deepEqual(said, ["The ticket costs Rs. 450 today."]);
});
