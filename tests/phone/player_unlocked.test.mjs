// Run: node --test tests/phone/player_unlocked.test.mjs
// Loads phone/player.js under node with a stub page and checks the unlock rule.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const src = fs.readFileSync(path.join(here, "..", "..", "phone", "player.js"), "utf8");
let player = null;
const sandbox = {
  window: { LarmorContracts: {} },
  LarmorApp: { register: (name, mod) => { player = mod; } },
  console,
};
vm.runInNewContext(src, sandbox);

function fakeAudio(state, rejects) {
  return {
    state,
    resumed: 0,
    resume() {
      this.resumed++;
      return rejects ? Promise.reject(new Error("no gesture")) : Promise.resolve();
    },
  };
}

test("suspended: frames are kept and resume is called once per stretch", () => {
  const gate = player.createFrameGate(() => {});
  const audio = fakeAudio("suspended");
  gate.reset();
  assert.equal(gate.accept(audio), true);       // audio_start
  assert.equal(gate.accept(audio), true);       // a frame
  assert.equal(gate.accept(audio), true);       // another frame
  assert.equal(audio.resumed, 1);
  audio.state = "running";
  assert.equal(gate.accept(audio), true);
  audio.state = "suspended";                    // suspended again mid-stream
  assert.equal(gate.accept(audio), true);
  assert.equal(audio.resumed, 2);
});

test("running: frames are kept and resume is not called", () => {
  const gate = player.createFrameGate(() => {});
  const audio = fakeAudio("running");
  assert.equal(gate.accept(audio), true);
  assert.equal(audio.resumed, 0);
});

test("closed or no context: frames are dropped", () => {
  const gate = player.createFrameGate(() => {});
  const audio = fakeAudio("closed");
  assert.equal(gate.accept(audio), false);
  assert.equal(audio.resumed, 0);
  assert.equal(gate.accept(null), false);
});

test("a rejected resume reports it (the Tap Play hint)", async () => {
  const failed = [];
  const gate = player.createFrameGate((a) => failed.push(a.state));
  const audio = fakeAudio("suspended", true);
  assert.equal(gate.accept(audio), true);
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(failed, ["suspended"]);
});
