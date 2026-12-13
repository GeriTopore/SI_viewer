import assert from "node:assert/strict";
import test from "node:test";
import { contrastModeOf, limitsOf } from "./contrast.ts";

const frame = (values, more = {}) => ({ data: Float32Array.from(values), width: values.length, height: 1, bin: 1, ...more });

test("limits held by hand come before the toggle, and the toggle before the view", () => {
  assert.equal(contrastModeOf({ held: true, follows: true }, "full"), null);
  assert.equal(contrastModeOf({ follows: true }, "full"), "full");
  assert.equal(contrastModeOf({ follows: true }, null), "auto");
  assert.equal(contrastModeOf({}, null), null);
  assert.equal(contrastModeOf(undefined, "auto"), "auto");
});

test("min–max finds one bright pixel in a large image, auto clips it", () => {
  const data = new Float32Array(2048 * 2048).fill(1);
  data[0] = 0;
  data[33] = 1000;
  data[34] = NaN;
  data[35] = Infinity;
  const large = { data, width: 2048, height: 2048, bin: 1 };
  assert.deepEqual(limitsOf(large, "gray", "full", 0.5), [0, 1000]);
  assert.ok(limitsOf(large, "gray", "auto", 0.5)[1] < 1000);
});

test("limits are never empty", () => {
  for (const mode of ["auto", "full"]) {
    assert.deepEqual(limitsOf(frame([5, 5]), "gray", mode, 0.5), [5, 6]);
    assert.deepEqual(limitsOf(frame([NaN]), "gray", mode, 0.5), [0, 1]);
  }
});

test("a phase, a log pattern and a diverging map get their own limits", () => {
  assert.deepEqual(limitsOf(frame([-0.5, 1]), "phase", "auto", 0.5), [-1, 1]);
  assert.deepEqual(limitsOf(frame([0, 6]), "phase", "auto", 0.5), [0, 2 * Math.PI]);
  assert.deepEqual(limitsOf(frame([-20, -3, 2], { log: true }), "gray", "auto", 0), [-2, 2]);
  assert.deepEqual(limitsOf(frame([-20, -3, 2], { log: true }), "gray", "full", 0), [-20, 2]);
  assert.deepEqual(limitsOf(frame([-1, 3]), "rdbu", "full", 0), [-3, 3]);
  assert.deepEqual(limitsOf(frame([1, 2], { shade: new Float32Array(2) }), "hsv", "auto", 0.5), [-180, 180]);
});
