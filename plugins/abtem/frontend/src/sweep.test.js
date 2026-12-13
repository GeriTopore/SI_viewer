import assert from "node:assert/strict";
import test from "node:test";
import { angleRange, listOf, savedValues, spanOf, sweepOf, thicknessOf, typedOf, typedValues } from "./sweep.js";

test("a typed list: any separator, in order, each once", () => {
  assert.deepEqual(listOf("20, 0;5  5\n12.5"), [0, 5, 12.5, 20]);
  assert.deepEqual(listOf("1e4 1e6"), [1e4, 1e6]);
  assert.equal(listOf("5, x"), null);
});

test("the values of a range or a list, or null when they can't be swept", () => {
  const steps = (from, to, step) => typedValues({ mode: "steps", from, to, step });
  assert.deepEqual(steps("0", "0.3", "0.1"), [0, 0.1, 0.2, 0.3]);
  assert.equal(steps("0", "5", "10"), null);
  assert.equal(steps("0", "", "10"), null);
  // While a step is being typed the range can be enormous: refused, not made.
  assert.equal(steps("100000", "1e12", "1"), null);
  assert.deepEqual(typedValues({ mode: "values", list: "40, 0, 5" }), [0, 5, 40]);
  assert.equal(typedValues({ mode: "values", list: "5 5" }), null);
  assert.equal(typedValues({ mode: "values", list: Array.from({ length: 101 }, (_, i) => i).join(" ") }), null);
});

test("a detector's angle sweep starts with usable values", () => {
  const values = (...args) => typedValues(angleRange(...args));
  assert.deepEqual(values("outer", 90, 134, 134), [114, 119, 124, 129, 134]); // HAADF, cut to the limit
  assert.deepEqual(values("outer", 50, 120, 134), [120, 125, 130]);
  assert.deepEqual(values("inner", 90, 134, 134), [90, 95, 100, 105, 110]);
  assert.deepEqual(values("inner", 15, 30, 134), [15, 20, 25]); // ABF
  // Few angles between them: still two or more, and never past the other one.
  for (const [inner, outer] of [[0, 5], [4, 8], [120, 134], [130, 134], [133, 134]]) {
    const lows = values("inner", inner, outer, 134);
    const highs = values("outer", inner, outer, 134);
    assert.ok(lows?.length >= 2 && lows[0] >= 0 && Math.max(...lows) < outer, `inner ${inner}–${outer}: ${lows}`);
    assert.ok(highs?.length >= 2 && Math.max(...highs) <= 134 && highs[0] > inner, `outer ${inner}–${outer}: ${highs}`);
  }
});

test("saved and typed sweeps are the same sweep", () => {
  for (const saved of [{ start: 0, stop: 20, step: 5 }, { values: [0, 5, 40] }]) {
    assert.deepEqual(sweepOf({ defocus: typedOf(saved), cs_um: null }), { defocus: saved });
    assert.deepEqual(savedValues(saved), typedValues(typedOf(saved)));
  }
});

test("values in a few words", () => {
  assert.equal(spanOf([0, 10, 20]), "0 to 20");
  assert.equal(spanOf([0, 5, 20]), "0, 5, 20");
  assert.equal(spanOf([0, 1, 2, 3, 4, 9], String, "–"), "0–9");
});

test("planes through the thickness", () => {
  assert.deepEqual(thicknessOf(null, 61).body, { thickness_step: null, thickness_slices: null });
  assert.equal(thicknessOf({ mode: "steps", every: "6" }, 61).planes, 10);
  assert.ok(thicknessOf({ mode: "steps", every: "31" }, 61).problem);
  assert.deepEqual(thicknessOf({ mode: "values", list: "61, 5, 20" }, 61), {
    planes: 3, problem: null, body: { thickness_step: null, thickness_slices: [5, 20, 61] },
  });
  for (const list of ["5", "0, 5", "5, 62", "5, 7.5", ""]) assert.ok(thicknessOf({ mode: "values", list }, 61).problem, list);
});
