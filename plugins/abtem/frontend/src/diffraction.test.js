import assert from "node:assert/strict";
import test from "node:test";
import { columnsOf, nearestCentre } from "./diffraction.js";

test("atoms stacked along z form one column, labelled by what it holds", () => {
  const atoms = {
    symbol: ["Mo", "S", "S", "Mo"],
    frac: [[0.5, 0.5, 0.5], [0.25, 0.75, 0.2], [0.25, 0.75, 0.8], [1.0, 0.9999999, 0.5]],
  };
  assert.deepEqual(columnsOf(atoms), { Mo: [[0.5, 0.5], [0, 0]], "2 S": [[0.25, 0.75]] });
});

test("the column nearest the tiled cell's centre", () => {
  // Cell 10 × 20 Å, tiled 2 × 1: centre (10, 10); columns at x 0.1 and 0.9.
  assert.deepEqual(nearestCentre([[0.1, 0.5], [0.9, 0.5]], [10, 20], [2, 1]), [11, 10]);
  assert.deepEqual(nearestCentre([[0.5, 0.5]], [10, 20], [1, 1]), [5, 10]);
});
