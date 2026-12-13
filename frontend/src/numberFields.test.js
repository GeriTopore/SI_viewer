import assert from "node:assert/strict";
import test from "node:test";
import { freeNumberTyping } from "./numberFields.ts";

/** A page with one number box whose field keeps to 0…``max``, drawn again
 * after each change as React does: written only if its number differs. */
function page(max) {
  const listeners = {};
  class HTMLInputElement {
    type = "number";
    text = "";
    get whole() {
      return this.text.trim() !== "" && Number.isFinite(Number(this.text));
    }
    get validity() {
      return { badInput: this.text !== "" && !this.whole };
    }
    get value() {
      return this.whole ? this.text : "";
    }
    set value(v) {
      this.text = v;
    }
  }
  freeNumberTyping({ HTMLInputElement, addEventListener: (type, f) => (listeners[type] = f) });
  const box = new HTMLInputElement();
  const fire = (type, more) => listeners[type]?.({ target: box, ...more });
  const field = { state: 0 };
  const draw = () => {
    if (box.value != field.state) box.value = String(field.state); // eslint-disable-line eqeqeq
  };
  const type = (text) => {
    for (const c of text) {
      fire("beforeinput");
      box.text += c;
      fire("input");
      field.state = Math.min(max, Number(box.value));
      draw();
    }
  };
  return { box, field, fire, type, draw };
}

test("1e6 is typed as it is, and half of it is never 0", () => {
  const { box, field, type, draw } = page(1e9);
  type("1e");
  assert.equal(field.state, 1);
  draw(); // something else on the page changed
  assert.equal(box.text, "1e");
  type("6");
  assert.deepEqual([box.text, field.state], ["1e6", 1e6]);
});

test("a limit doesn't change the text on the way to 5e-2", () => {
  const { box, field, fire, type } = page(0.5);
  type("5e-2");
  assert.deepEqual([box.text, field.state], ["5e-2", 0.05]);
  fire("focusout");
  assert.equal(box.text, "5e-2");
});

test("leaving the box shows the value in use", () => {
  for (const [typed, shown] of [["7", "0.5"], ["0.1e", "0.1"]]) {
    const { box, fire, type } = page(0.5);
    type(typed);
    assert.equal(box.text, typed);
    fire("pointerdown"); // in the box itself
    assert.equal(box.text, typed);
    fire("focusout");
    assert.equal(box.text, shown);
  }
});
