/** Number boxes (``<input type="number">``) that can be typed in freely, e.g.
 * 1e6 or 5e-2, whatever the field does with each change. Two things got in
 * the way, for every such box (the plugins' too, so it is done here once):
 *
 * - half a number ("1e", "-") reads as an empty box, which a field takes for
 *   0: it now reads as the last whole number;
 * - a field that keeps to its limits rewrote the text meanwhile (5, on the way
 *   to 5e-2, became the highest allowed): its value is now shown on leaving.
 *
 * Called once, before React draws: React reads and writes a box through the
 * property replaced here. */
export function freeNumberTyping(win: Window & typeof globalThis = window) {
  const proto = win.HTMLInputElement.prototype;
  const native = Object.getOwnPropertyDescriptor(proto, "value")!;
  const get = (el: HTMLInputElement): string => native.get!.call(el);
  /** The box being typed in, its last whole number, and what the app set it to since. */
  let typing: { el: HTMLInputElement; whole: string; set: string | null } | null = null;
  const unfinished = (el: HTMLInputElement) => el.validity.badInput;

  Object.defineProperty(proto, "value", {
    ...native,
    get(this: HTMLInputElement) {
      return typing?.el === this && unfinished(this) ? typing.whole : get(this);
    },
    set(this: HTMLInputElement, value: string) {
      if (typing?.el === this) typing.set = value;
      else native.set!.call(this, value);
    },
  });

  const finish = () => {
    if (!typing) return;
    const { el, whole, set } = typing;
    typing = null;
    if (set !== null || unfinished(el)) native.set!.call(el, set ?? whole);
  };
  // Capture on the window: before React and the fields' own handlers.
  const on = <K extends keyof WindowEventMap>(type: K, f: (e: WindowEventMap[K]) => void) => win.addEventListener(type, f, true);
  on("beforeinput", (e) => {
    const el = e.target as HTMLInputElement;
    if (el.type !== "number") return;
    if (typing?.el !== el) {
      finish();
      typing = { el, whole: get(el), set: null };
    } else if (!unfinished(el)) typing.whole = get(el);
  });
  on("input", () => {
    if (typing) typing.set = null; // what is typed now counts
  });
  on("keydown", (e) => {
    if (["Enter", "Escape", "ArrowUp", "ArrowDown"].includes(e.key)) finish();
  });
  on("change", finish);
  on("focusout", finish);
  // A slider or button that doesn't take the focus; a click in the box only moves its cursor.
  on("pointerdown", (e) => {
    if (e.target !== typing?.el) finish();
  });
}
