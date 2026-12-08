// The overlays drawn over an image (regions, lines, columns, …), as an SVG in
// the image's pixels, for a saved PNG: as shown, sized as on screen relative
// to the image.

import type { ViewTransform } from "./renderer";

// Styles copied onto every element: an SVG drawn as an image has no stylesheet.
const STYLE_PROPS = [
  "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-opacity", "stroke-dasharray",
  "stroke-dashoffset", "stroke-linecap", "stroke-linejoin", "opacity", "font-size", "font-family", "font-weight",
  "font-style", "text-anchor", "dominant-baseline", "paint-order", "vector-effect", "mix-blend-mode",
];

/** The overlay ``svg`` on screen (``size`` px, the image under it at
 * ``view``) as an SVG whose user units are the image's pixels (``width`` ×
 * ``height``); null if nothing is drawn. */
export function overlaySnapshot(
  svg: SVGSVGElement,
  view: ViewTransform,
  size: { w: number; h: number },
  width: number,
  height: number,
): string | null {
  if (!svg.querySelector("*")) return null;
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const from = [svg, ...svg.querySelectorAll("*")];
  const to = [clone, ...clone.querySelectorAll("*")];
  from.forEach((el, i) => {
    const out = to[i];
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden") {
      out.remove();
      return;
    }
    out.setAttribute("style", STYLE_PROPS.map((p) => `${p}:${cs.getPropertyValue(p)}`).join(";"));
    out.removeAttribute("class");
  });
  if (!clone.querySelector("*")) return null;
  // Screen px → image px: x = (sx − w/2) / zoom + cx.
  const k = 1 / view.zoom;
  const tx = view.cx - (size.w / 2) * k;
  const ty = view.cy - (size.h / 2) * k;
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">` +
    `<g transform="translate(${tx} ${ty}) scale(${k})">${clone.innerHTML}</g></svg>`
  );
}

/** ``base`` with the overlay ``markup`` (see ``overlaySnapshot``) drawn over
 * it, stretched to its size. */
export async function withOverlay(base: HTMLCanvasElement, markup: string): Promise<HTMLCanvasElement> {
  const sized = markup.replace(
    /^<svg ([^>]*?)width="[^"]*" height="[^"]*"/,
    `<svg $1width="${base.width}" height="${base.height}"`,
  );
  const url = URL.createObjectURL(new Blob([sized], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    img.decoding = "sync";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("The overlays could not be drawn"));
      img.src = url;
    });
    const out = document.createElement("canvas");
    out.width = base.width;
    out.height = base.height;
    const ctx = out.getContext("2d")!;
    ctx.drawImage(base, 0, 0);
    ctx.drawImage(img, 0, 0, base.width, base.height);
    return out;
  } finally {
    URL.revokeObjectURL(url);
  }
}
