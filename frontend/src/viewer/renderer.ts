import { colormapLut } from "./colormaps";

/** Pan/zoom state. ``zoom`` is CSS pixels per data pixel; (cx, cy) is the data
 * coordinate (in full-resolution pixels) at the centre of the canvas. */
export interface ViewTransform {
  zoom: number;
  cx: number;
  cy: number;
}

export interface DisplayParams {
  lo: number;
  hi: number;
  gamma: number;
  /** A named colormap, or a "#rrggbb" colour (black → colour). */
  colormap: string;
  /** The limits are kept symmetric about 0 (lo = −hi), e.g. for strain. */
  symmetric?: boolean;
  /** The limits stay as they are when the image changes: set by hand, or the
   * contrast toggle switched off here (see ``contrastModeOf``). */
  held?: boolean;
  /** Its view goes through images of different ranges (a sweep, a PCA's maps):
   * each gets auto contrast even with the app's toggle off. */
  follows?: boolean;
}

/** Image data for one layer; may be binned relative to the full image. */
export interface LayerData {
  data: Float32Array;
  width: number;
  height: number;
  bin: number;
  /** Brightness of each pixel (same size as ``data``): the colour is scaled
   * by it, 0 at 0 and full at ``shadeHi`` (e.g. a DPC image's magnitude). */
  shade?: Float32Array;
  shadeHi?: number;
  /** Colours of each pixel (r, g, b interleaved, 0–1; e.g. an IPF map): drawn
   * instead of the colormap, darkened by the value through the contrast (the
   * value as an overlay, e.g. the match's correlation). */
  rgb?: Float32Array;
}

export interface LayerDraw {
  key: string;
  display: DisplayParams;
  opacity: number;
}

const VERT = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;

// Every fragment maps back to data coordinates. When zoomed out, up to 4 × 4
// texels under the fragment are averaged (texelFetch: float textures don't
// need to be filterable), which avoids aliasing on atomic-resolution images.
// The first layer paints the background outside the image; later layers add
// their colour on top (additive blending) and contribute nothing outside.
const FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_data;
uniform sampler2D u_lut;
uniform sampler2D u_shade;
uniform bool u_shaded;
uniform sampler2D u_rgb;
uniform bool u_isRgb;
uniform float u_shadeHi;
uniform vec2 u_canvas;
uniform vec2 u_center;
uniform float u_zoom;
uniform float u_bin;
uniform ivec2 u_texSize;
uniform float u_lo;
uniform float u_hi;
uniform float u_gamma;
uniform float u_opacity;
uniform bool u_first;
uniform vec4 u_bg;
out vec4 outColor;

void main() {
  vec4 outside = u_first ? u_bg : vec4(0.0);
  vec2 frag = vec2(gl_FragCoord.x, u_canvas.y - gl_FragCoord.y);
  vec2 d = (frag - 0.5 * u_canvas) / u_zoom + u_center;
  vec2 size = vec2(u_texSize);
  vec2 t = d / u_bin;
  if (t.x < 0.0 || t.y < 0.0 || t.x >= size.x || t.y >= size.y) { outColor = outside; return; }

  float fp = 1.0 / (u_zoom * u_bin);
  int n = int(clamp(ceil(fp), 1.0, 4.0));
  float sum = 0.0;
  float cnt = 0.0;
  float shade = 0.0;
  vec3 rgb = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= n) break;
    for (int j = 0; j < 4; j++) {
      if (j >= n) break;
      vec2 s = t + ((vec2(float(i), float(j)) + 0.5) / float(n) - 0.5) * fp;
      ivec2 p = clamp(ivec2(floor(s)), ivec2(0), u_texSize - 1);
      float v = texelFetch(u_data, p, 0).r;
      if (!isnan(v) && !isinf(v)) {
        sum += v;
        cnt += 1.0;
        if (u_shaded) shade += texelFetch(u_shade, p, 0).r;
        if (u_isRgb) rgb += texelFetch(u_rgb, p, 0).rgb;
      }
    }
  }
  if (cnt == 0.0) { outColor = u_first ? vec4(0.0, 0.0, 0.0, 1.0) : vec4(0.0); return; }
  float x = clamp((sum / cnt - u_lo) / max(u_hi - u_lo, 1e-30), 0.0, 1.0);
  x = pow(x, u_gamma);
  vec3 c = u_isRgb ? rgb / cnt * x : texture(u_lut, vec2(x * (255.0 / 256.0) + 0.5 / 256.0, 0.5)).rgb;
  if (u_shaded) c *= clamp(shade / cnt / max(u_shadeHi, 1e-30), 0.0, 1.0);
  outColor = vec4(c * u_opacity, 1.0);
}`;

const UNIFORMS = [
  "u_data", "u_lut", "u_shade", "u_shaded", "u_shadeHi", "u_rgb", "u_isRgb", "u_canvas", "u_center", "u_zoom", "u_bin", "u_texSize",
  "u_lo", "u_hi", "u_gamma", "u_opacity", "u_first", "u_bg",
] as const;

export const VIEWPORT_BG = [0.06, 0.067, 0.082, 1] as const;

interface LayerTexture {
  tex: WebGLTexture;
  /** The brightness, if the layer has one. */
  shade: WebGLTexture | null;
  /** The colours, if the layer has them. */
  rgb: WebGLTexture | null;
  source: LayerData;
}

/** The WebGL2 context every image is drawn with, on a canvas of its own:
 * browsers keep only about 16, and drop the oldest for another (a grid of
 * panels needs one for each). */
interface Context {
  gl: WebGL2RenderingContext;
  canvas: HTMLCanvasElement;
  program: WebGLProgram;
  loc: Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null>;
  luts: Map<string, WebGLTexture>;
}

let shared: Context | null = null;
/** The largest side its canvas keeps: an export's larger one is given back. */
const KEPT_SIDE = 4096;

function context(): Context {
  if (shared && !shared.gl.isContextLost()) return shared;
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: false });
  if (!gl) throw new Error("WebGL2 is not available in this browser.");
  const program = link(gl, VERT, FRAG);
  const loc = {} as Context["loc"];
  for (const name of UNIFORMS) loc[name] = gl.getUniformLocation(program, name);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const pos = gl.getAttribLocation(program, "a_pos");
  gl.enableVertexAttribArray(pos);
  gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 0, 0);
  return (shared = { gl, canvas, program, loc, luts: new Map() });
}

/** Draws float32 image layers with colormaps on a canvas. */
export class ImageRenderer {
  private context: Context;
  private out: CanvasRenderingContext2D;
  private layers = new Map<string, LayerTexture>();

  constructor(private canvas: HTMLCanvasElement) {
    this.context = context();
    const out = canvas.getContext("2d");
    if (!out) throw new Error("The image's canvas can't be drawn on.");
    this.out = out;
  }

  /** The context to draw with; a new one (the old was lost) has the layers uploaded again. */
  private current(): Context {
    const now = context();
    if (now !== this.context) {
      this.context = now;
      const layers = [...this.layers].map(([key, l]) => ({ key, data: l.source }));
      this.layers.clear();
      this.setLayers(layers);
    }
    return now;
  }

  /** Upload layer data; unchanged arrays (same object) are not re-uploaded. */
  setLayers(layers: { key: string; data: LayerData }[]) {
    const { gl } = this.current();
    const keep = new Set(layers.map((l) => l.key));
    for (const [key, l] of this.layers) {
      if (!keep.has(key)) {
        gl.deleteTexture(l.tex);
        if (l.shade) gl.deleteTexture(l.shade);
        if (l.rgb) gl.deleteTexture(l.rgb);
        this.layers.delete(key);
      }
    }
    for (const { key, data } of layers) {
      let entry = this.layers.get(key);
      if (entry?.source === data) continue;
      if (!entry) {
        entry = { tex: makeTexture(gl, gl.NEAREST), shade: null, rgb: null, source: data };
        this.layers.set(key, entry);
      }
      entry.source = data;
      gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, data.width, data.height, 0, gl.RED, gl.FLOAT, data.data);
      if (data.shade) {
        entry.shade ??= makeTexture(gl, gl.NEAREST);
        gl.bindTexture(gl.TEXTURE_2D, entry.shade);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, data.width, data.height, 0, gl.RED, gl.FLOAT, data.shade);
      } else if (entry.shade) {
        gl.deleteTexture(entry.shade);
        entry.shade = null;
      }
      if (data.rgb) {
        entry.rgb ??= makeTexture(gl, gl.NEAREST);
        gl.bindTexture(gl.TEXTURE_2D, entry.rgb);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB32F, data.width, data.height, 0, gl.RGB, gl.FLOAT, data.rgb);
      } else if (entry.rgb) {
        gl.deleteTexture(entry.rgb);
        entry.rgb = null;
      }
    }
  }

  private lut(name: string): WebGLTexture {
    const { gl, luts } = this.context;
    let tex = luts.get(name);
    if (!tex) {
      tex = makeTexture(gl, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, colormapLut(name));
      luts.set(name, tex);
    }
    return tex;
  }

  /** Draw ``layers`` bottom to top (layers without uploaded data are skipped). */
  draw(view: ViewTransform, layers: LayerDraw[], dpr: number, blend: "add" | "max" = "add") {
    const { gl, loc, program, canvas: surface } = this.current();
    const { canvas } = this;
    if (!canvas.width || !canvas.height) return;
    // Only ever larger: making it again for each panel's size would be slow.
    if (surface.width < canvas.width) surface.width = canvas.width;
    if (surface.height < canvas.height) surface.height = canvas.height;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.BLEND);
    gl.clearColor(...VIEWPORT_BG);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(program);
    gl.uniform2f(loc.u_canvas, canvas.width, canvas.height);
    gl.uniform2f(loc.u_center, view.cx, view.cy);
    gl.uniform1f(loc.u_zoom, view.zoom * dpr);
    gl.uniform4f(loc.u_bg, ...VIEWPORT_BG);
    gl.uniform1i(loc.u_data, 0);
    gl.uniform1i(loc.u_lut, 1);
    gl.uniform1i(loc.u_shade, 2);
    gl.uniform1i(loc.u_rgb, 3);

    let first = true;
    for (const layer of layers) {
      const entry = this.layers.get(layer.key);
      if (!entry) continue;
      const { source } = entry;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.lut(layer.display.colormap));
      gl.uniform1i(loc.u_shaded, entry.shade ? 1 : 0);
      if (entry.shade) {
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, entry.shade);
        gl.uniform1f(loc.u_shadeHi, source.shadeHi ?? 1);
      }
      gl.uniform1i(loc.u_isRgb, entry.rgb ? 1 : 0);
      if (entry.rgb) {
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, entry.rgb);
      }
      gl.uniform1f(loc.u_bin, source.bin);
      gl.uniform2i(loc.u_texSize, source.width, source.height);
      gl.uniform1f(loc.u_lo, layer.display.lo);
      gl.uniform1f(loc.u_hi, layer.display.hi);
      gl.uniform1f(loc.u_gamma, layer.display.gamma);
      gl.uniform1f(loc.u_opacity, layer.opacity);
      gl.uniform1i(loc.u_first, first ? 1 : 0);
      if (!first) {
        // Later layers add their colour, or ("max") keep the brighter of
        // theirs and what is drawn, channel by channel.
        gl.enable(gl.BLEND);
        gl.blendEquation(blend === "max" ? gl.MAX : gl.FUNC_ADD);
        gl.blendFunc(gl.ONE, gl.ONE);
      }
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      first = false;
    }
    gl.disable(gl.BLEND);
    // Copied at once, before the browser clears what was drawn (its bottom left corner).
    this.out.globalCompositeOperation = "copy";
    this.out.drawImage(
      surface, 0, surface.height - canvas.height, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height,
    );
    if (Math.max(surface.width, surface.height) > KEPT_SIDE) surface.width = surface.height = 1;
  }

  dispose() {
    const { gl } = this.context;
    for (const l of this.layers.values()) {
      gl.deleteTexture(l.tex);
      if (l.shade) gl.deleteTexture(l.shade);
      if (l.rgb) gl.deleteTexture(l.rgb);
    }
    this.layers.clear();
  }
}

function makeTexture(gl: WebGL2RenderingContext, filter: number): WebGLTexture {
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

function link(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const compile = (type: number, src: string) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
    return s;
  };
  const p = gl.createProgram()!;
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
  return p;
}
