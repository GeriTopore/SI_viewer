import * as THREE from "three";
import { TrackballControls } from "three/examples/jsm/controls/TrackballControls.js";
import { colormapLut } from "../viewer/colormaps";
import { lineInRect, slabNormal, type Slab } from "./slab";

export type { Slab } from "./slab";

/** ``data[z * height * width + y * width + x]``. */
export interface VolumeData {
  data: Float32Array;
  depth: number;
  height: number;
  width: number;
}

export type VolumeMode = "mip" | "volume" | "mean";
/** "3D": oblique (the start); "xz": along the image's y, x across and depth
 * down; "yz": along x, y across and depth down; "xy": down the depth, the
 * image as in the 2D view; "Slab": along the slab's normal (x with none),
 * depth down. */
export type VolumeView = "3D" | "xz" | "yz" | "xy" | "Slab";

export interface VolumeDisplay {
  lo: number;
  hi: number;
  gamma: number;
  /** A named colormap or a "#rrggbb" colour, as for the 2D viewer. */
  colormap: string;
}

/** A camera's pose: perspective or not, position, up, target, orthographic zoom. */
export interface CameraState {
  perspective: boolean;
  position: [number, number, number];
  up: [number, number, number];
  target: [number, number, number];
  zoom: number;
}

export interface VolumeScene {
  /** Show ``volume`` (null: nothing). Only the 3D texture is re-created. */
  setVolume(volume: VolumeData | null): void;
  /** Physical size of one voxel [z, y, x]. */
  setSpacing(spacing: [number, number, number]): void;
  /** Factor on the depth extent (1: true proportions). */
  setDepthScale(factor: number): void;
  /** Value limits, gamma and colormap: uniforms only, no re-upload. */
  setDisplay(display: VolumeDisplay): void;
  setMode(mode: VolumeMode): void;
  /** Scale of the opacity in "volume" mode (0–1). */
  setOpacity(opacity: number): void;
  /** Mapped values (0–1, after lo/hi/gamma) below this are empty. */
  setThreshold(threshold: number): void;
  /** Clip to a slab between two vertical planes (null: no clip). */
  setSlab(slab: Slab | null): void;
  /** The slice to outline. */
  setSlice(slice: number): void;
  /** Go to a preset view (and make it the one ``reset`` returns to). */
  setView(view: VolumeView): void;
  /** Perspective (rays from the eye, nearer is larger) or orthographic
   * (parallel rays): the view keeps its direction and size on screen. */
  setPerspective(on: boolean): void;
  /** Show the box's outline (and the slab's planes), and the slice's. */
  setOutlines(outlines: { box: boolean; slice: boolean }): void;
  /** Where the user has put the camera (null: still the preset's fit). */
  getCamera(): CameraState | null;
  /** Put the camera back where ``getCamera`` found it, kept when the volume
   * next arrives. */
  setCamera(state: CameraState): void;
  /** The view as shown, as a PNG data URL, rendered larger (up to about
   * EXPORT_LONG_SIDE px on its long side). */
  toPng(): string;
  reset(): void;
  dispose(): void;
}

// World axes: x along the image's columns, y up the depth (slice 0 at the
// top, where the beam enters), z along the image's rows (row 0 at the back).
// Directions to the viewer for the presets, and the screen's up for each:
// "xy" looks down the beam with the image as in the 2D viewer (row 0 at the
// top); "xz" from the image's bottom edge (x to the right), "yz" from its
// left edge (y, rows, to the right), both with the depth down the screen.
// "Slab" is along the slab's normal (see ``reset``), as "yz" with none.
const TILT = THREE.MathUtils.degToRad(20);
const TURN = THREE.MathUtils.degToRad(35);
const DIRECTIONS: Record<VolumeView, THREE.Vector3> = {
  "3D": new THREE.Vector3(Math.sin(TURN) * Math.cos(TILT), Math.sin(TILT), Math.cos(TURN) * Math.cos(TILT)),
  xz: new THREE.Vector3(0, 0, 1),
  yz: new THREE.Vector3(-1, 0, 0),
  xy: new THREE.Vector3(0, 1, 0),
  Slab: new THREE.Vector3(-1, 0, 0),
};
const UPS: Record<VolumeView, THREE.Vector3> = {
  "3D": new THREE.Vector3(0, 1, 0),
  xz: new THREE.Vector3(0, 1, 0),
  yz: new THREE.Vector3(0, 1, 0),
  xy: new THREE.Vector3(0, 0, -1),
  Slab: new THREE.Vector3(0, 1, 0),
};
const MARGIN = 1.1;
// A PNG is rendered at up to this many pixels on its long side, at most
// MAX_EXPORT_RATIO × the view's.
const EXPORT_LONG_SIDE = 2400;
const MAX_EXPORT_RATIO = 4;
// The perspective camera's vertical field of view (degrees).
const FOV = 30;
const HALF_TAN = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
const BACKGROUND = 0x0f1115;
const OUTLINE_COLOR = 0x8b93a1;
const SLICE_COLOR = 0x4cc2ff;
const MIN_STEPS = 64;
const MAX_STEPS = 512;
// Opacity per unit of the ramp above the threshold, in 1 / (box diagonal), at opacity 1.
const DENSITY = 30;

const VERT = `
varying vec3 vWorld;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

// Orthographic: every ray runs along the view direction; perspective
// (u_persp): every ray runs from the eye through its pixel. Each is marched
// from where it enters the box to where it leaves, in world units. Values map to
// colours exactly as in the 2D viewer's shader:
// x = clamp((v - lo) / (hi - lo), 0, 1); x = pow(x, gamma); colour from the LUT.
const FRAG = `
precision highp sampler3D;
uniform sampler3D u_vol;
uniform sampler2D u_lut;
uniform vec3 u_size;
uniform float u_step;
uniform float u_lo;
uniform float u_hi;
uniform float u_gamma;
uniform float u_thr;
uniform vec2 u_slab;
uniform vec3 u_slabN;
uniform float u_density;
uniform int u_mode;
uniform bool u_persp;
varying vec3 vWorld;

// World position -> texture coordinates: x along columns, rows along world z
// (row 0 at -z), slices down world y (slice 0 at the top, +y).
vec3 toTex(vec3 p) {
  return vec3(p.x / u_size.x + 0.5, p.z / u_size.z + 0.5, 0.5 - p.y / u_size.y);
}

float norm(float v) {
  float x = clamp((v - u_lo) / max(u_hi - u_lo, 1e-30), 0.0, 1.0);
  return pow(x, u_gamma);
}

vec3 lut(float x) {
  return texture(u_lut, vec2(x * (255.0 / 256.0) + 0.5 / 256.0, 0.5)).rgb;
}

void main() {
  vec3 rd;
  vec3 ro;
  if (u_persp) {
    ro = cameraPosition;
    rd = normalize(vWorld - cameraPosition);
  } else {
    rd = -normalize(vec3(viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2]));
    ro = vWorld - rd * 2.0 * length(u_size);
  }
  // The box.
  vec3 half_ = 0.5 * u_size;
  vec3 inv = 1.0 / rd;
  vec3 t0 = (-half_ - ro) * inv;
  vec3 t1 = (half_ - ro) * inv;
  vec3 tmin = min(t0, t1);
  vec3 tmax = max(t0, t1);
  float tn = max(0.0, max(max(tmin.x, tmin.y), tmin.z));
  float tf = min(min(tmax.x, tmax.y), tmax.z);
  // Clipped to the slab: u_slab.x <= dot(p, u_slabN) <= u_slab.y.
  float dn = dot(rd, u_slabN);
  float on = dot(ro, u_slabN);
  if (abs(dn) > 1e-6) {
    float sa = (u_slab.x - on) / dn;
    float sb = (u_slab.y - on) / dn;
    tn = max(tn, min(sa, sb));
    tf = min(tf, max(sa, sb));
  } else if (on < u_slab.x || on > u_slab.y) {
    discard;
  }
  if (tf <= tn) discard;

  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float t = tn + jitter * u_step;

  if (u_mode != 1) {
    // MIP (0): the largest value along the ray; Mean (2): the average, a
    // projection through the box (or slab) in the slices' own contrast.
    float m = 0.0;
    float sum = 0.0;
    float n = 0.0;
    bool any_ = false;
    for (int i = 0; i < ${MAX_STEPS + 8}; i++) {
      if (t > tf) break;
      float v = texture(u_vol, toTex(ro + rd * t)).r;
      if (!isnan(v) && !isinf(v)) {
        m = any_ ? max(m, v) : v;
        sum += v;
        n += 1.0;
        any_ = true;
      }
      t += u_step;
    }
    if (u_mode == 2 && any_) m = sum / n;
    // Below the threshold: the background shows through.
    float x = any_ ? norm(m) : 0.0;
    if (!any_ || x < u_thr) gl_FragColor = vec4(0.0);
    else gl_FragColor = vec4(lut(x), 1.0);
  } else {
    vec3 rgb = vec3(0.0);
    float a = 0.0;
    for (int i = 0; i < ${MAX_STEPS + 8}; i++) {
      if (t > tf || a > 0.98) break;
      float v = texture(u_vol, toTex(ro + rd * t)).r;
      if (!isnan(v) && !isinf(v)) {
        float x = norm(v);
        if (x >= u_thr) {
          float ramp = (x - u_thr) / max(1.0 - u_thr, 1e-4);
          float s = 1.0 - exp(-u_density * ramp * u_step);
          rgb += (1.0 - a) * s * lut(x);
          a += (1.0 - a) * s;
        }
      }
      t += u_step;
    }
    gl_FragColor = vec4(rgb, a);
  }
}`;

const positiveOr = (x: number, fallback: number) => (Number.isFinite(x) && x > 0 ? x : fallback);

/** A GPU ray-marched view of a volume in ``container``: left-drag rotates,
 * wheel zooms, right-drag pans. The depth is vertical (slice 0 at the top),
 * the image's x and y horizontal. */
export function createVolumeScene(
  container: HTMLElement,
  /** Told where the camera is whenever the user leaves it somewhere (null:
   * back at the preset's fit). */
  onCamera?: (camera: CameraState | null) => void,
): VolumeScene {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(BACKGROUND, 1);
  container.appendChild(renderer.domElement);
  const canvas = renderer.domElement;
  const linear = renderer.extensions.has("OES_texture_float_linear");

  const scene = new THREE.Scene();
  // Orthographic by default; the perspective camera replaces it while on.
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
  const persp = new THREE.PerspectiveCamera(FOV, 1, 0.01, 100);
  let camera: THREE.OrthographicCamera | THREE.PerspectiveCamera = ortho;
  scene.add(ortho, persp);

  const lutTexture = (name: string) => {
    const texture = new THREE.DataTexture(colormapLut(name), 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
  };
  let colormap = "inferno";
  let lut = lutTexture(colormap);
  let texture: THREE.Data3DTexture | null = null;
  // Stands in for the volume until there is one.
  const empty = new THREE.Data3DTexture(new Float32Array(1), 1, 1, 1);
  empty.format = THREE.RedFormat;
  empty.type = THREE.FloatType;
  empty.needsUpdate = true;

  const material = new THREE.ShaderMaterial({
    vertexShader: VERT,
    fragmentShader: FRAG,
    uniforms: {
      u_vol: { value: empty },
      u_lut: { value: lut },
      u_size: { value: new THREE.Vector3(1, 1, 1) },
      u_step: { value: 0.01 },
      u_lo: { value: 0 },
      u_hi: { value: 1 },
      u_gamma: { value: 1 },
      u_thr: { value: 0 },
      // No slab: a band wider than any box.
      u_slab: { value: new THREE.Vector2(-1e30, 1e30) },
      u_slabN: { value: new THREE.Vector3(1, 0, 0) },
      u_density: { value: 1 },
      u_mode: { value: 0 },
      u_persp: { value: false },
    },
    side: THREE.BackSide,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneMinusSrcAlphaFactor,
  });
  const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material);
  box.visible = false;
  box.renderOrder = 0;
  scene.add(box);

  const outlineMaterial = new THREE.LineBasicMaterial({
    color: OUTLINE_COLOR, transparent: true, opacity: 0.8, depthTest: false, depthWrite: false,
  });
  const outlineGeometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
  const outline = new THREE.LineSegments(outlineGeometry, outlineMaterial);
  outline.visible = false;
  outline.renderOrder = 1;
  scene.add(outline);

  const sliceMaterial = new THREE.LineBasicMaterial({ color: SLICE_COLOR, depthTest: false, depthWrite: false, transparent: true });
  // A slice: a horizontal rectangle (the xz plane) at its depth.
  const sliceGeometry = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-0.5, 0, -0.5),
    new THREE.Vector3(0.5, 0, -0.5),
    new THREE.Vector3(0.5, 0, 0.5),
    new THREE.Vector3(-0.5, 0, 0.5),
  ]);
  const sliceOutline = new THREE.LineLoop(sliceGeometry, sliceMaterial);
  sliceOutline.visible = false;
  sliceOutline.renderOrder = 2;
  scene.add(sliceOutline);

  // The slab's two bounding planes, dimmer than the box.
  const slabMaterial = new THREE.LineBasicMaterial({
    color: OUTLINE_COLOR, transparent: true, opacity: 0.4, depthTest: false, depthWrite: false,
  });
  // Each plane's cut through the box: a vertical rectangle, set by placeSlab.
  const slabGeometries = [0, 1].map(() =>
    new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3)),
  );
  const slabPlanes = slabGeometries.map((g) => new THREE.LineLoop(g, slabMaterial));
  for (const plane of slabPlanes) {
    plane.visible = false;
    plane.renderOrder = 1;
    scene.add(plane);
  }

  const controls = new TrackballControls(camera, canvas);
  controls.rotateSpeed = 3;
  controls.zoomSpeed = 5;
  controls.panSpeed = 1;
  controls.staticMoving = true;
  controls.keys = ["", "", ""]; // the app has its own keys

  let dirty = true;
  // Once the user has moved the view, it is no longer re-fitted.
  let moved = false;
  controls.addEventListener("change", () => {
    dirty = true;
  });
  controls.addEventListener("start", () => {
    moved = true;
  });
  /** Where the camera is now. */
  const cameraState = (): CameraState => {
    const t = controls.target;
    return {
      perspective: camera === persp,
      position: camera.position.toArray() as [number, number, number],
      up: camera.up.toArray() as [number, number, number],
      target: [t.x, t.y, t.z],
      zoom: ortho.zoom,
    };
  };
  // A drag or a zoom ended: the camera is left there.
  controls.addEventListener("end", () => onCamera?.(cameraState()));
  // The camera was put back (setCamera): the next volume keeps it.
  let keepCamera = false;
  // Which outlines are wanted (shown once there is a volume).
  let outlines = { box: true, slice: true };

  let dims: [number, number, number] | null = null; // depth, height, width
  let spacing: [number, number, number] = [1, 1, 1];
  let depthScale = 1;
  let slice = 0;
  let opacity = 0.5;
  let view: VolumeView = "3D";
  // Box size in world units: x across columns, y along the depth, z along rows.
  const size = new THREE.Vector3(1, 1, 1);
  let radius = 1;
  let aspect = 1;

  const placeSlice = () => {
    if (!dims) return;
    const k = Math.min(Math.max(slice, 0), dims[0] - 1);
    sliceOutline.position.y = (0.5 - (k + 0.5) / dims[0]) * size.y;
    dirty = true;
  };

  let slab: Slab | null = null;
  /** The slab's normal in world coordinates (horizontal: x and z). */
  const slabNormalWorld = () => {
    const [nx, nz] = slabNormal(slab?.angle ?? 0);
    return new THREE.Vector3(nx, 0, nz);
  };
  const placeSlab = () => {
    const n = slabNormalWorld();
    slabPlanes.forEach((plane, i) => {
      const ends = slab && dims ? lineInRect(n.x, n.z, i ? slab.hi : slab.lo, size.x / 2, size.z / 2) : null;
      plane.visible = !!ends && outlines.box;
      if (!ends) return;
      const [[ax, az], [bx, bz]] = ends;
      const h = size.y / 2;
      const position = slabGeometries[i].getAttribute("position") as THREE.BufferAttribute;
      position.set([ax, -h, az, bx, -h, bz, bx, h, bz, ax, h, az]);
      position.needsUpdate = true;
      slabGeometries[i].computeBoundingSphere();
    });
    material.uniforms.u_slabN.value.copy(n);
    material.uniforms.u_slab.value.set(slab?.lo ?? -1e30, slab?.hi ?? 1e30);
    dirty = true;
  };

  /** The outlines as wanted, once there is a volume: the box's (with the
   * slab's planes) and the slice's. */
  const showOutlines = () => {
    outline.visible = !!dims && outlines.box;
    sliceOutline.visible = !!dims && outlines.slice;
    placeSlab();
  };

  const setDensity = () => {
    material.uniforms.u_density.value = (DENSITY * opacity) / size.length();
  };

  const frustum = () => {
    ortho.left = -radius * aspect;
    ortho.right = radius * aspect;
    ortho.top = radius;
    ortho.bottom = -radius;
    ortho.near = 0.01;
    ortho.far = radius * 20;
    persp.aspect = aspect;
    persp.near = radius * 0.002;
    persp.far = radius * 200;
  };

  /** Place ``camera`` looking at the target along ``direction`` (towards the
   * viewer) with ``halfHeight`` of the scene (at the target) filling half the
   * screen's height: an orthographic zoom, or a perspective distance. */
  const place = (direction: THREE.Vector3, up: THREE.Vector3, halfHeight: number) => {
    const target = controls.target;
    const distance = camera === persp ? halfHeight / HALF_TAN : radius * 6;
    camera.position.copy(direction).normalize().multiplyScalar(distance).add(target);
    camera.up.copy(up);
    camera.lookAt(target);
    frustum();
    if (camera === ortho) ortho.zoom = radius / halfHeight;
    camera.updateProjectionMatrix();
  };
  /** Half the height (world units) the view shows at its target. */
  const halfHeight = () =>
    camera === persp ? camera.position.distanceTo(controls.target) * HALF_TAN : radius / ortho.zoom;

  /** Back to the preset view, zoomed to fit the box. */
  const reset = () => {
    // Slab: looking along the slab's normal (from its −normal side, as along −x with none).
    const direction = view === "Slab" ? slabNormalWorld().negate() : DIRECTIONS[view].clone();
    controls.target.set(0, 0, 0);
    // The box's extent across the screen, for the zoom.
    const right = new THREE.Vector3().crossVectors(UPS[view], direction).normalize();
    const up = new THREE.Vector3().crossVectors(direction, right);
    let ex = 1e-9;
    let ey = 1e-9;
    let ez = 0;
    for (let i = 0; i < 8; i++) {
      const corner = new THREE.Vector3(i & 1 ? 0.5 : -0.5, i & 2 ? 0.5 : -0.5, i & 4 ? 0.5 : -0.5).multiply(size);
      ex = Math.max(ex, Math.abs(corner.dot(right)));
      ey = Math.max(ey, Math.abs(corner.dot(up)));
      ez = Math.max(ez, Math.abs(corner.dot(direction)));
    }
    let half = Math.max(ex / aspect, ey) * MARGIN;
    // Perspective: the box's near side, closer than the target, looks larger.
    if (camera === persp) half += ez * HALF_TAN;
    place(direction, UPS[view], half);
    // Back at the preset's fit: no camera of the user's to keep.
    if (moved) onCamera?.(null);
    moved = false;
    dirty = true;
  };

  /** Switch camera, keeping the view's direction, up and size on screen. */
  const usePerspective = (on: boolean) => {
    if ((camera === persp) === on) return;
    const direction = camera.position.clone().sub(controls.target);
    const up = camera.up.clone();
    const half = halfHeight();
    camera = on ? persp : ortho;
    controls.object = camera;
    material.uniforms.u_persp.value = on;
    place(direction, up, half);
    if (moved) onCamera?.(cameraState());
    controls.handleResize();
    dirty = true;
  };

  /** Size the box from the dimensions, spacing and depth scale. */
  const layout = () => {
    if (!dims) return;
    const [d, h, w] = dims;
    size.set(w * spacing[2], d * spacing[0] * depthScale, h * spacing[1]);
    box.scale.copy(size);
    outline.scale.copy(size);
    sliceOutline.scale.set(size.x, 1, size.z);
    radius = 0.5 * size.length();
    const steps = Math.min(MAX_STEPS, Math.max(MIN_STEPS, 2 * Math.max(d, h, w)));
    material.uniforms.u_size.value.copy(size);
    material.uniforms.u_step.value = size.length() / steps;
    setDensity();
    placeSlice();
    showOutlines();
    dirty = true;
  };

  /** The box changed: keep fitting it until the user moves the view. */
  const relayout = () => {
    layout();
    if (dims && !moved) reset();
  };

  const fit = () => {
    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    renderer.setSize(width, height);
    aspect = width / height;
    frustum();
    ortho.updateProjectionMatrix();
    persp.updateProjectionMatrix();
    controls.handleResize();
    if (!moved && dims) reset();
    dirty = true;
  };
  const observer = new ResizeObserver(fit);
  observer.observe(container);
  fit();

  let frame = requestAnimationFrame(function tick() {
    controls.update();
    if (dirty) {
      dirty = false;
      renderer.render(scene, camera);
    }
    frame = requestAnimationFrame(tick);
  });

  return {
    setVolume(volume) {
      texture?.dispose();
      texture = null;
      material.uniforms.u_vol.value = empty;
      if (!volume) {
        dims = null;
        box.visible = false;
        showOutlines();
        dirty = true;
        return;
      }
      const { depth, height, width } = volume;
      // Non-finite values would spread through the filtering: use the minimum.
      let data = volume.data;
      let min = Infinity;
      let bad = false;
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (Number.isFinite(v)) {
          if (v < min) min = v;
        } else bad = true;
      }
      if (bad) {
        data = data.map((v) => (Number.isFinite(v) ? v : min));
      }
      texture = new THREE.Data3DTexture(data, width, height, depth);
      texture.format = THREE.RedFormat;
      texture.type = THREE.FloatType;
      texture.minFilter = linear ? THREE.LinearFilter : THREE.NearestFilter;
      texture.magFilter = linear ? THREE.LinearFilter : THREE.NearestFilter;
      texture.wrapS = THREE.ClampToEdgeWrapping;
      texture.wrapT = THREE.ClampToEdgeWrapping;
      texture.wrapR = THREE.ClampToEdgeWrapping;
      texture.generateMipmaps = false;
      texture.unpackAlignment = 1;
      texture.needsUpdate = true;
      material.uniforms.u_vol.value = texture;
      const changed = !dims || dims[0] !== depth || dims[1] !== height || dims[2] !== width;
      dims = [depth, height, width];
      box.visible = true;
      layout();
      // A new box is fitted, unless the camera was just put back.
      if (changed && !keepCamera) reset();
      keepCamera = false;
      dirty = true;
    },
    setSpacing(next) {
      spacing = [positiveOr(next[0], 1), positiveOr(next[1], 1), positiveOr(next[2], 1)];
      relayout();
    },
    setDepthScale(factor) {
      depthScale = positiveOr(factor, 1);
      relayout();
    },
    setDisplay(display) {
      const u = material.uniforms;
      u.u_lo.value = display.lo;
      u.u_hi.value = display.hi;
      u.u_gamma.value = Math.max(display.gamma, 1e-3);
      if (display.colormap !== colormap) {
        colormap = display.colormap;
        lut.dispose();
        lut = lutTexture(colormap);
        u.u_lut.value = lut;
      }
      dirty = true;
    },
    setMode(mode) {
      material.uniforms.u_mode.value = mode === "mip" ? 0 : mode === "volume" ? 1 : 2;
      dirty = true;
    },
    setOpacity(next) {
      opacity = next;
      setDensity();
      dirty = true;
    },
    setThreshold(next) {
      material.uniforms.u_thr.value = next;
      dirty = true;
    },
    setSlab(next) {
      const turned = (next?.angle ?? 0) !== (slab?.angle ?? 0);
      slab = next && { angle: next.angle, lo: Math.min(next.lo, next.hi), hi: Math.max(next.lo, next.hi) };
      placeSlab();
      // The Slab view looks along the slab's normal: it turns with it.
      if (turned && view === "Slab" && !moved) reset();
    },
    setSlice(next) {
      slice = next;
      placeSlice();
    },
    setView(next) {
      view = next;
      reset();
    },
    setPerspective(on) {
      usePerspective(on);
    },
    setOutlines(next) {
      outlines = { ...next };
      showOutlines();
      dirty = true;
    },
    toPng() {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      const ratio = Math.min(MAX_EXPORT_RATIO, Math.max(1, EXPORT_LONG_SIDE / Math.max(width, height)));
      renderer.setPixelRatio(ratio);
      renderer.setSize(width, height);
      renderer.render(scene, camera);
      const url = canvas.toDataURL("image/png");
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      fit();
      return url;
    },
    getCamera() {
      return moved ? cameraState() : null;
    },
    setCamera(state) {
      usePerspective(state.perspective);
      controls.target.fromArray(state.target);
      camera.position.fromArray(state.position);
      camera.up.fromArray(state.up);
      camera.lookAt(controls.target);
      ortho.zoom = state.zoom;
      frustum();
      camera.updateProjectionMatrix();
      moved = true;
      keepCamera = true;
      dirty = true;
      onCamera?.(cameraState());
    },
    reset,
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      texture?.dispose();
      empty.dispose();
      lut.dispose();
      box.geometry.dispose();
      material.dispose();
      outlineGeometry.dispose();
      outlineMaterial.dispose();
      sliceGeometry.dispose();
      sliceMaterial.dispose();
      slabGeometries.forEach((g) => g.dispose());
      slabMaterial.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
