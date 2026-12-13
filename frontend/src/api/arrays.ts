import { ApiError, type MaskEdits, type MaskSettings } from "./client";

export interface ArrayResult {
  data: Float32Array;
  shape: number[];
  meta: Record<string, unknown>;
}

/** Fetch a float32 array from an endpoint that returns raw bytes. */
export async function fetchArray(url: string, signal?: AbortSignal, init?: RequestInit): Promise<ArrayResult> {
  const res = await fetch(url, { ...init, signal });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  const shape = (res.headers.get("X-Array-Shape") ?? "").split(",").map(Number);
  const meta = JSON.parse(res.headers.get("X-Array-Meta") ?? "{}");
  return { data: new Float32Array(await res.arrayBuffer()), shape, meta };
}

/** A 2D frame as displayed: ``bin`` is the number of pixels of the full
 * image per pixel of the frame (a binned preview; or a map drawn over a finer
 * navigator, see ``views/si/scan.ts``). */
export interface Frame {
  data: Float32Array;
  width: number;
  height: number;
  bin: number;
  /** Brightness of each pixel (see ``LayerData.shade``): a DPC image's magnitude. */
  shade?: Float32Array;
  shadeHi?: number;
  /** Colours (r, g, b interleaved, 0–1), e.g. an IPF map's. */
  rgb?: Float32Array;
  /** log10 of an image's values (``shownFrame``): its contrast reaches the maximum. */
  log?: boolean;
}

export async function fetchFrame(
  datasetId: string,
  params: { index?: number; projection?: string; bin?: number } = {},
  signal?: AbortSignal,
): Promise<Frame> {
  const q = new URLSearchParams();
  if (params.index !== undefined) q.set("index", String(params.index));
  if (params.projection) q.set("projection", params.projection);
  if (params.bin && params.bin > 1) q.set("bin", String(params.bin));
  const { data, shape } = await fetchArray(`/api/datasets/${datasetId}/frame?${q}`, signal);
  return { data, height: shape[0], width: shape[1], bin: params.bin ?? 1 };
}

/** A stack's frames as shown, cut to ``region`` (px; default whole) and binned
 * so no side is over ``maxSize``: for a 3D view. */
export async function fetchVolume(
  datasetId: string, maxSize = 256, signal?: AbortSignal,
  region?: { x0: number; y0: number; x1: number; y1: number },
) {
  const q = new URLSearchParams({ max_size: String(maxSize) });
  if (region) for (const [k, v] of Object.entries(region)) q.set(k, String(v));
  const { data, shape, meta } = await fetchArray(`/api/datasets/${datasetId}/volume?${q}`, signal);
  const [depth, height, width] = shape;
  // ``zbin`` frames averaged per slice of the volume (a stack of many planes).
  return { data, depth, height, width, bin: Number(meta.bin ?? 1), zbin: Number(meta.zbin ?? 1) };
}

/** A depth stack's 2D cross-section: [frame, position], ``step`` apart (axis units). */
export interface DepthSection {
  data: Float32Array;
  depth: number;
  width: number;
  step: number;
}

/** The cross-section asked for by ``body`` (JSON: region, ``across``, ``slab``;
 * see the backend's ``DepthSectionBody``). */
export async function fetchDepthSection(datasetId: string, body: string, signal?: AbortSignal): Promise<DepthSection> {
  const { data, shape, meta } = await fetchArray(`/api/datasets/${datasetId}/depth-section`, signal, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
  });
  const [depth, width] = shape;
  return { data, depth, width, step: Number(meta.step) };
}

/** A DPC image (or a frame of a DPC stack, or its projection): the direction
 * of the deflection, with its magnitude as the brightness (up to the 99.5th
 * percentile at full). */
export async function fetchDpcFrame(
  datasetId: string,
  params: { index?: number; projection?: string; bin?: number } = {},
  signal?: AbortSignal,
): Promise<Frame> {
  const q = new URLSearchParams();
  if (params.index !== undefined) q.set("index", String(params.index));
  if (params.projection) q.set("projection", params.projection);
  if (params.bin && params.bin > 1) q.set("bin", String(params.bin));
  const { data, shape } = await fetchArray(`/api/datasets/${datasetId}/dpc/frame?${q}`, signal);
  const [, height, width] = shape;
  return colourFrame(data, height, width, params.bin ?? 1);
}

/** An IPF image of an orientation map: its value (the correlation) and its
 * colours (orix's IPF key). */
export async function fetchIpfFrame(datasetId: string, signal?: AbortSignal): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${datasetId}/orientation/ipf`, signal);
  const [, height, width] = shape;
  const n = height * width;
  const rgb = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    rgb[3 * i] = data[n + i];
    rgb[3 * i + 1] = data[2 * n + i];
    rgb[3 * i + 2] = data[3 * n + i];
  }
  return { data: data.slice(0, n), height, width, bin: 1, rgb };
}

/** A direction (degrees) and magnitude, one after the other in ``data``, as
 * a frame drawn in colour: the magnitude as brightness (full at its 99.5th
 * percentile). */
export function colourFrame(data: Float32Array, height: number, width: number, bin = 1): Frame {
  const n = height * width;
  const shade = data.subarray(n, 2 * n);
  const sorted = Float32Array.from(shade).sort();
  const shadeHi = sorted[Math.min(n - 1, Math.floor(n * 0.995))] || 1;
  return { data: data.subarray(0, n), height, width, bin, shade, shadeHi };
}

/** The spectrum of component ``index`` (0-based) of a PCA, with its energy axis. */
export async function fetchPcaFactor(
  pcaId: string, index: number, signal?: AbortSignal,
): Promise<{ data: Float32Array; offset: number; scale: number; units: string }> {
  const { data, meta } = await fetchArray(`/api/datasets/${pcaId}/pca/factor?index=${index}`, signal);
  return { data, offset: Number(meta.offset), scale: Number(meta.scale), units: String(meta.units ?? "") };
}

/** Complex data as drawn: its phase (degrees) as the colour, its magnitude as
 * the brightness (up to the 99.5th percentile at full). */
export async function fetchComplexFrame(
  datasetId: string,
  params: { index?: number; projection?: string; bin?: number } = {},
  signal?: AbortSignal,
): Promise<Frame> {
  const q = new URLSearchParams({ parts: "true" });
  if (params.index !== undefined) q.set("index", String(params.index));
  if (params.projection) q.set("projection", params.projection);
  if (params.bin && params.bin > 1) q.set("bin", String(params.bin));
  const { data, shape } = await fetchArray(`/api/datasets/${datasetId}/frame?${q}`, signal);
  const [, height, width] = shape;
  return colourFrame(data, height, width, params.bin ?? 1);
}

/** A stack's frame (or projection) as shown: a DPC stack's in colour, complex data's by phase and magnitude. */
export const fetchStackFrame = (
  d: { id: string; dpc?: { output: string } | null; complex?: boolean },
  params: { index?: number; projection?: string; bin?: number },
) => (d.dpc?.output === "colour" ? fetchDpcFrame(d.id, params) : d.complex ? fetchComplexFrame(d.id, params) : fetchFrame(d.id, params));

/** The ADF image of the frame (or range) an in-situ series holds, at the ADF's
 * own resolution (finer than the scan for a sub-scan). */
export async function fetchInsituAdf(datasetId: string, signal?: AbortSignal): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${datasetId}/insitu/adf`, signal);
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

export async function fetchSpectrum(datasetId: string, signal?: AbortSignal): Promise<Float32Array> {
  return (await fetchArray(`/api/datasets/${datasetId}/spectrum`, signal)).data;
}

/** A summed spectrum and the number of pixels it covers. */
export interface PixelsSpectrum {
  data: Float32Array;
  pixels: number;
}

const asPixels = ({ data, meta }: ArrayResult): PixelsSpectrum => ({ data, pixels: Number(meta.pixels ?? 1) });

/** Summed spectrum of the size × size block around pixel (x, y). */
export async function fetchPixelSpectrum(si: string, x: number, y: number, size: number) {
  return asPixels(await fetchArray(`/api/datasets/${si}/pixel-spectrum?x=${x}&y=${y}&size=${size}`));
}

/** Summed spectrum over a region (rect/ellipse bounds or polygon points). */
export async function fetchRegionSpectrum(si: string, region: object) {
  return asPixels(
    await fetchArray(`/api/datasets/${si}/region-spectrum`, undefined, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(region),
    }),
  );
}

/** Map of the counts between energies lo and hi, as a frame. */
export async function fetchEnergyMap(si: string, lo: number, hi: number): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${si}/energy-map?lo=${lo}&hi=${hi}`);
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

/** Square frames of a (k, rows, cols) array, e.g. a registration's panels. */
export function splitFrames({ data, shape }: ArrayResult): Frame[] {
  const [k, height, width] = shape;
  return Array.from({ length: k }, (_, i) => ({
    data: data.subarray(i * height * width, (i + 1) * height * width),
    width,
    height,
    bin: 1,
  }));
}

/** Frame i of a stack being registered, as loaded. */
export async function fetchRegistrationFrame(stack: string, i: number): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${stack}/registration/frame?i=${i}`);
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

/** Frame i shifted into register, cropped to the area every frame covers. */
export async function fetchAlignedFrame(stack: string, i: number): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${stack}/registration/aligned?i=${i}`);
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

/** The average of the aligned frames, cropped like them. */
export async function fetchAlignedAverage(stack: string): Promise<Frame> {
  const { data, shape } = await fetchArray(`/api/datasets/${stack}/registration/average`);
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

/** Correlation of frames i, j with a Fourier mask (zero shift at the centre);
 * cross (cc), mutual (mc) or phase (pc). */
export async function fetchCorrelation(
  stack: string, i: number, j: number, mask: MaskSettings, corr = "cc",
): Promise<Frame> {
  const { type, n, n2, theta } = mask;
  const { data, shape } = await fetchArray(
    `/api/datasets/${stack}/registration/correlation?i=${i}&j=${j}&type=${type}&n=${n}&n2=${n2}&theta=${theta}&corr=${corr}`,
  );
  return { data, height: shape[0], width: shape[1], bin: 1 };
}

/** Which pair shifts the outlier settings keep (1) or mask (0). */
export async function fetchOutlierMask(stack: string, outliers: object, badFrames: number[], edits: MaskEdits) {
  const r = await fetchArray(`/api/datasets/${stack}/registration/outlier-mask`, undefined, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ outliers, bad_frames: badFrames, edits }),
  });
  const [n] = r.shape;
  return { kept: r.data, n, masked: Number(r.meta.masked), pairs: Number(r.meta.pairs) };
}

/** The corrected shift matrices: Δx, Δy and which entries are known (1). */
export async function fetchCorrectedMatrices(stack: string) {
  const [dx, dy, known] = splitFrames(await fetchArray(`/api/datasets/${stack}/registration/corrected`));
  return { dx, dy, known: known.data };
}

/** The shift matrices of a registration: Δx and Δy (px) of frame j relative to i. */
export async function fetchShiftMatrices(stack: string) {
  const r = await fetchArray(`/api/datasets/${stack}/registration/matrices`);
  const [dx, dy] = splitFrames(r);
  return { dx, dy, first: Number(r.meta.first) };
}

/** Cross-correlations of frames i, j for several cutoffs n (an elliptical
 * mask keeps its shape). */
export async function fetchCompareN(stack: string, i: number, j: number, mask: MaskSettings, ns: number[]) {
  const q = ns.map((n) => `n=${n}`).join("&");
  const { type, n, n2, theta } = mask;
  return splitFrames(
    await fetchArray(
      `/api/datasets/${stack}/registration/compare-n?i=${i}&j=${j}&type=${type}&n1=${n}&n2=${n2}&theta=${theta}&${q}`,
    ),
  );
}
