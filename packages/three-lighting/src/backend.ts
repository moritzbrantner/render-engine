// Browser backend selection (docs/webgl2-fallback.md): WebGPU first (render-engine compiled to
// wasm), then WebGL 2 (this package, three.js), else an error that says why each one failed.
//
// render-engine's wgpu renderer does not run on wgpu's WebGL 2 backend (storage buffers, compute,
// cube-array and multisampled depth textures; the probe in the doc), so the WebGL 2 side is this
// package's port of the same shaders, gated against the same Bevy oracle (D8). This module only
// decides; it imports nothing, so a page can choose before it loads either renderer.

/** Browser backends in the order `selectBackend` tries them. */
export type Backend = 'webgpu' | 'webgl2';

/** A backend that did not start, and why. */
export interface Attempt {
  backend: Backend;
  reason: string;
}

/** A probe's answer: `{ ok: true }` or `{ ok: false, reason }`. */
export type Probe = { ok: true } | { ok: false; reason: string };

/** Whether a capability runs on a backend: `{ supported: true }` or `{ supported: false, reason }`. */
export type Support = { supported: true } | { supported: false; reason: string };

/** Backends in the order they are tried. */
export const BACKENDS: readonly Backend[] = Object.freeze(['webgpu', 'webgl2']);

/**
 * WebGL 2 extensions the port needs on every scene: its HDR targets are half-float render
 * targets, which core WebGL 2 cannot render to. (`OES_texture_float_linear` is needed only under
 * a sky; the sky reports its own error.)
 */
export const WEBGL2_EXTENSIONS: readonly string[] = Object.freeze(['EXT_color_buffer_float']);

const LABEL: Record<string, string> = { webgpu: 'WebGPU', webgl2: 'WebGL 2' };

/** Neither backend could start. `attempts` lists `{ backend, reason }` in the order tried. */
export class NoGraphicsBackendError extends Error {
  declare readonly attempts: Attempt[];

  constructor(attempts: Attempt[]) {
    const lines = attempts.map((a) => `${LABEL[a.backend] ?? a.backend}: ${a.reason}`);
    super(
      `No supported graphics backend. ${lines.join('; ')}. ` +
        'Use a current browser with hardware acceleration enabled (WebGPU, or WebGL 2 with float render targets).',
    );
    this.name = 'NoGraphicsBackendError';
    this.attempts = attempts;
  }
}

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/**
 * Whether WebGPU can give an adapter. `{ ok: true }` or `{ ok: false, reason }`. The adapter is
 * not kept: wgpu requests its own.
 */
export async function probeWebGpu(nav: Navigator | { gpu?: unknown } = globalThis.navigator): Promise<Probe> {
  if (!nav?.gpu) {
    return { ok: false, reason: 'navigator.gpu is missing (no WebGPU in this browser, or not a secure context)' };
  }
  try {
    const adapter = await (nav.gpu as GPU).requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { ok: false, reason: 'no WebGPU adapter (WebGPU disabled or the GPU is blocklisted)' };
    return { ok: true };
  } catch (e) {
    return { ok: false, reason: `requestAdapter failed: ${message(e)}` };
  }
}

/**
 * Whether a WebGL 2 context with `extensions` can be created on a fresh canvas from
 * `createCanvas`. `{ ok: true }` or `{ ok: false, reason }`. The probe context is released.
 */
export function probeWebGl2(
  createCanvas: () => HTMLCanvasElement | OffscreenCanvas = () => globalThis.document.createElement('canvas'),
  extensions: readonly string[] = WEBGL2_EXTENSIONS,
): Probe {
  let gl: WebGL2RenderingContext | null;
  try {
    gl = createCanvas().getContext('webgl2') as WebGL2RenderingContext | null;
  } catch (e) {
    return { ok: false, reason: `getContext('webgl2') failed: ${message(e)}` };
  }
  if (!gl) return { ok: false, reason: 'no WebGL 2 context (WebGL disabled, or the GPU is blocklisted)' };
  const missing = extensions.filter((name) => !gl!.getExtension(name));
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  if (missing.length) return { ok: false, reason: `missing ${missing.join(', ')}` };
  return { ok: true };
}

/**
 * Starts the first backend that both probes and initialises: `init.webgpu()` and
 * `init.webgl2()` are the caller's async initialisers (an initialiser that throws falls through
 * to the next backend, like a failed probe). Returns `{ backend, value, attempts }`, where `value`
 * is the initialiser's result and `attempts` the backends that failed before it. Throws
 * `NoGraphicsBackendError` when none starts.
 *
 * Options: `backends` restricts and orders the candidates (default `BACKENDS`; a page's
 * `?backend=webgl2` maps here), `navigator` and `createCanvas` replace the browser's (tests).
 */
export async function selectBackend<G, W>(
  init: { webgpu?: () => Promise<G>; webgl2?: () => Promise<W> },
  {
    backends = BACKENDS,
    navigator = globalThis.navigator,
    createCanvas,
    extensions,
  }: {
    backends?: readonly Backend[];
    navigator?: Navigator | { gpu?: unknown };
    createCanvas?: () => HTMLCanvasElement | OffscreenCanvas;
    extensions?: readonly string[];
  } = {},
): Promise<
  | { backend: 'webgpu'; value: G; attempts: Attempt[] }
  | { backend: 'webgl2'; value: W; attempts: Attempt[] }
> {
  const probes: Record<Backend, () => Probe | Promise<Probe>> = {
    webgpu: () => probeWebGpu(navigator),
    webgl2: () => probeWebGl2(createCanvas, extensions),
  };
  const attempts: Attempt[] = [];
  for (const backend of backends) {
    if (!probes[backend]) throw new TypeError(`unknown backend ${backend}; expected one of ${BACKENDS.join(', ')}`);
    if (!init[backend]) {
      attempts.push({ backend, reason: 'not offered by this page' });
      continue;
    }
    const probe = await probes[backend]();
    if (!probe.ok) {
      attempts.push({ backend, reason: probe.reason });
      continue;
    }
    try {
      return { backend, value: await init[backend]!(), attempts } as { backend: 'webgpu'; value: G; attempts: Attempt[] } | { backend: 'webgl2'; value: W; attempts: Attempt[] };
    } catch (e) {
      attempts.push({ backend, reason: `initialisation failed: ${message(e)}` });
    }
  }
  throw new NoGraphicsBackendError(attempts);
}

/**
 * Whether HDR bloom (render-engine#233, `Viewport::set_bloom`) runs on `backend`: on WebGPU it is
 * render-engine's own pass; this WebGL 2 port does not have it, so a page there renders the same
 * frame without the glow. `{ supported: true }` or `{ supported: false, reason }`.
 */
export function bloomSupport(backend: Backend): Support {
  return backend === 'webgpu'
    ? { supported: true }
    : { supported: false, reason: `HDR bloom is not ported to ${LABEL[backend] ?? backend}; the frame renders without it` };
}

/**
 * Whether temporal anti-aliasing (render-engine#356, `Viewport::set_temporal_anti_aliasing`) runs on
 * `backend`: on WebGPU it is render-engine's own jitter, motion vectors and resolve; on WebGL 2
 * this port's (render-engine#360, `Lighting.temporalAntiAliasing`), whose motion vectors and
 * history are float render targets: given the page's WebGL 2 context `gl`, it is unsupported
 * where the context lacks `EXT_color_buffer_float` (the frame then renders without it, with the
 * main pass's 4× MSAA). `{ supported: true }` or `{ supported: false, reason }`.
 */
export function temporalAntiAliasingSupport(backend: Backend, gl: Pick<WebGL2RenderingContext, 'getExtension'> | null = null): Support {
  if (backend === 'webgl2' && gl && !gl.getExtension('EXT_color_buffer_float')) {
    return { supported: false, reason: 'temporal anti-aliasing on WebGL 2 needs EXT_color_buffer_float (float render targets), which this context does not have; the frame renders without it' };
  }
  return { supported: true };
}

/**
 * Whether screen-space ambient occlusion (render-engine#232, `Viewport::set_ambient_occlusion`)
 * runs on `backend`: on WebGPU it is render-engine's own prepass and compute passes (where the
 * adapter allows 5 storage textures per stage, `Renderer::supports_ambient_occlusion`); WebGL 2
 * has neither compute nor storage textures, so a page there renders the same frame without it.
 * `{ supported: true }` or `{ supported: false, reason }`.
 */
export function ambientOcclusionSupport(backend: Backend): Support {
  return backend === 'webgpu'
    ? { supported: true }
    : { supported: false, reason: `ambient occlusion needs compute shaders, which ${LABEL[backend] ?? backend} does not have; the frame renders without it` };
}

/**
 * Whether the view from inside a water volume (render-engine#230, `Viewport::set_water_volume`:
 * the underwater part, the surface seen from below and blended draws and particles attenuated
 * by the water) runs on `backend`: on WebGPU it is render-engine's own main-pass part and
 * shaders; this WebGL 2 port does not have it, so a page there draws the water surface from
 * above only (its underside culled) and blended draws and particles over it unattenuated, as
 * before #230. `{ supported: true }` or `{ supported: false, reason }`.
 */
export function underwaterSupport(backend: Backend): Support {
  return backend === 'webgpu'
    ? { supported: true }
    : { supported: false, reason: `the view from inside water volumes is not ported to ${LABEL[backend] ?? backend}; the frame renders the water from above only` };
}

/**
 * Whether local reflections on water (render-engine#228, `Viewport::set_water_reflections`: the
 * opaque scene mirrored in each water plane, read by the water in place of the environment) run
 * on `backend`: on WebGPU they are render-engine's own passes; this WebGL 2 port keeps the
 * environment-only reflection, as render-engine's low tier does, and with it their coarser
 * levels of detail (render-engine#294, `WaterReflections::lod_bias` over
 * `World::set_coarser_level`'s links). `{ supported: true }` or `{ supported: false, reason }`.
 */
export function waterReflectionSupport(backend: Backend): Support {
  return backend === 'webgpu'
    ? { supported: true }
    : { supported: false, reason: `local water reflections are not ported to ${LABEL[backend] ?? backend}; the water reflects the environment only` };
}

/**
 * Whether the procedural grass field (render-engine#298, `World::add_grass_tile`,
 * `Viewport::set_grass`) draws on `backend`, and where its blades are placed: on WebGPU
 * render-engine's compute pass places them every frame (`placement: 'gpu'`); WebGL 2 has no
 * compute, so this port's `GrassField` (#304) places them on the CPU per 8 m square, in module
 * workers (#333; on the main thread where there are none), kept until the camera comes close
 * enough to need more (`placement: 'cpu'`), and shapes, bends and lights them per vertex as
 * render-engine does. `{ supported: true, placement }`.
 */
export function grassSupport(backend: Backend): { supported: true; placement: 'gpu' | 'cpu' } {
  return { supported: true, placement: backend === 'webgpu' ? 'gpu' : 'cpu' };
}

/**
 * Whether the grass scatter (render-engine#368, `World::set_grass_scatter`: flowers, ferns and
 * stones placed through the grass field on its lattice) draws on `backend`, and where its plants
 * are placed: on WebGPU render-engine's compute pass places them with the blades and the lit
 * pipelines draw their kit meshes (`placement: 'gpu'`); on WebGL 2 this port's `GrassField`
 * places the same plants per 8 m square in its workers beside the blades (#369) and draws them as
 * instanced meshes of the kit pieces through their `LitMaterial`s (`placement: 'cpu'`).
 * `{ supported: true, placement }`.
 */
export function grassScatterSupport(backend: Backend): { supported: true; placement: 'gpu' | 'cpu' } {
  return { supported: true, placement: backend === 'webgpu' ? 'gpu' : 'cpu' };
}
