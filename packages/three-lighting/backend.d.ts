/** Browser backends in the order `selectBackend` tries them. */
export type Backend = 'webgpu' | 'webgl2';

export const BACKENDS: readonly Backend[];
/** WebGL 2 extensions the port needs on every scene (half-float HDR render targets). */
export const WEBGL2_EXTENSIONS: readonly string[];

export interface Attempt {
  backend: Backend;
  reason: string;
}

export type Probe = { ok: true } | { ok: false; reason: string };

/** Neither backend could start; the message names each backend's reason. */
export class NoGraphicsBackendError extends Error {
  readonly attempts: Attempt[];
}

export function probeWebGpu(navigator?: Navigator | { gpu?: unknown }): Promise<Probe>;
export function probeWebGl2(createCanvas?: () => HTMLCanvasElement | OffscreenCanvas, extensions?: readonly string[]): Probe;

/**
 * Starts the first backend that probes and initialises (WebGPU, then WebGL 2 by default). An
 * initialiser that throws falls through to the next backend. Throws `NoGraphicsBackendError`
 * when none starts.
 */
export function selectBackend<G, W>(
  init: { webgpu?: () => Promise<G>; webgl2?: () => Promise<W> },
  options?: {
    backends?: readonly Backend[];
    navigator?: Navigator | { gpu?: unknown };
    createCanvas?: () => HTMLCanvasElement | OffscreenCanvas;
    extensions?: readonly string[];
  },
): Promise<
  | { backend: 'webgpu'; value: G; attempts: Attempt[] }
  | { backend: 'webgl2'; value: W; attempts: Attempt[] }
>;

/** Whether HDR bloom (render-engine's `Viewport::set_bloom`) runs on `backend`: WebGPU only. */
export function bloomSupport(backend: Backend): { supported: true } | { supported: false; reason: string };

/** Whether temporal anti-aliasing (render-engine's `Viewport::set_temporal_anti_aliasing`) runs on `backend`: WebGPU only. */
export function temporalAntiAliasingSupport(backend: Backend): { supported: true } | { supported: false; reason: string };

/** Whether screen-space ambient occlusion (render-engine's `Viewport::set_ambient_occlusion`) runs on `backend`: WebGPU only. */
export function ambientOcclusionSupport(backend: Backend): { supported: true } | { supported: false; reason: string };

/** Whether the view from inside a water volume (render-engine's `Viewport::set_water_volume`) runs on `backend`: WebGPU only. */
export function underwaterSupport(backend: Backend): { supported: true } | { supported: false; reason: string };

/** Whether local reflections on water (render-engine's `Viewport::set_water_reflections`) run on `backend`: WebGPU only. */
export function waterReflectionSupport(backend: Backend): { supported: true } | { supported: false; reason: string };

/**
 * Whether the procedural grass field (render-engine's `Viewport::set_grass`) draws on `backend`:
 * on both, placed by render-engine's compute pass on WebGPU and by `GrassField` on the CPU (in
 * module workers, #333, else on the main thread) on WebGL 2.
 */
export function grassSupport(backend: Backend): { supported: true; placement: 'gpu' | 'cpu' };

/** Whether the grass scatter (render-engine's `World::set_grass_scatter`, #368) draws on `backend`: WebGPU only (WebGL 2 is render-engine#369). */
export function grassScatterSupport(backend: Backend): { supported: true } | { supported: false; reason: string };
