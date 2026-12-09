/** Browser backends in the order `selectBackend` tries them. */
export type Backend = 'webgpu' | 'webgl2';
/** A backend that did not start, and why. */
export interface Attempt {
    backend: Backend;
    reason: string;
}
/** A probe's answer: `{ ok: true }` or `{ ok: false, reason }`. */
export type Probe = {
    ok: true;
} | {
    ok: false;
    reason: string;
};
/** Whether a capability runs on a backend: `{ supported: true }` or `{ supported: false, reason }`. */
export type Support = {
    supported: true;
} | {
    supported: false;
    reason: string;
};
/** Backends in the order they are tried. */
export declare const BACKENDS: readonly Backend[];
/**
 * WebGL 2 extensions the port needs on every scene: its HDR targets are half-float render
 * targets, which core WebGL 2 cannot render to. (`OES_texture_float_linear` is needed only under
 * a sky; the sky reports its own error.)
 */
export declare const WEBGL2_EXTENSIONS: readonly string[];
/** Neither backend could start. `attempts` lists `{ backend, reason }` in the order tried. */
export declare class NoGraphicsBackendError extends Error {
    readonly attempts: Attempt[];
    constructor(attempts: Attempt[]);
}
/**
 * Whether WebGPU can give an adapter. `{ ok: true }` or `{ ok: false, reason }`. The adapter is
 * not kept: wgpu requests its own.
 */
export declare function probeWebGpu(nav?: Navigator | {
    gpu?: unknown;
}): Promise<Probe>;
/**
 * Whether a WebGL 2 context with `extensions` can be created on a fresh canvas from
 * `createCanvas`. `{ ok: true }` or `{ ok: false, reason }`. The probe context is released.
 */
export declare function probeWebGl2(createCanvas?: () => HTMLCanvasElement | OffscreenCanvas, extensions?: readonly string[]): Probe;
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
export declare function selectBackend<G, W>(init: {
    webgpu?: () => Promise<G>;
    webgl2?: () => Promise<W>;
}, { backends, navigator, createCanvas, extensions, }?: {
    backends?: readonly Backend[];
    navigator?: Navigator | {
        gpu?: unknown;
    };
    createCanvas?: () => HTMLCanvasElement | OffscreenCanvas;
    extensions?: readonly string[];
}): Promise<{
    backend: 'webgpu';
    value: G;
    attempts: Attempt[];
} | {
    backend: 'webgl2';
    value: W;
    attempts: Attempt[];
}>;
/**
 * Whether HDR bloom (render-engine#233, `Viewport::set_bloom`) runs on `backend`: on WebGPU it is
 * render-engine's own pass; this WebGL 2 port does not have it, so a page there renders the same
 * frame without the glow. `{ supported: true }` or `{ supported: false, reason }`.
 */
export declare function bloomSupport(backend: Backend): Support;
/**
 * Whether temporal anti-aliasing (render-engine#356, `Viewport::set_temporal_anti_aliasing`) runs on
 * `backend`: on WebGPU it is render-engine's own jitter, motion vectors and resolve; on WebGL 2
 * this port's (render-engine#360, `Lighting.temporalAntiAliasing`), whose motion vectors and
 * history are float render targets: given the page's WebGL 2 context `gl`, it is unsupported
 * where the context lacks `EXT_color_buffer_float` (the frame then renders without it, with the
 * main pass's 4× MSAA). `{ supported: true }` or `{ supported: false, reason }`.
 */
export declare function temporalAntiAliasingSupport(backend: Backend, gl?: Pick<WebGL2RenderingContext, 'getExtension'> | null): Support;
/**
 * Whether screen-space ambient occlusion (render-engine#232, `Viewport::set_ambient_occlusion`)
 * runs on `backend`: on WebGPU it is render-engine's own prepass and compute passes (where the
 * adapter allows 5 storage textures per stage, `Renderer::supports_ambient_occlusion`); WebGL 2
 * has neither compute nor storage textures, so a page there renders the same frame without it.
 * `{ supported: true }` or `{ supported: false, reason }`.
 */
export declare function ambientOcclusionSupport(backend: Backend): Support;
/**
 * Whether the view from inside a water volume (render-engine#230, `Viewport::set_water_volume`:
 * the underwater part, the surface seen from below and blended draws and particles attenuated
 * by the water) runs on `backend`: on WebGPU it is render-engine's own main-pass part and
 * shaders; this WebGL 2 port does not have it, so a page there draws the water surface from
 * above only (its underside culled) and blended draws and particles over it unattenuated, as
 * before #230. `{ supported: true }` or `{ supported: false, reason }`.
 */
export declare function underwaterSupport(backend: Backend): Support;
/**
 * Whether local reflections on water (render-engine#228, `Viewport::set_water_reflections`: the
 * opaque scene mirrored in each water plane, read by the water in place of the environment) run
 * on `backend`: on WebGPU they are render-engine's own passes; this WebGL 2 port keeps the
 * environment-only reflection, as render-engine's low tier does, and with it their coarser
 * levels of detail (render-engine#294, `WaterReflections::lod_bias` over
 * `World::set_coarser_level`'s links). `{ supported: true }` or `{ supported: false, reason }`.
 */
export declare function waterReflectionSupport(backend: Backend): Support;
/**
 * Whether the procedural grass field (render-engine#298, `World::add_grass_tile`,
 * `Viewport::set_grass`) draws on `backend`, and where its blades are placed: on WebGPU
 * render-engine's compute pass places them every frame (`placement: 'gpu'`); WebGL 2 has no
 * compute, so this port's `GrassField` (#304) places them on the CPU per 8 m square, in module
 * workers (#333; on the main thread where there are none), kept until the camera comes close
 * enough to need more (`placement: 'cpu'`), and shapes, bends and lights them per vertex as
 * render-engine does. `{ supported: true, placement }`.
 */
export declare function grassSupport(backend: Backend): {
    supported: true;
    placement: 'gpu' | 'cpu';
};
/**
 * Whether the grass scatter (render-engine#368, `World::set_grass_scatter`: flowers, ferns and
 * stones placed through the grass field on its lattice) draws on `backend`, and where its plants
 * are placed: on WebGPU render-engine's compute pass places them with the blades and the lit
 * pipelines draw their kit meshes (`placement: 'gpu'`); on WebGL 2 this port's `GrassField`
 * places the same plants per 8 m square in its workers beside the blades (#369) and draws them as
 * instanced meshes of the kit pieces through their `LitMaterial`s (`placement: 'cpu'`).
 * `{ supported: true, placement }`.
 */
export declare function grassScatterSupport(backend: Backend): {
    supported: true;
    placement: 'gpu' | 'cpu';
};
