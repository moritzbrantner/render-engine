import { DataTexture, Matrix4, WebGLRenderTarget } from 'three';
import type { Camera, IUniform, Material, Object3D, PerspectiveCamera, Texture, WebGLRenderer } from 'three';
/**
 * Temporal anti-aliasing's settings (render-engine `TemporalAntiAliasing`, #356):
 * `Lighting.temporalAntiAliasing`.
 */
export interface TemporalAntiAliasing {
    /**
     * Robust contrast-adaptive sharpening of the resolved frame (Bevy's
     * `ContrastAdaptiveSharpening` strength, AMD's RCAS), 0 for none; at most 1.
     */
    sharpening: number;
    /**
     * Added to the level of detail material textures are sampled at (Bevy's `MipBias`, −1 under
     * TAA): the jitter's average sharpens what a lower level would blur.
     */
    mipBias: number;
    /**
     * Reject the history where the reprojected surface was hidden the frame before (no Bevy
     * counterpart): stops ghosts in what moving foliage and objects uncover.
     */
    disocclusion: boolean;
    /**
     * Lean on the current frame where blended draws, water and particles changed the opaque scene
     * (AMD FSR 2's reactive mask; no Bevy counterpart): they write no motion vectors.
     */
    reactive: boolean;
}
/** Bevy's: its resolve and mip bias alone (render-engine `TemporalAntiAliasing::BEVY`, the oracle's). */
export declare const TAA_BEVY: Readonly<TemporalAntiAliasing>;
/** Bevy's plus the disocclusion test and the reactive mask (render-engine `TemporalAntiAliasing::DEFAULT`). */
export declare const TAA_DEFAULT: Readonly<TemporalAntiAliasing>;
/**
 * `Lighting.temporalAntiAliasing`'s value resolved: `true` is `TAA_DEFAULT`, an object fills its
 * missing fields from `TAA_DEFAULT` (sharpening clamped to [0, 1]), null or false is off.
 */
export declare function resolveTemporalAntiAliasing(value: Partial<TemporalAntiAliasing> | boolean | null | undefined): Readonly<TemporalAntiAliasing> | null;
/**
 * Bevy's jitter (render-engine `renderer::taa::HALTON`): the Halton (2, 3) sequence minus a half,
 * in pixels, by frame, as f32.
 */
export declare const TAA_JITTER: readonly (readonly [number, number])[];
/**
 * The sub-pixel offset of frame `frame` (pixels; Bevy's `TemporalJitter::offset`). Frames count
 * from 1 when TAA is turned on (Bevy's `FrameCount` by the first frame it renders), as
 * render-engine's do.
 */
export declare function taaJitter(frame: number): readonly [number, number];
/**
 * A column-major `clip_from_view` (three's `Matrix4.elements`) moved by `offset` pixels of a
 * `width × height` view (Bevy's `TemporalJitter::jitter_projection`, render-engine's
 * `jitter_projection`): a new array, the input unchanged.
 */
export declare function jitterProjection(elements: ArrayLike<number>, offset: readonly [number, number], width: number, height: number): number[];
/**
 * The dither patterns' offset on frame `frame` (pixels; render-engine's `dither_offset`): fades
 * and stochastic cut-outs move by the plastic sequence's steps over a 64-pixel tile, so the
 * history averages them.
 */
export declare function taaDitherOffset(frame: number): number;
/**
 * A GLSL port of render-engine's `taa.wgsl` (Bevy 0.20's `taa.wesl` with its `TONEMAP` define, line
 * for line, plus the disocclusion test and the reactive mask). Over three's depth (0 near, 1 far
 * and where nothing was drawn) the depths it compares are render-engine's reverse-Z ones as their
 * ratios matter (`reverseDepth`: 1 / view distance, 0 for the sky). The frames are stored top row
 * first, as render-engine's are (the main pass renders upside down), so `uv` runs down the screen
 * like wgpu's.
 */
export declare const taaResolveFragment: string;
/**
 * render-engine's `sharpen_fs` (`taa.wgsl`): Bevy 0.20's `robust_contrast_adaptive_sharpening`
 * (AMD FidelityFX RCAS, MIT) without its denoise, over the resolved HDR frame in the resolve's
 * reversible tone-mapped space.
 */
export declare const taaSharpenFragment: string;
/**
 * The opaque scene and its depth copied out of the main pass's targets (render-engine's opaque
 * snapshot): WebGL 2 cannot sample the depth and colour it draws into, so the sky, water, soft
 * particles and the reactive mask read the copy.
 */
export declare const taaCopyFragment: string;
/** The plain uniforms temporal anti-aliasing adds to a Lighting's frame uniforms. */
export declare function taaFrameUniforms(): Record<string, IUniform>;
type MotionObject = Object3D & {
    isInstancedMesh?: boolean;
    isBatchedMesh?: boolean;
    isSkinnedMesh?: boolean;
    instanceMatrix?: {
        array: ArrayLike<number>;
        version: number;
    };
    _matricesTexture?: DataTexture | null;
    skeleton?: {
        boneMatrices: Float32Array | null;
        boneTexture: DataTexture | null;
        computeBoneTexture(): unknown;
    };
};
/**
 * A Lighting's temporal anti-aliasing between frames: its targets (the main pass's colour,
 * motion vectors and depth; the opaque snapshot; the resolve's output, history and depth by
 * turns; the sharpening's), the jitter's phase and the frame before's camera, objects, instances
 * and skins.
 */
export declare class TemporalPass {
    #private;
    settings: Readonly<TemporalAntiAliasing>;
    /** Frames since it was turned on, from 1: the jitter's phase and the history's parity. */
    frame: number;
    /** This frame's: which history it writes (the other it reads) and whether it starts it over. */
    parity: number;
    reset: boolean;
    /** The main pass's targets: colour and motion vectors, with its depth. */
    scene: WebGLRenderTarget;
    /** The opaque scene and its depth (`copy`). */
    snapshot: WebGLRenderTarget;
    resolved: [WebGLRenderTarget, WebGLRenderTarget];
    sharpened: WebGLRenderTarget | null;
    width: number;
    height: number;
    constructor(settings: Readonly<TemporalAntiAliasing>);
    /** Starts the history over at the next frame (a camera cut). */
    resetHistory(): void;
    /** Sizes the targets to `width × height`; new ones start the history over. */
    resize(width: number, height: number): void;
    /** This frame's sub-pixel jitter (pixels). */
    get jitter(): readonly [number, number];
    /**
     * Begins a frame seen by `camera` (matrices updated, unjittered) at `time`: fills the frame
     * uniforms' temporal fields and returns its jittered projection.
     */
    begin(camera: PerspectiveCamera, time: number, uniforms: Record<string, IUniform>): Matrix4;
    /**
     * Before `object` draws with `material` in the opaque part: the per-draw uniforms of its
     * position the frame before (`uniforms`, the frame's shared ones), uploaded for this draw.
     */
    motion(object: MotionObject, material: Material, uniforms: Record<string, IUniform>): void;
    /** Whether `copy` should take the colour for the reactive mask this frame. */
    wantsSnapshot(blended: boolean): boolean;
    /**
     * Copies the main pass's opaque scene and depth into `snapshot` (with `colour`, for the
     * reactive mask too), or with `compile` compiles the copy.
     */
    copy(renderer: WebGLRenderer, compile: ((object: Object3D, camera: Camera) => void) | null, colour: boolean): void;
    /**
     * The resolve (and sharpening) of the main pass's frame into this frame's history; returns
     * the texture tone mapping reads. With `compile` it compiles them instead.
     */
    resolve(renderer: WebGLRenderer, compile: ((object: Object3D, camera: Camera) => void) | null): Texture;
    /** After a frame: the world matrices of `objects` as it drew them, and the next frame's jitter. */
    end(objects: Iterable<Object3D>): void;
    dispose(): void;
}
export {};
