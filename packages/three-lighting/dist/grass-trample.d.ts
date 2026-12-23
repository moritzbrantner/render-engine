import { RawShaderMaterial, Texture, WebGLRenderTarget } from 'three';
import type { WebGLRenderer } from 'three';
/** The most interactors a frame stamps (render-engine `MAX_GRASS_INTERACTORS`). */
export declare const MAX_GRASS_INTERACTORS = 16;
/** The age (s) of an untouched texel (`TRAMPLE_REST_AGE`). */
export declare const TRAMPLE_REST_AGE = 32;
/** The step ages advance in (s, `TRAMPLE_AGE_STEP`): exact in half floats up to the rest age. */
export declare const TRAMPLE_AGE_STEP: number;
/** The crush (m) of an untouched texel (`TRAMPLE_REST_CRUSH`). */
export declare const TRAMPLE_REST_CRUSH = 8;
/** The longest recovery (s) a species may have (`MAX_TRAMPLE_RECOVERY`). */
export declare const MAX_TRAMPLE_RECOVERY = 30;
/** A texel touched again within this age (s) keeps the deeper crush (`TRAMPLE_MERGE_AGE`). */
export declare const TRAMPLE_MERGE_AGE = 1;
/**
 * Something moving through the grass (render-engine `GrassInteractor`): a sphere (`end` left out
 * or equal to `start`) or a capsule from `start` to `end`, of `radius`, in world space (m).
 */
export interface GrassInteractor {
    start: readonly [number, number, number];
    end?: readonly [number, number, number];
    radius: number;
}
/** The trample map's window (render-engine `TrampleWindow`): its first texel (texels from world 0), texels per side and a texel's side (m). */
export interface TrampleWindow {
    originX: number;
    originZ: number;
    texels: number;
    texel: number;
}
/** The window of `texels` texels over `extent` metres around `eye` (`TrampleWindow::around`). */
export declare function trampleWindow(eye: ArrayLike<number>, extent: number, texels: number): TrampleWindow;
/** The ground at (x, z): its height and slope (dy/dx, dy/dz), or null where no tile is. */
export type TrampleGround = (x: number, z: number) => readonly [number, number, number] | null;
/**
 * The frame's contacts (render-engine `grass::trample_contacts`): of `interactors`, those over
 * grass that reach below `tallest` metres above it and whose footprint meets `window`, nearest
 * `eye` first, at most 16, as the stamp's rows (three vec4s each: start and radius; end and the
 * ground's height; the plane's point x, z and slope).
 */
export declare function trampleContacts(interactors: readonly GrassInteractor[], ground: TrampleGround, eye: ArrayLike<number>, window: TrampleWindow, tallest: number): Float32Array[];
/**
 * The trample map's clock (render-engine `TrampleClock`): whole age steps of the scene's time
 * since the last frame, the rest carried (a clock going back advances nothing; a jump at most the
 * rest age).
 */
export declare class TrampleClock {
    last: number | null;
    carry: number;
    advance(time: number): number;
}
/**
 * One view's trample map (render-engine's per-viewport `TrampleFrame`): two half-float maps of
 * the window, the next stamped from the last each `step`. A `GrassField` makes one with the first
 * interactor over its grass and drops it once every trail has recovered.
 */
/**
 * The stamp's program and the triangle it draws: a field keeps one for its life, so a trail that
 * fades and a later contact compile nothing (#595).
 */
export declare class TrampleStamp {
    #private;
    readonly material: RawShaderMaterial;
    constructor();
    /** Draws the stamp into `target`. */
    render(renderer: WebGLRenderer, target: WebGLRenderTarget): void;
    /** Starts compiling its program as `render` draws it (a program depends on its target's kind). */
    compile(renderer: WebGLRenderer): void;
    dispose(): void;
}
export declare class GrassTrample {
    #private;
    readonly texels: number;
    readonly extent: number;
    readonly targets: [WebGLRenderTarget, WebGLRenderTarget];
    readonly clock: TrampleClock;
    /** The map the last step wrote, which the blades read. */
    current: number;
    /** The window the map written last holds. */
    window: TrampleWindow | null;
    /** Seconds since anything touched the grass. */
    sinceContact: number;
    constructor(texels: number, extent: number, stamp: TrampleStamp);
    /** The map the blades read. */
    get texture(): Texture;
    /**
     * One frame: the window moved to `window`, the clock to `time`, the next map stamped by
     * `contacts` (`trampleContacts`' rows) from the last; returns the advance (s).
     */
    step(renderer: WebGLRenderer, window: TrampleWindow, contacts: readonly Float32Array[], time: number): number;
    dispose(): void;
}
/** A map that is never read: what the blades bind while no trample map is. */
export declare function noTrampleMap(): Texture;
