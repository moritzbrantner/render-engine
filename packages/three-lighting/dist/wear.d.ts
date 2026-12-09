import type { Texture } from 'three';
/** What a wear mask's channels mean, by the Outpost kit material that reads it (render-engine `WearKind`). */
export type WearKind = 'plaster' | 'wood' | 'stone' | 'roof';
/**
 * How a LitMaterial ages from its texture's wear mask (render-engine `Wear`, #215): asset-tooling's
 * Outpost kit wear masks, drawn as mmorpg's browser client draws them. A roof loses units: each
 * occurrence of a unit (its id in R, its 1 m texture tile, the object's placement) goes missing at
 * its own random wear, 7 % of them at full wear.
 */
export interface Wear {
    /** The mask, as data (`NoColorSpace`), sampled with the mesh's `uv`; a roof's ids are read unfiltered from level 0. */
    mask: Texture;
    kind: WearKind;
    /** How worn, in [0, 1] (default 0); the material's `uniforms.wearAmount` afterwards. */
    amount?: number;
}
/** `Wear.kind` → the shader's `LIT_WEAR_KIND` (render-engine `WearKind`). */
export declare const WEAR_KINDS: Readonly<Record<WearKind, number>>;
/** The share of a roof's units missing at full wear (asset-tooling's `MISSING_SHARE`). */
export declare const MISSING_SHARE: number;
/** Chris Wellons' lowbias32, an avalanching 32-bit integer hash: the shader's `lowbias32`. */
export declare function lowbias32(value: number): number;
/** An object's placement key: its origin to the centimetre (in f32, as the shader), mixed. */
export declare function roofPlacement([x, y, z]: readonly [number, number, number]): number;
/** The tile a unit occurrence is keyed by: `floor(uv)`, `floor(u + 0.5)` for the unit on the row's seam. */
export declare function roofTile([u, v]: readonly [number, number], straddlesSeam: boolean): [number, number];
/** The hash of one occurrence of `unit` in `tile` of the object at `placement`, nested. */
export declare function roofUnitHash(unit: number, [tileX, tileY]: readonly [number, number], placement: number): number;
/** Whether the occurrence with hash `h` is missing at `wear` in [0, 1]. */
export declare function roofUnitGone(h: number, wear: number): boolean;
/** How light a missing occurrence's recess is, in [0.39, 1] of its darkest. */
export declare function recessTone(h: number): number;
export declare const wearVertexDeclarations: string;
export declare const wearVertexMain: string;
export declare const wearShading: string;
