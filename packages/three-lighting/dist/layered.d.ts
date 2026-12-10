import type { Texture } from 'three';
/** A mask channel. */
export type LayerChannel = 'r' | 'g' | 'b' | 'a';
/**
 * One tiling material of a layer library: an sRGB colour texture and optionally a tangent-space
 * normal map (+Y up, as data), both repeating, read triplanar.
 */
export interface SurfaceLayer {
    color: Texture;
    normal?: Texture | null;
    /** Metres one repeat covers. */
    metresPerTile: number;
    /** Default 0.95. */
    perceptualRoughness?: number;
    /** Scales the normal map's slopes (default 1). */
    normalStrength?: number;
}
/** A mask value's cover: none below `start`, all from `start + width` (a smoothstep). */
export interface Threshold {
    start: number;
    width: number;
}
/** Cover by the vertex normal's world up component: none below `facing - softness`, all above `facing + softness`. */
export interface Slope {
    facing: number;
    softness: number;
}
/** Cover by the cosine between the vertex normal and a world horizontal `direction` ([x, z]). */
export interface Aspect {
    direction: readonly [number, number];
    facing: number;
    softness: number;
}
/** How much of what lies below an overlay covers: `amount` × the mask (through `threshold`) × slope × aspect. */
export interface Cover {
    /** The mask channel (none: 1). */
    mask?: LayerChannel | null;
    threshold?: Threshold | null;
    /** Default 1. */
    amount?: number;
    slope?: Slope | null;
    aspect?: Aspect | null;
}
export interface Overlay {
    layer: SurfaceLayer;
    cover: Cover;
}
/** The cavities darkened towards `color` (a multiplier, linear RGB) by `strength` × the mask channel. */
export interface Cavity {
    mask: LayerChannel;
    strength: number;
    color: readonly [number, number, number];
}
/** A layered surface (render-engine `LayeredSurface`). */
export interface LayeredSurface {
    base: SurfaceLayer;
    /** Up to three overlays in blend order; null entries are skipped. */
    overlays?: readonly (Overlay | null)[];
    /** The geometry's `_surface_mask` attribute (default) or the material's `surfaceMaskTexture`. */
    masks?: 'attribute' | 'texture';
    cavity?: Cavity | null;
    /** The object's frame (default) or the world's. */
    projection?: 'object' | 'world';
    /** The triplanar blend's sharpness (default 4). */
    sharpness?: number;
    /** Projections below this share are not read (default 0.05, at most 0.3). */
    skipBelow?: number;
}
/** The blend's weights at a point (render-engine `LayerShares`): base first, summing to 1, and the cavity's darkening. */
export interface LayerShares {
    shares: [number, number, number, number];
    cavity: number;
}
/** An overlay's cover at the masks `mask` (RGBA in [0, 1]) and the unit world vertex normal `normal` (render-engine `Cover::weight`). */
export declare function coverWeight(cover: Cover, mask: readonly number[], normal: readonly number[]): number;
/** Each layer's share where the masks are `mask` and the world vertex normal `normal` (render-engine `LayeredSurface::shares`). */
export declare function layerShares(surface: LayeredSurface, mask: readonly number[], normal: readonly number[]): LayerShares;
/** The blended colour of layers whose linear colours are `colors` (base first), darkened in the cavity. */
export declare function layeredColor(s: LayerShares, colors: readonly (readonly number[])[], cavityColor: readonly number[]): [number, number, number];
/** A layered surface resolved: the defines and uniforms a LitMaterial takes. */
export interface ResolvedLayered {
    surface: Readonly<LayeredSurface>;
    defines: Record<string, string | number>;
    uniforms: Record<string, {
        value: unknown;
    }>;
}
/**
 * A LitMaterial's layered surface, packed as render-engine's `layered::uniform` packs it: the
 * defines (LIT_LAYERED, which layers and normal maps are bound, the projection, the mask source)
 * and uniforms. `surfaceMaskTexture` is the material's mask texture, for `masks: 'texture'`.
 */
export declare function resolveLayered(surface: LayeredSurface, surfaceMaskTexture?: Texture | null): ResolvedLayered;
export declare const layeredVertexDeclarations: string;
export declare const layeredVertexMain: string;
export declare const layeredShading: string;
/** How wide the moss threshold's ramp is and how much moss covers at most (asset-tooling's `SURFACE_WEATHERING`, not in the descriptor). */
export declare const LAYERED_MOSS_WIDTH = 0.3;
export declare const LAYERED_MOSS_AMOUNT = 0.9;
/** What the cavities darken towards (the descriptor's `blend`). */
export declare const LAYERED_CAVITY_COLOR: readonly [number, number, number];
/** A layered kit's `surface` block (render-engine-kits `SurfaceBlock`). */
export interface SurfaceBlock {
    /** The pieces' one material: the parts the blend replaces. */
    material: string;
    /** What each mask channel holds (`soil`, `moss`, `grass`, `cavity`). */
    channels: Partial<Record<LayerChannel, string>>;
    /** The library's bundle entry. */
    library: string;
    layers: Record<string, {
        material: string;
        tileMetres: number;
    }>;
    weathering: Record<string, {
        moss: number;
        cavity: number;
    }>;
}
/** A descriptor's layered `surface` block, or null (render-engine-kits `SurfaceBlock::from_descriptor`). */
export declare function surfaceBlock(descriptor: {
    surface?: unknown;
} | null | undefined): SurfaceBlock | null;
/**
 * The LayeredSurface a layered kit's blend describes at `weathering` (render-engine-kits
 * `Loader::layered_surface`): the base layer the channels do not name (limestone, by name order);
 * over it moss by its channel through the weathering's threshold, soil by its, the grass layer
 * (moss without one) by its; the cavity by its channel. `library(material)` gives a library
 * material's colour and normal textures and roughness (three's GLTFLoader material: `map`,
 * `normalMap`, `roughness`).
 */
export declare function kitLayeredSurface(block: SurfaceBlock, weathering: string, library: (material: string) => {
    color: Texture;
    normal?: Texture | null;
    perceptualRoughness?: number;
} | null): LayeredSurface;
