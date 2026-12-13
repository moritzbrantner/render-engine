import { DataArrayTexture } from 'three';
import type { Texture } from 'three';
import type { HexTiling } from './sampling.js';
/** The most layers a surface blends: a base and `MAX_OVERLAYS` overlays (render-engine `MAX_LAYERS`). */
export declare const MAX_LAYERS = 8;
/** The most overlays over the base. */
export declare const MAX_OVERLAYS: number;
/** A mask channel: R–A of the first mask, r1–a1 of the second. */
export type LayerChannel = 'r' | 'g' | 'b' | 'a' | 'r1' | 'g1' | 'b1' | 'a1';
/**
 * A layered surface's textures (render-engine `LayerLibrary`): two 2D array textures (a
 * `DataArrayTexture`, `layerArray`), one size and format each. Each `SurfaceLayer` names its colour's
 * and its normal map's layer in them.
 */
export interface LayerLibrary {
    /** The layers' colours: sRGB, repeating. */
    colors: Texture;
    /** Their tangent-space normal maps (+Y up, as data), repeating; none: every layer is flat. */
    normals?: Texture | null;
}
/** One tiling material of a layer library, read triplanar: its colour's and normal map's layers in the library's arrays. */
export interface SurfaceLayer {
    /** Its colour's layer in `LayerLibrary.colors`. */
    color: number;
    /** Its normal map's layer in `LayerLibrary.normals` (none: flat). */
    normal?: number | null;
    /** Metres one repeat covers. */
    metresPerTile: number;
    /** Default 0.95. */
    perceptualRoughness?: number;
    /** Scales the normal map's slopes (default 1). */
    normalStrength?: number;
    /**
     * Hex tiling (render-engine `SurfaceLayer::stochastic`, #550; each field defaults to
     * `HEX_DEFAULTS`): each projection reads three randomly offset and rotated copies of the layer's
     * colour and normal map, hashed in the layer's projection space. For stochastic layers (grass,
     * gravel, rock, sand); none (the default) for structured ones (cobbles, planks).
     */
    hex?: HexTiling | null;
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
    /** The array textures its layers are layers of. */
    library: LayerLibrary;
    base: SurfaceLayer;
    /** Up to seven overlays in blend order; null entries are skipped. */
    overlays?: readonly (Overlay | null)[];
    /**
     * The geometry's `_surface_mask` and `_surface_mask_1` attributes (default; zero where it has
     * none), or the material's `surfaceMaskTexture` (1 without one) and `secondMask` (zero without one).
     */
    masks?: 'attribute' | 'texture';
    /** The second mask's texture, at the `surfaceMaskTexture`'s UV set (with `masks: 'texture'`). */
    secondMask?: Texture | null;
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
    shares: number[];
    cavity: number;
}
/** An overlay's cover at the masks `mask` (first RGBA, then second, in [0, 1]; missing ones 0) and the unit world vertex normal `normal` (render-engine `Cover::weight`). */
export declare function coverWeight(cover: Cover, mask: readonly number[], normal: readonly number[]): number;
/**
 * Each layer's share where the masks are `mask` (the first mask's RGBA, then the second's, in
 * [0, 1]; missing entries 0) and the world vertex normal `normal` (render-engine `LayeredSurface::shares`).
 */
export declare function layerShares(surface: LayeredSurface, mask: readonly number[], normal: readonly number[]): LayerShares;
/** The blended colour of layers whose linear colours are `colors` (base first; missing ones black), darkened in the cavity. */
export declare function layeredColor(s: LayerShares, colors: readonly (readonly number[] | null | undefined)[], cavityColor: readonly number[]): [number, number, number];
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
 * defines (LIT_LAYERED, the projection, the mask sources, whether the library has normal maps) and
 * uniforms. `surfaceMaskTexture` is the material's mask texture, for `masks: 'texture'`.
 */
export declare function resolveLayered(surface: LayeredSurface, surfaceMaskTexture?: Texture | null): ResolvedLayered;
/** How `layerArray` builds an array. */
export interface LayerArrayOptions {
    /** Colour (sRGB, the default when the first texture is sRGB) or data (normal maps). */
    srgb?: boolean;
    /** Its size: by default the largest of the textures'. Image textures are drawn at it; data textures must have it. */
    size?: readonly [number, number];
}
/**
 * Every texture of `textures` as one layer of a repeating RGBA8 `DataArrayTexture`, in order: the
 * library array a `LayerLibrary` takes. Image-backed textures (a GLTFLoader's, a TextureLoader's)
 * are drawn through a canvas at the array's size; data textures (`DataTexture`, RGBA8) are copied
 * and must have its size. Rows follow each texture's `flipY`, so a layer reads as the texture
 * did. Its filters and anisotropy are the first texture's; mipmaps are generated where its
 * minification filter uses them.
 */
export declare function layerArray(textures: readonly Texture[], options?: LayerArrayOptions): DataArrayTexture;
export declare const layeredVertexDeclarations: string;
export declare const layeredVertexMain: string;
export declare const layeredShading: string;
/** How wide the moss threshold's ramp is and how much moss covers at most (asset-tooling's `SURFACE_WEATHERING`, not in the descriptor). */
export declare const LAYERED_MOSS_WIDTH = 0.3;
export declare const LAYERED_MOSS_AMOUNT = 0.9;
/** What the cavities darken towards (the descriptor's `blend`). */
export declare const LAYERED_CAVITY_COLOR: readonly [number, number, number];
/** A first-mask channel, as a kit's descriptor names them. */
type KitChannel = 'r' | 'g' | 'b' | 'a';
/** A layered kit's `surface` block (render-engine-kits `SurfaceBlock`). */
export interface SurfaceBlock {
    /** The pieces' one material: the parts the blend replaces. */
    material: string;
    /** What each mask channel holds (`soil`, `moss`, `grass`, `cavity`). */
    channels: Partial<Record<KitChannel, string>>;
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
/** A layered kit's library on the GPU: its arrays, and each library layer (by name) as a layer of them. */
export interface KitLayerLibrary {
    library: LayerLibrary;
    layers: Record<string, SurfaceLayer>;
}
/**
 * A layered kit's library (render-engine-kits `Loader::layered_surface`'s upload) as a
 * `LayerLibrary`: every layer's colour, by layer name order, one layer of a colour array, and the
 * normal maps of those that have one of a normal array (a texture two layers share is stored
 * once). `library(material)` gives a library material's colour and normal textures and roughness
 * (three's GLTFLoader material: `map`, `normalMap`, `roughness`); `toArray` builds an array
 * (`layerArray` by default). Build it once per kit: every weathering shares it.
 */
export declare function kitLayerLibrary(block: SurfaceBlock, library: (material: string) => {
    color: Texture;
    normal?: Texture | null;
    perceptualRoughness?: number;
} | null, toArray?: (textures: readonly Texture[], options: LayerArrayOptions) => Texture): KitLayerLibrary;
/**
 * The LayeredSurface a layered kit's blend describes at `weathering` (render-engine-kits
 * `Loader::layered_surface`), over its library `kit` (`kitLayerLibrary`): the base layer the
 * channels do not name (limestone, by name order); over it moss by its channel through the
 * weathering's threshold, soil by its, the grass layer (moss without one) by its; the cavity by its
 * channel.
 */
export declare function kitLayeredSurface(block: SurfaceBlock, weathering: string, kit: KitLayerLibrary): LayeredSurface;
export {};
