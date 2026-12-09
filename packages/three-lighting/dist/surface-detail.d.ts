import type { Texture } from 'three';
/**
 * Where a moss or wetness mask comes from (render-engine `SurfaceMask`): a channel of the
 * material's `surfaceMaskTexture` (none without it) or of the vertex colour; null for none.
 */
export type SurfaceMask = 'texture.r' | 'texture.g' | 'texture.b' | 'texture.a' | 'vertexColor.r' | 'vertexColor.g' | 'vertexColor.b' | 'vertexColor.a' | null;
/**
 * A tiling detail normal map (render-engine `DetailNormal`, #314): tangent-space (+Y up, as data),
 * repeating; its slopes are added to the shading normal and fade out with distance. Read at the
 * mesh's `uv` × `uvScale` along its tangents (or the UVs' screen-space frame without), or along a
 * world-mapped `sampling`'s projections.
 */
export interface DetailNormal {
    texture: Texture;
    /** Repeats per repeat of the material's own maps (default 1). */
    uvScale?: number;
    /** 0 none, 1 as authored (default 1). */
    strength?: number;
    /** Metres from the camera where it starts to fade (default 8) and is gone (default 24). */
    fadeStart?: number;
    fadeEnd?: number;
}
/** A detail normal's values without its texture, every one present. */
export type DetailNormalValues = Required<Omit<DetailNormal, 'texture'>>;
/** Moss where the shading normal faces up (render-engine `Moss`, #314). */
export interface Moss {
    /** Linear RGB albedo. */
    color: readonly [number, number, number];
    perceptualRoughness: number;
    /** In [0, 1]. */
    amount: number;
    /** The up component around which moss starts, and half the transition's width. */
    facing: number;
    softness: number;
    /** How much it smooths the relief under it, in [0, 1]. */
    flatten: number;
    mask: SurfaceMask;
}
/** Wetness by height: full at and below `level` (world y, m), none `fade` metres above. */
export interface WetHeight {
    level: number;
    fade: number;
}
/** A wet surface (render-engine `Wetness`, #314): darker albedo, roughness lowered. */
export interface Wetness {
    amount: number;
    darkening: number;
    perceptualRoughness: number;
    mask: SurfaceMask;
    height: WetHeight | null;
}
/** A LitMaterial's surface detail options (`resolveSurfaceDetail`). */
export interface SurfaceDetailOptions {
    detailNormal?: DetailNormal | null;
    moss?: boolean | Partial<Moss> | null;
    wetness?: boolean | Partial<Wetness> | null;
    surfaceMaskTexture?: Texture | null;
}
/** The resolved, clamped surface detail with the defines and uniforms a LitMaterial takes. */
export interface ResolvedSurfaceDetail {
    detailNormal: Readonly<DetailNormalValues> | null;
    moss: Readonly<Moss & {
        source: number;
    }> | null;
    wetness: Readonly<Wetness & {
        source: number;
    }> | null;
    defines: Record<string, string | number>;
    uniforms: Record<string, {
        value: unknown;
    }>;
}
/** A detail normal's defaults (render-engine `DetailNormal::new`): full strength, fading out between 8 and 24 m. */
export declare const DETAIL_NORMAL_DEFAULTS: Readonly<DetailNormalValues>;
/** Damp forest moss (render-engine `Moss::FOREST`), the default. */
export declare const MOSS_FOREST: Readonly<Moss>;
/** Dry lichen (render-engine `Moss::LICHEN`). */
export declare const MOSS_LICHEN: Readonly<Moss>;
/** Rain-soaked stone, bark or ground (render-engine `Wetness::SOAKED`), the default. */
export declare const WETNESS_SOAKED: Readonly<Wetness>;
/**
 * A moss or wetness mask as the shader's source (`lit.wgsl`'s `surface_mask`): 0 none, 1–4 the
 * surface mask texture's R–A ('texture.r' … 'texture.a', none without the texture), 5–8 the
 * vertex colour's ('vertexColor.r' … 'vertexColor.a').
 */
export declare function surfaceMaskSource(mask: SurfaceMask | undefined, hasTexture: boolean): number;
/**
 * A LitMaterial's surface detail, resolved and clamped as render-engine's `material_uniform`
 * clamps it: `{ detailNormal, moss, wetness }`, each null when off (no texture, zero strength or
 * amount), with the defines and uniforms the shader takes.
 */
export declare function resolveSurfaceDetail({ detailNormal, moss, wetness, surfaceMaskTexture }?: SurfaceDetailOptions): ResolvedSurfaceDetail;
/** The moss a surface gathers where its shading normal's up component is `up` (WGSL smoothstep). */
export declare function mossWeight(up: number, moss?: Pick<Moss, 'facing' | 'softness' | 'amount'>, mask?: number): number;
/** The share of a detail normal left at `distance` metres (1 − WGSL smoothstep). */
export declare function detailFade(distance: number, detail?: Pick<DetailNormalValues, 'fadeStart' | 'fadeEnd'>): number;
export declare const surfaceDetailShading: string;
