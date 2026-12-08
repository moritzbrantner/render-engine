import type { Texture } from 'three';

/**
 * Where a moss or wetness mask comes from (render-engine `SurfaceMask`): a channel of the
 * material's `surfaceMaskTexture` (none without it) or of the vertex colour; null for none.
 */
export type SurfaceMask =
  | 'texture.r'
  | 'texture.g'
  | 'texture.b'
  | 'texture.a'
  | 'vertexColor.r'
  | 'vertexColor.g'
  | 'vertexColor.b'
  | 'vertexColor.a'
  | null;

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

export const DETAIL_NORMAL_DEFAULTS: Readonly<Required<Omit<DetailNormal, 'texture'>>>;
export const MOSS_FOREST: Readonly<Moss>;
export const MOSS_LICHEN: Readonly<Moss>;
export const WETNESS_SOAKED: Readonly<Wetness>;

/** A mask's shader source: 0 none, 1–4 the texture's R–A, 5–8 the vertex colour's. */
export function surfaceMaskSource(mask: SurfaceMask | undefined, hasTexture: boolean): number;

/** The resolved, clamped surface detail with the defines and uniforms a LitMaterial takes. */
export function resolveSurfaceDetail(options?: {
  detailNormal?: DetailNormal | null;
  moss?: boolean | Partial<Moss> | null;
  wetness?: boolean | Partial<Wetness> | null;
  surfaceMaskTexture?: Texture | null;
}): {
  detailNormal: Readonly<Required<Omit<DetailNormal, 'texture'>>> | null;
  moss: Readonly<Moss & { source: number }> | null;
  wetness: Readonly<Wetness & { source: number }> | null;
  defines: Record<string, string | number>;
  uniforms: Record<string, { value: unknown }>;
};

/** The moss gathered where the shading normal's up component is `up`. */
export function mossWeight(up: number, moss?: Moss, mask?: number): number;
/** The share of a detail normal left at `distance` metres. */
export function detailFade(distance: number, detail?: Omit<DetailNormal, 'texture'>): number;

/** The GLSL chunk (internal). */
export const surfaceDetailShading: string;
