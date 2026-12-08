// asset-tooling's kits for three-lighting (render-engine-kits, #347).
import type { FoliageWind, WindWeights } from './wind.js';

export type LodTier = 'high' | 'mid' | 'low';
export const LOD_TIERS: readonly LodTier[];

export interface LodPolicy {
  /** `minScreenSizeScale` per tier. */
  scale: Record<LodTier, number>;
  resolution: Record<LodTier, [number, number]>;
  /** The vertical field of view (radians) the reference distances are stated at. */
  referenceFovY: number;
}
export const DEFAULT_LOD_POLICY: Readonly<LodPolicy>;

export interface LodLevel {
  /** 'lod0', 'lod1', … or 'impostor'. */
  level: string;
  /** The manifest variant that draws it. */
  variant: string;
  /** Its baked variant ('lod2.baked', object-space normal map), or null. */
  baked: string | null;
  triangles: number | null;
  minScreenSize: number;
  referenceMaxDistance: number | null;
  /** The tiers that draw it. */
  tiers: LodTier[];
  silhouetteIoU: number | null;
}

export interface LodChain {
  center: [number, number, number];
  radius: number;
  levels: LodLevel[];
  /** Not drawn beyond this distance (m), whatever its scale (the scatter rule), or null. */
  maxDistance: number | null;
  policy: LodPolicy;
}

export interface LodView {
  tier?: LodTier;
  /** Vertical field of view (radians); the policy's reference by default. */
  fovY?: number;
  /** The instance's scale. */
  scale?: number;
}

export interface SurfaceDetailFields {
  /** The `surface-detail` map's name and the set's entry whose normal texture is the map. */
  map: string;
  key: string;
  /** LitMaterial's `detailNormal`, without its texture. */
  detailNormal: { uvScale: number; strength: number; fadeStart: number; fadeEnd: number };
  moss: object | null;
  wetness: object | null;
}

/** One kit: its parsed `manifest.json` and descriptor attachment. */
export class Kit {
  /** The files to fetch beside `manifest.json` before constructing a Kit. */
  static descriptorPaths(manifest: object): string[];
  constructor(manifest: object, descriptor?: object | null);
  readonly descriptor: object | null;
  readonly policy: LodPolicy;
  keys(): string[];
  variants(key: string): string[];
  has(key: string, variant: string): boolean;
  scenePath(key: string, variant: string): string | null;
  /** The files a scene reads: its glTF, buffers and images. */
  filesOf(key: string, variant: string): string[];
  /** The descriptor's entry for `key`. */
  piece(key: string): Record<string, unknown> | null;
  /** `key` and its `<key>-<n>` individuals, in order. */
  individuals(key: string): string[];
  /** Species (`kind`) → keys, individual 1 first. */
  species(): Record<string, string[]>;
  crown(key: string): { center: [number, number, number]; radii: [number, number, number] } | null;
  lodVariants(key: string): string[];
  lodChain(key: string): LodChain | null;
  surfaceDetail(material: string, key?: string | null): SurfaceDetailFields | null;
}

export function screenSize(chain: LodChain, distance: number, view: { fovY: number; scale?: number }): number;
export function tierLevels(chain: LodChain, tier: LodTier): number[];
export function levelEnd(chain: LodChain, index: number, view?: LodView): number;
/** [level index, where it ends (m)] for each of the tier's levels, finest first. */
export function lodSwitches(chain: LodChain, view?: LodView): [number, number][];
export function selectLevel(chain: LodChain, distance: number, view?: LodView): number | null;

export interface KitMaterialConventions {
  name: string;
  normalMapSpace: 'tangent' | 'object';
  baseColorChannel: 'uv0' | 'uv1';
  metallicRoughnessChannel: 'uv0' | 'uv1';
  normalMapChannel: 'uv0' | 'uv1';
  occlusionChannel: 'uv0' | 'uv1';
  emissiveChannel: 'uv0' | 'uv1';
}
export function kitMaterialConventions(gltf: object, index: number): KitMaterialConventions;

export const LEAF_FLUTTER: number;
export const BARK_DETAIL_REPEATS: number;
export const MOSS_BARK: Readonly<object>;
export function plantWind(height: number, weights?: WindWeights): FoliageWind;
export function leafWind(wind: FoliageWind): FoliageWind;
/** LitMaterial options as leaf, needle or grass cards. */
export function foliageCard<T extends object>(options: T, wind?: FoliageWind | null): T & object;
export function barkDetail(texture: unknown, uvScale?: number): object;
export function bark<T extends object>(options: T, wind?: FoliageWind | null, detail?: object | null): T & object;
export function bakedLevel<T extends object>(options: T, channel?: 'uv0' | 'uv1'): T & object;
export function foliage<T extends { alphaMode?: string }>(
  options: T,
  plant: { height: number; weights?: WindWeights; crown?: object | null },
  barkTexture?: unknown,
): T & object;
