// asset-tooling's kits for three-lighting (render-engine-kits, #347): the manifest and descriptor
// conventions read as the Rust reader reads them, and the material presets. three's GLTFLoader
// reads the scenes themselves (`_WIND` arrives as the geometry's `_wind`); `LitMaterial.fromGltf`
// maps their materials, each texture at its `texCoord` and `extras.normalMapSpace`. Both readers
// are checked against `kits/tests/fixtures/expected.json`.

import { FOLIAGE_CARD_FADE, FOLIAGE_TRANSLUCENCY } from './index.js';
import { MOSS_FOREST, WETNESS_SOAKED } from './surface-detail.js';
// Layered kits (render-engine #393): the descriptor's `surface` block and its library.
export { kitLayeredSurface, kitLayerLibrary, LAYERED_CAVITY_COLOR, LAYERED_MOSS_AMOUNT, LAYERED_MOSS_WIDTH, surfaceBlock } from './layered.js';
export type { KitLayerLibrary, SurfaceBlock } from './layered.js';
import type { Texture } from 'three';
import type { FoliageWind, WindWeights } from './wind.js';
import { impostorLayout } from './impostor.js';
import type { OctahedralImpostor } from './impostor.js';
export { impostorLayout };

type Vec3 = [number, number, number];

/** asset-tooling's hardware tiers. */
export type LodTier = 'high' | 'mid' | 'low';

/** A UV set as LitMaterial names it. */
export type UvChannelName = 'uv0' | 'uv1';

/** An asset of a kit's `manifest.json` (or one of its attachments), as far as the reader reads it. */
export interface KitManifestAsset {
  key?: unknown;
  variant?: unknown;
  path?: unknown;
  name?: unknown;
  mediaType?: unknown;
  source?: { kind?: unknown };
  attachments?: KitManifestAsset[];
  resources?: { path: string }[];
}

/** A kit's parsed `manifest.json`. */
export interface KitManifest {
  assets?: KitManifestAsset[];
}

/** A descriptor's LOD policy (`lodPolicy`, else `lodSelection`). */
export interface KitLodPolicySource {
  referenceFovYDegrees?: unknown;
  tiers?: Partial<Record<LodTier, { minScreenSizeScale?: unknown; resolution?: unknown }>>;
}

/** A level of a descriptor's LOD chain. */
export interface KitLodLevelSource {
  level?: string;
  variant: string;
  triangles?: number;
  minScreenSize?: number;
  referenceMaxDistance?: number;
  tiers?: unknown;
  silhouette?: { iou?: number };
}

/** A descriptor's LOD chain (`lodChain`, else `lods`). */
export interface KitLodChainSource {
  levels?: KitLodLevelSource[];
  boundingSphere?: { center?: unknown; radius?: unknown };
}

/** A descriptor's surface detail for one material (`surface-detail-fields-v1`). */
export interface KitSurfaceDetailSource {
  detailNormal?: { map?: unknown; key?: unknown; uvScale?: number; strength?: number; fadeStart?: number; fadeEnd?: number };
  moss?: Partial<typeof MOSS_FOREST> & { mask?: unknown };
  wetness?: Partial<typeof WETNESS_SOAKED> & { mask?: unknown };
}

/** A kit's parsed descriptor attachment, as far as the reader reads it. */
export interface KitDescriptor {
  lodPolicy?: KitLodPolicySource;
  lodSelection?: KitLodPolicySource;
  surfaceDetail?: { materials?: Record<string, KitSurfaceDetailSource | undefined> };
  [field: string]: unknown;
}

/** A descriptor's entry for one key (`Kit.piece`). */
export interface KitPiece {
  key?: string;
  kind?: unknown;
  individual?: number;
  crown?: { center?: unknown; radii?: unknown };
  lodChain?: KitLodChainSource;
  lods?: KitLodChainSource;
  lodBake?: { levels?: { level: string; variant: string }[] };
  maxDistance?: number;
  surfaceDetail?: Record<string, { uvScale?: number } | undefined>;
  [field: string]: unknown;
}

export interface LodPolicy {
  /** `minScreenSizeScale` per tier. */
  scale: Record<LodTier, number>;
  resolution: Record<LodTier, [number, number]>;
  /** The vertical field of view (radians) the reference distances are stated at. */
  referenceFovY: number;
}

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
  center: Vec3;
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
  moss: (Omit<typeof MOSS_FOREST, 'mask'> & { mask: string | null }) | null;
  wetness: (Omit<typeof WETNESS_SOAKED, 'mask' | 'height'> & { mask: string | null; height: null }) | null;
}

export interface KitMaterialConventions {
  name: string;
  normalMapSpace: 'tangent' | 'object';
  baseColorChannel: UvChannelName;
  metallicRoughnessChannel: UvChannelName;
  normalMapChannel: UvChannelName;
  occlusionChannel: UvChannelName;
  emissiveChannel: UvChannelName;
  /** Its octahedral impostor's layout (`extras.octahedralImpostor`, asset-tooling#1060), or null. */
  impostor: OctahedralImpostor | null;
}

/** The parts of a parsed kit glTF `kitMaterialConventions` reads. */
export interface KitGltf {
  materials?: {
    name?: string;
    extras?: { normalMapSpace?: unknown; octahedralImpostor?: unknown };
    pbrMetallicRoughness?: { baseColorTexture?: { texCoord?: number }; metallicRoughnessTexture?: { texCoord?: number } };
    normalTexture?: { texCoord?: number };
    occlusionTexture?: { texCoord?: number };
    emissiveTexture?: { texCoord?: number };
  }[];
}

/** asset-tooling's hardware tiers (`LOD_TIERS`), finest first. */
export const LOD_TIERS: readonly LodTier[] = Object.freeze(['high', 'mid', 'low']);

/** The LOD policy where a descriptor states none: `LOD_TIERS` at the 60° reference. */
export const DEFAULT_LOD_POLICY: Readonly<LodPolicy> = Object.freeze({
  scale: Object.freeze({ high: 1, mid: 1.5, low: 2 }),
  resolution: Object.freeze({ high: [1920, 1080] as [number, number], mid: [1920, 1080] as [number, number], low: [1280, 720] as [number, number] }),
  referenceFovY: (60 * Math.PI) / 180,
});

const isDescriptor = (a: KitManifestAsset | undefined): boolean =>
  a?.mediaType === 'application/json' && [a.name, a.source?.kind].some((n) => typeof n === 'string' && n.endsWith('descriptor'));

/** The descriptor's LOD policy (`lodPolicy`, else the older `lodSelection`). */
function lodPolicy(descriptor: KitDescriptor | null): LodPolicy {
  const policy: KitLodPolicySource = descriptor?.lodPolicy ?? descriptor?.lodSelection ?? {};
  const out: LodPolicy = {
    scale: { ...DEFAULT_LOD_POLICY.scale },
    resolution: { ...DEFAULT_LOD_POLICY.resolution },
    referenceFovY: typeof policy.referenceFovYDegrees === 'number' ? (policy.referenceFovYDegrees * Math.PI) / 180 : DEFAULT_LOD_POLICY.referenceFovY,
  };
  for (const tier of LOD_TIERS) {
    const t = policy.tiers?.[tier];
    if (typeof t?.minScreenSizeScale === 'number') out.scale[tier] = t.minScreenSizeScale;
    if (Array.isArray(t?.resolution)) out.resolution[tier] = t.resolution as [number, number];
  }
  return out;
}

// Direct lists and nested lists, in the order piece() resolves duplicate keys.
function* descriptorLists(descriptor: KitDescriptor | null): Generator<KitPiece[]> {
  if (!descriptor) return;
  for (const value of Object.values(descriptor)) {
    const list = Array.isArray(value) ? value : (value as { entries?: unknown } | null)?.entries;
    if (Array.isArray(list)) yield list;
  }
}

/** One kit: its manifest (`manifest.json`, parsed) and its descriptor attachment (parsed, or null). */
export class Kit {
  /** The kit-relative files to fetch beside `manifest.json` before constructing a Kit. */
  static descriptorPaths(manifest: KitManifest): string[] {
    return manifest.assets!.flatMap((a) => (a.attachments ?? []).filter(isDescriptor).map((d) => d.path as string));
  }

  /** key → variant → { scene, resources } */
  declare entries: Map<string, Map<string, { scene: string; resources: string[] }>>;
  declare readonly descriptor: KitDescriptor | null;
  declare readonly policy: LodPolicy;

  constructor(manifest: KitManifest, descriptor: KitDescriptor | null = null) {
    /** key → variant → { scene, resources } */
    this.entries = new Map();
    for (const a of manifest.assets ?? []) {
      if (typeof a.key !== 'string' || typeof a.variant !== 'string' || typeof a.path !== 'string') continue;
      if (!this.entries.has(a.key)) this.entries.set(a.key, new Map());
      this.entries.get(a.key)!.set(a.variant, { scene: a.path, resources: (a.resources ?? []).map((r) => r.path) });
    }
    this.descriptor = descriptor;
    this.policy = lodPolicy(descriptor);
  }

  /** Every entry key, sorted. */
  keys(): string[] {
    return [...this.entries.keys()].sort();
  }

  /** The variants `key` ships in, sorted. */
  variants(key: string): string[] {
    return [...(this.entries.get(key)?.keys() ?? [])].sort();
  }

  has(key: string, variant: string): boolean {
    return this.entries.get(key)?.has(variant) ?? false;
  }

  /** The kit-relative glTF of `key` in `variant`, or null. */
  scenePath(key: string, variant: string): string | null {
    return this.entries.get(key)?.get(variant)?.scene ?? null;
  }

  /** The kit-relative files `key` in `variant` reads: its glTF, buffers and images. */
  filesOf(key: string, variant: string): string[] {
    const e = this.entries.get(key)?.get(variant);
    return e ? [e.scene, ...e.resources] : [];
  }

  /** The descriptor's entry for `key`: in `assets` or any other list of keyed entries. */
  piece(key: string): KitPiece | null {
    for (const list of descriptorLists(this.descriptor)) {
      const found = list.find((entry) => entry?.key === key);
      if (found) return found;
    }
    return null;
  }

  /** `key` and every `<key>-<n>` the kit ships: the individuals of its species, in order. */
  individuals(key: string): string[] {
    const prefix = key + '-';
    const individuals: [number, string][] = [];
    for (const candidate of this.entries.keys()) {
      if (candidate === key) {
        individuals.push([1, candidate]);
      } else if (candidate.startsWith(prefix)) {
        const suffix = candidate.slice(prefix.length);
        if (/^\d+$/.test(suffix)) {
          individuals.push([Number(suffix), candidate]);
        }
      }
    }
    // Equal numeric suffixes (e.g. -2 and -02) used to inherit keys() order.
    individuals.sort(([a, first], [b, second]) => {
      if (a !== b) {
        return a - b;
      }
      if (first === second) {
        return 0;
      }
      return first < second ? -1 : 1;
    });
    return individuals.map(([, individual]) => individual);
  }

  /** The descriptor's species (entries' `kind`), each with its keys, individual 1 first. */
  species(): Record<string, string[]> {
    const out: Record<string, [number, string][]> = Object.create(null);
    const remaining = new Set(this.entries.keys());
    if (!remaining.size) return {};
    lists: for (const list of descriptorLists(this.descriptor)) {
      for (const piece of list) {
        const key = piece?.key;
        if (typeof key !== 'string' || !remaining.delete(key)) continue;
        if (typeof piece.kind === 'string') (out[piece.kind] ??= []).push([piece.individual ?? 1, key]);
        if (!remaining.size) break lists;
      }
    }
    return Object.fromEntries(
      Object.keys(out)
        .sort()
        .map((kind) => [kind, out[kind].sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : 1)).map(([, k]) => k)]),
    );
  }

  /** A tree's crown ellipsoid ({ center, radii }, the piece's frame), or null. */
  crown(key: string): { center: Vec3; radii: Vec3 } | null {
    const c = this.piece(key)?.crown;
    return Array.isArray(c?.center) && Array.isArray(c?.radii) ? { center: c!.center as Vec3, radii: c!.radii as Vec3 } : null;
  }

  /** `key`'s octahedral impostor's layout (its descriptor entry's `impostor`, #388), or null. */
  impostor(key: string): OctahedralImpostor | null {
    return impostorLayout(this.piece(key)?.impostor);
  }

  /** `key`'s mesh levels as the manifest ships them: default, lod1, …, impostor. */
  lodVariants(key: string): string[] {
    const rank = (v: string): number | null => (v === 'default' ? 0 : v === 'impostor' ? Infinity : /^lod\d+$/.test(v) ? Number(v.slice(3)) : null);
    return this.variants(key)
      .filter((v) => rank(v) !== null)
      .sort((a, b) => rank(a)! - rank(b)!);
  }

  /**
   * `key`'s LOD chain from the descriptor (`lodChain`, else `lods`), each level with its baked
   * variant (`lodBake.levels`, else `<variant>.baked` in the manifest); null when it declares none.
   */
  lodChain(key: string): LodChain | null {
    const piece = this.piece(key);
    const tiered = Array.isArray(piece?.lodChain?.levels);
    const chain = tiered ? piece!.lodChain! : Array.isArray(piece?.lods?.levels) ? piece.lods : null;
    const sphere = chain?.boundingSphere;
    if (!chain || !Array.isArray(sphere?.center) || typeof sphere.radius !== 'number') return null;
    if (!chain.levels!.length) return null;
    const rows = piece!.lodBake?.levels;
    const listed = rows?.length ? new Map<string, (typeof rows)[number]>() : null;
    let nextBake = 0;
    const levels = chain.levels!.map((l): LodLevel => {
      const level = l.level ?? (l.variant === 'default' ? 'lod0' : l.variant);
      let match = listed?.get(level);
      // Remember the first declaration for each name, and only scan as far as this lookup needs.
      if (!match && rows && listed) {
        while (nextBake < rows.length) {
          const row = rows[nextBake++];
          const name = row.level;
          if (name === level) {
            listed.set(name, row);
            match = row;
            break;
          }
          if (!listed.has(name)) listed.set(name, row);
        }
      }
      let baked = match?.variant ?? null;
      if (baked === null || !this.has(key, baked)) {
        const variant = `${l.variant}.baked`;
        baked = this.has(key, variant) ? variant : null;
      }
      return {
        level,
        variant: l.variant,
        baked,
        triangles: l.triangles ?? null,
        minScreenSize: l.minScreenSize ?? 0,
        referenceMaxDistance: l.referenceMaxDistance ?? null,
        tiers: tiered && Array.isArray(l.tiers) ? LOD_TIERS.filter((t) => (l.tiers as unknown[]).includes(t)) : [...LOD_TIERS],
        silhouetteIoU: l.silhouette?.iou ?? null,
      };
    });
    return { center: sphere.center as Vec3, radius: sphere.radius, levels, maxDistance: piece!.maxDistance ?? null, policy: this.policy };
  }

  /**
   * The descriptor's surface detail for `material` (`surface-detail-fields-v1`), at `key`'s own
   * UV scale where its entry gives one: LitMaterial's `detailNormal` (without its texture),
   * `moss` and `wetness`, and the map's name and swatch key; null without.
   */
  surfaceDetail(material: string, key: string | null = null): SurfaceDetailFields | null {
    const fields = this.descriptor?.surfaceDetail?.materials?.[material];
    const d = fields?.detailNormal;
    if (typeof d?.map !== 'string' || typeof d?.key !== 'string') return null;
    const own = key ? this.piece(key)?.surfaceDetail?.[material]?.uvScale : undefined;
    const mask = (m: unknown) => (typeof m === 'string' ? m : null);
    return {
      map: d.map,
      key: d.key,
      detailNormal: { uvScale: own ?? d.uvScale ?? 1, strength: d.strength ?? 1, fadeStart: d.fadeStart ?? 8, fadeEnd: d.fadeEnd ?? 24 },
      moss: fields!.moss ? { ...MOSS_FOREST, ...fields!.moss, mask: mask(fields!.moss.mask) } : null,
      wetness: fields!.wetness ? { ...WETNESS_SOAKED, ...fields!.wetness, mask: mask(fields!.wetness.mask), height: null } : null,
    };
  }
}

/** The projected size the LOD rule compares: bounding-sphere diameter over viewport height. */
export function screenSize(chain: LodChain, distance: number, { fovY, scale = 1 }: { fovY: number; scale?: number }): number {
  return projectedRadius(chain, fovY, scale) / Math.max(distance, 1e-6);
}

function projectedRadius(chain: LodChain, fovY: number, scale: number): number {
  return (chain.radius * scale) / Math.tan(fovY / 2);
}

function switchDistance(level: LodLevel, projection: number, thresholdScale: number): number {
  const threshold = level.minScreenSize * thresholdScale;
  return threshold > 0 ? projection / threshold : Infinity;
}

/** The levels `tier` draws, finest first (indices into chain.levels). */
export function tierLevels(chain: LodChain, tier: LodTier): number[] {
  const indices: number[] = [];
  for (let i = 0; i < chain.levels.length; i++) {
    if (chain.levels[i].tiers.includes(tier)) indices.push(i);
  }
  return indices;
}

/** Where level `index` ends on the view's tier (m). Its last eligible level extends to maxDistance or infinity. */
export function levelEnd(chain: LodChain, index: number, { tier = 'high', fovY = chain.policy.referenceFovY, scale = 1 }: LodView = {}): number {
  const limit = chain.maxDistance ?? Infinity;
  if (chain.levels[index].tiers.includes(tier)) {
    let next = index + 1;
    while (next < chain.levels.length && !chain.levels[next].tiers.includes(tier)) next++;
    if (next === chain.levels.length) return limit;
  }
  return Math.min(limit, switchDistance(chain.levels[index], projectedRadius(chain, fovY, scale), chain.policy.scale[tier]));
}

/** Each of the tier's levels with where it ends: [[index, metres], …], finest first. */
export function lodSwitches(chain: LodChain, { tier = 'high', fovY = chain.policy.referenceFovY, scale = 1 }: LodView = {}): [number, number][] {
  const indices = tierLevels(chain, tier);
  const limit = chain.maxDistance ?? Infinity;
  const projection = indices.length > 1 ? projectedRadius(chain, fovY, scale) : 0;
  const thresholdScale = chain.policy.scale[tier];
  return indices.map((i, at) => [
    i, at === indices.length - 1 ? limit : Math.min(limit, switchDistance(chain.levels[i], projection, thresholdScale)),
  ]);
}

/** The level drawn at `distance` (an index into chain.levels), or null beyond its maxDistance. */
export function selectLevel(chain: LodChain, distance: number, { tier = 'high', fovY = chain.policy.referenceFovY, scale = 1 }: LodView = {}): number | null {
  if (chain.maxDistance !== null && distance > chain.maxDistance) return null;
  const projection = projectedRadius(chain, fovY, scale);
  const thresholdScale = chain.policy.scale[tier];
  let last: number | null = null;
  for (let i = 0; i < chain.levels.length; i++) {
    const level = chain.levels[i];
    if (!level.tiers.includes(tier)) continue;
    if (distance <= switchDistance(level, projection, thresholdScale)) return i;
    last = i;
  }
  return last;
}

/**
 * The conventions of material `index` of a kit glTF (its parsed JSON): its normal map's space
 * (`extras.normalMapSpace`) and each texture's UV channel (`texCoord`), as LitMaterial names them.
 */
export function kitMaterialConventions(gltf: KitGltf, index: number): KitMaterialConventions {
  const m: NonNullable<KitGltf['materials']>[number] = gltf.materials?.[index] ?? {};
  const pbr: NonNullable<typeof m.pbrMetallicRoughness> = m.pbrMetallicRoughness ?? {};
  const channel = (info: { texCoord?: number } | undefined): UvChannelName => (info?.texCoord === 1 ? 'uv1' : 'uv0');
  return {
    name: m.name ?? '',
    normalMapSpace: m.extras?.normalMapSpace === 'object' ? 'object' : 'tangent',
    baseColorChannel: channel(pbr.baseColorTexture),
    metallicRoughnessChannel: channel(pbr.metallicRoughnessTexture),
    normalMapChannel: channel(m.normalTexture),
    occlusionChannel: channel(m.occlusionTexture),
    emissiveChannel: channel(m.emissiveTexture),
    impostor: impostorLayout(m.extras?.octahedralImpostor),
  };
}


// Presets (render-engine `StandardMaterial::{foliage_card, bark, baked_level}`, `FoliageWind::plant`):
// LitMaterial options in, LitMaterial options out.

/** Leaf and needle cards' flutter (render-engine `FoliageWind::LEAF_FLUTTER`). */
export const LEAF_FLUTTER: number = 0.03;

/** Detail repeats per UV unit on the tree kits' bark atlas (render-engine-kits `BARK_DETAIL_REPEATS`). */
export const BARK_DETAIL_REPEATS = 7 / (480 / 1024);

/** Moss on bark (render-engine `Moss::BARK`). */
export const MOSS_BARK = Object.freeze({ ...MOSS_FOREST, amount: 0.7, facing: 0.55, softness: 0.2 });

/** A kit tree or bush `height` m tall (render-engine `FoliageWind::plant`). */
export function plantWind(height: number, weights: WindWeights = 'attribute'): Required<FoliageWind> {
  return { sway: 0.018 * height, height, branch: 0.05, flutter: weights === 'attribute' ? LEAF_FLUTTER : 0, weights };
}

/** The plant's wind on its leaf cards (render-engine `FoliageWind::leaves`). */
export function leafWind<W extends FoliageWind>(wind: W): W & { flutter: number } {
  return { ...wind, flutter: LEAF_FLUTTER };
}

/** Leaf, needle and grass cards (render-engine `StandardMaterial::foliage_card`). */
export function foliageCard<T extends object>(options: T, wind: FoliageWind | null = null) {
  return {
    ...options,
    alphaMode: 'alphaToCoverage' as const,
    doubleSided: true,
    backFaceNormals: 'keep' as const,
    translucency: FOLIAGE_TRANSLUCENCY,
    cardFade: FOLIAGE_CARD_FADE,
    wind,
  };
}

/** The bark detail normal (render-engine `DetailNormal::bark`). */
export function barkDetail<X = Texture>(texture: X, uvScale: number = BARK_DETAIL_REPEATS) {
  return { texture, uvScale, strength: 2.5, fadeStart: 15, fadeEnd: 40 };
}

/** Bark in the plant's wind, with its detail and moss up close (render-engine `StandardMaterial::bark`). */
export function bark<T extends object>(options: T, wind: FoliageWind | null = null, detail: object | null = null) {
  return { ...options, wind, detailNormal: detail, moss: detail ? MOSS_BARK : null };
}

/** A level baked from full detail (render-engine `StandardMaterial::baked_level`). */
export function bakedLevel<T extends object>(options: T, channel: UvChannelName = 'uv0') {
  return { ...options, normalMapSpace: 'object' as const, normalMapChannel: channel, occlusionChannel: channel };
}

/**
 * A tree kit's material with the foliage treatment (render-engine-kits `presets::foliage`): cut-out
 * cards as foliageCard in the plant's leaf wind, the rest as bark with `barkTexture` up close. With
 * the plant's `crown` (LitMaterial's `foliageVolume`, #342: `crownVolume(kit.crown(key))` or
 * `crownFromBounds`) the cards and hulls take all of it, the bark inside (`barkTexture` given) its
 * shade alone.
 */
export function foliage<T extends { alphaMode?: string }, X = Texture>(
  options: T,
  { height, weights = 'attribute', crown = null }: { height: number; weights?: WindWeights; crown?: object | null },
  barkTexture: X | null = null,
) {
  const wind = plantWind(height, weights);
  if ((options as { impostor?: unknown }).impostor) {
    // An octahedral impostor (#388): the crown, the cards' translucency and alpha to coverage,
    // swaying whole on the main bend.
    return { ...options, alphaMode: 'alphaToCoverage' as const, translucency: FOLIAGE_TRANSLUCENCY, foliageVolume: crown, wind: { ...wind, branch: 0, flutter: 0 } };
  }
  if (options.alphaMode === 'mask' || options.alphaMode === 'alphaToCoverage') {
    return { ...foliageCard(options, leafWind(wind)), foliageVolume: crown };
  }
  const inside: object | null = crown && barkTexture ? { ...crown, nearShare: 0, farShare: 0, sheen: [0, 0, 0] } : crown;
  return { ...bark(options, wind, barkTexture ? barkDetail(barkTexture) : null), foliageVolume: inside };
}
