import { MOSS_FOREST, WETNESS_SOAKED } from './surface-detail.js';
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
    source?: {
        kind?: unknown;
    };
    attachments?: KitManifestAsset[];
    resources?: {
        path: string;
    }[];
}
/** A kit's parsed `manifest.json`. */
export interface KitManifest {
    assets?: KitManifestAsset[];
}
/** A descriptor's LOD policy (`lodPolicy`, else `lodSelection`). */
export interface KitLodPolicySource {
    referenceFovYDegrees?: unknown;
    tiers?: Partial<Record<LodTier, {
        minScreenSizeScale?: unknown;
        resolution?: unknown;
    }>>;
}
/** A level of a descriptor's LOD chain. */
export interface KitLodLevelSource {
    level?: string;
    variant: string;
    triangles?: number;
    minScreenSize?: number;
    referenceMaxDistance?: number;
    tiers?: unknown;
    silhouette?: {
        iou?: number;
    };
}
/** A descriptor's LOD chain (`lodChain`, else `lods`). */
export interface KitLodChainSource {
    levels?: KitLodLevelSource[];
    boundingSphere?: {
        center?: unknown;
        radius?: unknown;
    };
}
/** A descriptor's surface detail for one material (`surface-detail-fields-v1`). */
export interface KitSurfaceDetailSource {
    detailNormal?: {
        map?: unknown;
        key?: unknown;
        uvScale?: number;
        strength?: number;
        fadeStart?: number;
        fadeEnd?: number;
    };
    moss?: Partial<typeof MOSS_FOREST> & {
        mask?: unknown;
    };
    wetness?: Partial<typeof WETNESS_SOAKED> & {
        mask?: unknown;
    };
}
/** A kit's parsed descriptor attachment, as far as the reader reads it. */
export interface KitDescriptor {
    lodPolicy?: KitLodPolicySource;
    lodSelection?: KitLodPolicySource;
    surfaceDetail?: {
        materials?: Record<string, KitSurfaceDetailSource | undefined>;
    };
    [field: string]: unknown;
}
/** A descriptor's entry for one key (`Kit.piece`). */
export interface KitPiece {
    key?: string;
    kind?: unknown;
    individual?: number;
    crown?: {
        center?: unknown;
        radii?: unknown;
    };
    lodChain?: KitLodChainSource;
    lods?: KitLodChainSource;
    lodBake?: {
        levels?: {
            level: string;
            variant: string;
        }[];
    };
    maxDistance?: number;
    surfaceDetail?: Record<string, {
        uvScale?: number;
    } | undefined>;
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
    detailNormal: {
        uvScale: number;
        strength: number;
        fadeStart: number;
        fadeEnd: number;
    };
    moss: (Omit<typeof MOSS_FOREST, 'mask'> & {
        mask: string | null;
    }) | null;
    wetness: (Omit<typeof WETNESS_SOAKED, 'mask' | 'height'> & {
        mask: string | null;
        height: null;
    }) | null;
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
        extras?: {
            normalMapSpace?: unknown;
            octahedralImpostor?: unknown;
        };
        pbrMetallicRoughness?: {
            baseColorTexture?: {
                texCoord?: number;
            };
            metallicRoughnessTexture?: {
                texCoord?: number;
            };
        };
        normalTexture?: {
            texCoord?: number;
        };
        occlusionTexture?: {
            texCoord?: number;
        };
        emissiveTexture?: {
            texCoord?: number;
        };
    }[];
}
/** asset-tooling's hardware tiers (`LOD_TIERS`), finest first. */
export declare const LOD_TIERS: readonly LodTier[];
/** The LOD policy where a descriptor states none: `LOD_TIERS` at the 60° reference. */
export declare const DEFAULT_LOD_POLICY: Readonly<LodPolicy>;
/** One kit: its manifest (`manifest.json`, parsed) and its descriptor attachment (parsed, or null). */
export declare class Kit {
    /** The kit-relative files to fetch beside `manifest.json` before constructing a Kit. */
    static descriptorPaths(manifest: KitManifest): string[];
    /** key → variant → { scene, resources } */
    entries: Map<string, Map<string, {
        scene: string;
        resources: string[];
    }>>;
    readonly descriptor: KitDescriptor | null;
    readonly policy: LodPolicy;
    constructor(manifest: KitManifest, descriptor?: KitDescriptor | null);
    /** Every entry key, sorted. */
    keys(): string[];
    /** The variants `key` ships in, sorted. */
    variants(key: string): string[];
    has(key: string, variant: string): boolean;
    /** The kit-relative glTF of `key` in `variant`, or null. */
    scenePath(key: string, variant: string): string | null;
    /** The kit-relative files `key` in `variant` reads: its glTF, buffers and images. */
    filesOf(key: string, variant: string): string[];
    /** The descriptor's entry for `key`: in `assets` or any other list of keyed entries. */
    piece(key: string): KitPiece | null;
    /** `key` and every `<key>-<n>` the kit ships: the individuals of its species, in order. */
    individuals(key: string): string[];
    /** The descriptor's species (entries' `kind`), each with its keys, individual 1 first. */
    species(): Record<string, string[]>;
    /** A tree's crown ellipsoid ({ center, radii }, the piece's frame), or null. */
    crown(key: string): {
        center: Vec3;
        radii: Vec3;
    } | null;
    /** `key`'s octahedral impostor's layout (its descriptor entry's `impostor`, #388), or null. */
    impostor(key: string): OctahedralImpostor | null;
    /** `key`'s mesh levels as the manifest ships them: default, lod1, …, impostor. */
    lodVariants(key: string): string[];
    /**
     * `key`'s LOD chain from the descriptor (`lodChain`, else `lods`), each level with its baked
     * variant (`lodBake.levels`, else `<variant>.baked` in the manifest); null when it declares none.
     */
    lodChain(key: string): LodChain | null;
    /**
     * The descriptor's surface detail for `material` (`surface-detail-fields-v1`), at `key`'s own
     * UV scale where its entry gives one: LitMaterial's `detailNormal` (without its texture),
     * `moss` and `wetness`, and the map's name and swatch key; null without.
     */
    surfaceDetail(material: string, key?: string | null): SurfaceDetailFields | null;
}
/** The projected size the LOD rule compares: bounding-sphere diameter over viewport height. */
export declare function screenSize(chain: LodChain, distance: number, { fovY, scale }: {
    fovY: number;
    scale?: number;
}): number;
/** The levels `tier` draws, finest first (indices into chain.levels). */
export declare function tierLevels(chain: LodChain, tier: LodTier): number[];
/** Where level `index` ends on the view's tier (m). Its last eligible level extends to maxDistance or infinity. */
export declare function levelEnd(chain: LodChain, index: number, { tier, fovY, scale }?: LodView): number;
/** Each of the tier's levels with where it ends: [[index, metres], …], finest first. */
export declare function lodSwitches(chain: LodChain, { tier, fovY, scale }?: LodView): [number, number][];
/** The level drawn at `distance` (an index into chain.levels), or null beyond its maxDistance. */
export declare function selectLevel(chain: LodChain, distance: number, { tier, fovY, scale }?: LodView): number | null;
/**
 * The conventions of material `index` of a kit glTF (its parsed JSON): its normal map's space
 * (`extras.normalMapSpace`) and each texture's UV channel (`texCoord`), as LitMaterial names them.
 */
export declare function kitMaterialConventions(gltf: KitGltf, index: number): KitMaterialConventions;
/** Leaf and needle cards' flutter (render-engine `FoliageWind::LEAF_FLUTTER`). */
export declare const LEAF_FLUTTER: number;
/** Detail repeats per UV unit on the tree kits' bark atlas (render-engine-kits `BARK_DETAIL_REPEATS`). */
export declare const BARK_DETAIL_REPEATS: number;
/** Moss on bark (render-engine `Moss::BARK`). */
export declare const MOSS_BARK: Readonly<{
    color: readonly [number, number, number];
    perceptualRoughness: number;
    flatten: number;
    mask: import("./surface-detail.js").SurfaceMask;
    amount: 0.7;
    facing: 0.55;
    softness: 0.2;
}>;
/** A kit tree or bush `height` m tall (render-engine `FoliageWind::plant`). */
export declare function plantWind(height: number, weights?: WindWeights): Required<FoliageWind>;
/** The plant's wind on its leaf cards (render-engine `FoliageWind::leaves`). */
export declare function leafWind<W extends FoliageWind>(wind: W): W & {
    flutter: number;
};
/** Leaf, needle and grass cards (render-engine `StandardMaterial::foliage_card`). */
export declare function foliageCard<T extends object>(options: T, wind?: FoliageWind | null): T & {
    alphaMode: 'alphaToCoverage';
    doubleSided: boolean;
    backFaceNormals: 'keep';
    translucency: Readonly<import("./index.js").Translucency>;
    cardFade: Readonly<import("./index.js").CardFade>;
    wind: FoliageWind | null;
};
/** The bark detail normal (render-engine `DetailNormal::bark`). */
export declare function barkDetail<X = Texture>(texture: X, uvScale?: number): {
    texture: X;
    uvScale: number;
    strength: number;
    fadeStart: number;
    fadeEnd: number;
};
/** Bark in the plant's wind, with its detail and moss up close (render-engine `StandardMaterial::bark`). */
export declare function bark<T extends object>(options: T, wind?: FoliageWind | null, detail?: object | null): T & {
    wind: FoliageWind | null;
    detailNormal: object | null;
    moss: Readonly<{
        color: readonly [number, number, number];
        perceptualRoughness: number;
        flatten: number;
        mask: import("./surface-detail.js").SurfaceMask;
        amount: 0.7;
        facing: 0.55;
        softness: 0.2;
    }> | null;
};
/** A level baked from full detail (render-engine `StandardMaterial::baked_level`). */
export declare function bakedLevel<T extends object>(options: T, channel?: UvChannelName): T & {
    normalMapSpace: 'object';
    normalMapChannel: UvChannelName;
    occlusionChannel: UvChannelName;
};
/**
 * A tree kit's material with the foliage treatment (render-engine-kits `presets::foliage`): cut-out
 * cards as foliageCard in the plant's leaf wind, the rest as bark with `barkTexture` up close. With
 * the plant's `crown` (LitMaterial's `foliageVolume`, #342: `crownVolume(kit.crown(key))` or
 * `crownFromBounds`) the cards and hulls take all of it, the bark inside (`barkTexture` given) its
 * shade alone.
 */
export declare function foliage<T extends {
    alphaMode?: string;
}, X = Texture>(options: T, { height, weights, crown }: {
    height: number;
    weights?: WindWeights;
    crown?: object | null;
}, barkTexture?: X | null): (T & {
    alphaMode: 'alphaToCoverage';
    translucency: Readonly<import("./index.js").Translucency>;
    foliageVolume: object | null;
    wind: {
        sway: number;
        height: number;
        weights: WindWeights;
        branch: number;
        flutter: number;
    };
}) | (T & {
    alphaMode: 'alphaToCoverage';
    doubleSided: boolean;
    backFaceNormals: 'keep';
    translucency: Readonly<import("./index.js").Translucency>;
    cardFade: Readonly<import("./index.js").CardFade>;
    wind: FoliageWind | null;
    foliageVolume: object | null;
}) | (T & {
    wind: FoliageWind | null;
    detailNormal: object | null;
    moss: Readonly<{
        color: readonly [number, number, number];
        perceptualRoughness: number;
        flatten: number;
        mask: import("./surface-detail.js").SurfaceMask;
        amount: 0.7;
        facing: 0.55;
        softness: 0.2;
    }> | null;
    foliageVolume: object | null;
});
