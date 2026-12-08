import type {
  BufferGeometry,
  CubeTexture,
  Data3DTexture,
  DataTexture,
  Material,
  Object3D,
  PerspectiveCamera,
  Scene,
  ShaderMaterial,
  Texture,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three';

export * from './backend.js';
export * from './particles.js';
export * from './wear.js';
export * from './surface-detail.js';
export * from './foliage-volume.js';
export * from './sampling.js';
export * from './grading.js';
export * from './wind.js';
export * from './height-fog.js';
export * from './grass.js';

export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];

/** Bevy `CascadeShadowConfigBuilder` and the sun's shadow biases. */
export interface SunShadows {
  numCascades: number;
  minDistance: number;
  firstCascadeFarBound: number;
  maxDistance: number;
  overlapProportion: number;
  /** World-space offset towards the light (m). */
  depthBias: number;
  /** Offset along the surface normal, in shadow texels. */
  normalBias: number;
}

export const DEFAULT_SUN_SHADOWS: Readonly<SunShadows>;
export function singleCascade(maxDistance: number): SunShadows;
export function farBounds(shadows: SunShadows): number[];
export function cascadeRanges(shadows: SunShadows): [number, number][];
export function fitCascade(
  near: number,
  far: number,
  mapSize: number,
  sunDirection: Vec3,
  fovY: number,
  aspect: number,
  worldFromView: ArrayLike<number>,
  /** Share of the diameter added on every side, in whole metres (default 0, Bevy's fit). */
  marginProportion?: number,
): Cascade;

/** One fitted sun cascade (`fitCascade`). */
export interface Cascade {
  clipFromWorld: number[];
  cascadeFromWorld: number[];
  texelSize: number;
  diameter: number;
  depthRange: number;
}

/**
 * Whether the view slice `near..far` lies inside `cascade` with `marginTexels` (default 8) of its
 * texels to spare on every side.
 */
export function sliceInside(
  cascade: Cascade,
  near: number,
  far: number,
  fovY: number,
  aspect: number,
  worldFromView: ArrayLike<number>,
  mapSize: number,
  marginTexels?: number,
): boolean;

/** Share of a staggered cascade's diameter added on every side. */
export const STAGGER_MARGIN: number;

/**
 * Which sun cascades a frame redraws (`Lighting.cascadeUpdateIntervals`): cascade `i` with interval
 * `n > 1` on frames where `(frame + i) % n === 0`, keeping its map and matrices in between unless
 * the view slice leaves it or the sun turns more than half a degree.
 */
export class StaggeredCascades {
  reset(): void;
  update(frame: {
    shadows: SunShadows;
    mapSize: number;
    sunDirection: Vec3;
    fovY: number;
    aspect: number;
    worldFromView: ArrayLike<number>;
    intervals?: readonly number[];
    scene?: unknown;
    peek?: boolean;
  }): (Cascade & { far: number; redraw: boolean })[];
}

/** Bevy `DirectionalLight`. */
export interface Sun {
  /** Direction the light travels. */
  direction: Vec3;
  /** Linear RGB. */
  color: Vec3;
  /** Lux. */
  illuminance: number;
  shadows: SunShadows | null;
}

/** An unshadowed directional light: the moon (Bevy `DirectionalLight` without shadow maps). */
export interface Moon {
  /** Direction the light travels. */
  direction: Vec3;
  /** Linear RGB. */
  color: Vec3;
  /** Lux. */
  illuminance: number;
}

/** Bevy `lux::RAW_SUNLIGHT`: sunlight above the atmosphere, the sun's illuminance under a sky. */
export const RAW_SUNLIGHT: number;

/** The visible disc of a directional light in the sky (Bevy `SunDisk`). */
export interface SunDiskValue {
  /** Angular diameter in radians. */
  angularSize: number;
  /** Brightness multiplier; 0 hides the disc. */
  intensity: number;
}
export const SunDisk: {
  readonly EARTH: Readonly<SunDiskValue>;
  readonly MOON: Readonly<SunDiskValue>;
  readonly OFF: Readonly<SunDiskValue>;
};

/**
 * Bevy's physically based atmosphere (`Atmosphere::earth`, Hillaire's LUTs) with the sun and moon
 * discs (render-engine `Sky`).
 */
export interface Sky {
  /** Average albedo of the planet's surface, for light reflected into the sky. */
  groundAlbedo: Vec3;
  sunDisk: SunDiskValue;
  moonDisk: SunDiskValue;
  /**
   * Ambient and reflected light from the sky, filtered like Bevy's
   * `GeneratedEnvironmentMapLight` (cd/m² scale) when the sun, moon, ground albedo or camera altitude
   * changed (Bevy filters every frame); null leaves it to `ambient` and `environment`.
   */
  environmentIntensity: number | null;
}

/**
 * How far the inputs of the sky's LUTs may drift before they are drawn again
 * (`Lighting.skyReuse`): the sun's or moon's turn (radians) and the camera's move (metres) for the
 * sky-view LUT, and also the camera's turn (radians) for the aerial-view LUT. 0 redraws on any
 * change.
 */
export interface SkyReuse {
  lightTurn: number;
  cameraMove: number;
  cameraTurn: number;
}
/** No reuse beyond unchanged inputs: every tolerance 0. */
export const NO_SKY_REUSE: Readonly<SkyReuse>;

/** render-engine `Sky::default()`. */
export const DEFAULT_SKY: Readonly<Sky>;

/** Sun and moon directions for a time of day (render-engine `DayCycle`); directions point towards the light. */
export class DayCycle {
  constructor(options?: { noonElevation?: number; moonLagHours?: number });
  /** Radians above the horizon at noon (default 60°). */
  noonElevation: number;
  /** Hours the moon trails the sun (default 12). */
  moonLagHours: number;
  toSun(hours: number): Vec3;
  toMoon(hours: number): Vec3;
  /** The hour between noon and midnight at which the sun stands `elevation` radians above the horizon. */
  afternoonHour(elevation: number): number;
}

/** Shadows of a point or spot light (Bevy `shadow_depth_bias`, `shadow_normal_bias`, `shadow_map_near_z`, `soft_shadows_enabled`). */
export interface LightShadows {
  /** World-space offset towards the light (m). */
  depthBias: number;
  /** Offset along the surface normal, in shadow texels. */
  normalBias: number;
  /** Near plane of the shadow projection (m); casters closer to the light cast nothing. */
  nearZ: number;
  /** Percentage-closer soft shadows with a penumbra from the light's radius (Bevy PCSS); otherwise `Lighting.shadowFilter`. */
  soft: boolean;
}

/** Bevy's `PointLight` shadow defaults. */
export const POINT_LIGHT_SHADOWS: Readonly<LightShadows>;
/** Bevy's `SpotLight` shadow defaults. */
export const SPOT_LIGHT_SHADOWS: Readonly<LightShadows>;

/** Bevy `PointLight`. */
export interface PointLight {
  position: Vec3;
  /** Linear RGB. */
  color: Vec3;
  /** Luminous power, lumens. */
  intensity: number;
  /** Distance where the light has faded out (m; Bevy's smooth window over 1/d²). */
  range: number;
  /** Radius of the light's sphere (m): widens highlights and soft-shadow penumbrae. */
  radius?: number;
  /** Cube-map shadows, or null for none. At most 4 shadowed point lights per frame. */
  shadows: LightShadows | null;
}

/** Bevy `SpotLight`. Shadows: a perspective map at `Lighting.shadowMapSize`, at most 4 per frame. */
export interface SpotLight extends PointLight {
  /** Direction the light points. */
  direction: Vec3;
  /** Radians off the axis where the falloff starts. */
  innerAngle: number;
  /** Radians off the axis where the light ends (below π/2). */
  outerAngle: number;
}

/** Bevy `GlobalAmbientLight`. */
export interface Ambient {
  color: Vec3;
  /** cd/m². */
  brightness: number;
}

/** Bevy `EnvironmentMapLight`: prefiltered cube maps from `loadCubemap`. */
export interface EnvironmentMap {
  diffuse: CubeTexture;
  specular: CubeTexture;
  /** cd/m² scale. */
  intensity: number;
}

export type FogFalloffValue =
  | { type: 'linear'; start: number; end: number }
  | { type: 'exponential'; density: number }
  | { type: 'exponentialSquared'; density: number }
  | { type: 'atmospheric'; extinction: Vec3; inscattering: Vec3 };

export const KOSCHMIEDER_CONTRAST_THRESHOLD: number;
export const FogFalloff: {
  linear(start: number, end: number): FogFalloffValue;
  exponential(density: number): FogFalloffValue;
  exponentialSquared(density: number): FogFalloffValue;
  atmospheric(extinction: Vec3, inscattering: Vec3): FogFalloffValue;
  fromVisibility(visibility: number): FogFalloffValue;
  fromVisibilitySquared(visibility: number): FogFalloffValue;
  fromVisibilityColors(visibility: number, extinction: Vec4, inscattering: Vec4): FogFalloffValue;
};

/** Bevy `DistanceFog`. */
export interface Fog {
  /** Linear RGBA; alpha scales how much fog is blended in. */
  color: Vec4;
  /** Sun inscattering colour, alpha its strength (0 = off). */
  directionalLightColor?: Vec4;
  directionalLightExponent?: number;
  falloff: FogFalloffValue;
}

export type ToneMapping = 'tonyMcMapface' | 'agx' | 'acesFitted';
export type ShadowFilter = 'gaussian' | 'hardware2x2';

export interface ToneMappingLuts {
  tonyMcMapface: Data3DTexture;
  agx: Data3DTexture;
}

export function exposureFromEv100(ev100: number): number;
/**
 * Whether `object` casts no shadow in any view (Bevy's `NotShadowCaster`): set
 * `object.userData.notShadowCaster = true`. Per object, not inherited by its children.
 */
export function notShadowCaster(object: Object3D): boolean;
/**
 * How many sun cascades, nearest first, `object` casts into: `object.userData.shadowCascades` (a
 * whole number from 0), or `Infinity` (all) when unset. Per object, not inherited by its children;
 * spot and point views ignore it.
 */
export function shadowCascades(object: Object3D): number;
/**
 * The geometry `object` casts with into sun cascade `cascade` (default 0; spot and point views take
 * 0): `object.userData.shadowGeometry`, one `BufferGeometry` or one per cascade (the last for later
 * cascades), else its own. A proxy keeps the attributes the shadow pass reads (positions, skin
 * joints and weights, UVs for alpha-masked materials). Per object, not inherited by its children.
 */
export function shadowGeometry(object: Object3D, cascade?: number): BufferGeometry;
/**
 * The world radius `Lighting.minCasterTexels` compares for `object`: its geometry's bounding
 * sphere times its largest world scale; `Infinity` for batched and instanced meshes (instances are
 * culled one by one) and objects without geometry.
 */
export function casterRadius(object: Object3D): number;
export function decodeKtx2(bytes: Uint8Array): Promise<{
  vkFormat: number;
  faceCount: number;
  levels: { width: number; height: number; depth: number; faces: (Uint32Array | Uint16Array)[] }[];
}>;
export function loadLut(url: string): Promise<Data3DTexture>;
export function loadCubemap(url: string): Promise<CubeTexture>;
export function loadToneMappingLuts(urls?: { tonyMcMapface?: string; agx?: string }): Promise<ToneMappingLuts>;

export type AddressMode = 'repeat' | 'clampToEdge' | 'mirrorRepeat';
export type FilterMode = 'linear' | 'nearest';

/** How a texture is sampled (glTF `sampler`, render-engine `Sampler`). */
export interface Sampler {
  addressModeU: AddressMode;
  addressModeV: AddressMode;
  magFilter: FilterMode;
  minFilter: FilterMode;
  mipmapFilter: FilterMode;
  /**
   * Anisotropic filtering, 1 to 16 (render-engine#262); `null` or absent follows the page's level
   * (`textureFromData`'s `anisotropy`, `applyTextureQuality`). Needs linear filters.
   */
  anisotropyClamp?: number | null;
}

/** Geometric specular anti-aliasing's defaults (render-engine `SpecularAntiAliasing::default`). */
export const SPECULAR_AA_DEFAULTS: Readonly<{ variance: number; threshold: number }>;
/** The perceptual roughness it shades with (render-engine `SpecularAntiAliasing::roughness`). */
export function specularAntiAliasingRoughness(
  perceptualRoughness: number,
  normalChange: number,
  params?: { variance: number; threshold: number },
): number;

/** glTF's default: repeat, trilinear, the page's anisotropy. */
export const DEFAULT_SAMPLER: Readonly<Sampler>;

/** The anisotropy `sampler` samples at under the page's `level` (render-engine `Sampler::anisotropy`). */
export function samplerAnisotropy(sampler: Sampler, level?: number): number;

/**
 * A material texture as render-engine uploads one (`TextureData`): RGBA8 texels, level 0 first,
 * each level half the previous one (one level: no mipmaps, none generated). `srgb` for base
 * colour and emissive, linear for normal, metallic-roughness and occlusion. Rows run top-down
 * from v = 0, as in glTF.
 */
export function textureFromData(data: {
  width: number;
  height: number;
  srgb: boolean;
  levels: Uint8Array[];
  sampler?: Sampler;
  /** The page's texture anisotropy, which a sampler without `anisotropyClamp` follows (default 1). */
  anisotropy?: number;
}): DataTexture;

/**
 * Bevy `AlphaMode`. 'alphaToCoverage' (#276): the alpha, sharpened around 0.5, sets the coverage
 * of the multisampled main pass (`Lighting`'s target has 4 samples); shadows cut out at 0.05.
 */
export type AlphaMode = 'opaque' | 'mask' | 'blend' | 'alphaToCoverage';

export interface LitMaterialParameters {
  /** Linear RGB (glTF `baseColorFactor`). */
  baseColor?: Vec3;
  alpha?: number;
  metallic?: number;
  perceptualRoughness?: number;
  /** Dielectric specular reflectance, 0.5 = 4% F0. */
  reflectance?: number;
  /** Emissive radiance, cd/m². */
  emissive?: Vec3;
  /** sRGB colour texture; its alpha feeds `alphaMode`. Textures sample the mesh's `uv` (TEXCOORD_0). */
  baseColorTexture?: Texture | null;
  /** sRGB, multiplies `emissive`. */
  emissiveTexture?: Texture | null;
  /** Linear; green scales roughness, blue scales metallic (glTF). */
  metallicRoughnessTexture?: Texture | null;
  /** Linear tangent-space normal map (OpenGL convention, +Y up); needs the mesh's MikkTSpace `tangent` attribute. */
  normalMapTexture?: Texture | null;
  /** Linear; red darkens ambient and environment diffuse light. */
  occlusionTexture?: Texture | null;
  /**
   * The UV set each texture reads (render-engine `UvChannel`, #337; Bevy's `*_channel`, glTF's
   * `texCoord`): 'uv0' (default, the mesh's `uv`) or 'uv1' (its `uv1`, TEXCOORD_1), so a map baked
   * onto unique UVs (normal, occlusion) sits beside colour textures that tile on the first set. A
   * geometry without `uv1` reads `uv` there, as Bevy does. A world-mapped `sampling` maps only the
   * textures on 'uv0'. A tangent-space normal map on 'uv1' turns along the mesh's tangents, which
   * follow `uv`: right where the two sets run the same way; an object-space one needs none.
   */
  baseColorChannel?: UvChannel;
  emissiveChannel?: UvChannel;
  metallicRoughnessChannel?: UvChannel;
  normalMapChannel?: UvChannel;
  occlusionChannel?: UvChannel;
  /**
   * 'opaque' (default); 'mask': fragments and shadows cut out below `alphaCutoff`; 'blend':
   * straight alpha, drawn after opaque and masked meshes from back to front by object origin,
   * without depth writes, shadows cut out below 0.05.
   */
  alphaMode?: AlphaMode;
  /** glTF `alphaCutoff` for 'mask' (default 0.5). */
  alphaCutoff?: number;
  /** Draws back faces too, with the normal flipped (glTF `doubleSided`). */
  doubleSided?: boolean;
  /**
   * How a double-sided material's back faces shade (render-engine `BackFaceNormals`, #278):
   * 'flip' (default, Bevy), 'keep' the authored normal (foliage cards), or 'mirror' it through
   * the face's plane.
   */
  backFaceNormals?: BackFaceNormals;
  /**
   * How `normalMapTexture` encodes its normals (render-engine `NormalMapSpace`, #329): 'tangent'
   * (default, glTF) or 'object', the mesh's own normal turned by the object's normal matrix: no
   * tangents needed, for levels of detail baked onto unique UVs and for terrain. Rigid meshes.
   */
  normalMapSpace?: NormalMapSpace;
  /** Outputs the base colour as is, without lighting or exposure (glTF `KHR_materials_unlit`). */
  unlit?: boolean;
  /** Ages the material from a wear mask (#215); none by default. */
  wear?: import('./wear.js').Wear | null;
  /** Non-repetitive sampling (#263): world mapping, hex tiling, macro variation; none by default. */
  sampling?: import('./sampling.js').Sampling | null;
  /**
   * Geometric specular anti-aliasing (render-engine `SpecularAntiAliasing`, #264): widens the
   * specular lobe where the shading normal varies within a pixel. `true` for the defaults; none by
   * default.
   */
  specularAntiAliasing?: boolean | { variance?: number; threshold?: number } | null;
  /**
   * Per-instance dither fade (render-engine `Appearance::fade`, #277): reads the geometry's
   * `instanceFade` attribute (an `InstancedBufferAttribute` of one float per instance, −1..=1; 1
   * where the mesh has none). `t` keeps that share of pixels, `t − 1` exactly the complement;
   * blended materials multiply alpha by `|fade|`. Shadows draw whole. The per-instance tint is
   * three's `InstancedMesh.setColorAt`. Off by default.
   */
  instanceFade?: boolean;
  /**
   * Moves its vertices in `Lighting.wind` (render-engine `FoliageWind`, #273), shadows included; none
   * by default. `weights: 'attribute'` reads the geometry's `_wind` attribute (#312).
   */
  wind?: import('./wind.js').FoliageWind | null;
  /**
   * Thin-surface translucency (render-engine `Translucency`, #274): Bevy's diffuse transmission
   * lobe (lit by every light through the shadow maps, the ambient and the environment) plus an
   * optional forward scatter towards the sun. `true` for `TRANSLUCENCY_DEFAULTS`; none by default.
   */
  translucency?: boolean | Partial<Translucency> | null;
  /**
   * Edge-on card fade (render-engine `CardFade`, #299): a 'mask' or 'alphaToCoverage' card keeps
   * its coverage while the |cos| between its face (the triangle's own, from screen derivatives)
   * and the view is above `start` and has none below `end`, so leaf cards never show as slivers.
   * Shadows keep the whole card; other alpha modes ignore it. `true` for `FOLIAGE_CARD_FADE`;
   * none by default.
   */
  cardFade?: boolean | Partial<CardFade> | null;
  /**
   * A tiling detail normal map over the shading normal, fading out with distance (render-engine
   * `DetailNormal`, #314); none by default.
   */
  detailNormal?: import('./surface-detail.js').DetailNormal | null;
  /** Moss on up-facing surfaces (render-engine `Moss`, #314); `true` for `MOSS_FOREST`; none by default. */
  moss?: boolean | Partial<import('./surface-detail.js').Moss> | null;
  /** Wet darkening and smoothing (render-engine `Wetness`, #314); `true` for `WETNESS_SOAKED`; none by default. */
  wetness?: boolean | Partial<import('./surface-detail.js').Wetness> | null;
  /** The mask 'texture.*' moss and wetness masks read (as data, at `surfaceMaskChannel`). */
  surfaceMaskTexture?: Texture | null;
  /** The UV set `surfaceMaskTexture` reads (#337): 'uv1' for a mask baked from the source mesh. */
  surfaceMaskChannel?: UvChannel;
  /**
   * The crown its leaves fill (render-engine `FoliageVolume`, #342): `{ centre, radii }` in the
   * object's frame and any of `CROWN_DEFAULTS`' fields (`crownFromBounds(min, max)` fits one).
   * Crown normals by distance, interior shade, the sun's way through the crown and a leaf sheen;
   * none by default.
   */
  foliageVolume?: (Partial<import('./foliage-volume.js').FoliageVolume> &
    Pick<import('./foliage-volume.js').FoliageVolume, 'centre' | 'radii'>) | null;
}

/** LitMaterial's edge-on card fade (render-engine `CardFade`, #299). */
export interface CardFade {
  /** |cos| between face and view below which the card starts to fade. */
  start: number;
  /** |cos| below which it is gone (at most `start`). */
  end: number;
}
/** Leaf cards (render-engine `CardFade::FOLIAGE`): whole down to about 70° from facing, gone at about 84°. */
export const FOLIAGE_CARD_FADE: Readonly<CardFade>;
/** The coverage a card fade keeps at `facing`, the |cos| between face and view (render-engine `card_fade`). */
export function cardFadeCoverage(facing: number, fade?: CardFade): number;

/** LitMaterial translucency (render-engine `Translucency`, #274). */
export interface Translucency {
  /** Share of the diffuse light transmitted, 0 to 1 (Bevy `diffuse_transmission`). */
  diffuseTransmission: number;
  /** How far behind the surface the back lobe lies (m; Bevy `thickness`). */
  thickness: number;
  /** Forward scatter towards a sun behind the leaf (0: Bevy's lobe). */
  forwardScatter: number;
  /** Its tightness (1 or more). */
  forwardScatterExponent: number;
}
export const TRANSLUCENCY_DEFAULTS: Readonly<Translucency>;
export const FOLIAGE_TRANSLUCENCY: Readonly<Translucency>;

/**
 * Bevy `StandardMaterial` (the glTF core subset render-engine covers), shaded by `Lighting`. The
 * mesh's `color` attribute (glTF `COLOR_0`) multiplies the base colour. On a `SkinnedMesh` it
 * skins on the GPU like the engine (four influences, linear blend), shadows included. On an
 * `InstancedMesh` each instance takes its `instanceMatrix` and its linear `instanceColor`
 * (`setColorAt`) times the base colour, shadows included; on a `BatchedMesh` likewise each
 * instance its matrix and linear colour, culled per view by three. Parameters are fixed at
 * construction.
 *
 * Shadow culling: in each sun cascade and light view an `InstancedMesh` draws nothing when no
 * instance's bounding sphere (`geometry.boundingSphere` through the instance) meets the view's
 * frustum, whatever its `frustumCulled`, and one with at least 64 instances draws only those
 * that meet it. The spheres are recomputed when the world matrix, the geometry,
 * `instanceMatrix` (its version) or `count` change; recompute the geometry's sphere after editing
 * its positions.
 */
export class LitMaterial extends ShaderMaterial {
  constructor(parameters?: LitMaterialParameters);
  /** The LitMaterial for a material three's GLTFLoader made (standard, physical or unlit basic). */
  static fromGltf(material: Material): LitMaterial;
  readonly isLitMaterial: true;
  readonly alphaMode: AlphaMode;
  readonly doubleSided: boolean;
  readonly backFaceNormals: BackFaceNormals;
  readonly normalMapSpace: NormalMapSpace;
  /** Each bound texture's UV set (#337), by its parameter name. */
  readonly uvChannels: Readonly<Partial<Record<'baseColorTexture' | 'emissiveTexture' | 'metallicRoughnessTexture' | 'occlusionTexture' | 'normalMapTexture' | 'surfaceMaskTexture', UvChannel>>>;
  readonly unlit: boolean;
  /** The wear mask's kind, or null without wear. */
  readonly wearKind: import('./wear.js').WearKind | null;
  /** The resolved sampling, or null when plain. */
  readonly sampling: ReturnType<typeof import('./sampling.js').resolveSampling>;
  /** The specular anti-aliasing parameters, or null without it. */
  readonly specularAntiAliasing: { variance: number; threshold: number } | null;
  /** Whether it reads the per-instance `instanceFade` attribute. */
  readonly instanceFade: boolean;
  /** The resolved wind response, or null. */
  readonly wind: Readonly<Required<import('./wind.js').FoliageWind>> | null;
  /** The resolved translucency, or null without it. */
  readonly translucency: Readonly<Translucency> | null;
  /** The resolved card fade, or null without it (or for an opaque or blended material). */
  readonly cardFade: Readonly<CardFade> | null;
  /** The resolved detail normal (#314), or null without it. */
  readonly detailNormal: ReturnType<typeof import('./surface-detail.js').resolveSurfaceDetail>['detailNormal'];
  /** The resolved moss (#314), or null without it. */
  readonly moss: ReturnType<typeof import('./surface-detail.js').resolveSurfaceDetail>['moss'];
  /** The resolved wetness (#314), or null without it; `uniforms.wetness.value.x` is its amount. */
  readonly wetness: ReturnType<typeof import('./surface-detail.js').resolveSurfaceDetail>['wetness'];
  /** The resolved crown volume (#342), or null without it. */
  readonly foliageVolume: Readonly<import('./foliage-volume.js').FoliageVolume> | null;
}

/** A double-sided LitMaterial's back-face normals (render-engine `BackFaceNormals`, #278). */
export type BackFaceNormals = 'flip' | 'keep' | 'mirror';
export type NormalMapSpace = 'tangent' | 'object';
/** The UV set a texture reads (render-engine `UvChannel`, #337). */
export type UvChannel = 'uv0' | 'uv1';

/** Whether a pixel of an instance at `fade` is drawn by its dither value `noise` in [0, 1) (render-engine `world::fade_keeps`). */
export function fadeKeeps(fade: number, noise: number): boolean;

/** Which plane a WaterMaterial's ripples and current live in (render-engine `FlowSpace`). */
export type FlowSpace = 'world' | 'uv';

/** WaterMaterial's parameters (render-engine `WaterMaterial`); every one defaults to `DEFAULT_WATER`'s. */
export interface WaterParameters {
  /** Beer–Lambert absorption per metre, linear RGB. */
  absorption?: Vec3;
  /** Linear albedo the water body scatters back: the colour deep water tends to. */
  scattering?: Vec3;
  /** The current in m/s, in `flowSpace`'s plane (world x/z, or uv authored in metres); [0, 0] still. */
  flow?: [number, number];
  flowSpace?: FlowSpace;
  /** Wavelength of the larger ripples in metres (the smaller are 0.31 of it). */
  rippleScale?: number;
  /** Slope of the ripples (0 a mirror). */
  rippleStrength?: number;
  /** How fast the two ripple scales drift apart on top of the current (m/s). */
  rippleDrift?: number;
  perceptualRoughness?: number;
  /** How far ripples bend the view of the bed (fraction of the frame height per unit tilt and metre); 0 off. */
  refraction?: number;
  /** Vertical depth (m) assumed where nothing is drawn behind the surface, times the vertex colour alpha. */
  fallbackDepth?: number;
  /** Slope of the small directional waves (render-engine#229); 0 off. */
  waves?: number;
  /** The longest wavelet's wavelength in metres (0.02 to 8). */
  waveLength?: number;
  /** Which way the waves travel in the flow plane; [0, 0] with the current. */
  waveDirection?: [number, number];
  /** How much of the surface foam may cover near shores and stones (0 off, at most 1). */
  foam?: number;
  /** The water depth (m) under which foam forms. */
  foamDepth?: number;
  /** How far (m) from where the water meets the bed foam reaches. */
  foamWidth?: number;
  /** Contrast of the sun's caustics on the visible bed (0 off, at most 1). */
  caustics?: number;
  /** The caustic network's cell size in metres. */
  causticScale?: number;
  /** Reads the vertex colour: r the local current as a factor of `flow`, g the foam allowed. */
  vertexInputs?: boolean;
  doubleSided?: boolean;
}

/** The water effects (render-engine `WaterEffects`, #229) in the shader's bit order. */
export type WaterEffect = 'localFlow' | 'waves' | 'foam' | 'caustics';
export const WATER_EFFECTS: readonly WaterEffect[];
/** The shader's bits for a list of water effects. */
export function waterEffectBits(effects: readonly WaterEffect[]): number;

/** WaterMaterial's defaults: clear, calm fresh water. */
export const DEFAULT_WATER: Readonly<Required<WaterParameters>>;

/**
 * A water surface over the bed the scene draws (render-engine `WaterMaterial`, #200): Beer–Lambert
 * absorption by depth from the opaque scene's resolved depth, its colour behind refracted by the
 * ripples, a dielectric (F0 0.02) surface reflecting the sun, lights and environment, ripples moved
 * by the current with `Lighting.time`. `Lighting` draws it after the opaque draws and the sky,
 * before the blended ones; it casts no shadow and writes no depth.
 */
export class WaterMaterial extends ShaderMaterial {
  constructor(parameters?: WaterParameters);
  /** Changes every parameter but `doubleSided` in place. */
  setWater(parameters: WaterParameters): void;
  readonly water: Readonly<Required<WaterParameters>>;
  readonly isWaterMaterial: true;
  readonly doubleSided: boolean;
}

export class Lighting {
  /**
   * `shadowMapSize`: texels per side of each sun cascade and spot map (Bevy
   * `DirectionalLightShadowMap`, default 2048); `pointShadowMapSize`: per point-light cube face
   * (Bevy `PointLightShadowMap`, default 1024).
   */
  constructor(luts: ToneMappingLuts, options?: { shadowMapSize?: number; pointShadowMapSize?: number });
  /** Linear RGB where nothing is drawn: tone mapped, not exposed. */
  clearColor: Vec3;
  /**
   * Alpha where nothing is drawn (default 1). Below 1 the page shows through a canvas created
   * with `alpha: true`; the output is premultiplied, like three's default canvas.
   */
  clearAlpha: number;
  ev100: number;
  tonemapping: ToneMapping;
  /** Filter of the sun's shadows and of point and spot shadows that are not soft. */
  shadowFilter: ShadowFilter;
  /**
   * Per sun cascade, nearest first, every how many frames it is redrawn (default 1). In between a
   * cascade keeps its map and matrices; it is fitted with a margin and redrawn early when the view
   * leaves it or the sun turns (`StaggeredCascades`).
   */
  cascadeUpdateIntervals: number[];
  /**
   * Per sun cascade, a mesh or an `InstancedMesh` or `BatchedMesh` instance whose bounding radius
   * is below this many of the cascade's texels casts nothing there (default 0: every caster).
   */
  minCasterTexels: number;
  /**
   * Shadowed-light budgets (render-engine#204, set by `applyQuality`): at most this many point and
   * spot lights keep their shadows, the nearest to the camera first (default `Infinity`).
   */
  maxShadowedPointLights: number;
  maxShadowedSpotLights: number;
  /** Presentation time in seconds (render-engine `Scene::time`): WaterMaterial ripples move with it. */
  time: number;
  /** How the tone-mapping pass grades the frame (render-engine `Viewport::set_color_grading`, #275). */
  colorGrading: import('./grading.js').ColorGrading;
  /** Dithers the tone-mapped frame against banding (render-engine `set_deband_dither`, #275). */
  debandDither: boolean;
  /** The wind LitMaterials with a `wind` move in (render-engine `Viewport::set_wind`, #273); null draws them still. */
  wind: import('./wind.js').Wind | null;
  /** Fog thickening towards the ground and local mist before the distance fog (render-engine `Viewport::set_height_fog`, #279); null draws without. */
  heightFog: import('./height-fog.js').HeightFog | null;
  /** The water effects WaterMaterials draw (render-engine `Viewport::set_water_effects`); all by default, `applyQuality` sets the profile's. */
  waterEffects: WaterEffect[];
  /**
   * The scene work of the last `render`: `nodes` the frame's one walk of the scene visited, and
   * per scene pass in drawing order (`cascade 0`, `spot 0`, `point 0 face 0`, `main opaque`,
   * `main water` with water, `main blended`, or `main` without a sky, water or soft particles) how many `objects` it handed three.js to draw and how
   * many `instances` of InstancedMeshes and BatchedMeshes it tested against its frustum.
   */
  frameWork: { nodes: number; passes: { pass: string; objects: number; instances: number }[] };
  sun: Sun | null;
  /** Shaded with the sun (unshadowed lights first, Bevy's order); its disc shows under a sky. */
  moon: Moon | null;
  /**
   * The atmosphere: LUTs every frame, the sky where nothing is drawn, aerial perspective over the
   * scene, the sun and moon filtered by its transmittance and, with `environmentIntensity`, the
   * ambient light (then `environment` must be null). Needs `EXT_color_buffer_float` and
   * `OES_texture_float_linear`.
   */
  sky: Sky | null;
  /**
   * Keeps the sky-view and aerial-view LUTs while the lights and the camera drift less than these
   * tolerances (default `NO_SKY_REUSE`: both are drawn again on any change, about 7 fullscreen
   * passes a frame under a moving sun or camera).
   */
  skyReuse: SkyReuse;
  /** Shaded before the spot lights and the sun (Bevy's order), shadow casters first. */
  pointLights: PointLight[];
  spotLights: SpotLight[];
  ambient: Ambient;
  environment: EnvironmentMap | null;
  fog: Fog | null;
  readonly shadowMapSize: number;
  readonly pointShadowMapSize: number;
  /**
   * Sky LUTs and environment cubes, shadow cascades, spot maps and point-light cube faces, MSAA
   * HDR pass, tone mapping and sRGB output into `target` (null: canvas). The HDR pass sorts like
   * Bevy (opaque, then masked, then blended back to front), replacing any custom opaque or
   * transparent sort while it draws; with a sky it draws the opaque and masked materials, the
   * sky, then the blended (`transparent`) ones, toggling `material.visible` meanwhile. It
   * renders upside down, as wgpu stores a frame (projection y negated, winding inverted), and
   * the output pass flips it back: a custom shader in the scene that reads `gl_FragCoord.y`
   * sees it mirrored (counting down from the top row). Only objects drawn with a `LitMaterial`
   * and not marked `userData.notShadowCaster` cast shadows; others (sprites, overlays) are drawn into the HDR pass as three draws them,
   * tone mapped but not exposed. On a lost context it draws nothing, like three's own render.
   */
  render(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target?: WebGLRenderTarget | null,
    width?: number,
    height?: number,
  ): void;
  /**
   * Compiles and links every program `render` with the same arguments would draw with now,
   * drawing nothing: each pass's materials (sky, sun cascades, spot and point-light views, HDR
   * pass, tone mapping, output) with the defines and render target that pass gives them, through
   * the same code as `render`. Links in parallel where the browser has
   * `KHR_parallel_shader_compile` and resolves once every program has linked, so that frame
   * compiles and links nothing. Set the lights, sky and scene as they will be for that frame
   * first. Resolves to how many programs it created: 0 on a lost context, where it compiles
   * nothing, as `render` draws nothing, until three restores the context.
   */
  prepare(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target?: WebGLRenderTarget | null,
    width?: number,
    height?: number,
  ): Promise<number>;
  /**
   * `prepare` for materials no object draws with yet (#322): the feature combinations a game
   * declares ahead (detail normals, moss, wetness, alpha modes, …, such as every material of a kit
   * still loading), compiled on stand-in meshes for every pass `render` would draw them in, so the
   * frame that first draws them compiles and links nothing. `{ material, instanced: true }`
   * compiles a material's `InstancedMesh` programs. Resolves to how many programs it created.
   */
  prepareMaterials(
    renderer: WebGLRenderer,
    materials: ReadonlyArray<Material | { material: Material; instanced?: boolean }>,
    camera: PerspectiveCamera,
    target?: WebGLRenderTarget | null,
    width?: number,
    height?: number,
  ): Promise<number>;
  dispose(): void;
}
