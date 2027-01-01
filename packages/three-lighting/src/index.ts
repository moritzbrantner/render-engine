// render-engine's lighting on three.js (WebGLRenderer, GLSL ES 3.0): Bevy's PBR BRDF, sun
// cascades with Bevy's fitting and filters, point and spot lights, ambient and image-based light
// from prefiltered cube maps, Bevy's atmosphere with the sun and moon and the ambient light it
// generates (sky.js), distance fog and Bevy's tone mappers. Scene values use Bevy's physical
// units (lux, cd/m², EV100, linear RGB), so a frame matches render-engine's and Bevy's (the
// oracle's `three` side).
//
// The consumer owns the WebGLRenderer, the Scene and the camera. Meshes use `LitMaterial`;
// `Lighting.render` draws the sky's LUTs, the shadow maps, the 4× MSAA HDR main pass (with the
// sky; single-sampled and resolved into a history under `Lighting.temporalAntiAliasing`, taa.js),
// tone mapping and the sRGB output.

import {
  BackSide,
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  Color,
  CubeDepthTexture,
  CubeTexture,
  Data3DTexture,
  DataTexture,
  DepthTexture,
  DoubleSide,
  FloatType,
  FrontSide,
  GLSL3,
  GreaterEqualCompare,
  GreaterEqualDepth,
  HalfFloatType,
  InstancedMesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  LinearMipmapNearestFilter,
  Matrix3,
  LinearSRGBColorSpace,
  Matrix4,
  Mesh,
  MirroredRepeatWrapping,
  NearestFilter,
  NearestMipmapLinearFilter,
  NearestMipmapNearestFilter,
  NoBlending,
  OrthographicCamera,
  PerspectiveCamera,
  RGBAFormat,
  RedFormat,
  RepeatWrapping,
  RGBFormat,
  SRGBColorSpace,
  Scene,
  ShaderMaterial,
  Sphere,
  UnsignedByteType,
  UnsignedInt5999Type,
  UnsignedIntType,
  Vector2,
  Vector3,
  Vector4,
  WebGLCubeRenderTarget,
  WebGLRenderTarget,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { read as readKtx2 } from 'three/addons/libs/ktx-parse.module.js';
import { ZSTDDecoder } from 'three/addons/libs/zstddec.module.js';
import { cascadeRanges, fitCascade, StaggeredCascades } from './cascades.js';
import { ShadowCulling } from './culling.js';
import { FrameBlock, frameBlockBytes } from './frame-block.js';
import { PassLists } from './pass-lists.js';
import { BufferUploads, type UploadEntry } from './upload.js';
import { WEAR_KINDS } from './wear.js';
import { DETAIL_NORMAL_DEFAULTS, MOSS_FOREST, resolveSurfaceDetail, WETNESS_SOAKED } from './surface-detail.js';
import { resolveFeatures } from './features.js';
import type { Feature, ResolvedFeatures } from './features.js';
import { resolveFoliageVolume } from './foliage-volume.js';
import { impostorLayout, resolveImpostor } from './impostor.js';
import { resolveParallax } from './parallax.js';
import { resolveLayered } from './layered.js';
import type { LayeredSurface, ResolvedLayered } from './layered.js';
import { DEFAULT_COLOR_GRADING, gradingFlags, resolveColorGrading, whiteBalance } from './grading.js';
import { resolveWind, windFrameFields, windMaterialFields } from './wind.js';
import { writeDistanceFog, type Fog } from './distance-fog.js';
import { heightFogFrameFields } from './height-fog.js';
import { cloudShadowFrameFields } from './cloud-shadows.js';
import type { CloudShadows } from './cloud-shadows.js';
import { resolveSampling, samplingDefines, samplingValues } from './sampling.js';
import { shadowBudget } from './quality.js';
import { ENVIRONMENT_MIPS, INNER_RADIUS, NO_SKY_REUSE, OUTER_RADIUS, SkyPasses, worldToAtmosphere } from './sky.js';
import { resolveTemporalAntiAliasing, TemporalPass, taaFrameUniforms } from './taa.js';
import type { TemporalAntiAliasing } from './taa.js';
import {
  fullscreenVertex,
  litFragment,
  litVertex,
  localShadowFragment,
  localShadowVertex,
  MAX_CASCADES,
  MAX_POINT_SHADOWS,
  MAX_SPOT_SHADOWS,
  NO_LOCAL_LIGHTS,
  outputFragment,
  shadowFragment,
  shadowVertex,
  tonemapFragment,
  waterFragment,
} from './shaders.js';
import type {
  Camera,
  MinificationTextureFilter,
  Wrapping,
  DepthTexture as DepthTextureType,
  IUniform,
  Material,
  Object3D,
  RenderItem,
  Side,
  Texture,
  UniformsGroup,
  WebGLProgram,
  WebGLRenderer,
} from 'three';
import type { Cascade, CascadeFrame, FrameCascade, SunShadows, Vec3, Vec4 } from './cascades.js';
import type { FrameValues } from './frame-block.js';
import type { Wear, WearKind } from './wear.js';
import type { DetailNormal, Moss, ResolvedSurfaceDetail, Wetness } from './surface-detail.js';
import type { FoliageVolume, ResolvedFoliageVolume } from './foliage-volume.js';
import type { OctahedralImpostor, ResolvedImpostor } from './impostor.js';
import type { ColorGrading, ColorGradingSection } from './grading.js';
import type { FoliageWind, Wind } from './wind.js';
import type { HeightFog } from './height-fog.js';
import type { ResolvedSampling, Sampling } from './sampling.js';
import type { ParallaxFade, ParallaxMappingMethod, ParallaxValues } from './parallax.js';
import type { SkyLight, SkyReuse } from './sky.js';

export {
  DEFAULT_SUN_SHADOWS,
  singleCascade,
  farBounds,
  cascadeRanges,
  fitCascade,
  sliceInside,
  StaggeredCascades,
  STAGGER_MARGIN,
} from './cascades.js';
export { NO_SKY_REUSE } from './sky.js';
export * from './backend.js';
export * from './particles.js';
export { JointPalette, SkinnedInstances } from './skinning.js';
export * from './wear.js';
export * from './surface-detail.js';
export * from './features.js';
export * from './foliage-volume.js';
export * from './impostor.js';
export * from './parallax.js';
export * from './layered.js';
export * from './sampling.js';
export * from './grading.js';
export * from './wind.js';
export { FogFalloff, KOSCHMIEDER_CONTRAST_THRESHOLD, type Fog, type FogFalloffValue } from './distance-fog.js';
export * from './height-fog.js';
export * from './cloud-shadows.js';
export * from './grass.js';
export { jitterProjection, resolveTemporalAntiAliasing, TAA_BEVY, TAA_DEFAULT, TAA_JITTER, taaDitherOffset, taaJitter } from './taa.js';
export type { TemporalAntiAliasing } from './taa.js';
export type { Cascade, CascadeFrame, FrameCascade, SunShadows, Vec3, Vec4 } from './cascades.js';
export type { SkyReuse } from './sky.js';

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

/** The visible disc of a directional light in the sky (Bevy `SunDisk`). */
export interface SunDiskValue {
  /** Angular diameter in radians. */
  angularSize: number;
  /** Brightness multiplier; 0 hides the disc. */
  intensity: number;
}

/**
 * Bevy's physically based atmosphere (`Atmosphere::earth`, Hillaire's LUTs) with the sun and moon
 * discs (render-engine `Sky`).
 */
export interface Sky {
  /** Average albedo of the planet's surface, for light reflected into the sky. */
  groundAlbedo: Readonly<Vec3>;
  sunDisk: Readonly<SunDiskValue>;
  moonDisk: Readonly<SunDiskValue>;
  /**
   * Ambient and reflected light from the sky, filtered like Bevy's
   * `GeneratedEnvironmentMapLight` (cd/m² scale) when the sun, moon, ground albedo or camera altitude
   * changed (Bevy filters every frame); null leaves it to `ambient` and `environment`.
   */
  environmentIntensity: number | null;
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
  shadows: Readonly<LightShadows> | null;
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

export type ToneMapping = 'tonyMcMapface' | 'agx' | 'acesFitted';
export type ShadowFilter = 'gaussian' | 'hardware2x2';

export interface ToneMappingLuts {
  tonyMcMapface: Data3DTexture;
  agx: Data3DTexture;
}

/** A decoded KTX2 file (`decodeKtx2`). */
export interface Ktx2Image {
  vkFormat: number;
  faceCount: number;
  levels: { width: number; height: number; depth: number; faces: (Uint32Array | Uint16Array)[] }[];
}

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

/** `textureFromData`'s input: render-engine's `TextureData`. */
export interface TextureData {
  width: number;
  height: number;
  srgb: boolean;
  levels: Uint8Array[];
  sampler?: Readonly<Sampler>;
  /** The page's texture anisotropy, which a sampler without `anisotropyClamp` follows (default 1). */
  anisotropy?: number;
}

/** Geometric specular anti-aliasing's parameters (render-engine `SpecularAntiAliasing`). */
export interface SpecularAntiAliasing {
  variance: number;
  threshold: number;
}

/**
 * More use of a material's baked occlusion map (render-engine `BakedOcclusion`, #373): direct
 * light darkened in its cavities by the light's angle (micro-shadowing), and the environment's
 * specular light occluded by it too. Both by default.
 */
export interface BakedOcclusion {
  microShadowing: boolean;
  specularOcclusion: boolean;
}

/**
 * Bevy `AlphaMode`. 'alphaToCoverage' (#276): the alpha, sharpened around 0.5, sets the coverage
 * of the multisampled main pass (`Lighting`'s target has 4 samples); shadows cut out at 0.05.
 */
export type AlphaMode = 'opaque' | 'mask' | 'blend' | 'alphaToCoverage';
/** A double-sided LitMaterial's back-face normals (render-engine `BackFaceNormals`, #278). */
export type BackFaceNormals = 'flip' | 'keep' | 'mirror';
export type NormalMapSpace = 'tangent' | 'object';
/** The UV set a texture reads (render-engine `UvChannel`, #337). */
export type UvChannel = 'uv0' | 'uv1';
/** The textures of a LitMaterial that read a UV set. */
export type LitTextureName =
  | 'baseColorTexture'
  | 'emissiveTexture'
  | 'metallicRoughnessTexture'
  | 'occlusionTexture'
  | 'normalMapTexture'
  | 'surfaceMaskTexture'
  | 'depthMap';

/** LitMaterial's edge-on card fade (render-engine `CardFade`, #299). */
export interface CardFade {
  /** |cos| between face and view below which the card starts to fade. */
  start: number;
  /** |cos| below which it is gone (at most `start`). */
  end: number;
}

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

/**
 * render-engine's `DepthBias` (#598): the depth moves by `constant` × the depth buffer's smallest
 * step plus `slopeScale` × the triangle's steepest change of depth per pixel, positive nearer to
 * the camera (three's `polygonOffset` with its signs turned). A step is relative in the engine's
 * float depth; in this port's 24-bit depth it is about distance² / (near × 2²⁴).
 */
export interface DepthBias {
  constant: number;
  slopeScale: number;
}

/** For a surface lying on the one it is drawn over: roads, tracks, puddles, leaf drifts (render-engine `DepthBias::DECAL`). */
export const DECAL_DEPTH_BIAS: Readonly<DepthBias> = Object.freeze({ constant: 32, slopeScale: 1 });

export interface LitMaterialParameters {
  /** Linear RGB (glTF `baseColorFactor`). */
  baseColor?: Readonly<Vec3>;
  alpha?: number;
  metallic?: number;
  perceptualRoughness?: number;
  /** Dielectric specular reflectance, 0.5 = 4% F0. */
  reflectance?: number;
  /** Emissive radiance, cd/m². */
  emissive?: Readonly<Vec3>;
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
   * Parallax mapping's depth map (render-engine `StandardMaterial::depth_map`, #362; Bevy
   * `depth_map`): linear, red the depth, white deepest. The UVs move along the view ray through it
   * (in the tangent frame: needs the mesh's `tangent` attribute) before any texture is read; shadows
   * keep the mesh's UVs, as Bevy's. Read and marched at `depthMapChannel`; the other set moves by
   * the same shift on the surface. None by default.
   */
  depthMap?: Texture | null;
  /** How deep the depth map's white lies, in UV units (Bevy `parallax_depth_scale`, default 0.1). */
  parallaxDepthScale?: number;
  /** 'occlusion' (default) or 'relief' (Bevy `ParallaxMappingMethod`). */
  parallaxMappingMethod?: ParallaxMappingMethod;
  /** Relief mapping's binary steps (Bevy `Relief { max_steps }`, default 5). */
  maxReliefMappingSearchSteps?: number;
  /** Layers seen edge-on, one head-on (Bevy `max_parallax_layer_count`, default 16). */
  maxParallaxLayerCount?: number;
  /** Fewer layers and less depth with distance, none past `end` (render-engine `ParallaxFade`); none by default. */
  parallaxFade?: ParallaxFade | null;
  /**
   * Pixel depth offset (render-engine `parallax_depth_offset`, #382; beyond Bevy): the depth
   * written (`gl_FragDepth`) moves along the view ray to where it met the depth map, so where
   * other geometry meets the surface the intersection follows the relief; shading, shadows and
   * silhouettes stay the mesh's. Opaque and masked materials with a depth map; costs early depth
   * testing. Off by default.
   */
  parallaxDepthOffset?: boolean;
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
  depthMapChannel?: UvChannel;
  /**
   * 'opaque' (default); 'mask': fragments and shadows cut out below `alphaCutoff`; 'blend':
   * straight alpha, drawn after opaque and masked meshes from back to front by object origin,
   * without depth writes, shadows cut out below 0.05.
   */
  alphaMode?: AlphaMode;
  /** glTF `alphaCutoff` for 'mask' (default 0.5). */
  alphaCutoff?: number;
  /**
   * Where a 'blend' material's shadows cut out (render-engine `blend_shadow_alpha_cutoff`, default
   * Bevy's 0.05; 1 casts none). The main pass blends whatever the alpha.
   */
  blendShadowAlphaCutoff?: number;
  /**
   * Draws the surface over others it lies on without z-fighting (render-engine `depth_bias`,
   * #598): `DECAL_DEPTH_BIAS` for a decal coplanar with the ground. Shadows and the order blended
   * draws are sorted in stay the mesh's. None by default.
   */
  depthBias?: DepthBias | null;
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
  wear?: Wear | null;
  /** Non-repetitive sampling (#263): world mapping, hex tiling, macro variation; none by default. */
  sampling?: Sampling | null;
  /**
   * Geometric specular anti-aliasing (render-engine `SpecularAntiAliasing`, #264): widens the
   * specular lobe where the shading normal varies within a pixel. `true` for the defaults; none by
   * default.
   */
  specularAntiAliasing?: boolean | Partial<SpecularAntiAliasing> | null;
  /**
   * More use of `occlusionTexture` (render-engine `BakedOcclusion`, #373): micro-shadowing of
   * direct light and occlusion of the environment's specular light by the map, for opaque stone,
   * timber and ground. `true` for both; none by default, and none without an occlusion map.
   */
  bakedOcclusion?: boolean | Partial<BakedOcclusion> | null;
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
  wind?: FoliageWind | null;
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
  detailNormal?: DetailNormal | null;
  /** Moss on up-facing surfaces (render-engine `Moss`, #314); `true` for `MOSS_FOREST`; none by default. */
  moss?: boolean | Partial<Moss> | null;
  /** Wet darkening and smoothing (render-engine `Wetness`, #314); `true` for `WETNESS_SOAKED`; none by default. */
  wetness?: boolean | Partial<Wetness> | null;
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
  foliageVolume?: (Partial<FoliageVolume> & Pick<FoliageVolume, 'centre' | 'radii'>) | null;
  /**
   * An octahedral impostor (render-engine `OctahedralImpostor`, #388): the mesh is its card
   * (`impostorCard`), drawn per object or instance facing the camera, showing the atlas's views
   * blended (`baseColorTexture` the albedo and coverage, `normalMapTexture` the normals in the
   * mesh's frame and the depth, `metallicRoughnessTexture` the translucency and roughness), cut out
   * (an opaque or blended material at 0.5) and shaded at the surface the depth gives; its shadow
   * faces the light. None by default.
   */
  impostor?: OctahedralImpostor | null;
  /**
   * A layered surface (render-engine `LayeredSurface`, #393, #549): a base layer and up to seven
   * overlays of tiling materials, layers of its library's array textures, blended by masks (the
   * geometry's `_surface_mask` and `_surface_mask_1`, or `surfaceMaskTexture` and the surface's
   * `secondMask`), slope and aspect, read triplanar without UVs or tangents, darkened in the cavities. The
   * material's own maps, sampling, wear and depth map are then not read; `baseColor` and the vertex
   * colour tint it, its layers set the roughness. None by default.
   */
  layered?: LayeredSurface | null;
}

/** Which plane a WaterMaterial's ripples and current live in (render-engine `FlowSpace`). */
export type FlowSpace = 'world' | 'uv';

/** WaterMaterial's parameters (render-engine `WaterMaterial`); every one defaults to `DEFAULT_WATER`'s. */
export interface WaterParameters {
  /** Beer–Lambert absorption per metre, linear RGB. */
  absorption?: Readonly<Vec3>;
  /** Linear albedo the water body scatters back: the colour deep water tends to. */
  scattering?: Readonly<Vec3>;
  /** The current in m/s, in `flowSpace`'s plane (world x/z, or uv authored in metres); [0, 0] still. */
  flow?: readonly [number, number];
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
  waveDirection?: readonly [number, number];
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
  /** Radiance (cd/m²) a body thick enough to absorb all light gives off by itself, less where thinner. */
  glow?: Readonly<Vec3>;
  /** Reads the vertex colour's b as the liquid's thickness behind the surface (m), never taking it for thicker. */
  vertexThickness?: boolean;
  /** The share (0 off, at most 1) of a film (`vertexThickness`) where bubbles rise and burst. */
  bubbles?: number;
  /** How wide the largest bubbles are (m). */
  bubbleSize?: number;
  /** How unevenly a film shows its own colour and `glow` (0 to 1): bright veins between darker cells. */
  marbling?: number;
  /** How strongly a film shows the interference colours of a thin skin of oil (0 to 1). */
  sheen?: number;
  doubleSided?: boolean;
}

/** The water effects (render-engine `WaterEffects`, #229) in the shader's bit order. */
export type WaterEffect = 'localFlow' | 'waves' | 'foam' | 'caustics';

/** One shadow view of a point-light cube face or a spot light (`packLocalLights`). */
interface LocalView {
  world: Matrix4;
  clipFromWorld: Matrix4;
  fovY: number;
  near: number;
  range: number;
}

/** The packed local lights of a frame (`packLocalLights`). */
interface LocalLights {
  pointCount: number;
  capacity: number;
  data: Vector4[];
  pointViews: LocalView[];
  spotViews: LocalView[];
  defines: Record<string, number | string>;
}

/** What `Lighting.prepare` compiles instead of drawing: `renderer.compile`. */
type Compile = (object: Object3D, camera: Camera) => void;

/**
 * Compiles what a shadow view of `scene` draws, without the scene's three.js lights: the view
 * draws without them (`PassLists`), and three counts them into every program's key, so programs
 * compiled with them were linked again in the first frame. three takes the lights on the camera's
 * layers, and compiles meshes on any.
 */
function compileShadowView(compile: Compile, scene: Scene, camera: Camera): void {
  const { mask } = camera.layers;
  camera.layers.disableAll();
  try {
    compile(scene, camera);
  } finally {
    camera.layers.mask = mask;
  }
}

/** The plain uniforms a Lighting shares with its materials (`frameUniforms`). */
type FrameUniforms = ReturnType<typeof frameUniforms>;

/**
 * The fields three's materials and objects carry that `Lighting` reads off any of them: its own
 * materials' markers and three's `is*` flags, untyped on the base classes.
 */
type AnyMaterial = Material & {
  isLitMaterial?: boolean;
  isWaterMaterial?: boolean;
  isGrassMaterial?: boolean;
  usesLighting?: boolean;
  readsSceneDepth?: boolean;
  alphaMode?: AlphaMode;
  doubleSided?: boolean;
  uniforms: Record<string, IUniform>;
  defines: Record<string, unknown>;
  uniformsGroups: unknown[];
};
type MeshLike = Object3D & {
  geometry?: BufferGeometry;
  isMesh?: boolean;
  isSkinnedMesh?: boolean;
  isInstancedMesh?: boolean;
  isBatchedMesh?: boolean;
  instanceColor?: unknown;
  morphTexture?: unknown;
  _colorsTexture?: unknown;
};
type AnyObject = MeshLike & { material: Material | Material[] };
type ShaderQuad = FullScreenQuad & { material: ShaderMaterial };
/** `EXT_clip_control`. */
interface ClipControlExtension {
  LOWER_LEFT_EXT: GLenum;
  ZERO_TO_ONE_EXT: GLenum;
  NEGATIVE_ONE_TO_ONE_EXT: GLenum;
  clipControlEXT(origin: GLenum, depth: GLenum): void;
}

function shadowExtensions(renderer: WebGLRenderer) {
  const ext = <T,>(name: string): T | null => (renderer.extensions.has(name) ? (renderer.extensions.get(name) as T) : null);
  const clipControl = ext<ClipControlExtension>('EXT_clip_control');
  const depthClamp = ext<{ DEPTH_CLAMP_EXT: GLenum }>('EXT_depth_clamp');
  return { clipControl, depthClamp };
}

/** The fields of the materials three's GLTFLoader makes that `LitMaterial.fromGltf` reads. */
/** Vertex attribute defaults beyond the ones three's typings list (`defaultAttributeValues`). */
type AttributeDefaults = ShaderMaterial['defaultAttributeValues'];

type GltfMaterial = Material & {
  color?: Color;
  map?: Texture | null;
  isMeshBasicMaterial?: boolean;
  emissive?: Color;
  emissiveIntensity?: number;
  emissiveMap?: Texture | null;
  metalness?: number;
  roughness?: number;
  roughnessMap?: Texture | null;
  metalnessMap?: Texture | null;
  normalMap?: Texture | null;
  aoMap?: Texture | null;
};
/** A shadow material's variants for a LitMaterial (`#shadowMaterial`). */
interface ShadowVariants {
  cascade: ShaderMaterial;
  local: ShaderMaterial;
}

/** Bevy `Exposure::exposure()` for an EV100. */
export function exposureFromEv100(ev100: number): number {
  return Math.pow(2, -ev100) / 1.2;
}

/** Bevy `lux::RAW_SUNLIGHT`: sunlight above the atmosphere, the sun's illuminance under a sky. */
export const RAW_SUNLIGHT = 130_000;

/** The visible disc of a directional light in the sky (Bevy `SunDisk`): radians, brightness. */
export const SunDisk: { readonly EARTH: Readonly<SunDiskValue>; readonly MOON: Readonly<SunDiskValue>; readonly OFF: Readonly<SunDiskValue> } = Object.freeze({
  /** Bevy `SunDisk::EARTH`: the sun seen from Earth (about 32′). */
  EARTH: Object.freeze({ angularSize: 0.00930842, intensity: 1 }),
  /** The moon seen from Earth (about 31′). */
  MOON: Object.freeze({ angularSize: 0.00904, intensity: 1 }),
  /** No disc (Bevy `SunDisk::OFF`). */
  OFF: Object.freeze({ angularSize: 0, intensity: 0 }),
});

/**
 * render-engine's `Sky::default()`: Bevy's Earth atmosphere with its ground albedo, the sun and
 * moon discs, and the sky's environment-map light at intensity 1 (`environmentIntensity: null`
 * leaves ambient light to `Lighting.ambient` and `Lighting.environment`).
 */
export const DEFAULT_SKY: Readonly<Sky> = Object.freeze({
  groundAlbedo: Object.freeze([0.3, 0.3, 0.3] as Vec3),
  sunDisk: SunDisk.EARTH,
  moonDisk: SunDisk.MOON,
  environmentIntensity: 1,
});

// Reduce each clock separately so subtracting the moon's lag preserves its daily phase.
function dayHours(hours: number): number {
  return Math.abs(hours) <= 24 ? hours : hours % 24;
}

/**
 * Sun and moon directions for a time of day (render-engine `DayCycle`). The game owns the clock;
 * this only maps an hour to directions. The sun rises in the east (+X) at 06:00, culminates
 * towards the south (+Z) at `noonElevation` at 12:00 and sets in the west at 18:00; the moon
 * follows the same path `moonLagHours` behind it. Directions point towards the light (negate
 * them for `Lighting.sun.direction`).
 */
export class DayCycle {
  /** Radians above the horizon at noon (default 60°). */
  declare noonElevation: number;
  /** Hours the moon trails the sun (default 12). */
  declare moonLagHours: number;

  constructor({ noonElevation = (60 * Math.PI) / 180, moonLagHours = 12 }: { noonElevation?: number; moonLagHours?: number } = {}) {
    this.noonElevation = noonElevation;
    this.moonLagHours = moonLagHours;
  }

  /** Unit direction towards the sun at `hours` (any value; the path repeats every 24 h). */
  toSun(hours: number): Vec3 {
    const angle = ((dayHours(hours) - 6) / 12) * Math.PI;
    const s = Math.sin(angle);
    return [Math.cos(angle), Math.sin(this.noonElevation) * s, Math.cos(this.noonElevation) * s];
  }

  /** Unit direction towards the moon at `hours`. */
  toMoon(hours: number): Vec3 {
    return this.toSun(dayHours(hours) - dayHours(this.moonLagHours));
  }

  /**
   * The hour between noon and midnight at which the sun stands `elevation` radians above (or,
   * negative, below) the horizon; clamped to noon and midnight.
   */
  afternoonHour(elevation: number): number {
    const s = Math.min(Math.max(Math.sin(elevation) / Math.sin(this.noonElevation), -1), 1);
    return 6 + (12 * (Math.PI - Math.asin(s))) / Math.PI;
  }
}

const TONEMAPPING: Record<ToneMapping, number> = { acesFitted: 0, tonyMcMapface: 1, agx: 2 };

// Negates clip-space y: the main pass renders upside down (Lighting.render).
const FLIP_Y = new Matrix4().makeScale(1, -1, 1);

// The camera Lighting.prepare compiles fullscreen passes with: three's programs do not depend on
// the camera.
const FULLSCREEN_CAMERA = new OrthographicCamera(-1, 1, 1, -1, 0, 1);

/** Draws a FullScreenQuad into the bound target, or with `compile` compiles its mesh. */
function fullscreen(renderer: WebGLRenderer, quad: FullScreenQuad, compile: Compile | null): void {
  if (compile) compile((quad as unknown as { _mesh: Mesh })._mesh, FULLSCREEN_CAMERA);
  else quad.render(renderer);
}

/**
 * Waits until every program of `renderer` has linked, polling `KHR_parallel_shader_compile`
 * without blocking (without it, three counts a program ready at once), then gives each of
 * `programs` its first use (its link status and uniform and attribute lists), so a frame that
 * draws with them waits on nothing.
 */
async function linkPrograms(renderer: WebGLRenderer, programs: WebGLProgram[], groups: readonly UniformsGroup[], prepared: WeakSet<WebGLProgram>): Promise<void> {
  const parallel = renderer.extensions.has('KHR_parallel_shader_compile');
  while (!allLinked(renderer)) {
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  for (const program of programs) {
    // Without the extension each first use waits on its link: yield between them.
    if (!parallel) await new Promise((resolve) => setTimeout(resolve, 0));
    if (prepared.has(program)) continue;
    firstUse(renderer, program, groups);
    prepared.add(program);
  }
}

/**
 * Whether every live program of `renderer` has linked, polled without blocking where the browser
 * has `KHR_parallel_shader_compile` (without it, three counts a program ready at once). A query
 * that waits for a link waits for everything issued before it, so first uses wait for all.
 */
function allLinked(renderer: WebGLRenderer): boolean {
  // `info.programs` holds the live programs: one released meanwhile (its material disposed) leaves it.
  return !renderer.info.programs!.some((p) => !(p as WebGLProgram & { isReady(): boolean }).isReady());
}

/**
 * Gives `program` its first use (its link status and uniform and attribute lists, and its frame
 * uniform blocks' bindings), so a frame that draws with it waits on nothing. A program released
 * meanwhile (its material disposed) is skipped.
 */
function firstUse(renderer: WebGLRenderer, program: WebGLProgram, groups: readonly UniformsGroup[]): void {
  if (!renderer.info.programs!.includes(program)) return;
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const state = renderer.state as typeof renderer.state & { updateUBOMapping(group: UniformsGroup, program: globalThis.WebGLProgram): void };
  program.getUniforms();
  program.getAttributes();
  // The first draw would look its uniform blocks up (`getUniformBlockIndex`, a query that waits
  // for the GPU process): three keeps what it finds, so look them up here (#564).
  const glProgram = (program as WebGLProgram & { program: globalThis.WebGLProgram }).program;
  for (const group of groups) {
    if (gl.getUniformBlockIndex(glProgram, (group as UniformsGroup & { name: string }).name) !== gl.INVALID_INDEX) state.updateUBOMapping(group, glProgram);
  }
}

/** The names of `geometry`'s attributes and morph attributes, and a vertex colour's width. */
function geometryKey(geometry: BufferGeometry | null | undefined): string {
  if (!geometry) return '';
  const color = geometry.getAttribute('color');
  return `${Object.keys(geometry.attributes).sort().join(',')}/${color ? color.itemSize : 0}/${Object.keys(geometry.morphAttributes).sort().join(',')}${geometry.morphTargetsRelative ? 'r' : ''}`;
}

/**
 * What a mesh's programs depend on, for `prepareSteps` (#580): its materials (by identity and
 * version, which their defines bump), the kind of object, the geometry's attributes, and what the
 * lighting's shadow passes read of it (custom depth materials, shadow proxies, cascades, casting).
 * Two meshes alike here compile the same programs in every pass. Batched meshes, whose programs
 * read textures of their own, are never alike.
 */
function programKey(o: AnyObject): string {
  const materials = (Array.isArray(o.material) ? o.material : [o.material]).map((m) => (m ? `${m.uuid}.${m.version}` : '')).join('|');
  const kind = o as AnyObject & { isPoints?: boolean; isLine?: boolean; isSprite?: boolean; skeleton?: { bones?: unknown[] } };
  const shadows = o.userData.shadowGeometry as BufferGeometry | (BufferGeometry | null)[] | undefined;
  const proxies = Array.isArray(shadows) ? shadows.map(geometryKey).join('+') : geometryKey(shadows);
  return [
    o.type,
    o.isBatchedMesh ? o.uuid : '',
    materials,
    geometryKey(o.geometry),
    o.isInstancedMesh ? 1 : 0,
    o.instanceColor ? 1 : 0,
    o.morphTexture ? 1 : 0,
    // A `JointPalette` has no bones of its own: its rows bring any number.
    kind.skeleton ? (kind.skeleton.bones?.length ?? 'palette') : '',
    o.customDepthMaterial ? `${o.customDepthMaterial.uuid}.${o.customDepthMaterial.version}` : '',
    o.customDistanceMaterial ? `${o.customDistanceMaterial.uuid}.${o.customDistanceMaterial.version}` : '',
    o.castShadow ? 1 : 0,
    o.receiveShadow ? 1 : 0,
    notShadowCaster(o) ? 1 : 0,
    shadowCascades(o),
    proxies,
  ].join(';');
}

/** The textures `material` samples: its own fields' and its uniforms' (arrays of them too). */
function materialTextures(material: Material, out: Set<Texture>): void {
  for (const value of Object.values(material)) if ((value as Texture | null)?.isTexture) out.add(value as Texture);
  const uniforms = (material as Partial<ShaderMaterial>).uniforms;
  if (!uniforms) return;
  for (const { value } of Object.values(uniforms)) {
    if ((value as Texture | null)?.isTexture) out.add(value as Texture);
    else if (Array.isArray(value)) for (const v of value) if ((v as Texture | null)?.isTexture) out.add(v as Texture);
  }
}

/** Options of `Lighting.prepareSteps` (#580). */
export interface PrepareStepsOptions {
  /**
   * Also upload ahead what the frame draws (default true): the vertex, index and instance buffers
   * of the scene's visible meshes and the textures their materials sample, so the first frame
   * uploads none of them.
   */
  upload?: boolean;
  /** Draw atmosphere LUTs and filter sky lighting offscreen before the first frame (default false). */
  warmSky?: boolean;
  /** Draw sun casters from the live scene into a single pixel before enabling shadows (default false). */
  warmSun?: boolean;
}

/** What a stepped preparation (`Lighting.prepareSteps`, #580) did so far. */
export interface PrepareStepWork {
  /** `step` calls. */
  steps: number;
  /** Frames compiled, each over a run of the scene's meshes. */
  runs: number;
  /** Meshes compiled. */
  meshes: number;
  /** Programs created. */
  programs: number;
  /** Programs given their first use. */
  firstUses: number;
  /** Geometries whose buffers went up. */
  geometries: number;
  /** Bytes of the buffers that went up. */
  uploadBytes: number;
  /** Textures uploaded. */
  textures: number;
  /** The longest step, in milliseconds. */
  longestStepMs: number;
}

/**
 * `Lighting.prepare` in steps a consumer drives (#580): each `step(budgetMs)` does about that much
 * of the main thread's work and returns whether the preparation is done.
 */
export interface PrepareSteps {
  /**
   * Does up to about `budgetMs` of the remaining work (at least one piece: one run of meshes, one
   * program's first use, one upload) and returns true once nothing is left. Between steps the
   * consumer may draw and change other content; the lighting must be configured for the prepared
   * frame (its lights, sky and settings) whenever a step runs.
   */
  step(budgetMs?: number): boolean;
  /** Whether every step is done. */
  readonly done: boolean;
  /** What is being done: creating programs, waiting for and first using their links, uploading, warming the sky or sun casters. */
  readonly phase: 'programs' | 'links' | 'uploads' | 'sky' | 'sun' | 'done';
  readonly work: PrepareStepWork;
}

/** `PrepareSteps.step`'s default budget: about a quarter of the 100 ms that makes a long task janky. */
export const PREPARE_STEP_BUDGET_MS = 25;

let zstd: Promise<ZSTDDecoder> | undefined;
async function decoder(): Promise<ZSTDDecoder> {
  zstd ??= (async () => {
    const d = new ZSTDDecoder();
    await d.init();
    return d;
  })();
  return zstd;
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

const VK_FORMAT_R16G16B16A16_SFLOAT = 97;
const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 = 123;

/**
 * Decodes an uncompressed KTX2 file (zstd or no supercompression) into per-level, per-face
 * texel arrays: `E5B9G9R9_UFLOAT_PACK32` (Uint32Array) or `R16G16B16A16_SFLOAT` (Uint16Array).
 */
export async function decodeKtx2(bytes: Uint8Array): Promise<Ktx2Image> {
  const container = readKtx2(bytes);
  const { vkFormat, pixelWidth, pixelHeight, pixelDepth, faceCount } = container;
  const texel = ({ [VK_FORMAT_E5B9G9R9_UFLOAT_PACK32]: 4, [VK_FORMAT_R16G16B16A16_SFLOAT]: 8 } as Record<number, number | undefined>)[vkFormat];
  if (!texel) throw new Error(`unsupported KTX2 vkFormat ${vkFormat}`);
  const zstdDecoder = container.supercompressionScheme === 2 ? await decoder() : null;
  if (container.supercompressionScheme !== 0 && !zstdDecoder) {
    throw new Error(`unsupported KTX2 supercompression ${container.supercompressionScheme}`);
  }
  const levels = container.levels.map((level, i) => {
    const data = zstdDecoder
      ? zstdDecoder.decode(level.levelData, level.uncompressedByteLength)
      : level.levelData;
    const width = Math.max(1, pixelWidth >> i);
    const height = Math.max(1, pixelHeight >> i);
    const depth = Math.max(1, pixelDepth >> i);
    const faceBytes = width * height * depth * texel;
    const faces = Array.from({ length: faceCount }, (_, face) => {
      const slice = data.slice(face * faceBytes, (face + 1) * faceBytes);
      return vkFormat === VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
        ? new Uint32Array(slice.buffer)
        : new Uint16Array(slice.buffer);
    });
    return { width, height, depth, faces };
  });
  return { vkFormat, levels, faceCount };
}

function formatOf(vkFormat: number) {
  return vkFormat === VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
    ? { format: RGBFormat, type: UnsignedInt5999Type }
    : { format: RGBAFormat, type: HalfFloatType };
}

/** A 3D tone-mapping LUT (Bevy's own KTX2 files), trilinear and clamped like Bevy's sampler. */
export async function loadLut(url: string): Promise<Data3DTexture> {
  const { vkFormat, levels } = await decodeKtx2(await fetchBytes(url));
  const { width, height, depth, faces } = levels[0];
  const { format, type } = formatOf(vkFormat);
  const texture = new Data3DTexture(faces[0], width, height, depth);
  Object.assign(texture, {
    format,
    type,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    wrapS: ClampToEdgeWrapping,
    wrapT: ClampToEdgeWrapping,
    wrapR: ClampToEdgeWrapping,
    generateMipmaps: false,
    unpackAlignment: 1,
    colorSpace: LinearSRGBColorSpace,
    needsUpdate: true,
  });
  return texture;
}

/**
 * A prefiltered cube map (render-engine's `bake_ibl` output, Bevy's `EnvironmentMapLight`
 * layout): faces in +X, −X, +Y, −Y, +Z, −Z order, every mip level, uploaded unflipped.
 */
export async function loadCubemap(url: string): Promise<CubeTexture> {
  const image = await decodeKtx2(await fetchBytes(url));
  if (image.faceCount !== 6) throw new Error(`${url} is not a cube map`);
  return cubemapFromImage(image);
}

/**
 * A prefiltered cube map from decoded levels (`decodeKtx2`'s shape: `vkFormat` 123 for
 * `E5B9G9R9_UFLOAT_PACK32`, else `R16G16B16A16_SFLOAT`; six faces a level), as `loadCubemap`
 * builds it: a mirrored world's scene environment (render-engine#551) crosses this way.
 */
export function cubemapFromImage({ vkFormat, levels }: Ktx2Image): CubeTexture {
  const { format, type } = formatOf(vkFormat);
  const level = (l: Ktx2Image['levels'][number]) =>
    Array.from({ length: 6 }, (_, face) => new DataTexture(l.faces[face], l.width, l.height, format, type));
  const cube = new CubeTexture(level(levels[0]));
  // three.js reads an uncompressed cube's mips (base level excluded) as `mipmaps[j].image[face]`.
  cube.mipmaps = levels.slice(1).map((l) => ({ image: level(l) })) as unknown as CubeTexture['mipmaps'];
  Object.assign(cube, {
    format,
    type,
    minFilter: levels.length > 1 ? LinearMipmapLinearFilter : LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
    flipY: false,
    unpackAlignment: 1,
    colorSpace: LinearSRGBColorSpace,
    needsUpdate: true,
  });
  cube.userData.mipLevels = levels.length;
  return cube;
}

/**
 * Bevy's tone-mapping LUTs, shipped with this package (`src/luts`). Bundlers that move the
 * package's files can pass the URLs they serve the two KTX2 files at.
 */
export async function loadToneMappingLuts({
  tonyMcMapface = new URL('../../../src/luts/tony_mc_mapface.ktx2', import.meta.url).href,
  agx = new URL('../../../src/luts/AgX-default_contrast.ktx2', import.meta.url).href,
}: { tonyMcMapface?: string; agx?: string } = {}): Promise<ToneMappingLuts> {
  const [tony, agxLut] = await Promise.all([loadLut(tonyMcMapface), loadLut(agx)]);
  return { tonyMcMapface: tony, agx: agxLut };
}

/**
 * The frame's values, by their names in the shader: `Lighting` fills them per frame and writes
 * them into the `LitFrame` uniform block every LitMaterial reads (frame-block.js).
 */
function frameValues() {
  return {
    exposure: { value: 1 },
    hasSun: { value: 0 },
    directionToLight: { value: new Vector3() },
    sunColor: { value: new Vector3() },
    ambientColor: { value: new Vector3() },
    sunShadows: { value: 0 },
    gaussianFilter: { value: 1 },
    shadowParams: { value: new Vector4() },
    cascadeClipFromWorld: { value: new Float32Array(16 * MAX_CASCADES) },
    cascadeParams: { value: new Float32Array(4 * MAX_CASCADES) },
    shadowMapSize: { value: 2048 },
    environment: { value: new Vector3() },
    fogColor: { value: new Vector4() },
    fogDirectionalLightColor: { value: new Vector4() },
    fogBe: { value: new Vector4() },
    fogBi: { value: new Vector4() },
    // The moon: direction to it (w 1 when there is one), colour × illuminance.
    moonDirectionToLight: { value: new Vector4() },
    moonColor: { value: new Vector3() },
    // The sky's atmosphere: x planet radius, y atmosphere radius, z 1 with a sky, w 1 when the
    // moon is shaded before the sun (Bevy's directional-light order); the sun and moon disc
    // sizes.
    worldToAtmosphere: { value: worldToAtmosphere() },
    atmosphere: { value: new Vector4(INNER_RADIUS, OUTER_RADIUS, 0, 0) },
    disks: { value: new Vector2() },
    // The presentation time (s): water ripples move with it.
    time: { value: 0 },
    // The water effects drawn (#229), as bits: Lighting.waterEffects.
    waterEffectBits: { value: 15 },
    // The height fog (#279, Lighting.heightFog), as height-fog.js's heightFogFrameFields packs it.
    heightFog: { value: heightFogFrameFields(null) },
    // The cloud shadows (#374, Lighting.cloudShadows), as cloud-shadows.js's cloudShadowFrameFields packs them.
    cloudShadows: { value: cloudShadowFrameFields(null, 0) },
  };
}

/**
 * The frame's textures: the plain uniforms every LitMaterial shares with its Lighting (a sampler
 * cannot be a member of the uniform block the frame's values are in).
 */
function frameUniforms(): Record<string, IUniform> {
  return {
    shadowMap0: { value: null },
    shadowMap1: { value: null },
    shadowMap2: { value: null },
    shadowMap3: { value: null },
    diffuseEnvironmentMap: { value: null },
    specularEnvironmentMap: { value: null },
    // The sky's transmittance LUT.
    atmosphereTransmittance: { value: null },
    // The opaque draws' resolved depth, for soft particles and water (set when one is in the
    // scene), and their resolved colour with the sky, for water.
    sceneDepth: { value: null },
    sceneColor: { value: null },
    // three's depth-to-view-distance terms of the frame's camera (projection elements 10, 14).
    sceneDepthToDistance: { value: new Vector2() },
    // The wind (#273, Lighting.wind): x, z of its direction, strength, gust strength; gust
    // spacing, gust speed, the time. Plain uniforms, as the shadow passes read them too.
    windFrame: { value: new Vector4() },
    windGust: { value: new Vector4() },
    // Temporal anti-aliasing (#360, taa.js): the views, times and per-draw matrices of motion vectors.
    ...taaFrameUniforms(),
    ...Object.fromEntries(
      ['pointShadowMap', 'pointShadowDepth', 'spotShadowMap', 'spotShadowDepth'].flatMap((name) =>
        Array.from({ length: 4 }, (_, i) => [`${name}${i}`, { value: null }]),
      ),
    ),
  };
}

/** Bevy's `PointLight` shadow defaults. */
export const POINT_LIGHT_SHADOWS: Readonly<LightShadows> = Object.freeze({ depthBias: 0.08, normalBias: 0.6, nearZ: 0.1, soft: false });
/** Bevy's `SpotLight` shadow defaults. */
export const SPOT_LIGHT_SHADOWS: Readonly<LightShadows> = Object.freeze({ depthBias: 0.02, normalBias: 1.8, nearZ: 0.1, soft: false });

/** Bevy's point-light cube faces (`CUBE_MAP_FACES`): look direction and up per cube face. */
const CUBE_FACES: [Vec3, Vec3][] = [
  [[1, 0, 0], [0, 1, 0]],
  [[-1, 0, 0], [0, 1, 0]],
  [[0, 1, 0], [0, 0, 1]],
  [[0, -1, 0], [0, 0, -1]],
  [[0, 0, -1], [0, 1, 0]],
  [[0, 0, 1], [0, 1, 0]],
];

/** Bevy's right-handed infinite reverse-Z perspective projection (column-major). */
function perspectiveInfiniteReverse(fovY: number, aspect: number, near: number): Matrix4 {
  const f = 1 / Math.tan(fovY / 2);
  return new Matrix4().set(f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, 0, near, 0, 0, -1, 0);
}

/** Bevy `maths::orthonormalize`: a right-handed basis whose z axis is `z`. */
function orthonormalize(z: Vector3): [Vector3, Vector3, Vector3] {
  // `1.copysign(z.z)`: −0 counts as negative.
  const sign = z.z > 0 || Object.is(z.z, 0) ? 1 : -1;
  const a = -1 / (sign + z.z);
  const b = z.x * z.y * a;
  return [new Vector3(1 + sign * z.x * z.x * a, sign * b, -sign * z.x), new Vector3(b, sign + z.y * z.y * a, -z.y), z];
}

/** The rotation of Bevy `Transform::looking_to(direction, up)` as [right, up, back]. */
function lookingTo(direction: Readonly<Vec3>, up: Readonly<Vec3>): [Vector3, Vector3, Vector3] {
  const back = new Vector3(...direction).normalize().negate();
  const right = new Vector3(...up).cross(back).normalize();
  return [right, back.clone().cross(right), back];
}

/** World-from-view for a light at `position` with basis columns `[x, y, z]`. */
function worldFromView(position: Readonly<Vec3>, [x, y, z]: [Vector3, Vector3, Vector3]): Matrix4 {
  return new Matrix4().makeBasis(x, y, z).setPosition(...position);
}

/**
 * Bevy's `extract_lights` and `prepare_lights` for point and spot lights (render-engine
 * `LocalLights`): the packed uniform data, point lights then spot lights with the shadow casters
 * first, and one shadow view per spot map and point-light cube face.
 */
function packLocalLights(
  pointLights: readonly PointLight[], spotLights: readonly SpotLight[], directionalSize: number, pointSize: number,
  pointCapacity: number, spotCapacity: number, maxBlockBytes: number,
): LocalLights {
  if (!Number.isSafeInteger(pointCapacity) || pointCapacity < 0 || !Number.isSafeInteger(spotCapacity) || spotCapacity < 0) {
    throw new RangeError('local light capacities must be non-negative integers');
  }
  // Keep the active entries contiguous. Discard spare room before rejecting a frame
  // whose lights fit the context but would overflow with both reservations.
  let points = Math.max(pointCapacity, pointLights.length);
  let spots = Math.max(spotCapacity, spotLights.length);
  if (frameBlockBytes(points + spots) > maxBlockBytes) {
    points = pointLights.length;
    spots = spotLights.length;
    const bytes = frameBlockBytes(points + spots);
    if (bytes > maxBlockBytes) {
      throw new Error(`${points + spots} local lights need a uniform block of ${bytes} bytes; this context allows ${maxBlockBytes}`);
    }
  }
  const data: Vector4[] = [];
  const pointViews: LocalView[] = [];
  const spotViews: LocalView[] = [];
  const softShadows = [...pointLights, ...spotLights].some((l) => l.shadows?.soft);
  const base = (l: PointLight): Vector4[] => {
    const k = l.intensity / (4 * Math.PI);
    return [
      new Vector4(),
      new Vector4(l.color[0] * k, l.color[1] * k, l.color[2] * k, 1 / (l.range * l.range)),
      new Vector4(...l.position, l.radius ?? 0),
      new Vector4(),
      new Vector4(),
    ];
  };
  const shadowed = (light: Vector4[], s: Readonly<LightShadows>, texelSize: number, radius: number, index: number): void => {
    // √2 for the worst-case diagonal texel offset, as in Bevy.
    light[3].set(s.depthBias, s.normalBias * texelSize * Math.SQRT2, s.nearZ, s.soft ? radius : 0);
    light[4].y = index;
    light[4].z = 1;
  };
  const casterFirst = <L extends PointLight>(lights: readonly L[]): L[] => [...lights.filter((l) => l.shadows), ...lights.filter((l) => !l.shadows)];

  for (const l of casterFirst(pointLights)) {
    const light = base(l);
    const nearZ = l.shadows?.nearZ ?? POINT_LIGHT_SHADOWS.nearZ;
    const projection = perspectiveInfiniteReverse(Math.PI / 2, 1, nearZ);
    const p = projection.elements;
    light[0].set(p[10], p[11], p[14], p[15]);
    if (l.shadows) {
      const cube = pointViews.length / 6;
      if (cube >= MAX_POINT_SHADOWS) throw new Error(`at most ${MAX_POINT_SHADOWS} shadowed point lights`);
      shadowed(light, l.shadows, 2 / pointSize, l.radius ?? 0, cube);
      for (const [direction, up] of CUBE_FACES) {
        const world = worldFromView(l.position, lookingTo(direction, up));
        pointViews.push({ world, clipFromWorld: projection.clone().multiply(world.clone().invert()), fovY: Math.PI / 2, near: nearZ, range: l.range });
      }
    }
    data.push(...light);
  }
  for (const l of casterFirst(spotLights)) {
    const light = base(l);
    const outer = Math.min(l.outerAngle, Math.PI / 2 - 1e-4);
    const inner = Math.min(l.innerAngle, outer);
    const direction = new Vector3(...l.direction).normalize();
    const cosOuter = Math.cos(outer);
    const spotScale = 1 / Math.max(Math.cos(inner) - cosOuter, 1e-4);
    light[0].set(direction.x, direction.z, spotScale, -cosOuter * spotScale);
    light[4].x = Math.tan(outer);
    light[4].w = direction.y < 0 || Object.is(direction.y, -0) ? 1 : 0;
    if (l.shadows) {
      const k = spotViews.length;
      if (k >= MAX_SPOT_SHADOWS) throw new Error(`at most ${MAX_SPOT_SHADOWS} shadowed spot lights`);
      // Spot maps follow the cascades (shader layers 4 and up), at the cascades' size.
      shadowed(light, l.shadows, (2 * Math.tan(outer)) / directionalSize, l.radius ?? 0, MAX_CASCADES + k);
      // Bevy spot_light_world_from_view / spot_light_clip_from_view.
      const world = worldFromView(l.position, orthonormalize(direction.clone().negate()));
      const projection = perspectiveInfiniteReverse(2 * outer, 1, l.shadows.nearZ);
      spotViews.push({ world, clipFromWorld: projection.clone().multiply(world.clone().invert()), fovY: 2 * outer, near: l.shadows.nearZ, range: l.range });
    }
    data.push(...light);
  }
  return {
    data,
    pointCount: pointLights.length,
    capacity: points + spots,
    pointViews,
    spotViews,
    defines: {
      LIT_POINT_LIGHTS: points,
      LIT_SPOT_LIGHTS: spots,
      LIT_VARIABLE_LIGHTS: pointCapacity || spotCapacity ? 1 : 0,
      LIT_POINT_SHADOWS: pointViews.length / 6,
      LIT_SPOT_SHADOWS: spotViews.length,
      ...(softShadows ? { LIT_SOFT_SHADOWS: '' } : {}),
    },
  };
}

const WRAP: Record<AddressMode, Wrapping> = { repeat: RepeatWrapping, clampToEdge: ClampToEdgeWrapping, mirrorRepeat: MirroredRepeatWrapping };

/** three's minification filter for render-engine's `min_filter` and `mipmap_filter`. */
function minFilterOf(min: FilterMode, mipmap: FilterMode, mipmapped: boolean): MinificationTextureFilter {
  if (!mipmapped) return min === 'nearest' ? NearestFilter : LinearFilter;
  if (min === 'nearest') return mipmap === 'nearest' ? NearestMipmapNearestFilter : NearestMipmapLinearFilter;
  return mipmap === 'nearest' ? LinearMipmapNearestFilter : LinearMipmapLinearFilter;
}

/** glTF's default sampler (render-engine `Sampler::default`): repeat, trilinear. */
export const DEFAULT_SAMPLER: Readonly<Sampler> = Object.freeze({
  addressModeU: 'repeat',
  addressModeV: 'repeat',
  magFilter: 'linear',
  minFilter: 'linear',
  mipmapFilter: 'linear',
  anisotropyClamp: null,
});

/**
 * The anisotropy a texture with `sampler` samples at when the page's level is `level`
 * (render-engine `Sampler::anisotropy`, #262): the sampler's `anisotropyClamp` or `level`, within
 * 1 to 16, and 1 unless every filter is linear. three clamps it further to the context's
 * `EXT_texture_filter_anisotropic` limit.
 */
export function samplerAnisotropy(sampler: Readonly<Sampler>, level = 1): number {
  const linear = sampler.magFilter === 'linear' && sampler.minFilter === 'linear' && sampler.mipmapFilter === 'linear';
  return linear ? Math.min(16, Math.max(1, sampler.anisotropyClamp ?? level)) : 1;
}

/**
 * A material texture as render-engine uploads one (`TextureData`): RGBA8 texels, level 0 first,
 * each level half the previous one, with its sampler. One level means no mipmaps; none are
 * generated. `srgb` for colour (base colour, emissive), linear for data (normal,
 * metallic-roughness, occlusion), as glTF prescribes. Rows run top-down from v = 0, as in glTF.
 * `anisotropy` is the page's texture anisotropy (render-engine `World::set_texture_anisotropy`,
 * default 1), which a sampler without its own `anisotropyClamp` follows; `applyTextureQuality`
 * (`quality.js`) changes it later.
 */
export function textureFromData({ width, height, srgb, levels, sampler = DEFAULT_SAMPLER, anisotropy = 1 }: TextureData): DataTexture {
  const texture = new DataTexture(levels[0], width, height, RGBAFormat, UnsignedByteType);
  const mipmapped = levels.length > 1;
  texture.mipmaps = mipmapped
    ? levels.map((data, i) => ({ data, width: Math.max(1, width >> i), height: Math.max(1, height >> i) }))
    : [];
  return applySampler(texture, { srgb, sampler, mipmapped, anisotropy });
}

/**
 * Samples `texture` as render-engine samples a texture uploaded with `sampler` (`textureFromData`'s
 * settings, for any texture with its mip chain in place): wrapping, filters, anisotropy at the
 * page's level `anisotropy`, colour space, no generated mipmaps, rows as stored.
 */
export function applySampler<T extends Texture>(
  texture: T,
  { srgb, sampler = DEFAULT_SAMPLER, mipmapped, anisotropy = 1 }: { srgb: boolean; sampler?: Readonly<Sampler>; mipmapped: boolean; anisotropy?: number },
): T {
  Object.assign(texture, {
    wrapS: WRAP[sampler.addressModeU],
    wrapT: WRAP[sampler.addressModeV],
    magFilter: sampler.magFilter === 'nearest' ? NearestFilter : LinearFilter,
    minFilter: minFilterOf(sampler.minFilter, sampler.mipmapFilter, mipmapped),
    generateMipmaps: false,
    flipY: false,
    unpackAlignment: 1,
    colorSpace: srgb ? SRGBColorSpace : LinearSRGBColorSpace,
    anisotropy: samplerAnisotropy(sampler, anisotropy),
    needsUpdate: true,
  });
  // `applyTextureQuality` sets the page's level on textures that follow it.
  texture.userData.sampler = { ...DEFAULT_SAMPLER, ...sampler };
  return texture;
}

/** Geometric specular anti-aliasing's defaults (render-engine `SpecularAntiAliasing::default`, #264). */
export const SPECULAR_AA_DEFAULTS: Readonly<SpecularAntiAliasing> = Object.freeze({ variance: 0.03, threshold: 0.05 });

/** Baked occlusion's defaults (render-engine `BakedOcclusion::default`, #373): both terms. */
export const BAKED_OCCLUSION_DEFAULTS: Readonly<BakedOcclusion> = Object.freeze({ microShadowing: true, specularOcclusion: true });

/**
 * The share of a direct light that reaches a fragment whose occlusion map reads `occlusion`, lit
 * at `nDotL` (render-engine `BakedOcclusion::micro_shadowing`, #373): 1 where the map reads 1
 * or the light falls along the normal, `nDotL²` in a fully occluded cavity.
 */
export function microShadowing(nDotL: number, occlusion: number): number {
  if (!(occlusion < 1)) return 1;
  const m = Math.min(Math.max(nDotL / Math.sqrt(1 - Math.max(occlusion, 0)), 0), 1);
  return m * m;
}

/**
 * The share of the environment's specular light that reaches a fragment with ambient `visibility`,
 * viewed at `nDotV`, at GGX `roughness` (render-engine `BakedOcclusion::specular_occlusion`,
 * #373; Lagarde and de Rousiers 2014): in [0, 1], 1 where `visibility` is 1.
 */
export function bakedSpecularOcclusion(nDotV: number, visibility: number, roughness: number): number {
  return Math.min(Math.max((nDotV + visibility) ** 2 ** (-16 * roughness - 1) - 1 + visibility, 0), 1);
}

/** LitMaterial translucency's defaults (render-engine `Translucency::default`, #274). */
export const TRANSLUCENCY_DEFAULTS: Readonly<Translucency> = Object.freeze({ diffuseTransmission: 0.4, thickness: 0.005, forwardScatter: 0, forwardScatterExponent: 8 });
/** Foliage under a low sun (render-engine `Translucency::FOLIAGE`). */
export const FOLIAGE_TRANSLUCENCY: Readonly<Translucency> = Object.freeze({ ...TRANSLUCENCY_DEFAULTS, forwardScatter: 2 });

/** Leaf cards' edge-on fade (render-engine `CardFade::FOLIAGE`, #299): whole down to about 70°, gone at about 84°. */
export const FOLIAGE_CARD_FADE: Readonly<CardFade> = Object.freeze({ start: 0.35, end: 0.1 });

/** A card fade's numbers as the shaders take them: `start` in [0, 1], `end` in [0, start]. */
function clampCardFade({ start, end }: Readonly<CardFade>): CardFade {
  const s = Math.min(Math.max(start, 0), 1);
  return { start: s, end: Math.min(Math.max(end, 0), s) };
}

/**
 * The coverage an edge-on card fade keeps at `facing`, the |cos| of the angle between the card's
 * face and the view (render-engine `card_fade`, WGSL's smoothstep): 1 above `start`, 0 below
 * `end`, smooth between.
 */
export function cardFadeCoverage(facing: number, fade: Readonly<CardFade> = FOLIAGE_CARD_FADE): number {
  const { start, end } = clampCardFade(fade);
  if (!(start > end)) return facing < end ? 0 : 1;
  const t = Math.min(Math.max((facing - end) / (start - end), 0), 1);
  return t * t * (3 - 2 * t);
}

/**
 * The perceptual roughness a LitMaterial with `specularAntiAliasing` shades with, from its own and
 * the summed squared lengths of the shading normal's screen derivatives (render-engine
 * `SpecularAntiAliasing::roughness`): never lower, and unchanged where the normal does not vary.
 */
export function specularAntiAliasingRoughness(
  perceptualRoughness: number,
  normalChange: number,
  { variance, threshold }: Readonly<SpecularAntiAliasing> = SPECULAR_AA_DEFAULTS,
): number {
  const kernel = Math.min(2 * Math.max(0, variance) * normalChange, Math.max(0, threshold));
  if (!(kernel > 0)) return perceptualRoughness;
  const alpha = perceptualRoughness * perceptualRoughness;
  return Math.max(Math.sqrt(Math.sqrt(Math.min(alpha * alpha + kernel, 1))), perceptualRoughness);
}

/** Bevy `AlphaMode`: 'opaque', 'mask' (with `alphaCutoff`) or 'blend'. */
const ALPHA_MODES: readonly string[] = ['opaque', 'mask', 'blend', 'alphaToCoverage'];
const BACK_FACE_NORMALS: readonly string[] = ['flip', 'keep', 'mirror'];
const NORMAL_MAP_SPACES: readonly string[] = ['tangent', 'object'];
// The UV set a texture reads (render-engine `UvChannel`, #337): TEXCOORD_0 (three's `uv`) or
// TEXCOORD_1 (`uv1`).
const UV_CHANNELS: readonly string[] = ['uv0', 'uv1'];
// Below any UV: a geometry without `uv1` reads this, and the shader falls back to `uv`.
const UV1_ABSENT = -1e30;

const TEXTURE_UV1_DEFINES: Partial<Record<LitTextureName, string>> = {
  baseColorTexture: 'LIT_BASE_COLOR_UV1',
  emissiveTexture: 'LIT_EMISSIVE_UV1',
  metallicRoughnessTexture: 'LIT_METALLIC_ROUGHNESS_UV1',
  occlusionTexture: 'LIT_OCCLUSION_UV1',
  normalMapTexture: 'LIT_NORMAL_MAP_UV1',
};

const TEXTURE_DEFINES: Partial<Record<LitTextureName, string>> = {
  baseColorTexture: 'LIT_BASE_COLOR_TEXTURE',
  emissiveTexture: 'LIT_EMISSIVE_TEXTURE',
  metallicRoughnessTexture: 'LIT_METALLIC_ROUGHNESS_TEXTURE',
  occlusionTexture: 'LIT_OCCLUSION_TEXTURE',
  normalMapTexture: 'LIT_NORMAL_MAP',
};

/**
 * Bevy `StandardMaterial` (the glTF core subset render-engine covers): linear base colour and
 * alpha, metallic, perceptual roughness, reflectance (0.5 = 4% F0), emissive radiance (cd/m²),
 * each times its texture (`TEXCOORD_0`, three's `uv`, or with its `*Channel: 'uv1'`
 * `TEXCOORD_1`, `uv1`, #337: a map baked onto unique UVs beside tiling ones; a geometry without
 * `uv1` reads `uv` there, as Bevy does); the mesh's `color` attribute (glTF
 * `COLOR_0`) multiplies the base colour. Normal maps need the mesh's MikkTSpace `tangent`
 * attribute. Alpha modes sort and draw like Bevy's phases (opaque, then masked, then blended back
 * to front by object origin) and masked or blended materials cut their shadows out. On a
 * `SkinnedMesh` it skins on the GPU (Bevy's four-influence linear blend), shadows included.
 * The parameters are fixed at construction.
 */
export class LitMaterial extends ShaderMaterial {
  declare readonly isLitMaterial: true;
  declare readonly alphaMode: AlphaMode;
  declare readonly doubleSided: boolean;
  declare readonly backFaceNormals: BackFaceNormals;
  declare readonly normalMapSpace: NormalMapSpace;
  /** Each bound texture's UV set (#337), by its parameter name. */
  declare readonly uvChannels: Readonly<Partial<Record<LitTextureName, UvChannel>>>;
  declare readonly unlit: boolean;
  /** The wear mask's kind, or null without wear. */
  declare readonly wearKind: WearKind | null;
  /** The resolved sampling, or null when plain. */
  declare readonly sampling: ResolvedSampling | null;
  /** The specular anti-aliasing parameters, or null without it. */
  declare readonly specularAntiAliasing: SpecularAntiAliasing | null;
  /** The resolved baked occlusion (#373), or null without it (or without an occlusion map). */
  declare readonly bakedOcclusion: Readonly<BakedOcclusion> | null;
  /** Whether it reads the per-instance `instanceFade` attribute. */
  declare readonly instanceFade: boolean;
  /** The resolved wind response, or null. */
  declare readonly wind: Readonly<Required<FoliageWind>> | null;
  /** The resolved translucency, or null without it. */
  declare readonly translucency: Readonly<Translucency> | null;
  /** The resolved card fade, or null without it (or for an opaque or blended material). */
  declare readonly cardFade: Readonly<CardFade> | null;
  /** The resolved detail normal (#314), or null without it. */
  declare readonly detailNormal: ResolvedSurfaceDetail['detailNormal'];
  /** The resolved moss (#314), or null without it. */
  declare readonly moss: ResolvedSurfaceDetail['moss'];
  /** The resolved wetness (#314), or null without it; `uniforms.wetness.value.x` is its amount. */
  declare readonly wetness: ResolvedSurfaceDetail['wetness'];
  /** The resolved crown volume (#342), or null without it. */
  declare readonly foliageVolume: ResolvedFoliageVolume['volume'];
  /** The resolved parallax mapping (#362), or null without a depth map. */
  declare readonly parallax: Readonly<ParallaxValues> | null;
  /** The resolved impostor (#388), or null without one. */
  declare readonly impostor: ResolvedImpostor['impostor'];
  /** The layered surface (#393), or null without one. */
  declare readonly layered: Readonly<LayeredSurface> | null;
  /** The features it is drawn with and why the others asked for fall back (#399, `resolveFeatures`). */
  declare readonly features: ResolvedFeatures;

  constructor({
    baseColor = [1, 1, 1],
    alpha = 1,
    metallic = 0,
    perceptualRoughness = 0.5,
    reflectance = 0.5,
    emissive = [0, 0, 0],
    baseColorTexture = null,
    baseColorChannel = 'uv0',
    emissiveTexture = null,
    emissiveChannel = 'uv0',
    metallicRoughnessTexture = null,
    metallicRoughnessChannel = 'uv0',
    normalMapTexture = null,
    normalMapSpace = 'tangent',
    normalMapChannel = 'uv0',
    occlusionTexture = null,
    occlusionChannel = 'uv0',
    depthMap = null,
    depthMapChannel = 'uv0',
    parallaxDepthScale = 0.1,
    parallaxMappingMethod = 'occlusion',
    maxReliefMappingSearchSteps = 5,
    maxParallaxLayerCount = 16,
    parallaxFade = null,
    parallaxDepthOffset = false,
    alphaMode = 'opaque',
    alphaCutoff = 0.5,
    blendShadowAlphaCutoff = 0.05,
    depthBias = null,
    doubleSided = false,
    backFaceNormals = 'flip',
    unlit = false,
    wear = null,
    sampling = null,
    specularAntiAliasing = null,
    bakedOcclusion = null,
    instanceFade = false,
    wind = null,
    translucency = null,
    cardFade = null,
    detailNormal = null,
    moss = null,
    wetness = null,
    surfaceMaskTexture = null,
    surfaceMaskChannel = 'uv0',
    foliageVolume = null,
    impostor = null,
    layered = null,
  }: LitMaterialParameters = {}) {
    // An impostor always cuts out (#388).
    if (impostor && (alphaMode === 'opaque' || alphaMode === 'blend')) {
      alphaMode = 'mask';
      alphaCutoff = 0.5;
    }
    // Its normal map is in the mesh's frame.
    if (impostor) normalMapSpace = 'object';
    if (!ALPHA_MODES.includes(alphaMode)) throw new Error(`unknown alphaMode ${alphaMode}`);
    if (!BACK_FACE_NORMALS.includes(backFaceNormals)) throw new Error(`unknown backFaceNormals ${backFaceNormals}`);
    if (!NORMAL_MAP_SPACES.includes(normalMapSpace)) throw new Error(`unknown normalMapSpace ${normalMapSpace}`);
    const { constant, slopeScale } = depthBias ?? { constant: 0, slopeScale: 0 };
    if (!Number.isInteger(constant) || !Number.isFinite(slopeScale)) throw new Error(`depthBias needs an integer constant and a finite slopeScale, not ${constant} and ${slopeScale}`);
    const channels: Record<LitTextureName, UvChannel> = {
      baseColorTexture: baseColorChannel,
      emissiveTexture: emissiveChannel,
      metallicRoughnessTexture: metallicRoughnessChannel,
      occlusionTexture: occlusionChannel,
      normalMapTexture: normalMapChannel,
      surfaceMaskTexture: surfaceMaskChannel,
      depthMap: depthMapChannel,
    };
    for (const [name, channel] of Object.entries(channels) as [LitTextureName, UvChannel][]) {
      if (!UV_CHANNELS.includes(channel)) throw new Error(`unknown ${name.replace('Texture', 'Channel')} ${channel}`);
    }
    const plant = resolveWind(wind);
    // How its features compose (#399, render-engine `StandardMaterial::features`): resolved once
    // here; what falls back is dropped before anything below reads it.
    const sampledRequest = resolveSampling(sampling);
    const asked: [Feature, unknown][] = [
      ['unlit', unlit],
      ['cutOut', alphaMode === 'mask' || alphaMode === 'alphaToCoverage'],
      ['normalMap', normalMapTexture && normalMapSpace === 'tangent'],
      ['objectNormalMap', normalMapTexture && normalMapSpace === 'object'],
      ['occlusionMap', occlusionTexture],
      ['layered', layered],
      ['layeredAttributeMasks', layered && (layered.masks ?? 'attribute') === 'attribute'],
      ['impostor', impostor],
      ['detailNormal', detailNormal && { ...DETAIL_NORMAL_DEFAULTS, ...detailNormal }.strength > 0],
      ['moss', moss && { ...MOSS_FOREST, ...(moss === true ? {} : moss) }.amount > 0],
      ['wetness', wetness && { ...WETNESS_SOAKED, ...(wetness === true ? {} : wetness) }.amount > 0],
      ['wear', wear],
      ['sampling', sampledRequest],
      ['parallax', depthMap],
      ['cardFade', cardFade],
      ['bakedOcclusion', bakedOcclusion],
      ['foliageVolume', foliageVolume],
      ['windAttribute', plant?.weights === 'attribute'],
    ];
    const features = resolveFeatures(asked.filter(([, on]) => Boolean(on)).map(([f]) => f));
    const on = new Set(features.active);
    if (!on.has('normalMap') && !on.has('objectNormalMap')) normalMapTexture = null;
    if (!on.has('occlusionMap')) occlusionTexture = null;
    if (!on.has('layered')) layered = null;
    if (!on.has('detailNormal')) detailNormal = null;
    if (!on.has('moss')) moss = null;
    if (!on.has('wetness')) wetness = null;
    if (!on.has('wear')) wear = null;
    if (!on.has('parallax')) depthMap = null;
    if (!on.has('cardFade')) cardFade = null;
    if (!on.has('bakedOcclusion')) bakedOcclusion = null;
    if (!on.has('foliageVolume')) foliageVolume = null;
    // A layered surface (#393) reads its layers in place of the material's own maps, on an
    // object-space normal map's normal (#609, the only normal map left active under it).
    const textures: Partial<Record<LitTextureName, Texture | null>> = layered ? { normalMapTexture } : { baseColorTexture, emissiveTexture, metallicRoughnessTexture, normalMapTexture, occlusionTexture };
    const defines: Record<string, unknown> = { ...NO_LOCAL_LIGHTS };
    for (const [name, define] of Object.entries(TEXTURE_DEFINES) as [LitTextureName, string][]) {
      if (textures[name]) defines[define] = '';
    }
    // Textures on TEXCOORD_1 (#337).
    for (const [name, define] of Object.entries(TEXTURE_UV1_DEFINES) as [LitTextureName, string][]) {
      if (textures[name] && channels[name] === 'uv1') defines[define] = '';
    }
    if (alphaMode === 'mask') defines.LIT_ALPHA_MASK = '';
    if (alphaMode === 'alphaToCoverage') defines.LIT_ALPHA_TO_COVERAGE = '';
    if (alphaMode === 'blend') defines.LIT_ALPHA_BLEND = '';
    if (doubleSided) defines.LIT_DOUBLE_SIDED = '';
    // Kept or mirrored back faces (#278); flipped ones need no define.
    if (doubleSided && backFaceNormals === 'keep') defines.LIT_BACK_FACE_KEEP = '';
    if (doubleSided && backFaceNormals === 'mirror') defines.LIT_BACK_FACE_MIRROR = '';
    // Object-space normal maps (render-engine `NormalMapSpace::Object`, #329).
    if (textures.normalMapTexture && normalMapSpace === 'object') defines.LIT_OBJECT_NORMAL_MAP = '';
    if (unlit) defines.LIT_UNLIT = '';
    // Foliage wind (#273): the vertices move in Lighting.wind.
    if (plant) defines.LIT_WIND = '';
    if (plant?.weights === 'vertexColor') defines.LIT_WIND_VERTEX_COLOR = '';
    // From the geometry's `_wind` attribute (#312): the colour keeps tinting.
    if (plant?.weights === 'attribute') defines.LIT_WIND_ATTRIBUTE = '';
    if (wear) {
      if (!(wear.kind in WEAR_KINDS)) throw new Error(`unknown wear kind ${wear.kind}`);
      if (!wear.mask) throw new Error('wear needs its mask');
      defines.LIT_WEAR = '';
      defines.LIT_WEAR_KIND = WEAR_KINDS[wear.kind];
    }
    // Geometric specular anti-aliasing (#264): `true` for the defaults, or { variance, threshold }.
    const specularAa = specularAntiAliasing ? { ...SPECULAR_AA_DEFAULTS, ...(specularAntiAliasing === true ? {} : specularAntiAliasing) } : null;
    if (specularAa) defines.LIT_SPECULAR_AA = '';
    // Baked occlusion (#373): `true` for both terms, or { microShadowing, specularOcclusion };
    // lit materials with an occlusion map only.
    const baked = bakedOcclusion ? Object.freeze({ ...BAKED_OCCLUSION_DEFAULTS, ...(bakedOcclusion === true ? {} : bakedOcclusion) }) : null;
    if (baked?.microShadowing) defines.LIT_MICRO_SHADOWING = '';
    if (baked?.specularOcclusion) defines.LIT_BAKED_SPECULAR_OCCLUSION = '';
    // Per-instance dither fade (#277): the geometry's `instanceFade` attribute.
    if (instanceFade) defines.LIT_INSTANCE_FADE = '';
    // Foliage translucency (#274): `true` for the defaults, or { diffuseTransmission, thickness,
    // forwardScatter, forwardScatterExponent }; none at zero transmission.
    const translucentParams = translucency ? { ...TRANSLUCENCY_DEFAULTS, ...(translucency === true ? {} : translucency) } : null;
    const translucent = translucentParams && translucentParams.diffuseTransmission > 0 ? Object.freeze(translucentParams) : null;
    if (translucent) defines.LIT_TRANSLUCENCY = '';
    // Edge-on card fade (#299): `true` for FOLIAGE_CARD_FADE, or { start, end }; cut-out cards
    // only (not impostors, #399), the camera's pass only (shadows keep the whole card).
    const cardFaded = cardFade ? Object.freeze(clampCardFade({ ...FOLIAGE_CARD_FADE, ...(cardFade === true ? {} : cardFade) })) : null;
    if (cardFaded) defines.LIT_CARD_FADE = '';
    // Detail normals, moss and wetness (#314); lit materials only.
    const surface = resolveSurfaceDetail(unlit ? {} : { detailNormal, moss, wetness, surfaceMaskTexture });
    Object.assign(defines, surface.defines);
    // A layered surface (#393), its layers and masks.
    const layers: ResolvedLayered | null = layered ? resolveLayered(layered, surfaceMaskTexture) : null;
    if (layers) Object.assign(defines, layers.defines);
    const maskTexture = surface.defines.LIT_SURFACE_MASK !== undefined || layers?.defines.LIT_LAYERED_MASK_TEXTURE !== undefined || layers?.defines.LIT_LAYERED_SECOND_MASK_TEXTURE !== undefined;
    if (maskTexture && surfaceMaskChannel === 'uv1') defines.LIT_SURFACE_MASK_UV1 = '';
    // Parallax mapping (#362), unlit materials too (Bevy parallaxes before it reads any texture).
    // Its pixel depth offset (#382) where the material writes depth.
    const depthOffset = parallaxDepthOffset && alphaMode !== 'blend';
    const parallax = resolveParallax({ depthMap, parallaxDepthScale, parallaxMappingMethod, maxReliefMappingSearchSteps, maxParallaxLayerCount, parallaxFade, parallaxDepthOffset: depthOffset });
    Object.assign(defines, parallax.defines);
    if (parallax.parallax && depthMapChannel === 'uv1') defines.LIT_DEPTH_MAP_UV1 = '';
    if (Object.keys(defines).some((d) => d.endsWith('_UV1'))) defines.LIT_UV1 = '';
    // The crown's volume (#342): { centre, radii } in the object's frame and any of CROWN_DEFAULTS'.
    const crown = resolveFoliageVolume(foliageVolume, unlit);
    Object.assign(defines, crown.defines);
    // An octahedral impostor (#388): its card faces the camera and samples the atlas.
    const impostorAtlas = resolveImpostor(impostor, Boolean(normalMapTexture));
    Object.assign(defines, impostorAtlas.defines);
    const sampled = on.has('sampling') ? sampledRequest : null;
    if (sampled) Object.assign(defines, samplingDefines(sampled));
    const samplingUniforms = sampled
      ? (({ params, seed }: { params: number[][]; seed: number }) => ({
          samplingParams: { value: params.map((p) => new Vector4(...(p as [number, number, number, number]))) },
          samplingSeed: { value: seed },
        }))(samplingValues(sampled))
      : {};
    super({
      glslVersion: GLSL3,
      vertexShader: litVertex,
      fragmentShader: litFragment,
      uniforms: {
        baseColor: { value: new Vector4(baseColor[0], baseColor[1], baseColor[2], alpha) },
        emissive: { value: new Vector3(...emissive) },
        metallic: { value: metallic },
        perceptualRoughness: { value: perceptualRoughness },
        reflectance: { value: reflectance },
        // Masked: the material's cutoff. Blended: the shadow pass's (Bevy's 0.05 by default).
        // Alpha-to-coverage: Bevy's 0.5 (its shadows cut out at 0.05, `#shadowMaterial`).
        alphaCutoff: { value: alphaMode === 'blend' ? blendShadowAlphaCutoff : alphaMode === 'mask' ? alphaCutoff : alphaMode === 'alphaToCoverage' ? 0.5 : 0 },
        ...Object.fromEntries(Object.entries(textures).map(([name, t]) => [name, { value: t }])),
        // Wear (#215): the mask, as data (no sRGB decode), and the draw's wear in [0, 1].
        ...(wear ? { wearMask: { value: wear.mask }, wearAmount: { value: wear.amount ?? 0 } } : {}),
        // Non-repetitive sampling (#263): its numbers; the modes are defines.
        ...samplingUniforms,
        ...(specularAa
          ? { specularAntiAliasing: { value: new Vector2(Math.max(0, specularAa.variance), Math.min(1, Math.max(0, specularAa.threshold))) } }
          : {}),
        ...(plant ? { windMaterial: { value: new Vector4(...windMaterialFields(plant)) } } : {}),
        ...(translucent
          ? {
              translucency: {
                value: new Vector4(
                  Math.min(translucent.diffuseTransmission, 1),
                  Math.max(translucent.thickness, 0),
                  Math.max(translucent.forwardScatter, 0),
                  Math.max(translucent.forwardScatterExponent, 1),
                ),
              },
            }
          : {}),
        ...(cardFaded ? { cardFade: { value: new Vector2(cardFaded.start, cardFaded.end) } } : {}),
        ...surface.uniforms,
        ...crown.uniforms,
        ...parallax.uniforms,
        ...impostorAtlas.uniforms,
        ...(layers?.uniforms ?? {}),
        ...frameUniforms(),
      },
      defines,
      side: doubleSided ? DoubleSide : FrontSide,
      // Blended: straight alpha over what is behind, depth tested but not written, one pass
      // for both faces (Bevy's Transparent3d).
      transparent: alphaMode === 'blend',
      depthWrite: alphaMode !== 'blend',
      // three's offset is positive away from the camera; it turns it itself for a reversed buffer.
      polygonOffset: constant !== 0 || slopeScale !== 0,
      polygonOffsetFactor: -slopeScale,
      polygonOffsetUnits: -constant,
      // Alpha-to-coverage (#276): the multisampled main pass covers by the sharpened alpha.
      alphaToCoverage: alphaMode === 'alphaToCoverage',
      forceSinglePass: true,
    });
    // Attributes the mesh does not have: no tangents, white vertex colours, no fade, no wind weights.
    this.defaultAttributeValues = {
      ...this.defaultAttributeValues,
      tangent: [0, 0, 0, 0],
      color: [1, 1, 1, 1],
      instanceFade: [1],
      _wind: [0, 0, 0, 0],
      _surface_mask: [0, 0, 0, 0],
      _surface_mask_1: [0, 0, 0, 0],
      uv1: [UV1_ABSENT, 0],
    } as unknown as AttributeDefaults;
    this.isLitMaterial = true;
    this.toneMapped = false;
    this.instanceFade = Boolean(instanceFade);
    this.alphaMode = alphaMode;
    this.doubleSided = doubleSided;
    this.backFaceNormals = backFaceNormals;
    this.normalMapSpace = normalMapSpace;
    // Each bound texture's UV set (#337).
    this.uvChannels = Object.freeze(
      Object.fromEntries((Object.entries(channels) as [LitTextureName, UvChannel][]).filter(([name]) => (name === 'surfaceMaskTexture' ? maskTexture : name === 'depthMap' ? parallax.parallax : textures[name]))),
    );
    this.unlit = unlit;
    this.wearKind = wear ? wear.kind : null;
    this.sampling = sampled;
    this.specularAntiAliasing = specularAa;
    this.bakedOcclusion = baked && (baked.microShadowing || baked.specularOcclusion) ? baked : null;
    this.wind = plant;
    this.translucency = translucent;
    this.cardFade = cardFaded;
    this.detailNormal = surface.detailNormal;
    this.moss = surface.moss;
    this.wetness = surface.wetness;
    this.foliageVolume = crown.volume;
    this.parallax = parallax.parallax;
    this.impostor = impostorAtlas.impostor;
    this.layered = layers?.surface ?? null;
    this.features = features;
  }

  /**
   * The LitMaterial for a material three's GLTFLoader made: `MeshStandardMaterial` (or
   * `MeshPhysicalMaterial`, whose extensions are dropped) or, for `KHR_materials_unlit`,
   * `MeshBasicMaterial`. Maps glTF's factors and textures the way Bevy's glTF loader does, each
   * texture at its `texCoord` (three's `texture.channel`, #337). The material's `extras` (three's
   * `userData`) may state `normalMapSpace: 'object'` for a normal map baked in object space, as
   * asset-tooling's kits do.
   */
  static fromGltf(material: Material): LitMaterial;
  static fromGltf(material: GltfMaterial): LitMaterial {
    const channel = (texture: Texture | null | undefined): UvChannel => (texture?.channel === 1 ? 'uv1' : 'uv0');
    const color: Vec3 = material.color ? [material.color.r, material.color.g, material.color.b] : [1, 1, 1];
    const alphaMode: AlphaMode = material.transparent ? 'blend' : material.alphaTest > 0 ? 'mask' : 'opaque';
    const common: LitMaterialParameters = {
      baseColor: color,
      alpha: material.opacity ?? 1,
      baseColorTexture: material.map ?? null,
      baseColorChannel: channel(material.map),
      alphaMode,
      alphaCutoff: alphaMode === 'mask' ? material.alphaTest : 0.5,
      doubleSided: material.side === DoubleSide,
    };
    if (material.isMeshBasicMaterial) return new LitMaterial({ ...common, unlit: true });
    const e = material.emissive;
    const strength = material.emissiveIntensity ?? 1;
    return new LitMaterial({
      ...common,
      metallic: material.metalness ?? 0,
      perceptualRoughness: material.roughness ?? 1,
      metallicRoughnessTexture: material.roughnessMap ?? material.metalnessMap ?? null,
      metallicRoughnessChannel: channel(material.roughnessMap ?? material.metalnessMap),
      normalMapTexture: material.normalMap ?? null,
      normalMapSpace: material.userData?.normalMapSpace === 'object' ? 'object' : 'tangent',
      normalMapChannel: channel(material.normalMap),
      occlusionTexture: material.aoMap ?? null,
      occlusionChannel: channel(material.aoMap),
      emissive: e ? [e.r * strength, e.g * strength, e.b * strength] : [0, 0, 0],
      emissiveTexture: material.emissiveMap ?? null,
      emissiveChannel: channel(material.emissiveMap),
      // An octahedral impostor's atlas (asset-tooling#1060, #388): drawn on its card (`impostorCard`).
      impostor: impostorLayout(material.userData?.octahedralImpostor),
    });
  }
}

/**
 * Whether a pixel of an instance at `fade` (−1..=1) is drawn by its dither value `noise` in
 * [0, 1): render-engine's `world::fade_keeps`, in 32767 steps, as the shader's `fadedOut`.
 */
export function fadeKeeps(fade: number, noise: number): boolean {
  const v = Number.isNaN(fade) ? 32767 : Math.floor(Math.fround(Math.min(Math.max(fade, -1), 1) * 32767));
  const n = Math.trunc(Math.fround(noise * 32767));
  return v >= 0 ? n < v : n >= 32767 + v;
}

/** WaterMaterial's defaults: clear, calm fresh water (render-engine `WaterMaterial::default`). */
export const DEFAULT_WATER: Readonly<Required<WaterParameters>> = Object.freeze<Required<WaterParameters>>({
  absorption: [0.5, 0.2, 0.18],
  scattering: [0.004, 0.012, 0.012],
  flow: [0, 0],
  flowSpace: 'world',
  rippleScale: 1.2,
  rippleStrength: 0.03,
  rippleDrift: 0.04,
  perceptualRoughness: 0.06,
  refraction: 0.02,
  fallbackDepth: 4,
  waves: 0,
  waveLength: 0.3,
  waveDirection: [0, 0],
  foam: 0,
  foamDepth: 0.06,
  foamWidth: 0.3,
  caustics: 0,
  causticScale: 0.35,
  vertexInputs: false,
  glow: [0, 0, 0],
  vertexThickness: false,
  bubbles: 0,
  bubbleSize: 0.08,
  marbling: 0,
  sheen: 0,
  doubleSided: false,
});

const FLOW_SPACES: readonly string[] = ['world', 'uv'];

/** The water effects (render-engine#229, `WaterEffects`) in the shader's bit order. */
export const WATER_EFFECTS: readonly WaterEffect[] = Object.freeze(['localFlow', 'waves', 'foam', 'caustics']);

/** The shader's bits for a list of water effect names (an unknown name is an error). */
export function waterEffectBits(effects: readonly WaterEffect[]): number {
  let bits = 0;
  for (const name of effects) {
    const i = WATER_EFFECTS.indexOf(name);
    if (i < 0) throw new Error(`unknown water effect ${name}`);
    bits |= 1 << i;
  }
  return bits;
}

/**
 * A water surface (render-engine `WaterMaterial`, #200): fresh water over a bed the scene draws.
 * Light from what is behind the surface loses `exp(-absorption · path)` per channel along the
 * view ray through the water and the bed's depth again (Beer–Lambert, 1/m, linear RGB); the
 * water body adds `scattering` (linear albedo) lit like a diffuse surface in proportion to what
 * it absorbed; the surface reflects like a dielectric with water's F0 (0.02): the sun, the local
 * lights and the environment or sky. Ripples are two scales of gradient noise moved by `flow`
 * (m/s, in world x/z for `flowSpace: 'world'`, or along `uv` authored in metres for `'uv'`) plus
 * `rippleDrift` (m/s) between the scales, `rippleScale` metres long and `rippleStrength` steep;
 * they advance with `Lighting.time`. `refraction` bends the view of the bed (0 off). Where
 * nothing is drawn behind it the water is `fallbackDepth` metres deep (times the mesh's vertex
 * colour alpha) over a black bed.
 *
 * Water v2 (render-engine#229), each off at zero and each switched by `Lighting.waterEffects`:
 * `waves` (slope) of four capillary-gravity wavelets from `waveLength` metres down, along
 * `waveDirection` (zero: with the current); `foam` (0 to 1) where the water is shallower than
 * `foamDepth` and within `foamWidth` metres of where it meets the bed, broken into patches;
 * `caustics` (0 to 1) of the sun on the visible bed, `causticScale` metres a cell, moving light
 * around without adding any; `vertexInputs` reads the vertex colour's r as the local current's
 * factor of `flow` (a flow map) and g as the foam allowed.
 *
 * `glow` (cd/m²) and `vertexThickness` are for the closed surface of a moving body of liquid
 * (render-engine `fluid::LiquidSurface`): the vertex colour's b holds its thickness in metres, so
 * a jet with the scene metres behind it stays clear. A film of it seethes with `bubbles` up to
 * `bubbleSize` metres wide, shows its colour in veins (`marbling`) and shimmers like oil (`sheen`),
 * each off at zero and switched with `foam`.
 *
 * `Lighting` draws it after the opaque draws and the sky, whose resolved depth and colour it
 * reads, and before the blended ones; it casts no shadow and writes no depth. The mesh needs
 * normals pointing out of the water. The parameters are fixed at construction; `setWater`
 * changes them in place.
 */
export class WaterMaterial extends ShaderMaterial {
  declare readonly isWaterMaterial: true;
  /** Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial. */
  declare readonly usesLighting: true;
  declare readonly doubleSided: boolean;
  /** Its parameters, `DEFAULT_WATER`'s where `setWater` left one out. */
  declare water: Readonly<Required<WaterParameters>>;

  constructor(params: WaterParameters = {}) {
    const p = { ...DEFAULT_WATER, ...params };
    if (!FLOW_SPACES.includes(p.flowSpace)) throw new Error(`unknown flowSpace ${p.flowSpace}`);
    const defines: Record<string, unknown> = { ...NO_LOCAL_LIGHTS };
    if (p.doubleSided) defines.LIT_DOUBLE_SIDED = '';
    super({
      glslVersion: GLSL3,
      vertexShader: litVertex,
      fragmentShader: waterFragment,
      uniforms: {
        perceptualRoughness: { value: 0 },
        // The lit BRDF's F0 = 0.16 · reflectance² = 0.02.
        reflectance: { value: Math.sqrt(0.02 / 0.16) },
        waterAbsorption: { value: new Vector4() },
        waterScattering: { value: new Vector4() },
        waterFlow: { value: new Vector4() },
        waterParams: { value: new Vector4() },
        waterWaves: { value: new Vector4() },
        waterEffects: { value: new Vector4() },
        waterGlow: { value: new Vector3() },
        waterLiquid: { value: new Vector4() },
        ...frameUniforms(),
      },
      defines,
      side: p.doubleSided ? DoubleSide : FrontSide,
      // Drawn in its own part of the main pass (Lighting.render): depth tested, not written, and
      // its whole colour written, since it composites what is behind it itself.
      transparent: true,
      depthWrite: false,
      blending: NoBlending,
      forceSinglePass: true,
    });
    this.defaultAttributeValues = { ...this.defaultAttributeValues, tangent: [0, 0, 0, 0], color: [1, 1, 1, 1] } as unknown as AttributeDefaults;
    this.isWaterMaterial = true;
    // Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial.
    this.usesLighting = true;
    this.toneMapped = false;
    this.doubleSided = p.doubleSided;
    this.setWater(p);
  }

  /** Changes the water's parameters (all but `doubleSided`) without a new program. */
  setWater(params: WaterParameters): void {
    const p = { ...DEFAULT_WATER, ...params };
    if (!FLOW_SPACES.includes(p.flowSpace)) throw new Error(`unknown flowSpace ${p.flowSpace}`);
    const u = this.uniforms;
    const nonNegative = (v: number): number => Math.max(0, v);
    u.perceptualRoughness.value = p.perceptualRoughness;
    u.waterAbsorption.value.set(...(p.absorption.map(nonNegative) as Vec3), p.rippleStrength);
    u.waterScattering.value.set(...(p.scattering.map(nonNegative) as Vec3), p.rippleDrift);
    u.waterFlow.value.set(p.flow[0], p.flow[1], Math.max(p.rippleScale, 1e-3), p.flowSpace === 'uv' ? 1 : 0);
    const clamp = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);
    u.waterParams.value.set(
      nonNegative(p.fallbackDepth),
      nonNegative(p.refraction),
      (p.vertexInputs ? 1 : 0) + (p.vertexThickness ? 2 : 0),
      clamp(p.foamWidth, 0.02, 4),
    );
    const [dx, dz] = p.waveDirection;
    const dl = Math.hypot(dx, dz);
    u.waterWaves.value.set(nonNegative(p.waves), clamp(p.waveLength, 0.02, 8), dl > 0 ? dx / dl : 0, dl > 0 ? dz / dl : 0);
    u.waterEffects.value.set(
      clamp(p.foam, 0, 1),
      clamp(p.foamDepth, 0.01, 1),
      clamp(p.caustics, 0, 1),
      clamp(p.causticScale, 0.05, 4),
    );
    u.waterGlow.value.set(...(p.glow.map(nonNegative) as Vec3));
    const film = p.vertexThickness ? 1 : 0;
    u.waterLiquid.value.set(
      film * clamp(p.bubbles, 0, 1),
      clamp(p.bubbleSize, 0.005, 1),
      film * clamp(p.marbling, 0, 1),
      film * clamp(p.sheen, 0, 1),
    );
    this.water = Object.freeze({ ...p, doubleSided: this.doubleSided });
  }
}

/**
 * Whether `object` opts out of every shadow view, like Bevy's `NotShadowCaster` component: its own
 * `userData.notShadowCaster`, not inherited by its children. three's `castShadow` defaults to
 * false, so it cannot be the opt-out without turning every unmarked mesh off.
 */
export function notShadowCaster(object: Object3D): boolean {
  return object.userData.notShadowCaster === true;
}

/**
 * How many sun cascades, nearest first, `object` casts into: its own `userData.shadowCascades`
 * (a whole number from 0), not inherited by its children, or all of them. Small detail can stay
 * out of the far cascades, where it covers less than a texel. Spot and point views ignore it.
 */
export function shadowCascades(object: Object3D): number {
  const n = object.userData.shadowCascades;
  return Number.isInteger(n) && n >= 0 ? n : Infinity;
}

/**
 * The geometry `object` casts with into sun cascade `cascade` (nearest 0): its own
 * `userData.shadowGeometry`, one geometry for every shadow view or an array per cascade (the last
 * entry for later ones), not inherited by its children; otherwise its own geometry. Spot and
 * point views take cascade 0's. A proxy keeps the attributes the shadow pass reads: positions,
 * skin joints and weights on a skinned mesh, and UVs where the material cuts out by alpha.
 */
export function shadowGeometry(object: Object3D, cascade = 0): BufferGeometry {
  const proxy = object.userData.shadowGeometry;
  const g = Array.isArray(proxy) ? proxy[Math.min(cascade, proxy.length - 1)] : proxy;
  return g?.isBufferGeometry ? g : (object as AnyObject).geometry!;
}

/**
 * The world radius `minCasterTexels` compares for `object`: its geometry's bounding sphere
 * scaled by its largest world axis (a skinned mesh's in its bind pose); Infinity for what is
 * never culled by size (batched or instanced meshes, which are culled per instance, and objects
 * without geometry).
 */
export function casterRadius(object: Object3D): number;
export function casterRadius(object: MeshLike): number {
  const geometry = object.geometry;
  if (!object.isMesh || object.isBatchedMesh || object.isInstancedMesh || !geometry?.isBufferGeometry) return Infinity;
  if (geometry.boundingSphere === null) geometry.computeBoundingSphere();
  const m = object.matrixWorld.elements;
  const scale = Math.sqrt(
    Math.max(m[0] * m[0] + m[1] * m[1] + m[2] * m[2], m[4] * m[4] + m[5] * m[5] + m[6] * m[6], m[8] * m[8] + m[9] * m[9] + m[10] * m[10]),
  );
  return geometry.boundingSphere!.radius * scale;
}

/** Opaque, then alpha-masked draws (Bevy's Opaque3d and AlphaMask3d), each three's way. */
function opaqueSort(a: RenderItem, b: RenderItem): number {
  const phase = (item: RenderItem): number => ((item.material as AnyMaterial).alphaMode === 'mask' || (item.material as AnyMaterial).alphaMode === 'alphaToCoverage' ? 1 : 0);
  return (
    phase(a) - phase(b) ||
    a.groupOrder - b.groupOrder ||
    a.renderOrder - b.renderOrder ||
    a.material.id - b.material.id ||
    (a.materialVariant ?? 0) - (b.materialVariant ?? 0) ||
    a.z - b.z ||
    a.id - b.id
  );
}

/** Blended draws from back to front by object origin in view space (Bevy's Transparent3d). */
function transparentSort(camera: Camera): (a: RenderItem, b: RenderItem) => number {
  const v = camera.matrixWorldInverse.elements;
  const viewZ = (item: RenderItem): number => {
    const m = item.object.matrixWorld.elements;
    return v[2] * m[12] + v[6] * m[13] + v[10] * m[14] + v[14];
  };
  return (a: RenderItem, b: RenderItem) =>
    a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder || viewZ(a) - viewZ(b) || a.id - b.id;
}

/** Turns a define on or off, recompiling when it changes. */
function setDefine(material: ShaderMaterial, name: string, on: boolean): void {
  if (on === Object.hasOwn(material.defines, name)) return;
  if (on) material.defines[name] = '';
  else delete material.defines[name];
  material.needsUpdate = true;
}

/** A reverse-Z comparison depth texture with Bevy's linear shadow sampler. */
function comparisonDepth<T extends DepthTextureType | CubeDepthTexture>(depthTexture: T): T {
  depthTexture.compareFunction = GreaterEqualCompare;
  depthTexture.minFilter = LinearFilter;
  depthTexture.magFilter = LinearFilter;
  return depthTexture;
}

function shadowTarget(size: number): WebGLRenderTarget {
  const depthTexture = comparisonDepth(new DepthTexture(size, size, FloatType));
  return new WebGLRenderTarget(size, size, { depthBuffer: true, depthTexture, type: HalfFloatType });
}

// A spot or point-light map: a comparison depth texture plus the depth in an R32F colour target
// (linear, for the soft-shadow blocker search).
const LOCAL_COLOR = {
  type: FloatType,
  format: RedFormat,
  minFilter: LinearFilter,
  magFilter: LinearFilter,
  generateMipmaps: false,
  colorSpace: LinearSRGBColorSpace,
};

function spotShadowTarget(size: number): WebGLRenderTarget {
  const depthTexture = comparisonDepth(new DepthTexture(size, size, FloatType));
  return new WebGLRenderTarget(size, size, { ...LOCAL_COLOR, depthBuffer: true, depthTexture });
}

function pointShadowTarget(size: number): WebGLCubeRenderTarget {
  const target = new WebGLCubeRenderTarget(size, { ...LOCAL_COLOR, depthBuffer: true });
  // three.js allocates cube depth as DEPTH_COMPONENT24 (Bevy: Depth32Float).
  target.depthTexture = comparisonDepth(new CubeDepthTexture(size, UnsignedIntType)) as unknown as DepthTextureType;
  return target;
}

/**
 * The frame's lights, sky colour, exposure and tone mapping, and the passes that render a scene
 * with them. Fields mirror render-engine's `Scene` and `Camera` (Bevy units).
 */
export class Lighting {
  declare luts: ToneMappingLuts;
  /** Linear RGB written where nothing is drawn; tone mapped, not exposed (Bevy ClearColor). */
  declare clearColor: Vec3;
  /**
   * Alpha written where nothing is drawn: 1 is opaque; below 1 the page shows through a canvas
   * created with `alpha: true` (premultiplied, three's default).
   */
  declare clearAlpha: number;
  declare ev100: number;
  /** 'tonyMcMapface' (Bevy's default), 'agx' or 'acesFitted'. */
  declare tonemapping: ToneMapping;
  /** 'gaussian' (Bevy's default) or 'hardware2x2': the filter of the sun's shadows and of point and spot shadows that are not soft. */
  declare shadowFilter: ShadowFilter;
  /**
   * `{ direction, color, illuminance, shadows }`: direction the light travels, linear colour,
   * lux, and `DEFAULT_SUN_SHADOWS`-shaped cascades or null.
   */
  declare sun: Sun | null;
  /** `{ color, brightness }` (cd/m²). */
  declare ambient: Ambient;
  /** `{ diffuse, specular, intensity }`: cube maps from loadCubemap, cd/m² scale. */
  declare environment: (EnvironmentMap & { mipLevels?: number }) | null;
  /** `{ color: rgba, directionalLightColor: rgba, directionalLightExponent, falloff }`. */
  declare fog: Fog | null;
  /**
   * `{ position, color, intensity, range, radius, shadows }`: lumens, metres, and
   * `POINT_LIGHT_SHADOWS`-shaped cube-map shadows or null. Shaded before the spot lights and the
   * sun (Bevy's order), shadow casters first.
   */
  declare pointLights: PointLight[];
  /**
   * `{ position, direction, color, intensity, range, radius, innerAngle, outerAngle, shadows }`:
   * the direction the light points, lumens over the full sphere like a point light's, radians
   * off the axis, and `SPOT_LIGHT_SHADOWS`-shaped shadows or null.
   */
  declare spotLights: SpotLight[];
  /** Minimum point and spot light slots compiled into shaders. Zero keeps exact counts.
   * Extra lights still draw. Shadow counts and filtering still select their own programs. */
  pointLightCapacity = 0;
  spotLightCapacity = 0;
  /**
   * `{ direction, color, illuminance }`: an unshadowed directional light, the moon (lux; its
   * disc shows under a sky). Shaded with the sun (unshadowed lights first, Bevy's order).
   */
  declare moon: Moon | null;
  /**
   * `DEFAULT_SKY`-shaped: Bevy's physically based atmosphere (transmittance, multiscattering,
   * sky-view and aerial-view LUTs every frame) with the sun and moon discs, the sky drawn where
   * nothing else is and aerial perspective over the scene. With `environmentIntensity` it is
   * also the ambient light: rendered into a cube and filtered like Bevy's
   * `GeneratedEnvironmentMapLight` when its inputs change (then `environment` must be null). Under a sky
   * the sun's illuminance is the light above the atmosphere (`RAW_SUNLIGHT`). Needs
   * `EXT_color_buffer_float` and `OES_texture_float_linear`.
   */
  declare sky: Readonly<Sky> | null;
  /**
   * `{ lightTurn, cameraMove, cameraTurn }` (radians, metres, radians): how far the sun or moon
   * may turn and the camera move before the sky-view LUT is drawn again, and the camera also
   * turn before the aerial-view LUT is. The default (`NO_SKY_REUSE`, all 0) draws each whenever
   * an input changed at all, so under a moving sun or camera every frame; with tolerances a kept
   * LUT lags by at most that much (the sun's and moon's discs and their light on the scene never
   * do).
   */
  declare skyReuse: Readonly<SkyReuse>;
  /**
   * Per sun cascade, nearest first, every how many frames it is redrawn (default 1, every
   * frame). A cascade with an interval above 1 keeps its map and matrices in between, is fitted
   * with a margin, and is redrawn early when the view leaves it (`StaggeredCascades`).
   */
  declare cascadeUpdateIntervals: number[];
  /**
   * Projected-size caster culling: in each sun cascade, a mesh or an `InstancedMesh` or
   * `BatchedMesh` instance whose bounding sphere's radius is below this many of the cascade's
   * texels casts nothing there (0, the default, keeps every caster).
   */
  declare minCasterTexels: number;
  /**
   * Shadowed-light budgets (render-engine#204; `applyQuality` sets them): at most this many
   * point and spot lights keep their shadows, the nearest to the camera first (equally near ones
   * in list order), and the others light the scene unshadowed. The defaults keep every one;
   * more shadowed lights than the port has maps for (`WEBGL2_SHADOWED_LIGHTS`) are then an error.
   */
  declare maxShadowedPointLights: number;
  declare maxShadowedSpotLights: number;
  /**
   * The presentation time in seconds on the consumer's clock (any origin): `WaterMaterial`
   * ripples move with it (render-engine `Scene::time`). Keep it running rather than wrapping it.
   */
  declare time: number;
  /**
   * How the tone-mapping pass grades the frame (render-engine `Viewport::set_color_grading`,
   * #275; Bevy `ColorGrading`): `{ global: { exposure, temperature, tint, hue, postSaturation,
   * midtonesRange }, shadows, midtones, highlights: { saturation, contrast, gamma, gain, lift } }`,
   * missing fields the identity's (`DEFAULT_COLOR_GRADING`). `lerpColorGrading` blends two for
   * the time of day.
   */
  declare colorGrading: ColorGrading;
  /** Dithers the tone-mapped frame against banding (render-engine `set_deband_dither`, #275). */
  declare debandDither: boolean;
  /**
   * The wind LitMaterials with a `wind` move in (render-engine `Viewport::set_wind`, #273), on
   * the clock of `time`: `{ direction: [x, z], strength, gustStrength, gustSpacing, gustSpeed }`,
   * missing fields `DEFAULT_WIND`'s; null (the default) draws them still.
   */
  declare wind: Wind | null;
  /**
   * Fog thickening towards the ground and local mist (render-engine `Viewport::set_height_fog`,
   * #279), before the distance fog: `{ color, density, baseHeight, falloff,
   * directionalLightColor, directionalLightExponent, volumes }`, each volume `{ shape: 'box',
   * min, max, density, falloff, edge }` or `{ shape: 'sphere', center, radius, density }`; null
   * (the default) draws without.
   */
  declare heightFog: HeightFog | null;
  /**
   * Moving cloud shadows (render-engine `Viewport::set_cloud_shadows`, #374): the sun's direct
   * light dimmed under a cloud layer the scene does not draw, drifting on `time`: `{ height, scale,
   * coverage, softness, shade, velocity }` (missing fields take `DEFAULT_CLOUD_SHADOWS`'); null (the
   * default) draws without. `applyCloudShadowQuality` turns them off on the low profile.
   */
  declare cloudShadows: CloudShadows | null;
  /**
   * The water effects (render-engine#229) `WaterMaterial`s draw, like render-engine's
   * `Viewport::set_water_effects`: any of `localFlow`, `waves`, `foam` and `caustics`; all of
   * them by default, none for the cheapest water (as before them). `applyQuality` sets the
   * profile's.
   */
  declare waterEffects: WaterEffect[];
  /**
   * Temporal anti-aliasing (render-engine `Viewport::set_temporal_anti_aliasing`, #356; this port
   * #360): null (the default, the frame unchanged), `true` for `TAA_DEFAULT`, or `{ sharpening,
   * mipBias, disocclusion, reactive }` with `TAA_DEFAULT`'s for the missing fields (`TAA_BEVY` is
   * Bevy's own). The camera's projection moves by Bevy's Halton (2, 3) jitter each frame, the
   * opaque LitMaterials and grass blades write motion vectors into a second target and a
   * fullscreen resolve blends each frame into the history, before tone mapping. It replaces the
   * main pass's 4× MSAA, as Bevy and render-engine's measurements run it (`Msaa::Off`). Needs
   * `EXT_color_buffer_float` (`temporalAntiAliasingSupport`). Turning it on, resizing or
   * `resetTemporalHistory` start the history over.
   */
  declare temporalAntiAliasing: Partial<TemporalAntiAliasing> | boolean | null;
  /**
   * The scene work of the last `render`: `nodes` the frame's one walk of the scene visited, and
   * per scene pass in drawing order (`cascade 0`, `spot 0`, `point 0 face 0`, `main opaque`,
   * `main water` with water, `main blended`, or `main` without a sky, water or soft particles)
   * how many `objects` it handed three.js to draw and how many `instances` of InstancedMeshes and
   * BatchedMeshes it tested against its frustum.
   */
  declare frameWork: { nodes: number; passes: { pass: string; objects: number; instances: number }[] };
  /** The frame's textures, which every material drawn with this lighting shares. */
  declare uniforms: FrameUniforms;
  /** Texels per side of each sun cascade and spot map (Bevy `DirectionalLightShadowMap`). */
  declare readonly shadowMapSize: number;
  /** Texels per side of each point-light cube face (Bevy `PointLightShadowMap`). */
  declare readonly pointShadowMapSize: number;
  declare spotShadowTargets: WebGLRenderTarget[];
  declare pointShadowTargets: WebGLCubeRenderTarget[];
  declare localShadowCamera: PerspectiveCamera;
  declare localShadowMaterial: ShaderMaterial;
  declare shadowVariants: WeakMap<Material, ShadowVariants>;
  declare noShadow: ShaderMaterial;
  declare shadowCulling: ShadowCulling;
  declare shadowTargets: WebGLRenderTarget[];
  #unusedSunMap = comparisonDepth(new DepthTexture(1, 1, FloatType));
  declare shadowCamera: OrthographicCamera;
  declare shadowMaterial: ShaderMaterial;
  // A grade is mutable. Its white point alone determines the tone mapper's balance matrix.
  #balance: { temperature: number; tint: number; matrix: number[] } | null = null;
  declare tonemapQuad: ShaderQuad;
  declare outputQuad: ShaderQuad;
  declare size: [number, number];
  declare hdrTarget: WebGLRenderTarget;
  declare postTarget: WebGLRenderTarget;

  /**
   * `shadowMapSize`: texels per side of each sun cascade and spot map (Bevy
   * `DirectionalLightShadowMap`, default 2048); `pointShadowMapSize`: per point-light cube face
   * (Bevy `PointLightShadowMap`, default 1024).
   *
   * @param luts from loadToneMappingLuts()
   */
  constructor(luts: ToneMappingLuts, { shadowMapSize = 2048, pointShadowMapSize = 1024 }: { shadowMapSize?: number; pointShadowMapSize?: number } = {}) {
    this.luts = luts;
    this.clearColor = [0, 0, 0];
    this.clearAlpha = 1;
    this.ev100 = 9.7;
    this.tonemapping = 'tonyMcMapface';
    this.shadowFilter = 'gaussian';
    this.sun = null;
    this.ambient = { color: [1, 1, 1], brightness: 80 };
    this.environment = null;
    this.fog = null;
    this.pointLights = [];
    this.spotLights = [];
    this.moon = null;
    this.sky = null;
    this.skyReuse = NO_SKY_REUSE;
    this.cascadeUpdateIntervals = [];
    this.minCasterTexels = 0;
    this.maxShadowedPointLights = Infinity;
    this.maxShadowedSpotLights = Infinity;
    this.time = 0;
    this.colorGrading = DEFAULT_COLOR_GRADING;
    this.debandDither = false;
    this.wind = null;
    this.heightFog = null;
    this.cloudShadows = null;
    this.waterEffects = [...WATER_EFFECTS];
    this.temporalAntiAliasing = null;
    this.frameWork = { nodes: 0, passes: [] };
    this.#staggered = new StaggeredCascades();

    this.uniforms = frameUniforms();
    this.#values = frameValues();
    this.shadowMapSize = shadowMapSize;
    this.pointShadowMapSize = pointShadowMapSize;
    this.spotShadowTargets = [];
    this.pointShadowTargets = [];
    this.localShadowCamera = new PerspectiveCamera();
    this.localShadowMaterial = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: localShadowVertex,
      fragmentShader: localShadowFragment,
      uniforms: { lightClip: { value: new Matrix4() }, flipY: { value: 1 } },
      depthFunc: GreaterEqualDepth,
      side: FrontSide,
    });
    // Per LitMaterial that cuts its shadow out or draws both faces: { cascade, local }.
    this.shadowVariants = new WeakMap();
    // Objects without a LitMaterial skip the shadow passes.
    this.noShadow = new ShaderMaterial({ visible: false });
    // Per shadow view, an InstancedMesh draws only its instances inside (culling.js).
    this.shadowCulling = new ShadowCulling(this.noShadow, (m, standIn) => {
      // A stand-in has no instance colours: the mesh's copy would switch programs between them.
      const base = this.#kindBases.get(m);
      return base ? this.#kindMaterial(base, standIn) : m;
    });
    this.shadowTargets = Array.from({ length: MAX_CASCADES }, () => shadowTarget(shadowMapSize));
    // Three r186 leaves the fallback for a null shadow sampler uninitialized.
    // Share one comparison texture across all inactive cascades on both versions.
    this.#unusedSunMap.needsUpdate = true;
    this.shadowCamera = new OrthographicCamera();
    this.shadowMaterial = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: shadowVertex,
      fragmentShader: shadowFragment,
      uniforms: { cascadeClip: { value: new Matrix4() } },
      depthFunc: GreaterEqualDepth,
      colorWrite: false,
      side: FrontSide,
    });
    this.tonemapQuad = new FullScreenQuad(
      new ShaderMaterial({
        glslVersion: GLSL3,
        vertexShader: fullscreenVertex,
        fragmentShader: tonemapFragment,
        uniforms: {
          hdrTexture: { value: null },
          opaqueFrame: { value: true },
          lutTexture: { value: null },
          method: { value: 1 },
          // three's ACESFilmicToneMapping divides by 0.6; Bevy's fit does not.
          toneMappingExposure: { value: 0.6 },
          // Colour grading (#275): Lighting.colorGrading and debandDither.
          gradingBalance: { value: new Matrix3() },
          gradingSaturation: { value: new Vector3(1, 1, 1) },
          gradingContrast: { value: new Vector3(1, 1, 1) },
          gradingGamma: { value: new Vector3(1, 1, 1) },
          gradingGain: { value: new Vector3(1, 1, 1) },
          gradingLift: { value: new Vector3() },
          gradingGlobal: { value: new Vector4(0.2, 0.7, 0, 0) },
          gradingPostSaturation: { value: 1 },
          gradingFlags: { value: new Vector4() },
        },
        depthTest: false,
        depthWrite: false,
        blending: NoBlending,
      }),
    ) as ShaderQuad;
    this.outputQuad = new FullScreenQuad(
      new ShaderMaterial({
        glslVersion: GLSL3,
        vertexShader: fullscreenVertex,
        fragmentShader: outputFragment,
        uniforms: { postTexture: { value: null }, encodeSrgb: { value: 1 } },
        depthTest: false,
        depthWrite: false,
        blending: NoBlending,
      }),
    ) as ShaderQuad;
    this.size = [0, 0];
  }

  /**
   * Starts temporal anti-aliasing's history over at the next frame: a camera cut (render-engine
   * `Viewport::reset_temporal_history`, Bevy's `TemporalAntiAliasing::reset`).
   */
  resetTemporalHistory(): void {
    this.#taa?.resetHistory();
  }

  /**
   * Under temporal anti-aliasing, the last frame's motion vectors (RG16F, in UV units: this
   * frame's position less the frame before's, Bevy's convention, rows top first like the main
   * pass's frame); null without it.
   */
  get motionVectors(): Texture | null {
    return this.#taa?.scene.textures[1] ?? null;
  }

  // Temporal anti-aliasing's targets and history while it is on (taa.js).
  #taa: TemporalPass | null = null;

  /** The frame's temporal anti-aliasing at `width × height`, or null (its targets released). */
  #temporal(width: number, height: number): TemporalPass | null {
    const settings = resolveTemporalAntiAliasing(this.temporalAntiAliasing);
    if (!settings) {
      this.#taa?.dispose();
      this.#taa = null;
      return null;
    }
    if (this.#taa) this.#taa.settings = settings;
    else this.#taa = new TemporalPass(settings);
    this.#taa.resize(width, height);
    return this.#taa;
  }

  /**
   * The main pass's targets at `width × height`: the 4× MSAA HDR target (`multisampled`; under
   * temporal anti-aliasing `TemporalPass` has the main pass's, single-sampled) and tone mapping's.
   */
  #targets(width: number, height: number, multisampled: boolean): void {
    if (!multisampled && this.hdrTarget) {
      this.hdrTarget.depthTexture?.dispose();
      this.hdrTarget.dispose();
      this.hdrTarget = undefined as unknown as WebGLRenderTarget;
    }
    if (this.size[0] === width && this.size[1] === height && (Boolean(this.hdrTarget) || !multisampled)) return;
    this.hdrTarget?.depthTexture?.dispose();
    this.hdrTarget?.dispose();
    this.postTarget?.dispose();
    const options = {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      colorSpace: LinearSRGBColorSpace,
    };
    // The depth resolves into a texture after each draw, for the sky's aerial perspective.
    if (multisampled) {
      this.hdrTarget = new WebGLRenderTarget(width, height, {
        ...options,
        samples: 4,
        depthBuffer: true,
        depthTexture: new DepthTexture(width, height, UnsignedIntType),
      });
    }
    this.postTarget = new WebGLRenderTarget(width, height, { ...options, depthBuffer: false });
    this.size = [width, height];
  }

  /** Cascades for this frame, fitted to `camera` (a PerspectiveCamera with updated matrices). */
  cascades(camera: PerspectiveCamera, aspect: number): (Cascade & { far: number })[] {
    const shadows = this.sun?.shadows;
    if (!shadows) return [];
    const fovY = (camera.fov * Math.PI) / 180;
    return cascadeRanges(shadows).map(([near, far]) => ({
      far,
      ...fitCascade(near, far, this.shadowMapSize, this.sun!.direction, fovY, aspect, camera.matrixWorld.elements),
    }));
  }

  #updateUniforms(camera: Camera, cascades: readonly FrameCascade[], local: LocalLights): void {
    // The frame's textures (plain uniforms) and values (the uniform block), by name.
    const u: Record<string, IUniform> = { ...this.uniforms, ...this.#values };
    for (let i = 0; i < MAX_POINT_SHADOWS; i++) {
      const t = this.pointShadowTargets[i];
      u[`pointShadowMap${i}`].value = t?.depthTexture ?? null;
      u[`pointShadowDepth${i}`].value = t?.texture ?? null;
    }
    for (let i = 0; i < MAX_SPOT_SHADOWS; i++) {
      const t = this.spotShadowTargets[i];
      u[`spotShadowMap${i}`].value = t?.depthTexture ?? null;
      u[`spotShadowDepth${i}`].value = t?.texture ?? null;
    }
    u.exposure.value = exposureFromEv100(this.ev100);
    const sun = this.sun;
    u.hasSun.value = sun ? 1 : 0;
    if (sun) {
      const d = new Vector3(...sun.direction).normalize().negate();
      u.directionToLight.value.copy(d);
      u.sunColor.value.set(...sun.color).multiplyScalar(sun.illuminance);
    }
    u.ambientColor.value.set(...this.ambient.color).multiplyScalar(this.ambient.brightness);
    u.sunShadows.value = cascades.length ? 1 : 0;
    u.gaussianFilter.value = this.shadowFilter === 'gaussian' ? 1 : 0;
    u.shadowMapSize.value = this.shadowMapSize;
    if (cascades.length) {
      const s = sun!.shadows!;
      u.shadowParams.value.set(s.depthBias, s.normalBias * Math.SQRT2, s.overlapProportion, cascades.length);
    }
    cascades.forEach((c, i) => {
      u.cascadeClipFromWorld.value.set(c.clipFromWorld, i * 16);
      u.cascadeParams.value.set([c.far, c.texelSize, 0, 0], i * 4);
    });
    for (let i = 0; i < MAX_CASCADES; i++) {
      u[`shadowMap${i}`].value = i < cascades.length ? this.shadowTargets[i].depthTexture : this.#unusedSunMap;
    }
    const moon = this.moon;
    u.moonDirectionToLight.value.set(0, 0, 0, 0);
    u.moonColor.value.set(0, 0, 0);
    if (moon) {
      const d = new Vector3(...moon.direction).normalize().negate();
      u.moonDirectionToLight.value.set(d.x, d.y, d.z, 1);
      u.moonColor.value.set(...moon.color).multiplyScalar(moon.illuminance);
    }
    const sky = this.sky;
    u.atmosphere.value.z = sky ? 1 : 0;
    u.atmosphere.value.w = sun?.shadows ? 1 : 0;
    u.disks.value.set(sky?.sunDisk.angularSize ?? 0, sky?.moonDisk.angularSize ?? 0);
    u.time.value = this.time;
    u.waterEffectBits.value = waterEffectBits(this.waterEffects);
    const [windFrame, windGust] = windFrameFields(this.wind);
    u.windFrame.value.set(...windFrame);
    u.windGust.value.set(windGust[0], windGust[1], this.time, 0);
    u.heightFog.value = heightFogFrameFields(this.heightFog);
    u.cloudShadows.value = cloudShadowFrameFields(this.cloudShadows, this.time);
    const projection = camera.projectionMatrix.elements;
    u.sceneDepthToDistance.value.set(projection[10], projection[14]);
    u.atmosphereTransmittance.value = sky ? this.skyPasses.transmittance.texture : null;
    const skyEnvironment = sky?.environmentIntensity ?? null;
    if (this.environment && skyEnvironment !== null) {
      throw new Error('a sky with environment light replaces Lighting.environment; set one of them');
    }
    const env =
      this.environment ??
      (skyEnvironment === null
        ? null
        : {
            intensity: skyEnvironment,
            diffuse: this.skyPasses.diffuse.texture,
            specular: this.skyPasses.specular.texture,
            mipLevels: ENVIRONMENT_MIPS,
          });
    const mips = env ? (env.mipLevels ?? env.specular.userData.mipLevels) : 1;
    u.environment.value.set(env ? env.intensity : 0, mips - 1, env ? 1 : 0);
    u.diffuseEnvironmentMap.value = env?.diffuse ?? null;
    u.specularEnvironmentMap.value = env?.specular ?? null;
    writeDistanceFog(this.#values, this.fog);
    this.#block.write(this.#values, local.data, local.pointCount, local.capacity);
  }

  // The frame's values and the uniform block they are written into (frame-block.js).
  #values: ReturnType<typeof frameValues>;
  #block = new FrameBlock();
  #maxBlockBytes: number | null = null;

  /**
   * The sun's cascades, then the spot and point-light views. With `compile` (Lighting.prepare)
   * the casters take the same materials, and `compile(scene, camera)` takes the place of
   * clearing and drawing; all views of a kind draw the same programs (later cascades a subset of
   * the first's, but for shadow proxies), so it compiles one of each, and each cascade a proxy
   * first casts in. `instanced` holds the visible InstancedMeshes that cast (`PassLists`).
   */
  #renderShadows(
    renderer: WebGLRenderer,
    scene: Scene,
    casters: [AnyObject, Material | Material[]][],
    instanced: InstancedMesh[],
    cascades: readonly FrameCascade[],
    local: LocalLights | null,
    compile: Compile | null,
    warmTarget?: WebGLRenderTarget,
  ): void {
    const cam = this.shadowCamera;
    const state = renderer.state;
    // No view draws (no shadowed light, or every cascade keeps its map this frame): no caster
    // needs its shadow material, its spheres or its stand-ins.
    if (!compile && !cascades.some((c) => c.redraw) && !local?.spotViews.length && !local?.pointViews.length) {
      state.buffers.depth.setClear(1);
      return;
    }
    // Bevy's shadow pipeline where the browser allows it: zero-to-one clip space and unclipped
    // depth clamped by the rasterizer (EXT_clip_control + EXT_depth_clamp).
    const { clipControl, depthClamp } = shadowExtensions(renderer);
    const native = Boolean(clipControl && depthClamp);
    setDefine(this.shadowMaterial, 'NATIVE_DEPTH', native);
    // Spot and point views clip depth like Bevy's, so they need only the zero-to-one clip space.
    const localNative = Boolean(clipControl);
    setDefine(this.localShadowMaterial, 'NATIVE_DEPTH', localNative);
    const gl = renderer.getContext();
    if (clipControl) clipControl.clipControlEXT(clipControl.LOWER_LEFT_EXT, clipControl.ZERO_TO_ONE_EXT);
    if (native) gl.enable(depthClamp!.DEPTH_CLAMP_EXT);
    // Every caster draws with a shadow material: the shared one, or its LitMaterial's variant
    // when that cuts out by alpha or draws both faces. three culls a plain mesh per view by its
    // sphere; culling.js culls the instances of each visible InstancedMesh. An object marked
    // `userData.notShadowCaster` (Bevy's `NotShadowCaster`) draws with no material in these views.
    // `casters` holds every object with a material, and that material (#renderPasses).
    // A view then draws only what has a visible material there (#renderScene); compiling walks
    // the scene itself, so the stand-ins join it.
    const culling = this.shadowCulling;
    culling.begin(instanced, compile ? scene : null, this.#lists.batched, renderer);
    const assign = (local: boolean): void => {
      const pick = (m: Material): ShaderMaterial => this.#shadowMaterial(m as LitMaterial, local, native, localNative);
      for (const [o, m] of casters) {
        if (notShadowCaster(o)) o.material = Array.isArray(m) ? m.map(() => this.noShadow) : this.noShadow;
        else o.material = Array.isArray(m) ? m.map((x) => this.#kindMaterial(pick(x), o)) : this.#kindMaterial(pick(m), o);
      }
    };
    assign(false);
    // Casters kept out of some cascades, by `userData.shadowCascades` or by their size against
    // `minCasterTexels` (the radius they need there): [object, its shadow material, radius].
    const minTexels = compile ? 0 : this.minCasterTexels;
    const limited: [AnyObject, Material | Material[], number][] = [];
    // The radius under which a caster is left out of some cascade this frame draws.
    const largest = minTexels * cascades.reduce((m, c) => (c.redraw ? Math.max(m, c.texelSize) : m), 0);
    // Casters with a shadow proxy (`userData.shadowGeometry`): [object, its own geometry].
    const proxied: [AnyObject, BufferGeometry][] = [];
    for (const [o] of casters) {
      if (notShadowCaster(o)) continue;
      const radius = minTexels > 0 ? casterRadius(o) : Infinity;
      if (shadowCascades(o) < cascades.length || radius < largest) limited.push([o, o.material, radius]);
      if (o.userData.shadowGeometry && o.geometry) proxied.push([o, o.geometry]);
    }
    // Compiling, a later cascade draws the programs of the ones before unless a caster casts a
    // proxy there that it cast in none of them: other attributes (a shell without normals) are
    // other programs (#564). Each cascade that has one compiles again.
    const compiledGeometries = compile ? new Map<AnyObject, Set<BufferGeometry>>() : null;
    const drawCascade = (c: FrameCascade, i: number): void => {
      if (compiledGeometries) {
        let fresh = i === 0;
        for (const [o] of proxied) {
          if (shadowCascades(o) <= i) continue;
          const geometry = shadowGeometry(o, i);
          let seen = compiledGeometries.get(o);
          if (!seen) compiledGeometries.set(o, (seen = new Set()));
          if (!seen.has(geometry)) {
            seen.add(geometry);
            fresh = true;
          }
        }
        if (!fresh) return;
      }
      // A kept cascade (`cascadeUpdateIntervals`) still holds its map.
      if (!c.redraw) return;
      // Before culling, so a stand-in takes the material and geometry too.
      const minRadius = minTexels * c.texelSize;
      for (const [o, m, radius] of limited) {
        if (shadowCascades(o) <= i || radius < minRadius) o.material = Array.isArray(m) ? m.map(() => this.noShadow) : this.noShadow;
      }
      for (const [o] of proxied) o.geometry = shadowGeometry(o, i);
      // Culling camera: the cascade's x/y extent, unbounded towards the sun (pancaked casters).
      const half = c.diameter / 2;
      cam.matrixWorldInverse.fromArray(c.cascadeFromWorld);
      cam.matrixWorld.copy(cam.matrixWorldInverse).invert();
      cam.projectionMatrix.makeOrthographic(-half, half, half, -half, -1e7, c.depthRange, cam.coordinateSystem, cam.reversedDepth);
      cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
      cam.matrixAutoUpdate = false;
      cam.matrixWorldAutoUpdate = false;
      if (compile) culling.standInVariants();
      else culling.view(i, cam, minRadius);
      this.shadowMaterial.uniforms.cascadeClip.value.fromArray(c.clipFromWorld);
      renderer.setRenderTarget(warmTarget ?? this.shadowTargets[i]);
      if (compile) {
        compileShadowView(compile, scene, cam);
      } else {
        state.buffers.depth.setClear(0);
        renderer.clear(false, true, false);
        this.#renderScene(renderer, scene, cam, `cascade ${i}`, true);
      }
      // Culling gives hidden meshes back the material they had before theirs is restored.
      culling.reset();
      for (const [o, m] of limited) o.material = m;
    };
    try {
      try {
        cascades.forEach(drawCascade);
      } finally {
        if (native) gl.disable(depthClamp!.DEPTH_CLAMP_EXT);
      }
      if (local && (local.spotViews.length || local.pointViews.length)) {
        for (const [o] of proxied) o.geometry = shadowGeometry(o, 0);
        this.#renderLocalShadows(renderer, scene, local, () => assign(true), compile);
      }
    } finally {
      culling.end();
      for (const [o, g] of proxied) o.geometry = g;
      for (const [o, m] of casters) o.material = m;
      if (clipControl) {
        const reversed = state.buffers.depth.getReversed();
        clipControl.clipControlEXT(
          clipControl.LOWER_LEFT_EXT,
          reversed ? clipControl.ZERO_TO_ONE_EXT : clipControl.NEGATIVE_ONE_TO_ONE_EXT,
        );
      }
      state.buffers.depth.setClear(1);
    }
  }

  /**
   * The shadow material `material`'s casters draw with: a LitMaterial's own variant when it is
   * masked, blended or double-sided (sharing its uniforms), otherwise the shared one.
   */
  #shadowMaterial(material: LitMaterial, local: boolean, native: boolean, localNative: boolean): ShaderMaterial {
    // Objects drawn with any other material (sprites, overlays, a backdrop) cast no shadow.
    if (!material.isLitMaterial) return this.noShadow;
    const shared = local ? this.localShadowMaterial : this.shadowMaterial;
    if (material.alphaMode === 'opaque' && !material.doubleSided && !material.wind) return shared;
    let variants = this.shadowVariants.get(material);
    if (!variants) {
      const discard = material.alphaMode !== 'opaque';
      const variant = (base: ShaderMaterial): ShaderMaterial => {
        const m = base.clone();
        // Clones copy uniforms; share the pass's and the material's instead.
        m.uniforms = {
          ...base.uniforms,
          baseColor: material.uniforms.baseColor,
          // Alpha-to-coverage casters cut out at Bevy's 0.05 (#276).
          alphaCutoff: material.alphaMode === 'alphaToCoverage' ? { value: 0.05 } : material.uniforms.alphaCutoff,
          baseColorTexture: material.uniforms.baseColorTexture,
        };
        m.defines = { ...base.defines };
        if (discard) m.defines.LIT_ALPHA_DISCARD = '';
        if (discard && material.uniforms.baseColorTexture.value) m.defines.LIT_BASE_COLOR_TEXTURE = '';
        if (discard && material.uvChannels.baseColorTexture === 'uv1') {
          // The cut-out at the base colour's UV set (#337).
          m.defines.LIT_BASE_COLOR_UV1 = '';
          m.defaultAttributeValues = { ...m.defaultAttributeValues, uv1: [UV1_ABSENT, 0] };
        }
        if (material.wind) {
          // Casters move in the wind like the main pass (#273).
          m.defines.LIT_WIND = '';
          if (material.wind.weights === 'vertexColor') {
            m.defines.LIT_WIND_VERTEX_COLOR = '';
            m.defaultAttributeValues = { ...m.defaultAttributeValues, color: [1, 1, 1, 1] } as unknown as AttributeDefaults;
          }
          if (material.wind.weights === 'attribute') {
            m.defines.LIT_WIND_ATTRIBUTE = '';
            m.defaultAttributeValues = { ...m.defaultAttributeValues, _wind: [0, 0, 0, 0] } as unknown as AttributeDefaults;
          }
          m.uniforms.windMaterial = material.uniforms.windMaterial;
          m.uniforms.windFrame = this.uniforms.windFrame;
          m.uniforms.windGust = this.uniforms.windGust;
        }
        if (material.impostor) {
          // An impostor's card faces the light and cuts out by the atlas's coverage (#388).
          Object.assign(m.defines, { LIT_IMPOSTOR: '' }, material.defines.LIT_IMPOSTOR_OCTAHEDRAL === undefined ? {} : { LIT_IMPOSTOR_OCTAHEDRAL: '' });
          if (material.uniforms.normalMapTexture?.value) m.defines.LIT_NORMAL_MAP = '';
          m.uniforms.impostor = material.uniforms.impostor;
          m.uniforms.impostorGrid = material.uniforms.impostorGrid;
          m.uniforms.normalMapTexture = material.uniforms.normalMapTexture;
        }
        if (discard && material.sampling) {
          // The cut-out reads through the material's sampling (#263).
          Object.assign(m.defines, samplingDefines(material.sampling));
          m.uniforms.samplingParams = material.uniforms.samplingParams;
          m.uniforms.samplingSeed = material.uniforms.samplingSeed;
        }
        return m;
      };
      variants = { cascade: variant(this.shadowMaterial), local: variant(this.localShadowMaterial) };
      this.shadowVariants.set(material, variants);
      material.addEventListener('dispose', () => {
        variants!.cascade.dispose();
        variants!.local.dispose();
        this.shadowVariants.delete(material);
      });
    }
    const m = local ? variants.local : variants.cascade;
    setDefine(m, 'NATIVE_DEPTH', local ? localNative : native);
    m.side = material.doubleSided ? DoubleSide : shared.side;
    return m;
  }

  /**
   * The copy of shadow material `material` that draws objects of `object`'s kind. three keeps one
   * program per material and looks it up again whenever the next object drawn with it differs in
   * kind (skinned, instanced, batched, with instance or batch colours or morphs), so a material
   * shared by all casters would look its program up at nearly every draw of a shadow view (#179).
   * A copy shares the material's uniforms and follows its defines and side.
   */
  #kindMaterial(material: ShaderMaterial, object: AnyObject): ShaderMaterial {
    if (material === this.noShadow) return material;
    const kind =
      (object.isSkinnedMesh ? 1 : 0) |
      (object.isInstancedMesh ? 2 | (object.instanceColor ? 4 : 0) | (object.morphTexture ? 8 : 0) : 0) |
      (object.isBatchedMesh ? 16 | (object._colorsTexture ? 32 : 0) : 0);
    if (kind === 0) return material;
    let kinds = this.#kinds.get(material);
    if (!kinds) {
      kinds = [];
      this.#kinds.set(material, kinds);
      material.addEventListener('dispose', () => {
        for (const k of kinds!) k?.dispose();
        this.#kinds.delete(material);
      });
    }
    let m = kinds[kind];
    if (!m) {
      m = material.clone();
      m.uniforms = material.uniforms;
      m.userData = { of: -1 };
      kinds[kind] = m;
      this.#kindBases.set(m, material);
    }
    if (m.userData.of !== material.version) {
      m.defines = { ...material.defines };
      m.needsUpdate = true;
      m.userData.of = material.version;
    }
    m.side = material.side;
    return m;
  }

  // Per shadow material, its copies by object kind (#kindMaterial). Weak: a material dropped
  // without `dispose()` takes its copies (and the textures their uniforms share) with it.
  #kinds = new WeakMap<Material, (ShaderMaterial | undefined)[]>();
  // The material each copy was made from.
  #kindBases = new WeakMap<Material, ShaderMaterial>();

  /**
   * Spot maps, then point-light cube faces (render-engine's pass order). `assign` gives the
   * casters their local shadow materials, whose faces follow the shared material's side. With
   * `compile`, one spot view and one cube face (see #renderShadows).
   */
  #renderLocalShadows(renderer: WebGLRenderer, scene: Scene, local: LocalLights, assign: () => void, compile: Compile | null): void {
    const state = renderer.state;
    const material = this.localShadowMaterial;
    const cam = this.localShadowCamera;
    cam.matrixAutoUpdate = false;
    cam.matrixWorldAutoUpdate = false;
    renderer.setClearColor(new Color(0, 0, 0), 0);
    state.buffers.color.setMask(true);
    let index = MAX_CASCADES;
    const pass = (name: string, view: LocalView, target: WebGLRenderTarget, face?: number): void => {
      // Culling camera: the light's frustum out to its range (Bevy also culls casters beyond it).
      cam.fov = (view.fovY * 180) / Math.PI;
      cam.aspect = 1;
      cam.near = view.near;
      cam.far = view.range;
      cam.updateProjectionMatrix();
      cam.matrixWorld.copy(view.world);
      cam.matrixWorldInverse.copy(view.world).invert();
      if (compile) this.shadowCulling.standInVariants();
      else this.shadowCulling.view(index++, cam);
      material.uniforms.lightClip.value.copy(view.clipFromWorld);
      renderer.setRenderTarget(target, face);
      if (compile) {
        compileShadowView(compile, scene, cam);
        return;
      }
      state.buffers.depth.setClear(0);
      renderer.clear(true, true, false);
      this.#renderScene(renderer, scene, cam, name, true);
    };
    const views = (all: LocalView[]): LocalView[] => (compile ? all.slice(0, 1) : all);
    material.uniforms.flipY.value = 1;
    material.side = FrontSide;
    assign();
    views(local.spotViews).forEach((view, i) => pass(`spot ${i}`, view, this.spotShadowTargets[i]));
    // Cube faces render upside down (see localShadowVertex), which flips the winding.
    material.uniforms.flipY.value = -1;
    material.side = BackSide;
    assign();
    views(local.pointViews).forEach((view, i) =>
      pass(`point ${Math.floor(i / 6)} face ${i % 6}`, view, this.pointShadowTargets[Math.floor(i / 6)], i % 6),
    );
  }

  /** The sky's LUTs and environment cubes, created with the first sky. */
  get skyPasses(): SkyPasses {
    this.#sky ??= new SkyPasses();
    return this.#sky;
  }

  #sky: SkyPasses | null = null;
  #staggered: StaggeredCascades;
  // three's render count when this frame began (#renderScene).
  #renderFrame = 0;
  // The frame's one walk of the scene, and each pass's nodes from it.
  #lists = new PassLists();

  /**
   * `renderer.render(scene, camera)` as pass `pass` of this frame, a `shadow` view or a main draw.
   *
   * three walks every node of the scene it is given, per render call. The frame walked the scene
   * once (#renderPasses), so the pass gives the scene only the nodes that draw in it as its
   * children: those with a material visible now, inside the camera's frustum (`PassLists`), and a
   * shadow view's stand-ins.
   *
   * three also counts a frame per render call, and once per such frame re-checks every drawn
   * geometry's buffers, the matrices of each InstancedMesh and each skeleton's bone matrices.
   * None of them change between the passes of one frame (the world matrices are held, culling's
   * stand-ins are per view), so every scene pass counts as the frame's first: that work runs
   * once a frame, not once per sun cascade, light view and main draw.
   */
  #renderScene(renderer: WebGLRenderer, scene: Scene, camera: Camera, pass: string, shadow: boolean): void {
    const culling = this.shadowCulling;
    scene.children = this.#lists.list(camera, shadow, shadow ? culling.standIns : null);
    this.frameWork.passes.push({ pass, objects: scene.children.length, instances: shadow ? culling.tests : 0 });
    // Nothing to draw: a shadow view's map is cleared already, and the blended half of the main
    // pass adds nothing to the opaque half's frame (a scene background is three's to draw).
    if (this.#lists.empty && (shadow || (pass === 'main blended' && !scene.background))) return;
    renderer.info.render.frame = this.#renderFrame;
    renderer.render(scene, camera);
  }

  /**
   * This frame's cascades (`StaggeredCascades`), each with `redraw`; with `compile`, fresh fits
   * that leave the kept cascades alone.
   */
  #frameCascades(camera: PerspectiveCamera, aspect: number, scene: Scene, compile: Compile | null): FrameCascade[] {
    const shadows = this.sun?.shadows;
    if (!shadows) {
      this.#staggered.reset();
      return [];
    }
    return this.#staggered.update({
      shadows,
      mapSize: this.shadowMapSize,
      sunDirection: this.sun!.direction,
      fovY: (camera.fov * Math.PI) / 180,
      aspect,
      worldFromView: camera.matrixWorld.elements,
      intervals: this.cascadeUpdateIntervals,
      scene,
      peek: Boolean(compile),
    });
  }

  /**
   * The sky's directional lights in Bevy's order (`prepare_lights` sorts unshadowed lights
   * first, then by spawn order, sun before moon), each with its disc.
   */
  #skyLights(): SkyLight[] {
    const light = (l: Sun | Moon, disk: Readonly<SunDiskValue>): SkyLight => ({
      directionToLight: new Vector3(...l.direction).normalize().negate(),
      color: l.color.map((c) => c * l.illuminance) as Vec3,
      diskSize: disk.angularSize,
      diskIntensity: disk.intensity,
    });
    const sun = this.sun ? light(this.sun, this.sky!.sunDisk) : null;
    const moon = this.moon ? light(this.moon, this.sky!.moonDisk) : null;
    const ordered = this.sun?.shadows ? [moon, sun] : [sun, moon];
    return ordered.filter(Boolean) as SkyLight[];
  }

  #renderSky(renderer: WebGLRenderer, camera: PerspectiveCamera, aspect: number, deadline?: number): boolean {
    return this.skyPasses.render(renderer, {
      groundAlbedo: this.sky!.groundAlbedo,
      lights: this.#skyLights(),
      worldFromView: camera.matrixWorld,
      clipFromView: perspectiveInfiniteReverse((camera.fov * Math.PI) / 180, aspect, camera.near),
      exposure: exposureFromEv100(this.ev100),
      environment: (this.sky!.environmentIntensity ?? null) !== null,
      reuse: this.skyReuse,
    }, deadline);
  }

  /**
   * Renders `scene` from `camera` into `target` (null: the canvas), sized `width × height`.
   */
  render(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null = null,
    width: number | undefined = target?.width,
    height: number | undefined = target?.height,
  ): void {
    this.#frame(renderer, scene, camera, target, width, height, null);
  }

  /**
   * Compiles and links every program `render(renderer, scene, camera, target, width, height)`
   * would draw with now, drawing nothing: each pass's materials (sky, sun cascades, spot and
   * point-light views, the HDR pass, tone mapping and output) with the defines and render target
   * that pass gives them, through the same code as `render`. Linking runs in parallel where the
   * browser has `KHR_parallel_shader_compile`; the promise resolves once every program has
   * linked, so that frame compiles and links nothing. The lights, sky and scene must be as they
   * will be for that frame: a different light count or new material is a new program. Resolves
   * to how many programs it created.
   */
  async prepare(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null = null,
    width: number | undefined = target?.width,
    height: number | undefined = target?.height,
  ): Promise<number> {
    if (renderer.getContext().isContextLost()) return 0;
    const before = new Set(renderer.info.programs!);
    const compile: Compile = (object, view) => renderer.compile(object, view);
    this.#prepareSunMaps(renderer);
    this.#prepareSky(renderer, compile);
    this.#frame(renderer, scene, camera, target, width, height, compile);
    const programs = renderer.info.programs!.filter((p) => !before.has(p));
    const pending = renderer.info.programs!.filter((p) => !this.#preparedPrograms.has(p));
    await linkPrograms(renderer, pending, this.#block.group ? [this.#block.group] : [], this.#preparedPrograms);
    return programs.length;
  }

  // Compilation skips cascades with the same programs. Allocate their storage
  // here too so the first prepared draw never has to create a shadow map.
  #prepareSunMaps(renderer: WebGLRenderer, next = 0, deadline = Infinity): number | null {
    const count = this.sun?.shadows?.numCascades ?? 0;
    if (next >= count) return null;
    const target = renderer.getRenderTarget();
    const face = renderer.getActiveCubeFace();
    const mip = renderer.getActiveMipmapLevel();
    try {
      while (next < count && next < MAX_CASCADES) {
        renderer.initRenderTarget(this.shadowTargets[next++]);
        if (performance.now() >= deadline) return next;
      }
      return null;
    } finally {
      renderer.setRenderTarget(target, face, mip);
    }
  }

  #prepareSky(renderer: WebGLRenderer, compile: Compile, next = 0, deadline = Infinity): number | null {
    if (!this.sky) return null;
    // The first extension query can wait for every program submitted before it.
    // Let three cache the shadow capabilities before linking any sky pass (#624).
    if (next === 0) shadowExtensions(renderer);
    return this.skyPasses.compile(renderer, compile, next, deadline);
  }

  /**
   * `prepare` for materials no object draws with yet (#322): the feature combinations a game
   * declares ahead, such as every material of a kit still loading or the detail, moss and wetness
   * maps that arrive mid-flight, so the frame that first draws them compiles and links nothing.
   * Each entry is a `LitMaterial` (drawn on a stand-in triangle, as a plain mesh) or
   * `{ material, instanced: true }` (as an `InstancedMesh`), compiled for every pass `render`
   * would draw it in (shadow views included) under this lighting's lights, sky and fog and the
   * three.js lights of the scene last drawn or prepared, which three counts into every program, with
   * `camera`, `target` and size as for `render`. Resolves to how many programs it created.
   */
  async prepareMaterials(
    renderer: WebGLRenderer,
    materials: ReadonlyArray<Material | { material: Material; instanced?: boolean }>,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null = null,
    width: number | undefined = target?.width,
    height: number | undefined = target?.height,
  ): Promise<number> {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
    geometry.setAttribute('normal', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
    geometry.setAttribute('uv', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2));
    const scene = new Scene();
    for (const entry of materials) {
      const { material, instanced = false } = (entry as Material).isMaterial ? { material: entry as Material } : (entry as { material: Material; instanced?: boolean });
      const mesh = instanced ? new InstancedMesh(geometry, material, 1) : new Mesh(geometry, material);
      mesh.frustumCulled = false;
      mesh.castShadow = true;
      scene.add(mesh);
    }
    // Listed only, so the lights keep their parents.
    scene.children.push(...this.#lists.lights);
    try {
      return await this.prepare(renderer, scene, camera, target, width, height);
    } finally {
      geometry.dispose();
    }
  }

  /**
   * `prepare` in steps the consumer drives (#580), so preparing a world never blocks the page:
   * each `step(budgetMs)` of the returned preparation does about that much work and says whether
   * it is done. It prepares `scene` as it is now, even if the consumer draws or changes other
   * content between steps: its meshes in three's order, its lights, fog and environment, and
   * `camera` as it stands.
   *
   * 1. Programs: the frame `render` would draw, compiled (`prepare`'s passes and variants) over
   *    runs of the scene's meshes sized to the budget, each run a frame of its own over a stage
   *    holding those meshes and the scene's lights. Compiling one mesh at a time compiles what the
   *    whole scene does: three's programs depend on a mesh, its material and the frame's lights,
   *    not on the other meshes. A mesh alike one compiled (same materials, kind, attributes and
   *    shadow settings) is skipped. First, one at a time, the bounding spheres three and the
   *    shadow culling compute when they first meet a mesh.
   * 2. Links: once every program has linked (`KHR_parallel_shader_compile`, polled without
   *    blocking), each program's first use, a few per step.
   * 3. Uploads (`upload`, default true): the vertex, index and instance buffers of the scene's
   *    visible meshes (`BufferUploads`, the uploads `WorldMirror.prepare` makes, #569) and the
   *    textures their materials sample, a few per step, so the first frame uploads none of them.
   * 4. Sky (optional): draw its LUTs offscreen, yielding between environment filter passes.
   * 5. Sun (optional): warm shadow draws one cascade at a time. This phase visits the live scene
   *    afresh each step, so it never submits a removed mesh or walks a flattened scene twice.
   */
  prepareSteps(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null = null,
    width: number | undefined = target?.width,
    height: number | undefined = target?.height,
    { upload = true, warmSky = false, warmSun = false }: PrepareStepsOptions = {},
  ): PrepareSteps {
    const view = camera.clone();
    // What three compiles: every mesh, line, point cloud and sprite, hidden ones too.
    const meshes: Object3D[] = [];
    const lights: Object3D[] = [];
    scene.traverse((o) => {
      const m = o as Object3D & { isPoints?: boolean; isLine?: boolean; isSprite?: boolean };
      if ((m as MeshLike).isMesh || m.isPoints || m.isLine || m.isSprite) meshes.push(o);
    });
    // What the frame draws: the visible meshes, whose buffers and textures go up.
    const shown: AnyObject[] = [];
    scene.traverseVisible((o) => {
      if ((o as Object3D & { isLight?: boolean }).isLight) lights.push(o);
      if ((o as MeshLike).isMesh && (o as AnyObject).material) shown.push(o as AnyObject);
    });
    // The stage each run compiles: the scene's settings three's programs read, and as children the
    // lights and that run's meshes. The children keep their parents (world matrices included); the
    // stage only lists them, so the scene itself is never touched.
    const stage = new Scene();
    stage.fog = scene.fog;
    stage.environment = scene.environment;
    stage.background = scene.background;
    stage.matrixAutoUpdate = false;
    const parallel = renderer.extensions.has('KHR_parallel_shader_compile');
    const work: PrepareStepWork = { steps: 0, runs: 0, meshes: 0, programs: 0, firstUses: 0, geometries: 0, uploadBytes: 0, textures: 0, longestStepMs: 0 };
    let phase: PrepareSteps['phase'] = 'programs';
    const afterSky = warmSun && this.sun?.shadows?.numCascades ? 'sun' : 'done';
    const finish = warmSky && this.sky ? 'sky' : afterSky;
    let next = 0;
    // What a mesh new to this preparation costs to compile, and a megabyte to upload, in
    // milliseconds: measured as runs go (a dearer run counts at once, a cheaper one by half), they
    // size the next run to what the step has left. The first run compiles one mesh.
    let meshMs = Infinity;
    let megabyteMs = 8;
    // The bounds three and the shadow culling compute the first time they meet a mesh (a
    // geometry's sphere, an instanced or batched mesh's over its instances, a batched mesh's per
    // geometry), each a walk over vertices or instances: computed one at a time ahead of the
    // runs, so no run walks them all (#580: a batched mesh's took 130–170 ms).
    const bounds: (() => void)[] = [];
    for (const o of meshes as AnyObject[]) {
      const g = o.geometry;
      if (g && g.boundingSphere === null && !o.isBatchedMesh) bounds.push(() => g.boundingSphere ?? g.computeBoundingSphere());
      const many = o as AnyObject & { boundingSphere?: Sphere | null; computeBoundingSphere?(): void; getBoundingSphereAt?(id: number, target: Sphere): Sphere | null; _geometryCount?: number };
      if (o.isBatchedMesh && many.getBoundingSphereAt) {
        for (let id = 0; id < many._geometryCount!; id++) bounds.push(() => many.getBoundingSphereAt!(id, new Sphere()));
      }
      if ((o.isInstancedMesh || o.isBatchedMesh) && many.boundingSphere === null) bounds.push(() => many.boundingSphere ?? many.computeBoundingSphere!());
    }
    let bound = 0;
    // Meshes whose programs a run compiled, by what three's programs and the lighting's passes
    // read of them (`programKey`): a mesh alike compiles nothing new and needs no run.
    const compiled = new Set<string>();
    let linking: WebGLProgram[] | null = null;
    let uploads: UploadEntry[] | null = null;
    let textures: Texture[] | null = null;
    const bufferUploads = (this.#bufferUploads ??= new BufferUploads());
    const compile: Compile = (object, v) => renderer.compile(object, v);
    const programs = (): number => renderer.info.programs!.length;
    const left = (deadline: number): number => deadline - performance.now();
    const measured = (estimate: number, spent: number, amount: number): number => {
      if (amount <= 0) return estimate;
      const now = spent / amount;
      return now >= estimate || !Number.isFinite(estimate) ? now : (estimate + now) / 2;
    };

    const compileRun = (run: Object3D[]): void => {
      stage.children = [...lights, ...run];
      try {
        this.#frame(renderer, stage, view, target, width, height, compile);
      } finally {
        stage.children = [];
      }
    };
    let nextMap: number | null = 0;
    let nextSky: number | null = 0;
    const stepPrograms = (deadline: number): boolean => {
      while (bound < bounds.length) {
        bounds[bound++]();
        if (left(deadline) <= 0) return false;
      }
      if (nextMap !== null) {
        nextMap = this.#prepareSunMaps(renderer, nextMap, deadline);
        if (nextMap !== null || left(deadline) <= 0) return false;
      }
      // Compile the sky once across the whole preparation, even with many runs of meshes.
      if (nextSky !== null) {
        const count = programs();
        nextSky = this.#prepareSky(renderer, compile, nextSky, deadline);
        work.programs += Math.max(0, programs() - count);
        if (nextSky !== null || left(deadline) <= 0) return false;
      }
      // Link the carrier and compile tone mapping and output with a run of no mesh.
      if (work.runs === 0) {
        if (upload && bufferUploads.compileCarrier(renderer, view)) work.programs += 1;
        const count = programs();
        compileRun([]);
        work.programs += Math.max(0, programs() - count);
        work.runs += 1;
      }
      while (next < meshes.length && left(deadline) > 0) {
        // Without parallel compilation a fast linkProgram can leave all of its
        // cost for the next draw or uniform lookup. Wall time alone cannot bound
        // that queue. Yield after a mesh adds programs, but skip cache hits freely.
        const size = parallel ? Math.max(1, Math.min(256, Math.floor(left(deadline) / meshMs))) : 1;
        const run: Object3D[] = [];
        while (next < meshes.length && run.length < size) {
          const o = meshes[next++];
          if (!compiled.has(programKey(o as AnyObject))) run.push(o);
        }
        if (run.length === 0) continue;
        const start = performance.now();
        const count = programs();
        compileRun(run);
        work.programs += Math.max(0, programs() - count);
        work.runs += 1;
        work.meshes += run.length;
        meshMs = measured(meshMs, performance.now() - start, run.length);
        // Keyed after the run: a material it gave new defines has a new version.
        for (const o of run) compiled.add(programKey(o as AnyObject));
        if (!parallel && programs() > count) return false;
      }
      return next >= meshes.length;
    };
    const stepLinks = (deadline: number): boolean => {
      linking ??= renderer.info.programs!.filter((p) => !this.#preparedPrograms.has(p));
      if (!allLinked(renderer)) return false;
      const groups = this.#block.group ? [this.#block.group] : [];
      while (linking.length > 0) {
        const program = linking.shift()!;
        if (this.#preparedPrograms.has(program)) continue;
        firstUse(renderer, program, groups);
        this.#preparedPrograms.add(program);
        work.firstUses += 1;
        if (left(deadline) <= 0) break;
      }
      return linking.length === 0;
    };
    const stepUploads = (deadline: number): boolean => {
      if (!uploads) {
        const geometries = new Set<BufferGeometry>();
        const found = new Set<Texture>();
        uploads = [];
        for (const o of shown) {
          const geometry = o.geometry;
          // A geometry once, but each instanced mesh's own instance buffers.
          if (geometry && (o.isInstancedMesh || !geometries.has(geometry))) {
            geometries.add(geometry);
            uploads.push({ geometry, object: o as unknown as Mesh });
          }
          for (const m of Array.isArray(o.material) ? o.material : [o.material]) if (m) materialTextures(m, found);
        }
        // Textures with their image, not yet uploaded at their version; render targets draw theirs.
        textures = [...found].filter((t) => {
          const isTarget = (t as Texture & { isRenderTargetTexture?: boolean }).isRenderTargetTexture;
          return !isTarget && t.version > 0 && (renderer.properties.get(t) as { __version?: number }).__version !== t.version;
        });
      }
      while (uploads.length > 0 && left(deadline) > 0) {
        // At least one geometry a run, however large.
        const runBytes = (left(deadline) / megabyteMs) * (1 << 20);
        const run: UploadEntry[] = [];
        let bytes = 0;
        while (uploads.length > 0) {
          const pending = bufferUploads.pendingBytes(uploads[0]);
          if (run.length > 0 && bytes + pending > runBytes) break;
          const entry = uploads.shift()!;
          if (pending === 0) continue;
          bytes += pending;
          run.push(entry);
        }
        if (run.length === 0) continue;
        const start = performance.now();
        work.geometries += bufferUploads.upload(renderer, run, view);
        work.uploadBytes += bytes;
        megabyteMs = measured(megabyteMs, performance.now() - start, bytes / (1 << 20));
      }
      while (uploads.length === 0 && textures!.length > 0 && left(deadline) > 0) {
        renderer.initTexture(textures!.shift()!);
        work.textures += 1;
      }
      return uploads.length === 0 && textures!.length === 0;
    };

    let nextCascade = 0;
    const stepSun = (aspect: number, deadline: number): boolean => {
      // Fit independently of the staggered updates. Neither the live maps nor their
      // refresh schedule belongs to preparation, even if the caller stops mid-switch.
      view.updateMatrixWorld();
      const cascades = this.cascades(view, aspect).map(c => ({ ...c, redraw: false }));
      if (nextCascade >= cascades.length) return true;
      const lists = this.#lists;
      scene.updateMatrixWorld();
      lists.walk(scene, () => {}, notShadowCaster);
      const autoUpdate = scene.matrixWorldAutoUpdate;
      const frameWork = this.frameWork;
      lists.enter(scene);
      try {
        scene.matrixWorldAutoUpdate = false;
        this.frameWork = { nodes: lists.nodes, passes: [] };
        this.#renderFrame = renderer.info.render.frame;
        const casters = lists.materials as [AnyObject, Material | Material[]][];
        do {
          cascades[nextCascade].redraw = true;
          this.#renderShadows(renderer, scene, casters, lists.instanced, cascades, null, null, bufferUploads.target);
          cascades[nextCascade++].redraw = false;
        } while (nextCascade < cascades.length && left(deadline) > 0);
        return nextCascade === cascades.length;
      } finally {
        lists.leave(scene);
        scene.matrixWorldAutoUpdate = autoUpdate;
        this.frameWork = frameWork;
      }
    };

    const stepOffscreen = (deadline: number): void => {
      const previous = renderer.getRenderTarget();
      const face = renderer.getActiveCubeFace();
      const mip = renderer.getActiveMipmapLevel();
      const autoClear = renderer.autoClear;
      try {
        renderer.autoClear = false;
        const size = width === undefined ? renderer.getDrawingBufferSize(new Vector2()) : null;
        const aspect = size ? size.x / size.y : width! / height!;
        if (phase === 'sun') {
          if (stepSun(aspect, deadline)) phase = 'done';
        } else if (!this.sky || this.#renderSky(renderer, view, aspect, deadline)) {
          phase = afterSky;
        }
      } finally {
        renderer.setRenderTarget(previous, face, mip);
        renderer.autoClear = autoClear;
      }
    };

    return {
      get done() {
        return phase === 'done';
      },
      get phase() {
        return phase;
      },
      work,
      step: (budgetMs = PREPARE_STEP_BUDGET_MS): boolean => {
        if (phase === 'done') return true;
        // A lost context prepares nothing until three restores it (as `render` draws nothing).
        if (renderer.getContext().isContextLost()) return false;
        const start = performance.now();
        const deadline = start + budgetMs;
        work.steps += 1;
        try {
          if (phase === 'sky' || phase === 'sun') stepOffscreen(deadline);
          if (phase === 'programs' && stepPrograms(deadline)) {
            phase = 'links';
            // Without a nonblocking link status query, let the driver work before
            // the first uniform lookup can wait for the programs just submitted.
            if (work.programs && !parallel) return false;
          }
          if (phase === 'links' && performance.now() < deadline && stepLinks(deadline)) phase = upload ? 'uploads' : finish;
          if (phase === 'uploads' && performance.now() < deadline && stepUploads(deadline)) phase = finish;
        } finally {
          work.longestStepMs = Math.max(work.longestStepMs, performance.now() - start);
        }
        return phase === 'done';
      },
    };
  }

  // A foreground preparation can overtake a background one between compile and first use.
  // Only a completed first use lets either job skip a program already in the renderer.
  #preparedPrograms = new WeakSet<WebGLProgram>();

  /** The uploads `prepareSteps` makes, kept from preparation to preparation. */
  #bufferUploads: BufferUploads | null = null;

  /** `render`, or with `compile` its programs (`prepare`). */
  #frame(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null,
    width: number | undefined,
    height: number | undefined,
    compile: Compile | null,
  ): void {
    // A lost context (a GPU process restarting) draws and compiles nothing until three restores it,
    // as three's own render does; its limits read null meanwhile (#198).
    if (renderer.getContext().isContextLost()) return;
    if (width === undefined) {
      const size = renderer.getDrawingBufferSize(new Vector3() as unknown as Vector2);
      [width, height] = [size.x, size.y];
    }
    const taa = this.#temporal(width, height!);
    this.#targets(width, height!, !taa);
    const autoClear = renderer.autoClear;
    const clearColor = renderer.getClearColor(new Color());
    const clearAlpha = renderer.getClearAlpha();
    renderer.autoClear = false;

    scene.updateMatrixWorld();
    camera.updateMatrixWorld();
    // The world matrices hold for every pass of this frame: three need not update them per pass.
    const matrixWorldAutoUpdate = scene.matrixWorldAutoUpdate;
    scene.matrixWorldAutoUpdate = false;
    this.#renderFrame = renderer.info.render.frame;
    try {
      this.#renderPasses(renderer, scene, camera, target, width, height!, compile, taa);
    } finally {
      scene.matrixWorldAutoUpdate = matrixWorldAutoUpdate;
      renderer.setClearColor(clearColor, clearAlpha);
      renderer.autoClear = autoClear;
    }
  }

  /**
   * Every pass of a frame. With `compile(object, camera)` each pass compiles what it would draw
   * instead (with its target bound, which three's programs depend on), and nothing is drawn.
   */
  #renderPasses(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    target: WebGLRenderTarget | null,
    width: number,
    height: number,
    compile: Compile | null,
    taa: TemporalPass | null,
  ): void {
    const cascades = this.#frameCascades(camera, width / height, scene, compile);
    const eye = camera.getWorldPosition(new Vector3()).toArray();
    this.#maxBlockBytes ??= renderer.getContext().getParameter((renderer.getContext() as WebGL2RenderingContext).MAX_UNIFORM_BLOCK_SIZE) as number;
    const local = packLocalLights(
      shadowBudget(this.pointLights, this.maxShadowedPointLights, eye),
      shadowBudget(this.spotLights, this.maxShadowedSpotLights, eye),
      this.shadowMapSize,
      this.pointShadowMapSize,
      this.pointLightCapacity,
      this.spotLightCapacity,
      this.#maxBlockBytes,
    );
    while (this.spotShadowTargets.length < local.spotViews.length) {
      this.spotShadowTargets.push(spotShadowTarget(this.shadowMapSize));
    }
    while (this.pointShadowTargets.length < local.pointViews.length / 6) {
      this.pointShadowTargets.push(pointShadowTarget(this.pointShadowMapSize));
    }
    if (this.sky && !compile) this.#renderSky(renderer, camera, width / height);
    this.#updateUniforms(camera, cascades, local);
    const frameGroup = this.#block.group;
    const definesKey = JSON.stringify(local.defines);
    const sceneMaterials = new Set<AnyMaterial>();
    // Soft particles read the opaque draws' depth (particles.js); water their depth and colour.
    let readsSceneDepth = false;
    let drawsWater = false;
    // Blended draws over the opaque scene (temporal anti-aliasing's reactive mask).
    let drawsBlended = false;
    const take = (m: AnyMaterial, o: Object3D): void => {
      sceneMaterials.add(m);
      drawsBlended ||= Boolean(m.transparent && o.visible);
      if (m.readsSceneDepth) {
        readsSceneDepth ||= o.visible;
        m.uniforms.sceneDepth = this.uniforms.sceneDepth;
      }
      if (!m.isLitMaterial && !m.usesLighting) return;
      drawsWater ||= Boolean(m.isWaterMaterial && o.visible);
      // Temporal anti-aliasing (#360): motion vectors, the mip bias and moving dither patterns.
      if (m.isLitMaterial) setDefine(m as unknown as ShaderMaterial, 'LIT_TAA', Boolean(taa));
      if (m.isGrassMaterial) setDefine(m as unknown as ShaderMaterial, 'GRASS_TAA', Boolean(taa));
      // The frame uniforms are shared objects whose values #updateUniforms sets: a material
      // takes them once.
      if (m.uniforms.shadowMap0 !== this.uniforms.shadowMap0) Object.assign(m.uniforms, this.uniforms);
      // And the frame's values, as the uniform block (a new group when the lights outgrew it).
      if (m.uniformsGroups[0] !== frameGroup) m.uniformsGroups = [frameGroup];
      // Light capacities and shadow samplers select the shader program.
      if (m.userData.localLights !== definesKey) {
        delete m.defines.LIT_SOFT_SHADOWS;
        Object.assign(m.defines, local.defines);
        m.userData.localLights = definesKey;
        m.needsUpdate = true;
      }
    };
    // One walk for the frame: every object with a material, and the material it draws with
    // outside the shadow views (`casters`); and what the passes draw of the scene.
    const lists = this.#lists;
    lists.walk(
      scene,
      (o, material) => {
        if (!Array.isArray(material)) take(material as AnyMaterial, o);
        else for (const m of material) if (m) take(m as AnyMaterial, o);
      },
      notShadowCaster,
      // Compiling walks the scene as it is: three compiles hidden objects' materials too.
      Boolean(compile),
    );
    const casters = lists.materials as [AnyObject, Material | Material[]][];
    this.frameWork = { nodes: lists.nodes, passes: [] };

    // Compiling walks the scene as it is (three compiles hidden objects' materials too).
    if (!compile) lists.enter(scene);
    try {
      this.#renderShadows(renderer, scene, casters, lists.instanced, cascades, local, compile);

      // Under temporal anti-aliasing the main pass draws single-sampled into its targets, and
      // what reads its depth and colour reads their copies (taa.js).
      const main = taa ? taa.scene : this.hdrTarget;
      renderer.setRenderTarget(main);
      this.uniforms.sceneDepth.value = readsSceneDepth || drawsWater ? (taa ? taa.snapshot.textures[1] : this.hdrTarget.depthTexture) : null;
      this.uniforms.sceneColor.value = drawsWater ? (taa ? taa.snapshot.textures[0] : this.hdrTarget.texture) : null;
      // One compile covers the opaque and the blended draws: the split only toggles visibility.
      // The sky's composite compiled with its other passes.
      if (compile) {
        compile(scene, camera);
        taa?.copy(renderer, compile, false);
      } else {
        const jittered = taa ? taa.begin(camera, this.time, this.uniforms) : null;
        this.#renderMain(renderer, scene, camera, sceneMaterials, readsSceneDepth, drawsWater, taa && { pass: taa, jittered: jittered!, blended: drawsBlended });
      }
    } finally {
      lists.leave(scene);
    }

    const tm = this.tonemapQuad.material.uniforms;
    // Temporal anti-aliasing resolves the main pass's frame into its history (taa.js).
    tm.hdrTexture.value = taa ? taa.resolve(renderer, compile) : this.hdrTarget.texture;
    tm.opaqueFrame.value = this.clearAlpha >= 1;
    if (taa && !compile) taa.end(casters.map(([o]) => o));
    tm.method.value = TONEMAPPING[this.tonemapping];
    const grading = resolveColorGrading(this.colorGrading);
    const sections = (k: keyof ColorGradingSection): Vec3 => [grading.shadows[k], grading.midtones[k], grading.highlights[k]];
    const { temperature, tint } = grading.global;
    if (!this.#balance || this.#balance.temperature !== temperature || this.#balance.tint !== tint) {
      this.#balance = { temperature, tint, matrix: whiteBalance(grading) };
    }
    tm.gradingBalance.value.fromArray(this.#balance.matrix);
    tm.gradingSaturation.value.set(...sections('saturation'));
    tm.gradingContrast.value.set(...sections('contrast'));
    tm.gradingGamma.value.set(...sections('gamma'));
    tm.gradingGain.value.set(...sections('gain'));
    tm.gradingLift.value.set(...sections('lift'));
    tm.gradingGlobal.value.set(...grading.global.midtonesRange, grading.global.exposure, grading.global.hue);
    tm.gradingPostSaturation.value = grading.global.postSaturation;
    tm.gradingFlags.value.set(...gradingFlags(grading, this.debandDither));
    // Like Bevy, operators without a LUT still bind one (the small AgX LUT).
    tm.lutTexture.value = this.tonemapping === 'tonyMcMapface' ? this.luts.tonyMcMapface : this.luts.agx;
    renderer.setRenderTarget(this.postTarget);
    fullscreen(renderer, this.tonemapQuad, compile);

    this.outputQuad.material.uniforms.postTexture.value = this.postTarget.texture;
    // An sRGB target (SRGB8_ALPHA8) encodes on store, like Bevy's output; otherwise the shader does.
    this.outputQuad.material.uniforms.encodeSrgb.value = target?.texture.colorSpace === SRGBColorSpace ? 0 : 1;
    renderer.setRenderTarget(target);
    fullscreen(renderer, this.outputQuad, compile);
  }

  /**
   * The 4× MSAA HDR pass, its render target bound: the scene with the sky composited in. Under
   * temporal anti-aliasing (`taa`) single-sampled through the jittered projection, the opaque
   * draws writing motion vectors into the target's second texture (#360).
   */
  #renderMain(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: Camera,
    sceneMaterials: Set<AnyMaterial>,
    readsSceneDepth: boolean,
    drawsWater: boolean,
    taa: { pass: TemporalPass; jittered: Matrix4; blended: boolean } | null,
  ): void {
    // Premultiplied, so a transparent clear leaves nothing behind for the page.
    const alpha = Math.min(1, Math.max(0, this.clearAlpha));
    renderer.setClearColor(new Color(...this.clearColor).multiplyScalar(alpha), alpha);
    // The shadow material left colour writes off.
    renderer.state.buffers.color.setMask(true);
    renderer.clear(true, true, false);
    const gl = renderer.getContext() as WebGL2RenderingContext;
    // Nothing drawn moved: the sky's motion is the resolve's.
    if (taa) gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
    renderer.setOpaqueSort(opaqueSort);
    renderer.setTransparentSort(transparentSort(camera));
    // WebGL stores NDC y = -1 in row 0 where wgpu stores +1, which mirrors the frame and its 4×
    // MSAA sample pattern relative to Bevy's. So the main pass renders upside down (projection y
    // negated, winding inverted so culling and gl_FrontFacing hold) and stores the HDR frame top
    // row first, like wgpu; the output pass flips it back. three derives the winding from each
    // object's world matrix alone, so the inversion wraps state.setMaterial for this pass.
    const projection = camera.projectionMatrix;
    const upright = projection.clone();
    const state = renderer.state;
    const setMaterial = state.setMaterial as (material: Material, frontFaceCW: boolean) => void;
    const drawScene = (pass: string): void => {
      try {
        // Temporal anti-aliasing's jitter (#360) moves the projection, upright.
        if (taa) projection.copy(taa.jittered);
        projection.premultiply(FLIP_Y);
        state.setMaterial = (material: Material, frontFaceCW: boolean) => setMaterial(material, !frontFaceCW);
        this.#renderScene(renderer, scene, camera, pass, false);
      } finally {
        state.setMaterial = setMaterial;
        projection.copy(upright);
      }
    };
    if (this.sky || readsSceneDepth || drawsWater || taa) {
      // Like Bevy's main pass with a sky: the opaque and alpha-masked draws, the sky over them
      // (reading their depth), then the blended draws. Soft particles read the same resolved
      // depth (render-engine reads the multisampled one, which WebGL 2 cannot sample). Water
      // draws between the sky and the blended draws, reading the resolved depth and colour.
      // Under temporal anti-aliasing (#360) the opaque draws alone write motion vectors, and the
      // passes after them read the depth and colour from copies (`TemporalPass.copy`).
      const visible = new Map([...sceneMaterials].map((m) => [m, m.visible]));
      const main = taa ? taa.pass.scene : this.hdrTarget;
      // Each opaque LitMaterial's draw sets where it was the frame before (`TemporalPass.motion`).
      const hooked: [AnyMaterial, Material['onBeforeRender'] | undefined][] = [];
      try {
        for (const [m, v] of visible) m.visible = v && !m.transparent;
        if (taa) {
          for (const m of sceneMaterials) {
            if (!m.isLitMaterial || m.transparent) continue;
            const own = Object.hasOwn(m, 'onBeforeRender') ? m.onBeforeRender : undefined;
            const before = m.onBeforeRender;
            m.onBeforeRender = (r, s, c, g, o, group) => {
              before.call(m, r, s, c, g, o, group);
              taa.pass.motion(o, m, this.uniforms);
            };
            hooked.push([m, own]);
          }
        }
        try {
          drawScene('main opaque');
        } finally {
          for (const [m, own] of hooked) {
            if (own) m.onBeforeRender = own;
            else delete (m as { onBeforeRender?: unknown }).onBeforeRender;
          }
        }
        // The opaque draws' motion vectors are done: the rest draws into the colour alone.
        if (taa) gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE]);
        // What the sky reads, then what water, soft particles and the reactive mask read.
        const reactive = Boolean(taa?.pass.wantsSnapshot(taa.blended));
        if (taa && this.sky) taa.pass.copy(renderer, null, false);
        if (this.sky) {
          const depth = taa ? taa.pass.snapshot.textures[1] : main.depthTexture;
          const inverse = taa ? taa.jittered.clone().invert() : camera.projectionMatrixInverse;
          this.skyPasses.composite(renderer, main, depth, inverse);
        }
        if (taa && (drawsWater || reactive || (readsSceneDepth && !this.sky))) taa.pass.copy(renderer, null, reactive);
        if (drawsWater) {
          for (const [m, v] of visible) m.visible = v && Boolean(m.isWaterMaterial);
          drawScene('main water');
        }
        for (const [m, v] of visible) m.visible = v && m.transparent && !m.isWaterMaterial;
        drawScene('main blended');
      } finally {
        for (const [m, v] of visible) m.visible = v;
        if (taa) {
          renderer.setRenderTarget(main);
          gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
        }
      }
    } else {
      drawScene('main');
    }
    renderer.setOpaqueSort(null);
    renderer.setTransparentSort(null);
  }

  dispose(): void {
    this.#bufferUploads?.dispose();
    this.#unusedSunMap.dispose();
    for (const t of [...this.shadowTargets, ...this.spotShadowTargets, ...this.pointShadowTargets]) t.dispose();
    this.hdrTarget?.dispose();
    this.postTarget?.dispose();
    this.#taa?.dispose();
    this.#taa = null;
    this.shadowMaterial.dispose();
    this.localShadowMaterial.dispose();
    this.noShadow.dispose();
    this.tonemapQuad.material.dispose();
    this.outputQuad.material.dispose();
    this.#sky?.dispose();
    this.#block.dispose();
  }
}
