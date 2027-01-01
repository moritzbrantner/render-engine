import { BufferGeometry, CubeTexture, Data3DTexture, DataTexture, OrthographicCamera, PerspectiveCamera, Scene, ShaderMaterial, WebGLCubeRenderTarget, WebGLRenderTarget } from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { ShadowCulling } from './culling.js';
import type { ResolvedFeatures } from './features.js';
import type { LayeredSurface } from './layered.js';
import { type Fog } from './distance-fog.js';
import type { CloudShadows } from './cloud-shadows.js';
import { SkyPasses } from './sky.js';
import type { TemporalAntiAliasing } from './taa.js';
import type { IUniform, Material, Object3D, Texture, WebGLRenderer } from 'three';
import type { Cascade, SunShadows, Vec3 } from './cascades.js';
import type { Wear, WearKind } from './wear.js';
import type { DetailNormal, Moss, ResolvedSurfaceDetail, Wetness } from './surface-detail.js';
import type { FoliageVolume, ResolvedFoliageVolume } from './foliage-volume.js';
import type { OctahedralImpostor, ResolvedImpostor } from './impostor.js';
import type { ColorGrading } from './grading.js';
import type { FoliageWind, Wind } from './wind.js';
import type { HeightFog } from './height-fog.js';
import type { ResolvedSampling, Sampling } from './sampling.js';
import type { ParallaxFade, ParallaxMappingMethod, ParallaxValues } from './parallax.js';
import type { SkyReuse } from './sky.js';
export { DEFAULT_SUN_SHADOWS, singleCascade, farBounds, cascadeRanges, fitCascade, sliceInside, StaggeredCascades, STAGGER_MARGIN, } from './cascades.js';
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
    levels: {
        width: number;
        height: number;
        depth: number;
        faces: (Uint32Array | Uint16Array)[];
    }[];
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
export type LitTextureName = 'baseColorTexture' | 'emissiveTexture' | 'metallicRoughnessTexture' | 'occlusionTexture' | 'normalMapTexture' | 'surfaceMaskTexture' | 'depthMap';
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
export declare const DECAL_DEPTH_BIAS: Readonly<DepthBias>;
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
/** The plain uniforms a Lighting shares with its materials (`frameUniforms`). */
type FrameUniforms = ReturnType<typeof frameUniforms>;
type ShaderQuad = FullScreenQuad & {
    material: ShaderMaterial;
};
/** A shadow material's variants for a LitMaterial (`#shadowMaterial`). */
interface ShadowVariants {
    cascade: ShaderMaterial;
    local: ShaderMaterial;
}
/** Bevy `Exposure::exposure()` for an EV100. */
export declare function exposureFromEv100(ev100: number): number;
/** Bevy `lux::RAW_SUNLIGHT`: sunlight above the atmosphere, the sun's illuminance under a sky. */
export declare const RAW_SUNLIGHT = 130000;
/** The visible disc of a directional light in the sky (Bevy `SunDisk`): radians, brightness. */
export declare const SunDisk: {
    readonly EARTH: Readonly<SunDiskValue>;
    readonly MOON: Readonly<SunDiskValue>;
    readonly OFF: Readonly<SunDiskValue>;
};
/**
 * render-engine's `Sky::default()`: Bevy's Earth atmosphere with its ground albedo, the sun and
 * moon discs, and the sky's environment-map light at intensity 1 (`environmentIntensity: null`
 * leaves ambient light to `Lighting.ambient` and `Lighting.environment`).
 */
export declare const DEFAULT_SKY: Readonly<Sky>;
/**
 * Sun and moon directions for a time of day (render-engine `DayCycle`). The game owns the clock;
 * this only maps an hour to directions. The sun rises in the east (+X) at 06:00, culminates
 * towards the south (+Z) at `noonElevation` at 12:00 and sets in the west at 18:00; the moon
 * follows the same path `moonLagHours` behind it. Directions point towards the light (negate
 * them for `Lighting.sun.direction`).
 */
export declare class DayCycle {
    /** Radians above the horizon at noon (default 60°). */
    noonElevation: number;
    /** Hours the moon trails the sun (default 12). */
    moonLagHours: number;
    constructor({ noonElevation, moonLagHours }?: {
        noonElevation?: number;
        moonLagHours?: number;
    });
    /** Unit direction towards the sun at `hours` (any value; the path repeats every 24 h). */
    toSun(hours: number): Vec3;
    /** Unit direction towards the moon at `hours`. */
    toMoon(hours: number): Vec3;
    /**
     * The hour between noon and midnight at which the sun stands `elevation` radians above (or,
     * negative, below) the horizon; clamped to noon and midnight.
     */
    afternoonHour(elevation: number): number;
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
export declare const PREPARE_STEP_BUDGET_MS = 25;
/**
 * Decodes an uncompressed KTX2 file (zstd or no supercompression) into per-level, per-face
 * texel arrays: `E5B9G9R9_UFLOAT_PACK32` (Uint32Array) or `R16G16B16A16_SFLOAT` (Uint16Array).
 */
export declare function decodeKtx2(bytes: Uint8Array): Promise<Ktx2Image>;
/** A 3D tone-mapping LUT (Bevy's own KTX2 files), trilinear and clamped like Bevy's sampler. */
export declare function loadLut(url: string): Promise<Data3DTexture>;
/**
 * A prefiltered cube map (render-engine's `bake_ibl` output, Bevy's `EnvironmentMapLight`
 * layout): faces in +X, −X, +Y, −Y, +Z, −Z order, every mip level, uploaded unflipped.
 */
export declare function loadCubemap(url: string): Promise<CubeTexture>;
/**
 * A prefiltered cube map from decoded levels (`decodeKtx2`'s shape: `vkFormat` 123 for
 * `E5B9G9R9_UFLOAT_PACK32`, else `R16G16B16A16_SFLOAT`; six faces a level), as `loadCubemap`
 * builds it: a mirrored world's scene environment (render-engine#551) crosses this way.
 */
export declare function cubemapFromImage({ vkFormat, levels }: Ktx2Image): CubeTexture;
/**
 * Bevy's tone-mapping LUTs, shipped with this package (`src/luts`). Bundlers that move the
 * package's files can pass the URLs they serve the two KTX2 files at.
 */
export declare function loadToneMappingLuts({ tonyMcMapface, agx, }?: {
    tonyMcMapface?: string;
    agx?: string;
}): Promise<ToneMappingLuts>;
/**
 * The frame's textures: the plain uniforms every LitMaterial shares with its Lighting (a sampler
 * cannot be a member of the uniform block the frame's values are in).
 */
declare function frameUniforms(): Record<string, IUniform>;
/** Bevy's `PointLight` shadow defaults. */
export declare const POINT_LIGHT_SHADOWS: Readonly<LightShadows>;
/** Bevy's `SpotLight` shadow defaults. */
export declare const SPOT_LIGHT_SHADOWS: Readonly<LightShadows>;
/** glTF's default sampler (render-engine `Sampler::default`): repeat, trilinear. */
export declare const DEFAULT_SAMPLER: Readonly<Sampler>;
/**
 * The anisotropy a texture with `sampler` samples at when the page's level is `level`
 * (render-engine `Sampler::anisotropy`, #262): the sampler's `anisotropyClamp` or `level`, within
 * 1 to 16, and 1 unless every filter is linear. three clamps it further to the context's
 * `EXT_texture_filter_anisotropic` limit.
 */
export declare function samplerAnisotropy(sampler: Readonly<Sampler>, level?: number): number;
/**
 * A material texture as render-engine uploads one (`TextureData`): RGBA8 texels, level 0 first,
 * each level half the previous one, with its sampler. One level means no mipmaps; none are
 * generated. `srgb` for colour (base colour, emissive), linear for data (normal,
 * metallic-roughness, occlusion), as glTF prescribes. Rows run top-down from v = 0, as in glTF.
 * `anisotropy` is the page's texture anisotropy (render-engine `World::set_texture_anisotropy`,
 * default 1), which a sampler without its own `anisotropyClamp` follows; `applyTextureQuality`
 * (`quality.js`) changes it later.
 */
export declare function textureFromData({ width, height, srgb, levels, sampler, anisotropy }: TextureData): DataTexture;
/**
 * Samples `texture` as render-engine samples a texture uploaded with `sampler` (`textureFromData`'s
 * settings, for any texture with its mip chain in place): wrapping, filters, anisotropy at the
 * page's level `anisotropy`, colour space, no generated mipmaps, rows as stored.
 */
export declare function applySampler<T extends Texture>(texture: T, { srgb, sampler, mipmapped, anisotropy }: {
    srgb: boolean;
    sampler?: Readonly<Sampler>;
    mipmapped: boolean;
    anisotropy?: number;
}): T;
/** Geometric specular anti-aliasing's defaults (render-engine `SpecularAntiAliasing::default`, #264). */
export declare const SPECULAR_AA_DEFAULTS: Readonly<SpecularAntiAliasing>;
/** Baked occlusion's defaults (render-engine `BakedOcclusion::default`, #373): both terms. */
export declare const BAKED_OCCLUSION_DEFAULTS: Readonly<BakedOcclusion>;
/**
 * The share of a direct light that reaches a fragment whose occlusion map reads `occlusion`, lit
 * at `nDotL` (render-engine `BakedOcclusion::micro_shadowing`, #373): 1 where the map reads 1
 * or the light falls along the normal, `nDotL²` in a fully occluded cavity.
 */
export declare function microShadowing(nDotL: number, occlusion: number): number;
/**
 * The share of the environment's specular light that reaches a fragment with ambient `visibility`,
 * viewed at `nDotV`, at GGX `roughness` (render-engine `BakedOcclusion::specular_occlusion`,
 * #373; Lagarde and de Rousiers 2014): in [0, 1], 1 where `visibility` is 1.
 */
export declare function bakedSpecularOcclusion(nDotV: number, visibility: number, roughness: number): number;
/** LitMaterial translucency's defaults (render-engine `Translucency::default`, #274). */
export declare const TRANSLUCENCY_DEFAULTS: Readonly<Translucency>;
/** Foliage under a low sun (render-engine `Translucency::FOLIAGE`). */
export declare const FOLIAGE_TRANSLUCENCY: Readonly<Translucency>;
/** Leaf cards' edge-on fade (render-engine `CardFade::FOLIAGE`, #299): whole down to about 70°, gone at about 84°. */
export declare const FOLIAGE_CARD_FADE: Readonly<CardFade>;
/**
 * The coverage an edge-on card fade keeps at `facing`, the |cos| of the angle between the card's
 * face and the view (render-engine `card_fade`, WGSL's smoothstep): 1 above `start`, 0 below
 * `end`, smooth between.
 */
export declare function cardFadeCoverage(facing: number, fade?: Readonly<CardFade>): number;
/**
 * The perceptual roughness a LitMaterial with `specularAntiAliasing` shades with, from its own and
 * the summed squared lengths of the shading normal's screen derivatives (render-engine
 * `SpecularAntiAliasing::roughness`): never lower, and unchanged where the normal does not vary.
 */
export declare function specularAntiAliasingRoughness(perceptualRoughness: number, normalChange: number, { variance, threshold }?: Readonly<SpecularAntiAliasing>): number;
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
export declare class LitMaterial extends ShaderMaterial {
    readonly isLitMaterial: true;
    readonly alphaMode: AlphaMode;
    readonly doubleSided: boolean;
    readonly backFaceNormals: BackFaceNormals;
    readonly normalMapSpace: NormalMapSpace;
    /** Each bound texture's UV set (#337), by its parameter name. */
    readonly uvChannels: Readonly<Partial<Record<LitTextureName, UvChannel>>>;
    readonly unlit: boolean;
    /** The wear mask's kind, or null without wear. */
    readonly wearKind: WearKind | null;
    /** The resolved sampling, or null when plain. */
    readonly sampling: ResolvedSampling | null;
    /** The specular anti-aliasing parameters, or null without it. */
    readonly specularAntiAliasing: SpecularAntiAliasing | null;
    /** The resolved baked occlusion (#373), or null without it (or without an occlusion map). */
    readonly bakedOcclusion: Readonly<BakedOcclusion> | null;
    /** Whether it reads the per-instance `instanceFade` attribute. */
    readonly instanceFade: boolean;
    /** The resolved wind response, or null. */
    readonly wind: Readonly<Required<FoliageWind>> | null;
    /** The resolved translucency, or null without it. */
    readonly translucency: Readonly<Translucency> | null;
    /** The resolved card fade, or null without it (or for an opaque or blended material). */
    readonly cardFade: Readonly<CardFade> | null;
    /** The resolved detail normal (#314), or null without it. */
    readonly detailNormal: ResolvedSurfaceDetail['detailNormal'];
    /** The resolved moss (#314), or null without it. */
    readonly moss: ResolvedSurfaceDetail['moss'];
    /** The resolved wetness (#314), or null without it; `uniforms.wetness.value.x` is its amount. */
    readonly wetness: ResolvedSurfaceDetail['wetness'];
    /** The resolved crown volume (#342), or null without it. */
    readonly foliageVolume: ResolvedFoliageVolume['volume'];
    /** The resolved parallax mapping (#362), or null without a depth map. */
    readonly parallax: Readonly<ParallaxValues> | null;
    /** The resolved impostor (#388), or null without one. */
    readonly impostor: ResolvedImpostor['impostor'];
    /** The layered surface (#393), or null without one. */
    readonly layered: Readonly<LayeredSurface> | null;
    /** The features it is drawn with and why the others asked for fall back (#399, `resolveFeatures`). */
    readonly features: ResolvedFeatures;
    constructor({ baseColor, alpha, metallic, perceptualRoughness, reflectance, emissive, baseColorTexture, baseColorChannel, emissiveTexture, emissiveChannel, metallicRoughnessTexture, metallicRoughnessChannel, normalMapTexture, normalMapSpace, normalMapChannel, occlusionTexture, occlusionChannel, depthMap, depthMapChannel, parallaxDepthScale, parallaxMappingMethod, maxReliefMappingSearchSteps, maxParallaxLayerCount, parallaxFade, parallaxDepthOffset, alphaMode, alphaCutoff, blendShadowAlphaCutoff, depthBias, doubleSided, backFaceNormals, unlit, wear, sampling, specularAntiAliasing, bakedOcclusion, instanceFade, wind, translucency, cardFade, detailNormal, moss, wetness, surfaceMaskTexture, surfaceMaskChannel, foliageVolume, impostor, layered, }?: LitMaterialParameters);
    /**
     * The LitMaterial for a material three's GLTFLoader made: `MeshStandardMaterial` (or
     * `MeshPhysicalMaterial`, whose extensions are dropped) or, for `KHR_materials_unlit`,
     * `MeshBasicMaterial`. Maps glTF's factors and textures the way Bevy's glTF loader does, each
     * texture at its `texCoord` (three's `texture.channel`, #337). The material's `extras` (three's
     * `userData`) may state `normalMapSpace: 'object'` for a normal map baked in object space, as
     * asset-tooling's kits do.
     */
    static fromGltf(material: Material): LitMaterial;
}
/**
 * Whether a pixel of an instance at `fade` (−1..=1) is drawn by its dither value `noise` in
 * [0, 1): render-engine's `world::fade_keeps`, in 32767 steps, as the shader's `fadedOut`.
 */
export declare function fadeKeeps(fade: number, noise: number): boolean;
/** WaterMaterial's defaults: clear, calm fresh water (render-engine `WaterMaterial::default`). */
export declare const DEFAULT_WATER: Readonly<Required<WaterParameters>>;
/** The water effects (render-engine#229, `WaterEffects`) in the shader's bit order. */
export declare const WATER_EFFECTS: readonly WaterEffect[];
/** The shader's bits for a list of water effect names (an unknown name is an error). */
export declare function waterEffectBits(effects: readonly WaterEffect[]): number;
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
export declare class WaterMaterial extends ShaderMaterial {
    readonly isWaterMaterial: true;
    /** Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial. */
    readonly usesLighting: true;
    readonly doubleSided: boolean;
    /** Its parameters, `DEFAULT_WATER`'s where `setWater` left one out. */
    water: Readonly<Required<WaterParameters>>;
    constructor(params?: WaterParameters);
    /** Changes the water's parameters (all but `doubleSided`) without a new program. */
    setWater(params: WaterParameters): void;
}
/**
 * Whether `object` opts out of every shadow view, like Bevy's `NotShadowCaster` component: its own
 * `userData.notShadowCaster`, not inherited by its children. three's `castShadow` defaults to
 * false, so it cannot be the opt-out without turning every unmarked mesh off.
 */
export declare function notShadowCaster(object: Object3D): boolean;
/**
 * How many sun cascades, nearest first, `object` casts into: its own `userData.shadowCascades`
 * (a whole number from 0), not inherited by its children, or all of them. Small detail can stay
 * out of the far cascades, where it covers less than a texel. Spot and point views ignore it.
 */
export declare function shadowCascades(object: Object3D): number;
/**
 * The geometry `object` casts with into sun cascade `cascade` (nearest 0): its own
 * `userData.shadowGeometry`, one geometry for every shadow view or an array per cascade (the last
 * entry for later ones), not inherited by its children; otherwise its own geometry. Spot and
 * point views take cascade 0's. A proxy keeps the attributes the shadow pass reads: positions,
 * skin joints and weights on a skinned mesh, and UVs where the material cuts out by alpha.
 */
export declare function shadowGeometry(object: Object3D, cascade?: number): BufferGeometry;
/**
 * The world radius `minCasterTexels` compares for `object`: its geometry's bounding sphere
 * scaled by its largest world axis (a skinned mesh's in its bind pose); Infinity for what is
 * never culled by size (batched or instanced meshes, which are culled per instance, and objects
 * without geometry).
 */
export declare function casterRadius(object: Object3D): number;
/**
 * The frame's lights, sky colour, exposure and tone mapping, and the passes that render a scene
 * with them. Fields mirror render-engine's `Scene` and `Camera` (Bevy units).
 */
export declare class Lighting {
    #private;
    luts: ToneMappingLuts;
    /** Linear RGB written where nothing is drawn; tone mapped, not exposed (Bevy ClearColor). */
    clearColor: Vec3;
    /**
     * Alpha written where nothing is drawn: 1 is opaque; below 1 the page shows through a canvas
     * created with `alpha: true` (premultiplied, three's default).
     */
    clearAlpha: number;
    ev100: number;
    /** 'tonyMcMapface' (Bevy's default), 'agx' or 'acesFitted'. */
    tonemapping: ToneMapping;
    /** 'gaussian' (Bevy's default) or 'hardware2x2': the filter of the sun's shadows and of point and spot shadows that are not soft. */
    shadowFilter: ShadowFilter;
    /**
     * `{ direction, color, illuminance, shadows }`: direction the light travels, linear colour,
     * lux, and `DEFAULT_SUN_SHADOWS`-shaped cascades or null.
     */
    sun: Sun | null;
    /** `{ color, brightness }` (cd/m²). */
    ambient: Ambient;
    /** `{ diffuse, specular, intensity }`: cube maps from loadCubemap, cd/m² scale. */
    environment: (EnvironmentMap & {
        mipLevels?: number;
    }) | null;
    /** `{ color: rgba, directionalLightColor: rgba, directionalLightExponent, falloff }`. */
    fog: Fog | null;
    /**
     * `{ position, color, intensity, range, radius, shadows }`: lumens, metres, and
     * `POINT_LIGHT_SHADOWS`-shaped cube-map shadows or null. Shaded before the spot lights and the
     * sun (Bevy's order), shadow casters first.
     */
    pointLights: PointLight[];
    /**
     * `{ position, direction, color, intensity, range, radius, innerAngle, outerAngle, shadows }`:
     * the direction the light points, lumens over the full sphere like a point light's, radians
     * off the axis, and `SPOT_LIGHT_SHADOWS`-shaped shadows or null.
     */
    spotLights: SpotLight[];
    /** Minimum point and spot light slots compiled into shaders. Zero keeps exact counts.
     * Extra lights still draw. Shadow counts and filtering still select their own programs. */
    pointLightCapacity: number;
    spotLightCapacity: number;
    /**
     * `{ direction, color, illuminance }`: an unshadowed directional light, the moon (lux; its
     * disc shows under a sky). Shaded with the sun (unshadowed lights first, Bevy's order).
     */
    moon: Moon | null;
    /**
     * `DEFAULT_SKY`-shaped: Bevy's physically based atmosphere (transmittance, multiscattering,
     * sky-view and aerial-view LUTs every frame) with the sun and moon discs, the sky drawn where
     * nothing else is and aerial perspective over the scene. With `environmentIntensity` it is
     * also the ambient light: rendered into a cube and filtered like Bevy's
     * `GeneratedEnvironmentMapLight` when its inputs change (then `environment` must be null). Under a sky
     * the sun's illuminance is the light above the atmosphere (`RAW_SUNLIGHT`). Needs
     * `EXT_color_buffer_float` and `OES_texture_float_linear`.
     */
    sky: Readonly<Sky> | null;
    /**
     * `{ lightTurn, cameraMove, cameraTurn }` (radians, metres, radians): how far the sun or moon
     * may turn and the camera move before the sky-view LUT is drawn again, and the camera also
     * turn before the aerial-view LUT is. The default (`NO_SKY_REUSE`, all 0) draws each whenever
     * an input changed at all, so under a moving sun or camera every frame; with tolerances a kept
     * LUT lags by at most that much (the sun's and moon's discs and their light on the scene never
     * do).
     */
    skyReuse: Readonly<SkyReuse>;
    /**
     * Per sun cascade, nearest first, every how many frames it is redrawn (default 1, every
     * frame). A cascade with an interval above 1 keeps its map and matrices in between, is fitted
     * with a margin, and is redrawn early when the view leaves it (`StaggeredCascades`).
     */
    cascadeUpdateIntervals: number[];
    /**
     * Projected-size caster culling: in each sun cascade, a mesh or an `InstancedMesh` or
     * `BatchedMesh` instance whose bounding sphere's radius is below this many of the cascade's
     * texels casts nothing there (0, the default, keeps every caster).
     */
    minCasterTexels: number;
    /**
     * Shadowed-light budgets (render-engine#204; `applyQuality` sets them): at most this many
     * point and spot lights keep their shadows, the nearest to the camera first (equally near ones
     * in list order), and the others light the scene unshadowed. The defaults keep every one;
     * more shadowed lights than the port has maps for (`WEBGL2_SHADOWED_LIGHTS`) are then an error.
     */
    maxShadowedPointLights: number;
    maxShadowedSpotLights: number;
    /**
     * The presentation time in seconds on the consumer's clock (any origin): `WaterMaterial`
     * ripples move with it (render-engine `Scene::time`). Keep it running rather than wrapping it.
     */
    time: number;
    /**
     * How the tone-mapping pass grades the frame (render-engine `Viewport::set_color_grading`,
     * #275; Bevy `ColorGrading`): `{ global: { exposure, temperature, tint, hue, postSaturation,
     * midtonesRange }, shadows, midtones, highlights: { saturation, contrast, gamma, gain, lift } }`,
     * missing fields the identity's (`DEFAULT_COLOR_GRADING`). `lerpColorGrading` blends two for
     * the time of day.
     */
    colorGrading: ColorGrading;
    /** Dithers the tone-mapped frame against banding (render-engine `set_deband_dither`, #275). */
    debandDither: boolean;
    /**
     * The wind LitMaterials with a `wind` move in (render-engine `Viewport::set_wind`, #273), on
     * the clock of `time`: `{ direction: [x, z], strength, gustStrength, gustSpacing, gustSpeed }`,
     * missing fields `DEFAULT_WIND`'s; null (the default) draws them still.
     */
    wind: Wind | null;
    /**
     * Fog thickening towards the ground and local mist (render-engine `Viewport::set_height_fog`,
     * #279), before the distance fog: `{ color, density, baseHeight, falloff,
     * directionalLightColor, directionalLightExponent, volumes }`, each volume `{ shape: 'box',
     * min, max, density, falloff, edge }` or `{ shape: 'sphere', center, radius, density }`; null
     * (the default) draws without.
     */
    heightFog: HeightFog | null;
    /**
     * Moving cloud shadows (render-engine `Viewport::set_cloud_shadows`, #374): the sun's direct
     * light dimmed under a cloud layer the scene does not draw, drifting on `time`: `{ height, scale,
     * coverage, softness, shade, velocity }` (missing fields take `DEFAULT_CLOUD_SHADOWS`'); null (the
     * default) draws without. `applyCloudShadowQuality` turns them off on the low profile.
     */
    cloudShadows: CloudShadows | null;
    /**
     * The water effects (render-engine#229) `WaterMaterial`s draw, like render-engine's
     * `Viewport::set_water_effects`: any of `localFlow`, `waves`, `foam` and `caustics`; all of
     * them by default, none for the cheapest water (as before them). `applyQuality` sets the
     * profile's.
     */
    waterEffects: WaterEffect[];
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
    temporalAntiAliasing: Partial<TemporalAntiAliasing> | boolean | null;
    /**
     * The scene work of the last `render`: `nodes` the frame's one walk of the scene visited, and
     * per scene pass in drawing order (`cascade 0`, `spot 0`, `point 0 face 0`, `main opaque`,
     * `main water` with water, `main blended`, or `main` without a sky, water or soft particles)
     * how many `objects` it handed three.js to draw and how many `instances` of InstancedMeshes and
     * BatchedMeshes it tested against its frustum.
     */
    frameWork: {
        nodes: number;
        passes: {
            pass: string;
            objects: number;
            instances: number;
        }[];
    };
    /** The frame's textures, which every material drawn with this lighting shares. */
    uniforms: FrameUniforms;
    /** Texels per side of each sun cascade and spot map (Bevy `DirectionalLightShadowMap`). */
    readonly shadowMapSize: number;
    /** Texels per side of each point-light cube face (Bevy `PointLightShadowMap`). */
    readonly pointShadowMapSize: number;
    spotShadowTargets: WebGLRenderTarget[];
    pointShadowTargets: WebGLCubeRenderTarget[];
    localShadowCamera: PerspectiveCamera;
    localShadowMaterial: ShaderMaterial;
    shadowVariants: WeakMap<Material, ShadowVariants>;
    noShadow: ShaderMaterial;
    shadowCulling: ShadowCulling;
    shadowTargets: WebGLRenderTarget[];
    shadowCamera: OrthographicCamera;
    shadowMaterial: ShaderMaterial;
    tonemapQuad: ShaderQuad;
    outputQuad: ShaderQuad;
    size: [number, number];
    hdrTarget: WebGLRenderTarget;
    postTarget: WebGLRenderTarget;
    /**
     * `shadowMapSize`: texels per side of each sun cascade and spot map (Bevy
     * `DirectionalLightShadowMap`, default 2048); `pointShadowMapSize`: per point-light cube face
     * (Bevy `PointLightShadowMap`, default 1024).
     *
     * @param luts from loadToneMappingLuts()
     */
    constructor(luts: ToneMappingLuts, { shadowMapSize, pointShadowMapSize }?: {
        shadowMapSize?: number;
        pointShadowMapSize?: number;
    });
    /**
     * Starts temporal anti-aliasing's history over at the next frame: a camera cut (render-engine
     * `Viewport::reset_temporal_history`, Bevy's `TemporalAntiAliasing::reset`).
     */
    resetTemporalHistory(): void;
    /**
     * Under temporal anti-aliasing, the last frame's motion vectors (RG16F, in UV units: this
     * frame's position less the frame before's, Bevy's convention, rows top first like the main
     * pass's frame); null without it.
     */
    get motionVectors(): Texture | null;
    /** Cascades for this frame, fitted to `camera` (a PerspectiveCamera with updated matrices). */
    cascades(camera: PerspectiveCamera, aspect: number): (Cascade & {
        far: number;
    })[];
    /** The sky's LUTs and environment cubes, created with the first sky. */
    get skyPasses(): SkyPasses;
    /**
     * Renders `scene` from `camera` into `target` (null: the canvas), sized `width × height`.
     */
    render(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, target?: WebGLRenderTarget | null, width?: number | undefined, height?: number | undefined): void;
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
    prepare(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, target?: WebGLRenderTarget | null, width?: number | undefined, height?: number | undefined): Promise<number>;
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
    prepareMaterials(renderer: WebGLRenderer, materials: ReadonlyArray<Material | {
        material: Material;
        instanced?: boolean;
    }>, camera: PerspectiveCamera, target?: WebGLRenderTarget | null, width?: number | undefined, height?: number | undefined): Promise<number>;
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
    prepareSteps(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, target?: WebGLRenderTarget | null, width?: number | undefined, height?: number | undefined, { upload, warmSky, warmSun }?: PrepareStepsOptions): PrepareSteps;
    dispose(): void;
}
