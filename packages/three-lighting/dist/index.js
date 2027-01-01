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
import { BackSide, BufferAttribute, BufferGeometry, ClampToEdgeWrapping, Color, CubeDepthTexture, CubeTexture, Data3DTexture, DataTexture, DepthTexture, DoubleSide, FloatType, FrontSide, GLSL3, GreaterEqualCompare, GreaterEqualDepth, HalfFloatType, InstancedMesh, LinearFilter, LinearMipmapLinearFilter, LinearMipmapNearestFilter, Matrix3, LinearSRGBColorSpace, Matrix4, Mesh, MirroredRepeatWrapping, NearestFilter, NearestMipmapLinearFilter, NearestMipmapNearestFilter, NoBlending, OrthographicCamera, PerspectiveCamera, RGBAFormat, RedFormat, RepeatWrapping, RGBFormat, SRGBColorSpace, Scene, ShaderMaterial, Sphere, UnsignedByteType, UnsignedInt5999Type, UnsignedIntType, Vector2, Vector3, Vector4, WebGLCubeRenderTarget, WebGLRenderTarget, } from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { read as readKtx2 } from 'three/addons/libs/ktx-parse.module.js';
import { ZSTDDecoder } from 'three/addons/libs/zstddec.module.js';
import { cascadeRanges, fitCascade, StaggeredCascades } from './cascades.js';
import { ShadowCulling } from './culling.js';
import { FrameBlock, frameBlockBytes } from './frame-block.js';
import { PassLists } from './pass-lists.js';
import { BufferUploads } from './upload.js';
import { WEAR_KINDS } from './wear.js';
import { DETAIL_NORMAL_DEFAULTS, MOSS_FOREST, resolveSurfaceDetail, WETNESS_SOAKED } from './surface-detail.js';
import { resolveFeatures } from './features.js';
import { resolveFoliageVolume } from './foliage-volume.js';
import { impostorLayout, resolveImpostor } from './impostor.js';
import { resolveParallax } from './parallax.js';
import { resolveLayered } from './layered.js';
import { DEFAULT_COLOR_GRADING, gradingFlags, resolveColorGrading, whiteBalance } from './grading.js';
import { resolveWind, windFrameFields, windMaterialFields } from './wind.js';
import { writeDistanceFog } from './distance-fog.js';
import { heightFogFrameFields } from './height-fog.js';
import { cloudShadowFrameFields } from './cloud-shadows.js';
import { resolveSampling, samplingDefines, samplingValues } from './sampling.js';
import { shadowBudget } from './quality.js';
import { ENVIRONMENT_MIPS, INNER_RADIUS, NO_SKY_REUSE, OUTER_RADIUS, SkyPasses, worldToAtmosphere } from './sky.js';
import { resolveTemporalAntiAliasing, TemporalPass, taaFrameUniforms } from './taa.js';
import { fullscreenVertex, litFragment, litVertex, localShadowFragment, localShadowVertex, MAX_CASCADES, MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS, NO_LOCAL_LIGHTS, outputFragment, shadowFragment, shadowVertex, tonemapFragment, waterFragment, } from './shaders.js';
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
export { FogFalloff, KOSCHMIEDER_CONTRAST_THRESHOLD } from './distance-fog.js';
export * from './height-fog.js';
export * from './cloud-shadows.js';
export * from './grass.js';
export { jitterProjection, resolveTemporalAntiAliasing, TAA_BEVY, TAA_DEFAULT, TAA_JITTER, taaDitherOffset, taaJitter } from './taa.js';
/** For a surface lying on the one it is drawn over: roads, tracks, puddles, leaf drifts (render-engine `DepthBias::DECAL`). */
export const DECAL_DEPTH_BIAS = Object.freeze({ constant: 32, slopeScale: 1 });
/**
 * Compiles what a shadow view of `scene` draws, without the scene's three.js lights: the view
 * draws without them (`PassLists`), and three counts them into every program's key, so programs
 * compiled with them were linked again in the first frame. three takes the lights on the camera's
 * layers, and compiles meshes on any.
 */
function compileShadowView(compile, scene, camera) {
    const { mask } = camera.layers;
    camera.layers.disableAll();
    try {
        compile(scene, camera);
    }
    finally {
        camera.layers.mask = mask;
    }
}
function shadowExtensions(renderer) {
    const ext = (name) => (renderer.extensions.has(name) ? renderer.extensions.get(name) : null);
    const clipControl = ext('EXT_clip_control');
    const depthClamp = ext('EXT_depth_clamp');
    return { clipControl, depthClamp };
}
/** Bevy `Exposure::exposure()` for an EV100. */
export function exposureFromEv100(ev100) {
    return Math.pow(2, -ev100) / 1.2;
}
/** Bevy `lux::RAW_SUNLIGHT`: sunlight above the atmosphere, the sun's illuminance under a sky. */
export const RAW_SUNLIGHT = 130_000;
/** The visible disc of a directional light in the sky (Bevy `SunDisk`): radians, brightness. */
export const SunDisk = Object.freeze({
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
export const DEFAULT_SKY = Object.freeze({
    groundAlbedo: Object.freeze([0.3, 0.3, 0.3]),
    sunDisk: SunDisk.EARTH,
    moonDisk: SunDisk.MOON,
    environmentIntensity: 1,
});
// Reduce each clock separately so subtracting the moon's lag preserves its daily phase.
function dayHours(hours) {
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
    constructor({ noonElevation = (60 * Math.PI) / 180, moonLagHours = 12 } = {}) {
        this.noonElevation = noonElevation;
        this.moonLagHours = moonLagHours;
    }
    /** Unit direction towards the sun at `hours` (any value; the path repeats every 24 h). */
    toSun(hours) {
        const angle = ((dayHours(hours) - 6) / 12) * Math.PI;
        const s = Math.sin(angle);
        return [Math.cos(angle), Math.sin(this.noonElevation) * s, Math.cos(this.noonElevation) * s];
    }
    /** Unit direction towards the moon at `hours`. */
    toMoon(hours) {
        return this.toSun(dayHours(hours) - dayHours(this.moonLagHours));
    }
    /**
     * The hour between noon and midnight at which the sun stands `elevation` radians above (or,
     * negative, below) the horizon; clamped to noon and midnight.
     */
    afternoonHour(elevation) {
        const s = Math.min(Math.max(Math.sin(elevation) / Math.sin(this.noonElevation), -1), 1);
        return 6 + (12 * (Math.PI - Math.asin(s))) / Math.PI;
    }
}
const TONEMAPPING = { acesFitted: 0, tonyMcMapface: 1, agx: 2 };
// Negates clip-space y: the main pass renders upside down (Lighting.render).
const FLIP_Y = new Matrix4().makeScale(1, -1, 1);
// The camera Lighting.prepare compiles fullscreen passes with: three's programs do not depend on
// the camera.
const FULLSCREEN_CAMERA = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
/** Draws a FullScreenQuad into the bound target, or with `compile` compiles its mesh. */
function fullscreen(renderer, quad, compile) {
    if (compile)
        compile(quad._mesh, FULLSCREEN_CAMERA);
    else
        quad.render(renderer);
}
/**
 * Waits until every program of `renderer` has linked, polling `KHR_parallel_shader_compile`
 * without blocking (without it, three counts a program ready at once), then gives each of
 * `programs` its first use (its link status and uniform and attribute lists), so a frame that
 * draws with them waits on nothing.
 */
async function linkPrograms(renderer, programs, groups, prepared) {
    const parallel = renderer.extensions.has('KHR_parallel_shader_compile');
    while (!allLinked(renderer)) {
        await new Promise((resolve) => setTimeout(resolve, 10));
    }
    for (const program of programs) {
        // Without the extension each first use waits on its link: yield between them.
        if (!parallel)
            await new Promise((resolve) => setTimeout(resolve, 0));
        if (prepared.has(program))
            continue;
        firstUse(renderer, program, groups);
        prepared.add(program);
    }
}
/**
 * Whether every live program of `renderer` has linked, polled without blocking where the browser
 * has `KHR_parallel_shader_compile` (without it, three counts a program ready at once). A query
 * that waits for a link waits for everything issued before it, so first uses wait for all.
 */
function allLinked(renderer) {
    // `info.programs` holds the live programs: one released meanwhile (its material disposed) leaves it.
    return !renderer.info.programs.some((p) => !p.isReady());
}
/**
 * Gives `program` its first use (its link status and uniform and attribute lists, and its frame
 * uniform blocks' bindings), so a frame that draws with it waits on nothing. A program released
 * meanwhile (its material disposed) is skipped.
 */
function firstUse(renderer, program, groups) {
    if (!renderer.info.programs.includes(program))
        return;
    const gl = renderer.getContext();
    const state = renderer.state;
    program.getUniforms();
    program.getAttributes();
    // The first draw would look its uniform blocks up (`getUniformBlockIndex`, a query that waits
    // for the GPU process): three keeps what it finds, so look them up here (#564).
    const glProgram = program.program;
    for (const group of groups) {
        if (gl.getUniformBlockIndex(glProgram, group.name) !== gl.INVALID_INDEX)
            state.updateUBOMapping(group, glProgram);
    }
}
/** The names of `geometry`'s attributes and morph attributes, and a vertex colour's width. */
function geometryKey(geometry) {
    if (!geometry)
        return '';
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
function programKey(o) {
    const materials = (Array.isArray(o.material) ? o.material : [o.material]).map((m) => (m ? `${m.uuid}.${m.version}` : '')).join('|');
    const kind = o;
    const shadows = o.userData.shadowGeometry;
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
function materialTextures(material, out) {
    for (const value of Object.values(material))
        if (value?.isTexture)
            out.add(value);
    const uniforms = material.uniforms;
    if (!uniforms)
        return;
    for (const { value } of Object.values(uniforms)) {
        if (value?.isTexture)
            out.add(value);
        else if (Array.isArray(value))
            for (const v of value)
                if (v?.isTexture)
                    out.add(v);
    }
}
/** `PrepareSteps.step`'s default budget: about a quarter of the 100 ms that makes a long task janky. */
export const PREPARE_STEP_BUDGET_MS = 25;
let zstd;
async function decoder() {
    zstd ??= (async () => {
        const d = new ZSTDDecoder();
        await d.init();
        return d;
    })();
    return zstd;
}
async function fetchBytes(url) {
    const response = await fetch(url);
    if (!response.ok)
        throw new Error(`${url}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
}
const VK_FORMAT_R16G16B16A16_SFLOAT = 97;
const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 = 123;
/**
 * Decodes an uncompressed KTX2 file (zstd or no supercompression) into per-level, per-face
 * texel arrays: `E5B9G9R9_UFLOAT_PACK32` (Uint32Array) or `R16G16B16A16_SFLOAT` (Uint16Array).
 */
export async function decodeKtx2(bytes) {
    const container = readKtx2(bytes);
    const { vkFormat, pixelWidth, pixelHeight, pixelDepth, faceCount } = container;
    const texel = { [VK_FORMAT_E5B9G9R9_UFLOAT_PACK32]: 4, [VK_FORMAT_R16G16B16A16_SFLOAT]: 8 }[vkFormat];
    if (!texel)
        throw new Error(`unsupported KTX2 vkFormat ${vkFormat}`);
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
function formatOf(vkFormat) {
    return vkFormat === VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
        ? { format: RGBFormat, type: UnsignedInt5999Type }
        : { format: RGBAFormat, type: HalfFloatType };
}
/** A 3D tone-mapping LUT (Bevy's own KTX2 files), trilinear and clamped like Bevy's sampler. */
export async function loadLut(url) {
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
export async function loadCubemap(url) {
    const image = await decodeKtx2(await fetchBytes(url));
    if (image.faceCount !== 6)
        throw new Error(`${url} is not a cube map`);
    return cubemapFromImage(image);
}
/**
 * A prefiltered cube map from decoded levels (`decodeKtx2`'s shape: `vkFormat` 123 for
 * `E5B9G9R9_UFLOAT_PACK32`, else `R16G16B16A16_SFLOAT`; six faces a level), as `loadCubemap`
 * builds it: a mirrored world's scene environment (render-engine#551) crosses this way.
 */
export function cubemapFromImage({ vkFormat, levels }) {
    const { format, type } = formatOf(vkFormat);
    const level = (l) => Array.from({ length: 6 }, (_, face) => new DataTexture(l.faces[face], l.width, l.height, format, type));
    const cube = new CubeTexture(level(levels[0]));
    // three.js reads an uncompressed cube's mips (base level excluded) as `mipmaps[j].image[face]`.
    cube.mipmaps = levels.slice(1).map((l) => ({ image: level(l) }));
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
export async function loadToneMappingLuts({ tonyMcMapface = new URL('../../../src/luts/tony_mc_mapface.ktx2', import.meta.url).href, agx = new URL('../../../src/luts/AgX-default_contrast.ktx2', import.meta.url).href, } = {}) {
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
function frameUniforms() {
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
        ...Object.fromEntries(['pointShadowMap', 'pointShadowDepth', 'spotShadowMap', 'spotShadowDepth'].flatMap((name) => Array.from({ length: 4 }, (_, i) => [`${name}${i}`, { value: null }]))),
    };
}
/** Bevy's `PointLight` shadow defaults. */
export const POINT_LIGHT_SHADOWS = Object.freeze({ depthBias: 0.08, normalBias: 0.6, nearZ: 0.1, soft: false });
/** Bevy's `SpotLight` shadow defaults. */
export const SPOT_LIGHT_SHADOWS = Object.freeze({ depthBias: 0.02, normalBias: 1.8, nearZ: 0.1, soft: false });
/** Bevy's point-light cube faces (`CUBE_MAP_FACES`): look direction and up per cube face. */
const CUBE_FACES = [
    [[1, 0, 0], [0, 1, 0]],
    [[-1, 0, 0], [0, 1, 0]],
    [[0, 1, 0], [0, 0, 1]],
    [[0, -1, 0], [0, 0, -1]],
    [[0, 0, -1], [0, 1, 0]],
    [[0, 0, 1], [0, 1, 0]],
];
/** Bevy's right-handed infinite reverse-Z perspective projection (column-major). */
function perspectiveInfiniteReverse(fovY, aspect, near) {
    const f = 1 / Math.tan(fovY / 2);
    return new Matrix4().set(f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, 0, near, 0, 0, -1, 0);
}
/** Bevy `maths::orthonormalize`: a right-handed basis whose z axis is `z`. */
function orthonormalize(z) {
    // `1.copysign(z.z)`: −0 counts as negative.
    const sign = z.z > 0 || Object.is(z.z, 0) ? 1 : -1;
    const a = -1 / (sign + z.z);
    const b = z.x * z.y * a;
    return [new Vector3(1 + sign * z.x * z.x * a, sign * b, -sign * z.x), new Vector3(b, sign + z.y * z.y * a, -z.y), z];
}
/** The rotation of Bevy `Transform::looking_to(direction, up)` as [right, up, back]. */
function lookingTo(direction, up) {
    const back = new Vector3(...direction).normalize().negate();
    const right = new Vector3(...up).cross(back).normalize();
    return [right, back.clone().cross(right), back];
}
/** World-from-view for a light at `position` with basis columns `[x, y, z]`. */
function worldFromView(position, [x, y, z]) {
    return new Matrix4().makeBasis(x, y, z).setPosition(...position);
}
/**
 * Bevy's `extract_lights` and `prepare_lights` for point and spot lights (render-engine
 * `LocalLights`): the packed uniform data, point lights then spot lights with the shadow casters
 * first, and one shadow view per spot map and point-light cube face.
 */
function packLocalLights(pointLights, spotLights, directionalSize, pointSize, pointCapacity, spotCapacity, maxBlockBytes) {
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
    const data = [];
    const pointViews = [];
    const spotViews = [];
    const softShadows = [...pointLights, ...spotLights].some((l) => l.shadows?.soft);
    const base = (l) => {
        const k = l.intensity / (4 * Math.PI);
        return [
            new Vector4(),
            new Vector4(l.color[0] * k, l.color[1] * k, l.color[2] * k, 1 / (l.range * l.range)),
            new Vector4(...l.position, l.radius ?? 0),
            new Vector4(),
            new Vector4(),
        ];
    };
    const shadowed = (light, s, texelSize, radius, index) => {
        // √2 for the worst-case diagonal texel offset, as in Bevy.
        light[3].set(s.depthBias, s.normalBias * texelSize * Math.SQRT2, s.nearZ, s.soft ? radius : 0);
        light[4].y = index;
        light[4].z = 1;
    };
    const casterFirst = (lights) => [...lights.filter((l) => l.shadows), ...lights.filter((l) => !l.shadows)];
    for (const l of casterFirst(pointLights)) {
        const light = base(l);
        const nearZ = l.shadows?.nearZ ?? POINT_LIGHT_SHADOWS.nearZ;
        const projection = perspectiveInfiniteReverse(Math.PI / 2, 1, nearZ);
        const p = projection.elements;
        light[0].set(p[10], p[11], p[14], p[15]);
        if (l.shadows) {
            const cube = pointViews.length / 6;
            if (cube >= MAX_POINT_SHADOWS)
                throw new Error(`at most ${MAX_POINT_SHADOWS} shadowed point lights`);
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
            if (k >= MAX_SPOT_SHADOWS)
                throw new Error(`at most ${MAX_SPOT_SHADOWS} shadowed spot lights`);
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
const WRAP = { repeat: RepeatWrapping, clampToEdge: ClampToEdgeWrapping, mirrorRepeat: MirroredRepeatWrapping };
/** three's minification filter for render-engine's `min_filter` and `mipmap_filter`. */
function minFilterOf(min, mipmap, mipmapped) {
    if (!mipmapped)
        return min === 'nearest' ? NearestFilter : LinearFilter;
    if (min === 'nearest')
        return mipmap === 'nearest' ? NearestMipmapNearestFilter : NearestMipmapLinearFilter;
    return mipmap === 'nearest' ? LinearMipmapNearestFilter : LinearMipmapLinearFilter;
}
/** glTF's default sampler (render-engine `Sampler::default`): repeat, trilinear. */
export const DEFAULT_SAMPLER = Object.freeze({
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
export function samplerAnisotropy(sampler, level = 1) {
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
export function textureFromData({ width, height, srgb, levels, sampler = DEFAULT_SAMPLER, anisotropy = 1 }) {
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
export function applySampler(texture, { srgb, sampler = DEFAULT_SAMPLER, mipmapped, anisotropy = 1 }) {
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
export const SPECULAR_AA_DEFAULTS = Object.freeze({ variance: 0.03, threshold: 0.05 });
/** Baked occlusion's defaults (render-engine `BakedOcclusion::default`, #373): both terms. */
export const BAKED_OCCLUSION_DEFAULTS = Object.freeze({ microShadowing: true, specularOcclusion: true });
/**
 * The share of a direct light that reaches a fragment whose occlusion map reads `occlusion`, lit
 * at `nDotL` (render-engine `BakedOcclusion::micro_shadowing`, #373): 1 where the map reads 1
 * or the light falls along the normal, `nDotL²` in a fully occluded cavity.
 */
export function microShadowing(nDotL, occlusion) {
    if (!(occlusion < 1))
        return 1;
    const m = Math.min(Math.max(nDotL / Math.sqrt(1 - Math.max(occlusion, 0)), 0), 1);
    return m * m;
}
/**
 * The share of the environment's specular light that reaches a fragment with ambient `visibility`,
 * viewed at `nDotV`, at GGX `roughness` (render-engine `BakedOcclusion::specular_occlusion`,
 * #373; Lagarde and de Rousiers 2014): in [0, 1], 1 where `visibility` is 1.
 */
export function bakedSpecularOcclusion(nDotV, visibility, roughness) {
    return Math.min(Math.max((nDotV + visibility) ** 2 ** (-16 * roughness - 1) - 1 + visibility, 0), 1);
}
/** LitMaterial translucency's defaults (render-engine `Translucency::default`, #274). */
export const TRANSLUCENCY_DEFAULTS = Object.freeze({ diffuseTransmission: 0.4, thickness: 0.005, forwardScatter: 0, forwardScatterExponent: 8 });
/** Foliage under a low sun (render-engine `Translucency::FOLIAGE`). */
export const FOLIAGE_TRANSLUCENCY = Object.freeze({ ...TRANSLUCENCY_DEFAULTS, forwardScatter: 2 });
/** Leaf cards' edge-on fade (render-engine `CardFade::FOLIAGE`, #299): whole down to about 70°, gone at about 84°. */
export const FOLIAGE_CARD_FADE = Object.freeze({ start: 0.35, end: 0.1 });
/** A card fade's numbers as the shaders take them: `start` in [0, 1], `end` in [0, start]. */
function clampCardFade({ start, end }) {
    const s = Math.min(Math.max(start, 0), 1);
    return { start: s, end: Math.min(Math.max(end, 0), s) };
}
/**
 * The coverage an edge-on card fade keeps at `facing`, the |cos| of the angle between the card's
 * face and the view (render-engine `card_fade`, WGSL's smoothstep): 1 above `start`, 0 below
 * `end`, smooth between.
 */
export function cardFadeCoverage(facing, fade = FOLIAGE_CARD_FADE) {
    const { start, end } = clampCardFade(fade);
    if (!(start > end))
        return facing < end ? 0 : 1;
    const t = Math.min(Math.max((facing - end) / (start - end), 0), 1);
    return t * t * (3 - 2 * t);
}
/**
 * The perceptual roughness a LitMaterial with `specularAntiAliasing` shades with, from its own and
 * the summed squared lengths of the shading normal's screen derivatives (render-engine
 * `SpecularAntiAliasing::roughness`): never lower, and unchanged where the normal does not vary.
 */
export function specularAntiAliasingRoughness(perceptualRoughness, normalChange, { variance, threshold } = SPECULAR_AA_DEFAULTS) {
    const kernel = Math.min(2 * Math.max(0, variance) * normalChange, Math.max(0, threshold));
    if (!(kernel > 0))
        return perceptualRoughness;
    const alpha = perceptualRoughness * perceptualRoughness;
    return Math.max(Math.sqrt(Math.sqrt(Math.min(alpha * alpha + kernel, 1))), perceptualRoughness);
}
/** Bevy `AlphaMode`: 'opaque', 'mask' (with `alphaCutoff`) or 'blend'. */
const ALPHA_MODES = ['opaque', 'mask', 'blend', 'alphaToCoverage'];
const BACK_FACE_NORMALS = ['flip', 'keep', 'mirror'];
const NORMAL_MAP_SPACES = ['tangent', 'object'];
// The UV set a texture reads (render-engine `UvChannel`, #337): TEXCOORD_0 (three's `uv`) or
// TEXCOORD_1 (`uv1`).
const UV_CHANNELS = ['uv0', 'uv1'];
// Below any UV: a geometry without `uv1` reads this, and the shader falls back to `uv`.
const UV1_ABSENT = -1e30;
const TEXTURE_UV1_DEFINES = {
    baseColorTexture: 'LIT_BASE_COLOR_UV1',
    emissiveTexture: 'LIT_EMISSIVE_UV1',
    metallicRoughnessTexture: 'LIT_METALLIC_ROUGHNESS_UV1',
    occlusionTexture: 'LIT_OCCLUSION_UV1',
    normalMapTexture: 'LIT_NORMAL_MAP_UV1',
};
const TEXTURE_DEFINES = {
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
    constructor({ baseColor = [1, 1, 1], alpha = 1, metallic = 0, perceptualRoughness = 0.5, reflectance = 0.5, emissive = [0, 0, 0], baseColorTexture = null, baseColorChannel = 'uv0', emissiveTexture = null, emissiveChannel = 'uv0', metallicRoughnessTexture = null, metallicRoughnessChannel = 'uv0', normalMapTexture = null, normalMapSpace = 'tangent', normalMapChannel = 'uv0', occlusionTexture = null, occlusionChannel = 'uv0', depthMap = null, depthMapChannel = 'uv0', parallaxDepthScale = 0.1, parallaxMappingMethod = 'occlusion', maxReliefMappingSearchSteps = 5, maxParallaxLayerCount = 16, parallaxFade = null, parallaxDepthOffset = false, alphaMode = 'opaque', alphaCutoff = 0.5, blendShadowAlphaCutoff = 0.05, depthBias = null, doubleSided = false, backFaceNormals = 'flip', unlit = false, wear = null, sampling = null, specularAntiAliasing = null, bakedOcclusion = null, instanceFade = false, wind = null, translucency = null, cardFade = null, detailNormal = null, moss = null, wetness = null, surfaceMaskTexture = null, surfaceMaskChannel = 'uv0', foliageVolume = null, impostor = null, layered = null, } = {}) {
        // An impostor always cuts out (#388).
        if (impostor && (alphaMode === 'opaque' || alphaMode === 'blend')) {
            alphaMode = 'mask';
            alphaCutoff = 0.5;
        }
        // Its normal map is in the mesh's frame.
        if (impostor)
            normalMapSpace = 'object';
        if (!ALPHA_MODES.includes(alphaMode))
            throw new Error(`unknown alphaMode ${alphaMode}`);
        if (!BACK_FACE_NORMALS.includes(backFaceNormals))
            throw new Error(`unknown backFaceNormals ${backFaceNormals}`);
        if (!NORMAL_MAP_SPACES.includes(normalMapSpace))
            throw new Error(`unknown normalMapSpace ${normalMapSpace}`);
        const { constant, slopeScale } = depthBias ?? { constant: 0, slopeScale: 0 };
        if (!Number.isInteger(constant) || !Number.isFinite(slopeScale))
            throw new Error(`depthBias needs an integer constant and a finite slopeScale, not ${constant} and ${slopeScale}`);
        const channels = {
            baseColorTexture: baseColorChannel,
            emissiveTexture: emissiveChannel,
            metallicRoughnessTexture: metallicRoughnessChannel,
            occlusionTexture: occlusionChannel,
            normalMapTexture: normalMapChannel,
            surfaceMaskTexture: surfaceMaskChannel,
            depthMap: depthMapChannel,
        };
        for (const [name, channel] of Object.entries(channels)) {
            if (!UV_CHANNELS.includes(channel))
                throw new Error(`unknown ${name.replace('Texture', 'Channel')} ${channel}`);
        }
        const plant = resolveWind(wind);
        // How its features compose (#399, render-engine `StandardMaterial::features`): resolved once
        // here; what falls back is dropped before anything below reads it.
        const sampledRequest = resolveSampling(sampling);
        const asked = [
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
        if (!on.has('normalMap') && !on.has('objectNormalMap'))
            normalMapTexture = null;
        if (!on.has('occlusionMap'))
            occlusionTexture = null;
        if (!on.has('layered'))
            layered = null;
        if (!on.has('detailNormal'))
            detailNormal = null;
        if (!on.has('moss'))
            moss = null;
        if (!on.has('wetness'))
            wetness = null;
        if (!on.has('wear'))
            wear = null;
        if (!on.has('parallax'))
            depthMap = null;
        if (!on.has('cardFade'))
            cardFade = null;
        if (!on.has('bakedOcclusion'))
            bakedOcclusion = null;
        if (!on.has('foliageVolume'))
            foliageVolume = null;
        // A layered surface (#393) reads its layers in place of the material's own maps, on an
        // object-space normal map's normal (#609, the only normal map left active under it).
        const textures = layered ? { normalMapTexture } : { baseColorTexture, emissiveTexture, metallicRoughnessTexture, normalMapTexture, occlusionTexture };
        const defines = { ...NO_LOCAL_LIGHTS };
        for (const [name, define] of Object.entries(TEXTURE_DEFINES)) {
            if (textures[name])
                defines[define] = '';
        }
        // Textures on TEXCOORD_1 (#337).
        for (const [name, define] of Object.entries(TEXTURE_UV1_DEFINES)) {
            if (textures[name] && channels[name] === 'uv1')
                defines[define] = '';
        }
        if (alphaMode === 'mask')
            defines.LIT_ALPHA_MASK = '';
        if (alphaMode === 'alphaToCoverage')
            defines.LIT_ALPHA_TO_COVERAGE = '';
        if (alphaMode === 'blend')
            defines.LIT_ALPHA_BLEND = '';
        if (doubleSided)
            defines.LIT_DOUBLE_SIDED = '';
        // Kept or mirrored back faces (#278); flipped ones need no define.
        if (doubleSided && backFaceNormals === 'keep')
            defines.LIT_BACK_FACE_KEEP = '';
        if (doubleSided && backFaceNormals === 'mirror')
            defines.LIT_BACK_FACE_MIRROR = '';
        // Object-space normal maps (render-engine `NormalMapSpace::Object`, #329).
        if (textures.normalMapTexture && normalMapSpace === 'object')
            defines.LIT_OBJECT_NORMAL_MAP = '';
        if (unlit)
            defines.LIT_UNLIT = '';
        // Foliage wind (#273): the vertices move in Lighting.wind.
        if (plant)
            defines.LIT_WIND = '';
        if (plant?.weights === 'vertexColor')
            defines.LIT_WIND_VERTEX_COLOR = '';
        // From the geometry's `_wind` attribute (#312): the colour keeps tinting.
        if (plant?.weights === 'attribute')
            defines.LIT_WIND_ATTRIBUTE = '';
        if (wear) {
            if (!(wear.kind in WEAR_KINDS))
                throw new Error(`unknown wear kind ${wear.kind}`);
            if (!wear.mask)
                throw new Error('wear needs its mask');
            defines.LIT_WEAR = '';
            defines.LIT_WEAR_KIND = WEAR_KINDS[wear.kind];
        }
        // Geometric specular anti-aliasing (#264): `true` for the defaults, or { variance, threshold }.
        const specularAa = specularAntiAliasing ? { ...SPECULAR_AA_DEFAULTS, ...(specularAntiAliasing === true ? {} : specularAntiAliasing) } : null;
        if (specularAa)
            defines.LIT_SPECULAR_AA = '';
        // Baked occlusion (#373): `true` for both terms, or { microShadowing, specularOcclusion };
        // lit materials with an occlusion map only.
        const baked = bakedOcclusion ? Object.freeze({ ...BAKED_OCCLUSION_DEFAULTS, ...(bakedOcclusion === true ? {} : bakedOcclusion) }) : null;
        if (baked?.microShadowing)
            defines.LIT_MICRO_SHADOWING = '';
        if (baked?.specularOcclusion)
            defines.LIT_BAKED_SPECULAR_OCCLUSION = '';
        // Per-instance dither fade (#277): the geometry's `instanceFade` attribute.
        if (instanceFade)
            defines.LIT_INSTANCE_FADE = '';
        // Foliage translucency (#274): `true` for the defaults, or { diffuseTransmission, thickness,
        // forwardScatter, forwardScatterExponent }; none at zero transmission.
        const translucentParams = translucency ? { ...TRANSLUCENCY_DEFAULTS, ...(translucency === true ? {} : translucency) } : null;
        const translucent = translucentParams && translucentParams.diffuseTransmission > 0 ? Object.freeze(translucentParams) : null;
        if (translucent)
            defines.LIT_TRANSLUCENCY = '';
        // Edge-on card fade (#299): `true` for FOLIAGE_CARD_FADE, or { start, end }; cut-out cards
        // only (not impostors, #399), the camera's pass only (shadows keep the whole card).
        const cardFaded = cardFade ? Object.freeze(clampCardFade({ ...FOLIAGE_CARD_FADE, ...(cardFade === true ? {} : cardFade) })) : null;
        if (cardFaded)
            defines.LIT_CARD_FADE = '';
        // Detail normals, moss and wetness (#314); lit materials only.
        const surface = resolveSurfaceDetail(unlit ? {} : { detailNormal, moss, wetness, surfaceMaskTexture });
        Object.assign(defines, surface.defines);
        // A layered surface (#393), its layers and masks.
        const layers = layered ? resolveLayered(layered, surfaceMaskTexture) : null;
        if (layers)
            Object.assign(defines, layers.defines);
        const maskTexture = surface.defines.LIT_SURFACE_MASK !== undefined || layers?.defines.LIT_LAYERED_MASK_TEXTURE !== undefined || layers?.defines.LIT_LAYERED_SECOND_MASK_TEXTURE !== undefined;
        if (maskTexture && surfaceMaskChannel === 'uv1')
            defines.LIT_SURFACE_MASK_UV1 = '';
        // Parallax mapping (#362), unlit materials too (Bevy parallaxes before it reads any texture).
        // Its pixel depth offset (#382) where the material writes depth.
        const depthOffset = parallaxDepthOffset && alphaMode !== 'blend';
        const parallax = resolveParallax({ depthMap, parallaxDepthScale, parallaxMappingMethod, maxReliefMappingSearchSteps, maxParallaxLayerCount, parallaxFade, parallaxDepthOffset: depthOffset });
        Object.assign(defines, parallax.defines);
        if (parallax.parallax && depthMapChannel === 'uv1')
            defines.LIT_DEPTH_MAP_UV1 = '';
        if (Object.keys(defines).some((d) => d.endsWith('_UV1')))
            defines.LIT_UV1 = '';
        // The crown's volume (#342): { centre, radii } in the object's frame and any of CROWN_DEFAULTS'.
        const crown = resolveFoliageVolume(foliageVolume, unlit);
        Object.assign(defines, crown.defines);
        // An octahedral impostor (#388): its card faces the camera and samples the atlas.
        const impostorAtlas = resolveImpostor(impostor, Boolean(normalMapTexture));
        Object.assign(defines, impostorAtlas.defines);
        const sampled = on.has('sampling') ? sampledRequest : null;
        if (sampled)
            Object.assign(defines, samplingDefines(sampled));
        const samplingUniforms = sampled
            ? (({ params, seed }) => ({
                samplingParams: { value: params.map((p) => new Vector4(...p)) },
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
                            value: new Vector4(Math.min(translucent.diffuseTransmission, 1), Math.max(translucent.thickness, 0), Math.max(translucent.forwardScatter, 0), Math.max(translucent.forwardScatterExponent, 1)),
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
        };
        this.isLitMaterial = true;
        this.toneMapped = false;
        this.instanceFade = Boolean(instanceFade);
        this.alphaMode = alphaMode;
        this.doubleSided = doubleSided;
        this.backFaceNormals = backFaceNormals;
        this.normalMapSpace = normalMapSpace;
        // Each bound texture's UV set (#337).
        this.uvChannels = Object.freeze(Object.fromEntries(Object.entries(channels).filter(([name]) => (name === 'surfaceMaskTexture' ? maskTexture : name === 'depthMap' ? parallax.parallax : textures[name]))));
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
    static fromGltf(material) {
        const channel = (texture) => (texture?.channel === 1 ? 'uv1' : 'uv0');
        const color = material.color ? [material.color.r, material.color.g, material.color.b] : [1, 1, 1];
        const alphaMode = material.transparent ? 'blend' : material.alphaTest > 0 ? 'mask' : 'opaque';
        const common = {
            baseColor: color,
            alpha: material.opacity ?? 1,
            baseColorTexture: material.map ?? null,
            baseColorChannel: channel(material.map),
            alphaMode,
            alphaCutoff: alphaMode === 'mask' ? material.alphaTest : 0.5,
            doubleSided: material.side === DoubleSide,
        };
        if (material.isMeshBasicMaterial)
            return new LitMaterial({ ...common, unlit: true });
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
export function fadeKeeps(fade, noise) {
    const v = Number.isNaN(fade) ? 32767 : Math.floor(Math.fround(Math.min(Math.max(fade, -1), 1) * 32767));
    const n = Math.trunc(Math.fround(noise * 32767));
    return v >= 0 ? n < v : n >= 32767 + v;
}
/** WaterMaterial's defaults: clear, calm fresh water (render-engine `WaterMaterial::default`). */
export const DEFAULT_WATER = Object.freeze({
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
const FLOW_SPACES = ['world', 'uv'];
/** The water effects (render-engine#229, `WaterEffects`) in the shader's bit order. */
export const WATER_EFFECTS = Object.freeze(['localFlow', 'waves', 'foam', 'caustics']);
/** The shader's bits for a list of water effect names (an unknown name is an error). */
export function waterEffectBits(effects) {
    let bits = 0;
    for (const name of effects) {
        const i = WATER_EFFECTS.indexOf(name);
        if (i < 0)
            throw new Error(`unknown water effect ${name}`);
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
    constructor(params = {}) {
        const p = { ...DEFAULT_WATER, ...params };
        if (!FLOW_SPACES.includes(p.flowSpace))
            throw new Error(`unknown flowSpace ${p.flowSpace}`);
        const defines = { ...NO_LOCAL_LIGHTS };
        if (p.doubleSided)
            defines.LIT_DOUBLE_SIDED = '';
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
        this.defaultAttributeValues = { ...this.defaultAttributeValues, tangent: [0, 0, 0, 0], color: [1, 1, 1, 1] };
        this.isWaterMaterial = true;
        // Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial.
        this.usesLighting = true;
        this.toneMapped = false;
        this.doubleSided = p.doubleSided;
        this.setWater(p);
    }
    /** Changes the water's parameters (all but `doubleSided`) without a new program. */
    setWater(params) {
        const p = { ...DEFAULT_WATER, ...params };
        if (!FLOW_SPACES.includes(p.flowSpace))
            throw new Error(`unknown flowSpace ${p.flowSpace}`);
        const u = this.uniforms;
        const nonNegative = (v) => Math.max(0, v);
        u.perceptualRoughness.value = p.perceptualRoughness;
        u.waterAbsorption.value.set(...p.absorption.map(nonNegative), p.rippleStrength);
        u.waterScattering.value.set(...p.scattering.map(nonNegative), p.rippleDrift);
        u.waterFlow.value.set(p.flow[0], p.flow[1], Math.max(p.rippleScale, 1e-3), p.flowSpace === 'uv' ? 1 : 0);
        const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
        u.waterParams.value.set(nonNegative(p.fallbackDepth), nonNegative(p.refraction), (p.vertexInputs ? 1 : 0) + (p.vertexThickness ? 2 : 0), clamp(p.foamWidth, 0.02, 4));
        const [dx, dz] = p.waveDirection;
        const dl = Math.hypot(dx, dz);
        u.waterWaves.value.set(nonNegative(p.waves), clamp(p.waveLength, 0.02, 8), dl > 0 ? dx / dl : 0, dl > 0 ? dz / dl : 0);
        u.waterEffects.value.set(clamp(p.foam, 0, 1), clamp(p.foamDepth, 0.01, 1), clamp(p.caustics, 0, 1), clamp(p.causticScale, 0.05, 4));
        u.waterGlow.value.set(...p.glow.map(nonNegative));
        const film = p.vertexThickness ? 1 : 0;
        u.waterLiquid.value.set(film * clamp(p.bubbles, 0, 1), clamp(p.bubbleSize, 0.005, 1), film * clamp(p.marbling, 0, 1), film * clamp(p.sheen, 0, 1));
        this.water = Object.freeze({ ...p, doubleSided: this.doubleSided });
    }
}
/**
 * Whether `object` opts out of every shadow view, like Bevy's `NotShadowCaster` component: its own
 * `userData.notShadowCaster`, not inherited by its children. three's `castShadow` defaults to
 * false, so it cannot be the opt-out without turning every unmarked mesh off.
 */
export function notShadowCaster(object) {
    return object.userData.notShadowCaster === true;
}
/**
 * How many sun cascades, nearest first, `object` casts into: its own `userData.shadowCascades`
 * (a whole number from 0), not inherited by its children, or all of them. Small detail can stay
 * out of the far cascades, where it covers less than a texel. Spot and point views ignore it.
 */
export function shadowCascades(object) {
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
export function shadowGeometry(object, cascade = 0) {
    const proxy = object.userData.shadowGeometry;
    const g = Array.isArray(proxy) ? proxy[Math.min(cascade, proxy.length - 1)] : proxy;
    return g?.isBufferGeometry ? g : object.geometry;
}
export function casterRadius(object) {
    const geometry = object.geometry;
    if (!object.isMesh || object.isBatchedMesh || object.isInstancedMesh || !geometry?.isBufferGeometry)
        return Infinity;
    if (geometry.boundingSphere === null)
        geometry.computeBoundingSphere();
    const m = object.matrixWorld.elements;
    const scale = Math.sqrt(Math.max(m[0] * m[0] + m[1] * m[1] + m[2] * m[2], m[4] * m[4] + m[5] * m[5] + m[6] * m[6], m[8] * m[8] + m[9] * m[9] + m[10] * m[10]));
    return geometry.boundingSphere.radius * scale;
}
/** Opaque, then alpha-masked draws (Bevy's Opaque3d and AlphaMask3d), each three's way. */
function opaqueSort(a, b) {
    const phase = (item) => (item.material.alphaMode === 'mask' || item.material.alphaMode === 'alphaToCoverage' ? 1 : 0);
    return (phase(a) - phase(b) ||
        a.groupOrder - b.groupOrder ||
        a.renderOrder - b.renderOrder ||
        a.material.id - b.material.id ||
        (a.materialVariant ?? 0) - (b.materialVariant ?? 0) ||
        a.z - b.z ||
        a.id - b.id);
}
/** Blended draws from back to front by object origin in view space (Bevy's Transparent3d). */
function transparentSort(camera) {
    const v = camera.matrixWorldInverse.elements;
    const viewZ = (item) => {
        const m = item.object.matrixWorld.elements;
        return v[2] * m[12] + v[6] * m[13] + v[10] * m[14] + v[14];
    };
    return (a, b) => a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder || viewZ(a) - viewZ(b) || a.id - b.id;
}
/** Turns a define on or off, recompiling when it changes. */
function setDefine(material, name, on) {
    if (on === Object.hasOwn(material.defines, name))
        return;
    if (on)
        material.defines[name] = '';
    else
        delete material.defines[name];
    material.needsUpdate = true;
}
/** A reverse-Z comparison depth texture with Bevy's linear shadow sampler. */
function comparisonDepth(depthTexture) {
    depthTexture.compareFunction = GreaterEqualCompare;
    depthTexture.minFilter = LinearFilter;
    depthTexture.magFilter = LinearFilter;
    return depthTexture;
}
function shadowTarget(size) {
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
function spotShadowTarget(size) {
    const depthTexture = comparisonDepth(new DepthTexture(size, size, FloatType));
    return new WebGLRenderTarget(size, size, { ...LOCAL_COLOR, depthBuffer: true, depthTexture });
}
function pointShadowTarget(size) {
    const target = new WebGLCubeRenderTarget(size, { ...LOCAL_COLOR, depthBuffer: true });
    // three.js allocates cube depth as DEPTH_COMPONENT24 (Bevy: Depth32Float).
    target.depthTexture = comparisonDepth(new CubeDepthTexture(size, UnsignedIntType));
    return target;
}
/**
 * The frame's lights, sky colour, exposure and tone mapping, and the passes that render a scene
 * with them. Fields mirror render-engine's `Scene` and `Camera` (Bevy units).
 */
export class Lighting {
    /** Minimum point and spot light slots compiled into shaders. Zero keeps exact counts.
     * Extra lights still draw. Shadow counts and filtering still select their own programs. */
    pointLightCapacity = 0;
    spotLightCapacity = 0;
    #unusedSunMap = comparisonDepth(new DepthTexture(1, 1, FloatType));
    // A grade is mutable. Its white point alone determines the tone mapper's balance matrix.
    #balance = null;
    /**
     * `shadowMapSize`: texels per side of each sun cascade and spot map (Bevy
     * `DirectionalLightShadowMap`, default 2048); `pointShadowMapSize`: per point-light cube face
     * (Bevy `PointLightShadowMap`, default 1024).
     *
     * @param luts from loadToneMappingLuts()
     */
    constructor(luts, { shadowMapSize = 2048, pointShadowMapSize = 1024 } = {}) {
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
        this.tonemapQuad = new FullScreenQuad(new ShaderMaterial({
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
        }));
        this.outputQuad = new FullScreenQuad(new ShaderMaterial({
            glslVersion: GLSL3,
            vertexShader: fullscreenVertex,
            fragmentShader: outputFragment,
            uniforms: { postTexture: { value: null }, encodeSrgb: { value: 1 } },
            depthTest: false,
            depthWrite: false,
            blending: NoBlending,
        }));
        this.size = [0, 0];
    }
    /**
     * Starts temporal anti-aliasing's history over at the next frame: a camera cut (render-engine
     * `Viewport::reset_temporal_history`, Bevy's `TemporalAntiAliasing::reset`).
     */
    resetTemporalHistory() {
        this.#taa?.resetHistory();
    }
    /**
     * Under temporal anti-aliasing, the last frame's motion vectors (RG16F, in UV units: this
     * frame's position less the frame before's, Bevy's convention, rows top first like the main
     * pass's frame); null without it.
     */
    get motionVectors() {
        return this.#taa?.scene.textures[1] ?? null;
    }
    // Temporal anti-aliasing's targets and history while it is on (taa.js).
    #taa = null;
    /** The frame's temporal anti-aliasing at `width × height`, or null (its targets released). */
    #temporal(width, height) {
        const settings = resolveTemporalAntiAliasing(this.temporalAntiAliasing);
        if (!settings) {
            this.#taa?.dispose();
            this.#taa = null;
            return null;
        }
        if (this.#taa)
            this.#taa.settings = settings;
        else
            this.#taa = new TemporalPass(settings);
        this.#taa.resize(width, height);
        return this.#taa;
    }
    /**
     * The main pass's targets at `width × height`: the 4× MSAA HDR target (`multisampled`; under
     * temporal anti-aliasing `TemporalPass` has the main pass's, single-sampled) and tone mapping's.
     */
    #targets(width, height, multisampled) {
        if (!multisampled && this.hdrTarget) {
            this.hdrTarget.depthTexture?.dispose();
            this.hdrTarget.dispose();
            this.hdrTarget = undefined;
        }
        if (this.size[0] === width && this.size[1] === height && (Boolean(this.hdrTarget) || !multisampled))
            return;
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
    cascades(camera, aspect) {
        const shadows = this.sun?.shadows;
        if (!shadows)
            return [];
        const fovY = (camera.fov * Math.PI) / 180;
        return cascadeRanges(shadows).map(([near, far]) => ({
            far,
            ...fitCascade(near, far, this.shadowMapSize, this.sun.direction, fovY, aspect, camera.matrixWorld.elements),
        }));
    }
    #updateUniforms(camera, cascades, local) {
        // The frame's textures (plain uniforms) and values (the uniform block), by name.
        const u = { ...this.uniforms, ...this.#values };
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
            const s = sun.shadows;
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
        const env = this.environment ??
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
    #values;
    #block = new FrameBlock();
    #maxBlockBytes = null;
    /**
     * The sun's cascades, then the spot and point-light views. With `compile` (Lighting.prepare)
     * the casters take the same materials, and `compile(scene, camera)` takes the place of
     * clearing and drawing; all views of a kind draw the same programs (later cascades a subset of
     * the first's, but for shadow proxies), so it compiles one of each, and each cascade a proxy
     * first casts in. `instanced` holds the visible InstancedMeshes that cast (`PassLists`).
     */
    #renderShadows(renderer, scene, casters, instanced, cascades, local, compile, warmTarget) {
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
        if (clipControl)
            clipControl.clipControlEXT(clipControl.LOWER_LEFT_EXT, clipControl.ZERO_TO_ONE_EXT);
        if (native)
            gl.enable(depthClamp.DEPTH_CLAMP_EXT);
        // Every caster draws with a shadow material: the shared one, or its LitMaterial's variant
        // when that cuts out by alpha or draws both faces. three culls a plain mesh per view by its
        // sphere; culling.js culls the instances of each visible InstancedMesh. An object marked
        // `userData.notShadowCaster` (Bevy's `NotShadowCaster`) draws with no material in these views.
        // `casters` holds every object with a material, and that material (#renderPasses).
        // A view then draws only what has a visible material there (#renderScene); compiling walks
        // the scene itself, so the stand-ins join it.
        const culling = this.shadowCulling;
        culling.begin(instanced, compile ? scene : null, this.#lists.batched, renderer);
        const assign = (local) => {
            const pick = (m) => this.#shadowMaterial(m, local, native, localNative);
            for (const [o, m] of casters) {
                if (notShadowCaster(o))
                    o.material = Array.isArray(m) ? m.map(() => this.noShadow) : this.noShadow;
                else
                    o.material = Array.isArray(m) ? m.map((x) => this.#kindMaterial(pick(x), o)) : this.#kindMaterial(pick(m), o);
            }
        };
        assign(false);
        // Casters kept out of some cascades, by `userData.shadowCascades` or by their size against
        // `minCasterTexels` (the radius they need there): [object, its shadow material, radius].
        const minTexels = compile ? 0 : this.minCasterTexels;
        const limited = [];
        // The radius under which a caster is left out of some cascade this frame draws.
        const largest = minTexels * cascades.reduce((m, c) => (c.redraw ? Math.max(m, c.texelSize) : m), 0);
        // Casters with a shadow proxy (`userData.shadowGeometry`): [object, its own geometry].
        const proxied = [];
        for (const [o] of casters) {
            if (notShadowCaster(o))
                continue;
            const radius = minTexels > 0 ? casterRadius(o) : Infinity;
            if (shadowCascades(o) < cascades.length || radius < largest)
                limited.push([o, o.material, radius]);
            if (o.userData.shadowGeometry && o.geometry)
                proxied.push([o, o.geometry]);
        }
        // Compiling, a later cascade draws the programs of the ones before unless a caster casts a
        // proxy there that it cast in none of them: other attributes (a shell without normals) are
        // other programs (#564). Each cascade that has one compiles again.
        const compiledGeometries = compile ? new Map() : null;
        const drawCascade = (c, i) => {
            if (compiledGeometries) {
                let fresh = i === 0;
                for (const [o] of proxied) {
                    if (shadowCascades(o) <= i)
                        continue;
                    const geometry = shadowGeometry(o, i);
                    let seen = compiledGeometries.get(o);
                    if (!seen)
                        compiledGeometries.set(o, (seen = new Set()));
                    if (!seen.has(geometry)) {
                        seen.add(geometry);
                        fresh = true;
                    }
                }
                if (!fresh)
                    return;
            }
            // A kept cascade (`cascadeUpdateIntervals`) still holds its map.
            if (!c.redraw)
                return;
            // Before culling, so a stand-in takes the material and geometry too.
            const minRadius = minTexels * c.texelSize;
            for (const [o, m, radius] of limited) {
                if (shadowCascades(o) <= i || radius < minRadius)
                    o.material = Array.isArray(m) ? m.map(() => this.noShadow) : this.noShadow;
            }
            for (const [o] of proxied)
                o.geometry = shadowGeometry(o, i);
            // Culling camera: the cascade's x/y extent, unbounded towards the sun (pancaked casters).
            const half = c.diameter / 2;
            cam.matrixWorldInverse.fromArray(c.cascadeFromWorld);
            cam.matrixWorld.copy(cam.matrixWorldInverse).invert();
            cam.projectionMatrix.makeOrthographic(-half, half, half, -half, -1e7, c.depthRange, cam.coordinateSystem, cam.reversedDepth);
            cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
            cam.matrixAutoUpdate = false;
            cam.matrixWorldAutoUpdate = false;
            if (compile)
                culling.standInVariants();
            else
                culling.view(i, cam, minRadius);
            this.shadowMaterial.uniforms.cascadeClip.value.fromArray(c.clipFromWorld);
            renderer.setRenderTarget(warmTarget ?? this.shadowTargets[i]);
            if (compile) {
                compileShadowView(compile, scene, cam);
            }
            else {
                state.buffers.depth.setClear(0);
                renderer.clear(false, true, false);
                this.#renderScene(renderer, scene, cam, `cascade ${i}`, true);
            }
            // Culling gives hidden meshes back the material they had before theirs is restored.
            culling.reset();
            for (const [o, m] of limited)
                o.material = m;
        };
        try {
            try {
                cascades.forEach(drawCascade);
            }
            finally {
                if (native)
                    gl.disable(depthClamp.DEPTH_CLAMP_EXT);
            }
            if (local && (local.spotViews.length || local.pointViews.length)) {
                for (const [o] of proxied)
                    o.geometry = shadowGeometry(o, 0);
                this.#renderLocalShadows(renderer, scene, local, () => assign(true), compile);
            }
        }
        finally {
            culling.end();
            for (const [o, g] of proxied)
                o.geometry = g;
            for (const [o, m] of casters)
                o.material = m;
            if (clipControl) {
                const reversed = state.buffers.depth.getReversed();
                clipControl.clipControlEXT(clipControl.LOWER_LEFT_EXT, reversed ? clipControl.ZERO_TO_ONE_EXT : clipControl.NEGATIVE_ONE_TO_ONE_EXT);
            }
            state.buffers.depth.setClear(1);
        }
    }
    /**
     * The shadow material `material`'s casters draw with: a LitMaterial's own variant when it is
     * masked, blended or double-sided (sharing its uniforms), otherwise the shared one.
     */
    #shadowMaterial(material, local, native, localNative) {
        // Objects drawn with any other material (sprites, overlays, a backdrop) cast no shadow.
        if (!material.isLitMaterial)
            return this.noShadow;
        const shared = local ? this.localShadowMaterial : this.shadowMaterial;
        if (material.alphaMode === 'opaque' && !material.doubleSided && !material.wind)
            return shared;
        let variants = this.shadowVariants.get(material);
        if (!variants) {
            const discard = material.alphaMode !== 'opaque';
            const variant = (base) => {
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
                if (discard)
                    m.defines.LIT_ALPHA_DISCARD = '';
                if (discard && material.uniforms.baseColorTexture.value)
                    m.defines.LIT_BASE_COLOR_TEXTURE = '';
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
                        m.defaultAttributeValues = { ...m.defaultAttributeValues, color: [1, 1, 1, 1] };
                    }
                    if (material.wind.weights === 'attribute') {
                        m.defines.LIT_WIND_ATTRIBUTE = '';
                        m.defaultAttributeValues = { ...m.defaultAttributeValues, _wind: [0, 0, 0, 0] };
                    }
                    m.uniforms.windMaterial = material.uniforms.windMaterial;
                    m.uniforms.windFrame = this.uniforms.windFrame;
                    m.uniforms.windGust = this.uniforms.windGust;
                }
                if (material.impostor) {
                    // An impostor's card faces the light and cuts out by the atlas's coverage (#388).
                    Object.assign(m.defines, { LIT_IMPOSTOR: '' }, material.defines.LIT_IMPOSTOR_OCTAHEDRAL === undefined ? {} : { LIT_IMPOSTOR_OCTAHEDRAL: '' });
                    if (material.uniforms.normalMapTexture?.value)
                        m.defines.LIT_NORMAL_MAP = '';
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
                variants.cascade.dispose();
                variants.local.dispose();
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
    #kindMaterial(material, object) {
        if (material === this.noShadow)
            return material;
        const kind = (object.isSkinnedMesh ? 1 : 0) |
            (object.isInstancedMesh ? 2 | (object.instanceColor ? 4 : 0) | (object.morphTexture ? 8 : 0) : 0) |
            (object.isBatchedMesh ? 16 | (object._colorsTexture ? 32 : 0) : 0);
        if (kind === 0)
            return material;
        let kinds = this.#kinds.get(material);
        if (!kinds) {
            kinds = [];
            this.#kinds.set(material, kinds);
            material.addEventListener('dispose', () => {
                for (const k of kinds)
                    k?.dispose();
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
    #kinds = new WeakMap();
    // The material each copy was made from.
    #kindBases = new WeakMap();
    /**
     * Spot maps, then point-light cube faces (render-engine's pass order). `assign` gives the
     * casters their local shadow materials, whose faces follow the shared material's side. With
     * `compile`, one spot view and one cube face (see #renderShadows).
     */
    #renderLocalShadows(renderer, scene, local, assign, compile) {
        const state = renderer.state;
        const material = this.localShadowMaterial;
        const cam = this.localShadowCamera;
        cam.matrixAutoUpdate = false;
        cam.matrixWorldAutoUpdate = false;
        renderer.setClearColor(new Color(0, 0, 0), 0);
        state.buffers.color.setMask(true);
        let index = MAX_CASCADES;
        const pass = (name, view, target, face) => {
            // Culling camera: the light's frustum out to its range (Bevy also culls casters beyond it).
            cam.fov = (view.fovY * 180) / Math.PI;
            cam.aspect = 1;
            cam.near = view.near;
            cam.far = view.range;
            cam.updateProjectionMatrix();
            cam.matrixWorld.copy(view.world);
            cam.matrixWorldInverse.copy(view.world).invert();
            if (compile)
                this.shadowCulling.standInVariants();
            else
                this.shadowCulling.view(index++, cam);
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
        const views = (all) => (compile ? all.slice(0, 1) : all);
        material.uniforms.flipY.value = 1;
        material.side = FrontSide;
        assign();
        views(local.spotViews).forEach((view, i) => pass(`spot ${i}`, view, this.spotShadowTargets[i]));
        // Cube faces render upside down (see localShadowVertex), which flips the winding.
        material.uniforms.flipY.value = -1;
        material.side = BackSide;
        assign();
        views(local.pointViews).forEach((view, i) => pass(`point ${Math.floor(i / 6)} face ${i % 6}`, view, this.pointShadowTargets[Math.floor(i / 6)], i % 6));
    }
    /** The sky's LUTs and environment cubes, created with the first sky. */
    get skyPasses() {
        this.#sky ??= new SkyPasses();
        return this.#sky;
    }
    #sky = null;
    #staggered;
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
    #renderScene(renderer, scene, camera, pass, shadow) {
        const culling = this.shadowCulling;
        scene.children = this.#lists.list(camera, shadow, shadow ? culling.standIns : null);
        this.frameWork.passes.push({ pass, objects: scene.children.length, instances: shadow ? culling.tests : 0 });
        // Nothing to draw: a shadow view's map is cleared already, and the blended half of the main
        // pass adds nothing to the opaque half's frame (a scene background is three's to draw).
        if (this.#lists.empty && (shadow || (pass === 'main blended' && !scene.background)))
            return;
        renderer.info.render.frame = this.#renderFrame;
        renderer.render(scene, camera);
    }
    /**
     * This frame's cascades (`StaggeredCascades`), each with `redraw`; with `compile`, fresh fits
     * that leave the kept cascades alone.
     */
    #frameCascades(camera, aspect, scene, compile) {
        const shadows = this.sun?.shadows;
        if (!shadows) {
            this.#staggered.reset();
            return [];
        }
        return this.#staggered.update({
            shadows,
            mapSize: this.shadowMapSize,
            sunDirection: this.sun.direction,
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
    #skyLights() {
        const light = (l, disk) => ({
            directionToLight: new Vector3(...l.direction).normalize().negate(),
            color: l.color.map((c) => c * l.illuminance),
            diskSize: disk.angularSize,
            diskIntensity: disk.intensity,
        });
        const sun = this.sun ? light(this.sun, this.sky.sunDisk) : null;
        const moon = this.moon ? light(this.moon, this.sky.moonDisk) : null;
        const ordered = this.sun?.shadows ? [moon, sun] : [sun, moon];
        return ordered.filter(Boolean);
    }
    #renderSky(renderer, camera, aspect, deadline) {
        return this.skyPasses.render(renderer, {
            groundAlbedo: this.sky.groundAlbedo,
            lights: this.#skyLights(),
            worldFromView: camera.matrixWorld,
            clipFromView: perspectiveInfiniteReverse((camera.fov * Math.PI) / 180, aspect, camera.near),
            exposure: exposureFromEv100(this.ev100),
            environment: (this.sky.environmentIntensity ?? null) !== null,
            reuse: this.skyReuse,
        }, deadline);
    }
    /**
     * Renders `scene` from `camera` into `target` (null: the canvas), sized `width × height`.
     */
    render(renderer, scene, camera, target = null, width = target?.width, height = target?.height) {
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
    async prepare(renderer, scene, camera, target = null, width = target?.width, height = target?.height) {
        if (renderer.getContext().isContextLost())
            return 0;
        const before = new Set(renderer.info.programs);
        const compile = (object, view) => renderer.compile(object, view);
        this.#prepareSunMaps(renderer);
        this.#prepareSky(renderer, compile);
        this.#frame(renderer, scene, camera, target, width, height, compile);
        const programs = renderer.info.programs.filter((p) => !before.has(p));
        const pending = renderer.info.programs.filter((p) => !this.#preparedPrograms.has(p));
        await linkPrograms(renderer, pending, this.#block.group ? [this.#block.group] : [], this.#preparedPrograms);
        return programs.length;
    }
    // Compilation skips cascades with the same programs. Allocate their storage
    // here too so the first prepared draw never has to create a shadow map.
    #prepareSunMaps(renderer, next = 0, deadline = Infinity) {
        const count = this.sun?.shadows?.numCascades ?? 0;
        if (next >= count)
            return null;
        const target = renderer.getRenderTarget();
        const face = renderer.getActiveCubeFace();
        const mip = renderer.getActiveMipmapLevel();
        try {
            while (next < count && next < MAX_CASCADES) {
                renderer.initRenderTarget(this.shadowTargets[next++]);
                if (performance.now() >= deadline)
                    return next;
            }
            return null;
        }
        finally {
            renderer.setRenderTarget(target, face, mip);
        }
    }
    #prepareSky(renderer, compile, next = 0, deadline = Infinity) {
        if (!this.sky)
            return null;
        // The first extension query can wait for every program submitted before it.
        // Let three cache the shadow capabilities before linking any sky pass (#624).
        if (next === 0)
            shadowExtensions(renderer);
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
    async prepareMaterials(renderer, materials, camera, target = null, width = target?.width, height = target?.height) {
        const geometry = new BufferGeometry();
        geometry.setAttribute('position', new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
        geometry.setAttribute('normal', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
        geometry.setAttribute('uv', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2));
        const scene = new Scene();
        for (const entry of materials) {
            const { material, instanced = false } = entry.isMaterial ? { material: entry } : entry;
            const mesh = instanced ? new InstancedMesh(geometry, material, 1) : new Mesh(geometry, material);
            mesh.frustumCulled = false;
            mesh.castShadow = true;
            scene.add(mesh);
        }
        // Listed only, so the lights keep their parents.
        scene.children.push(...this.#lists.lights);
        try {
            return await this.prepare(renderer, scene, camera, target, width, height);
        }
        finally {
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
    prepareSteps(renderer, scene, camera, target = null, width = target?.width, height = target?.height, { upload = true, warmSky = false, warmSun = false } = {}) {
        const view = camera.clone();
        // What three compiles: every mesh, line, point cloud and sprite, hidden ones too.
        const meshes = [];
        const lights = [];
        scene.traverse((o) => {
            const m = o;
            if (m.isMesh || m.isPoints || m.isLine || m.isSprite)
                meshes.push(o);
        });
        // What the frame draws: the visible meshes, whose buffers and textures go up.
        const shown = [];
        scene.traverseVisible((o) => {
            if (o.isLight)
                lights.push(o);
            if (o.isMesh && o.material)
                shown.push(o);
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
        const work = { steps: 0, runs: 0, meshes: 0, programs: 0, firstUses: 0, geometries: 0, uploadBytes: 0, textures: 0, longestStepMs: 0 };
        let phase = 'programs';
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
        const bounds = [];
        for (const o of meshes) {
            const g = o.geometry;
            if (g && g.boundingSphere === null && !o.isBatchedMesh)
                bounds.push(() => g.boundingSphere ?? g.computeBoundingSphere());
            const many = o;
            if (o.isBatchedMesh && many.getBoundingSphereAt) {
                for (let id = 0; id < many._geometryCount; id++)
                    bounds.push(() => many.getBoundingSphereAt(id, new Sphere()));
            }
            if ((o.isInstancedMesh || o.isBatchedMesh) && many.boundingSphere === null)
                bounds.push(() => many.boundingSphere ?? many.computeBoundingSphere());
        }
        let bound = 0;
        // Meshes whose programs a run compiled, by what three's programs and the lighting's passes
        // read of them (`programKey`): a mesh alike compiles nothing new and needs no run.
        const compiled = new Set();
        let linking = null;
        let uploads = null;
        let textures = null;
        const bufferUploads = (this.#bufferUploads ??= new BufferUploads());
        const compile = (object, v) => renderer.compile(object, v);
        const programs = () => renderer.info.programs.length;
        const left = (deadline) => deadline - performance.now();
        const measured = (estimate, spent, amount) => {
            if (amount <= 0)
                return estimate;
            const now = spent / amount;
            return now >= estimate || !Number.isFinite(estimate) ? now : (estimate + now) / 2;
        };
        const compileRun = (run) => {
            stage.children = [...lights, ...run];
            try {
                this.#frame(renderer, stage, view, target, width, height, compile);
            }
            finally {
                stage.children = [];
            }
        };
        let nextMap = 0;
        let nextSky = 0;
        const stepPrograms = (deadline) => {
            while (bound < bounds.length) {
                bounds[bound++]();
                if (left(deadline) <= 0)
                    return false;
            }
            if (nextMap !== null) {
                nextMap = this.#prepareSunMaps(renderer, nextMap, deadline);
                if (nextMap !== null || left(deadline) <= 0)
                    return false;
            }
            // Compile the sky once across the whole preparation, even with many runs of meshes.
            if (nextSky !== null) {
                const count = programs();
                nextSky = this.#prepareSky(renderer, compile, nextSky, deadline);
                work.programs += Math.max(0, programs() - count);
                if (nextSky !== null || left(deadline) <= 0)
                    return false;
            }
            // Link the carrier and compile tone mapping and output with a run of no mesh.
            if (work.runs === 0) {
                if (upload && bufferUploads.compileCarrier(renderer, view))
                    work.programs += 1;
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
                const run = [];
                while (next < meshes.length && run.length < size) {
                    const o = meshes[next++];
                    if (!compiled.has(programKey(o)))
                        run.push(o);
                }
                if (run.length === 0)
                    continue;
                const start = performance.now();
                const count = programs();
                compileRun(run);
                work.programs += Math.max(0, programs() - count);
                work.runs += 1;
                work.meshes += run.length;
                meshMs = measured(meshMs, performance.now() - start, run.length);
                // Keyed after the run: a material it gave new defines has a new version.
                for (const o of run)
                    compiled.add(programKey(o));
                if (!parallel && programs() > count)
                    return false;
            }
            return next >= meshes.length;
        };
        const stepLinks = (deadline) => {
            linking ??= renderer.info.programs.filter((p) => !this.#preparedPrograms.has(p));
            if (!allLinked(renderer))
                return false;
            const groups = this.#block.group ? [this.#block.group] : [];
            while (linking.length > 0) {
                const program = linking.shift();
                if (this.#preparedPrograms.has(program))
                    continue;
                firstUse(renderer, program, groups);
                this.#preparedPrograms.add(program);
                work.firstUses += 1;
                if (left(deadline) <= 0)
                    break;
            }
            return linking.length === 0;
        };
        const stepUploads = (deadline) => {
            if (!uploads) {
                const geometries = new Set();
                const found = new Set();
                uploads = [];
                for (const o of shown) {
                    const geometry = o.geometry;
                    // A geometry once, but each instanced mesh's own instance buffers.
                    if (geometry && (o.isInstancedMesh || !geometries.has(geometry))) {
                        geometries.add(geometry);
                        uploads.push({ geometry, object: o });
                    }
                    for (const m of Array.isArray(o.material) ? o.material : [o.material])
                        if (m)
                            materialTextures(m, found);
                }
                // Textures with their image, not yet uploaded at their version; render targets draw theirs.
                textures = [...found].filter((t) => {
                    const isTarget = t.isRenderTargetTexture;
                    return !isTarget && t.version > 0 && renderer.properties.get(t).__version !== t.version;
                });
            }
            while (uploads.length > 0 && left(deadline) > 0) {
                // At least one geometry a run, however large.
                const runBytes = (left(deadline) / megabyteMs) * (1 << 20);
                const run = [];
                let bytes = 0;
                while (uploads.length > 0) {
                    const pending = bufferUploads.pendingBytes(uploads[0]);
                    if (run.length > 0 && bytes + pending > runBytes)
                        break;
                    const entry = uploads.shift();
                    if (pending === 0)
                        continue;
                    bytes += pending;
                    run.push(entry);
                }
                if (run.length === 0)
                    continue;
                const start = performance.now();
                work.geometries += bufferUploads.upload(renderer, run, view);
                work.uploadBytes += bytes;
                megabyteMs = measured(megabyteMs, performance.now() - start, bytes / (1 << 20));
            }
            while (uploads.length === 0 && textures.length > 0 && left(deadline) > 0) {
                renderer.initTexture(textures.shift());
                work.textures += 1;
            }
            return uploads.length === 0 && textures.length === 0;
        };
        let nextCascade = 0;
        const stepSun = (aspect, deadline) => {
            // Fit independently of the staggered updates. Neither the live maps nor their
            // refresh schedule belongs to preparation, even if the caller stops mid-switch.
            view.updateMatrixWorld();
            const cascades = this.cascades(view, aspect).map(c => ({ ...c, redraw: false }));
            if (nextCascade >= cascades.length)
                return true;
            const lists = this.#lists;
            scene.updateMatrixWorld();
            lists.walk(scene, () => { }, notShadowCaster);
            const autoUpdate = scene.matrixWorldAutoUpdate;
            const frameWork = this.frameWork;
            lists.enter(scene);
            try {
                scene.matrixWorldAutoUpdate = false;
                this.frameWork = { nodes: lists.nodes, passes: [] };
                this.#renderFrame = renderer.info.render.frame;
                const casters = lists.materials;
                do {
                    cascades[nextCascade].redraw = true;
                    this.#renderShadows(renderer, scene, casters, lists.instanced, cascades, null, null, bufferUploads.target);
                    cascades[nextCascade++].redraw = false;
                } while (nextCascade < cascades.length && left(deadline) > 0);
                return nextCascade === cascades.length;
            }
            finally {
                lists.leave(scene);
                scene.matrixWorldAutoUpdate = autoUpdate;
                this.frameWork = frameWork;
            }
        };
        const stepOffscreen = (deadline) => {
            const previous = renderer.getRenderTarget();
            const face = renderer.getActiveCubeFace();
            const mip = renderer.getActiveMipmapLevel();
            const autoClear = renderer.autoClear;
            try {
                renderer.autoClear = false;
                const size = width === undefined ? renderer.getDrawingBufferSize(new Vector2()) : null;
                const aspect = size ? size.x / size.y : width / height;
                if (phase === 'sun') {
                    if (stepSun(aspect, deadline))
                        phase = 'done';
                }
                else if (!this.sky || this.#renderSky(renderer, view, aspect, deadline)) {
                    phase = afterSky;
                }
            }
            finally {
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
            step: (budgetMs = PREPARE_STEP_BUDGET_MS) => {
                if (phase === 'done')
                    return true;
                // A lost context prepares nothing until three restores it (as `render` draws nothing).
                if (renderer.getContext().isContextLost())
                    return false;
                const start = performance.now();
                const deadline = start + budgetMs;
                work.steps += 1;
                try {
                    if (phase === 'sky' || phase === 'sun')
                        stepOffscreen(deadline);
                    if (phase === 'programs' && stepPrograms(deadline)) {
                        phase = 'links';
                        // Without a nonblocking link status query, let the driver work before
                        // the first uniform lookup can wait for the programs just submitted.
                        if (work.programs && !parallel)
                            return false;
                    }
                    if (phase === 'links' && performance.now() < deadline && stepLinks(deadline))
                        phase = upload ? 'uploads' : finish;
                    if (phase === 'uploads' && performance.now() < deadline && stepUploads(deadline))
                        phase = finish;
                }
                finally {
                    work.longestStepMs = Math.max(work.longestStepMs, performance.now() - start);
                }
                return phase === 'done';
            },
        };
    }
    // A foreground preparation can overtake a background one between compile and first use.
    // Only a completed first use lets either job skip a program already in the renderer.
    #preparedPrograms = new WeakSet();
    /** The uploads `prepareSteps` makes, kept from preparation to preparation. */
    #bufferUploads = null;
    /** `render`, or with `compile` its programs (`prepare`). */
    #frame(renderer, scene, camera, target, width, height, compile) {
        // A lost context (a GPU process restarting) draws and compiles nothing until three restores it,
        // as three's own render does; its limits read null meanwhile (#198).
        if (renderer.getContext().isContextLost())
            return;
        if (width === undefined) {
            const size = renderer.getDrawingBufferSize(new Vector3());
            [width, height] = [size.x, size.y];
        }
        const taa = this.#temporal(width, height);
        this.#targets(width, height, !taa);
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
            this.#renderPasses(renderer, scene, camera, target, width, height, compile, taa);
        }
        finally {
            scene.matrixWorldAutoUpdate = matrixWorldAutoUpdate;
            renderer.setClearColor(clearColor, clearAlpha);
            renderer.autoClear = autoClear;
        }
    }
    /**
     * Every pass of a frame. With `compile(object, camera)` each pass compiles what it would draw
     * instead (with its target bound, which three's programs depend on), and nothing is drawn.
     */
    #renderPasses(renderer, scene, camera, target, width, height, compile, taa) {
        const cascades = this.#frameCascades(camera, width / height, scene, compile);
        const eye = camera.getWorldPosition(new Vector3()).toArray();
        this.#maxBlockBytes ??= renderer.getContext().getParameter(renderer.getContext().MAX_UNIFORM_BLOCK_SIZE);
        const local = packLocalLights(shadowBudget(this.pointLights, this.maxShadowedPointLights, eye), shadowBudget(this.spotLights, this.maxShadowedSpotLights, eye), this.shadowMapSize, this.pointShadowMapSize, this.pointLightCapacity, this.spotLightCapacity, this.#maxBlockBytes);
        while (this.spotShadowTargets.length < local.spotViews.length) {
            this.spotShadowTargets.push(spotShadowTarget(this.shadowMapSize));
        }
        while (this.pointShadowTargets.length < local.pointViews.length / 6) {
            this.pointShadowTargets.push(pointShadowTarget(this.pointShadowMapSize));
        }
        if (this.sky && !compile)
            this.#renderSky(renderer, camera, width / height);
        this.#updateUniforms(camera, cascades, local);
        const frameGroup = this.#block.group;
        const definesKey = JSON.stringify(local.defines);
        const sceneMaterials = new Set();
        // Soft particles read the opaque draws' depth (particles.js); water their depth and colour.
        let readsSceneDepth = false;
        let drawsWater = false;
        // Blended draws over the opaque scene (temporal anti-aliasing's reactive mask).
        let drawsBlended = false;
        const take = (m, o) => {
            sceneMaterials.add(m);
            drawsBlended ||= Boolean(m.transparent && o.visible);
            if (m.readsSceneDepth) {
                readsSceneDepth ||= o.visible;
                m.uniforms.sceneDepth = this.uniforms.sceneDepth;
            }
            if (!m.isLitMaterial && !m.usesLighting)
                return;
            drawsWater ||= Boolean(m.isWaterMaterial && o.visible);
            // Temporal anti-aliasing (#360): motion vectors, the mip bias and moving dither patterns.
            if (m.isLitMaterial)
                setDefine(m, 'LIT_TAA', Boolean(taa));
            if (m.isGrassMaterial)
                setDefine(m, 'GRASS_TAA', Boolean(taa));
            // The frame uniforms are shared objects whose values #updateUniforms sets: a material
            // takes them once.
            if (m.uniforms.shadowMap0 !== this.uniforms.shadowMap0)
                Object.assign(m.uniforms, this.uniforms);
            // And the frame's values, as the uniform block (a new group when the lights outgrew it).
            if (m.uniformsGroups[0] !== frameGroup)
                m.uniformsGroups = [frameGroup];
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
        lists.walk(scene, (o, material) => {
            if (!Array.isArray(material))
                take(material, o);
            else
                for (const m of material)
                    if (m)
                        take(m, o);
        }, notShadowCaster, 
        // Compiling walks the scene as it is: three compiles hidden objects' materials too.
        Boolean(compile));
        const casters = lists.materials;
        this.frameWork = { nodes: lists.nodes, passes: [] };
        // Compiling walks the scene as it is (three compiles hidden objects' materials too).
        if (!compile)
            lists.enter(scene);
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
            }
            else {
                const jittered = taa ? taa.begin(camera, this.time, this.uniforms) : null;
                this.#renderMain(renderer, scene, camera, sceneMaterials, readsSceneDepth, drawsWater, taa && { pass: taa, jittered: jittered, blended: drawsBlended });
            }
        }
        finally {
            lists.leave(scene);
        }
        const tm = this.tonemapQuad.material.uniforms;
        // Temporal anti-aliasing resolves the main pass's frame into its history (taa.js).
        tm.hdrTexture.value = taa ? taa.resolve(renderer, compile) : this.hdrTarget.texture;
        tm.opaqueFrame.value = this.clearAlpha >= 1;
        if (taa && !compile)
            taa.end(casters.map(([o]) => o));
        tm.method.value = TONEMAPPING[this.tonemapping];
        const grading = resolveColorGrading(this.colorGrading);
        const sections = (k) => [grading.shadows[k], grading.midtones[k], grading.highlights[k]];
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
    #renderMain(renderer, scene, camera, sceneMaterials, readsSceneDepth, drawsWater, taa) {
        // Premultiplied, so a transparent clear leaves nothing behind for the page.
        const alpha = Math.min(1, Math.max(0, this.clearAlpha));
        renderer.setClearColor(new Color(...this.clearColor).multiplyScalar(alpha), alpha);
        // The shadow material left colour writes off.
        renderer.state.buffers.color.setMask(true);
        renderer.clear(true, true, false);
        const gl = renderer.getContext();
        // Nothing drawn moved: the sky's motion is the resolve's.
        if (taa)
            gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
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
        const setMaterial = state.setMaterial;
        const drawScene = (pass) => {
            try {
                // Temporal anti-aliasing's jitter (#360) moves the projection, upright.
                if (taa)
                    projection.copy(taa.jittered);
                projection.premultiply(FLIP_Y);
                state.setMaterial = (material, frontFaceCW) => setMaterial(material, !frontFaceCW);
                this.#renderScene(renderer, scene, camera, pass, false);
            }
            finally {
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
            const hooked = [];
            try {
                for (const [m, v] of visible)
                    m.visible = v && !m.transparent;
                if (taa) {
                    for (const m of sceneMaterials) {
                        if (!m.isLitMaterial || m.transparent)
                            continue;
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
                }
                finally {
                    for (const [m, own] of hooked) {
                        if (own)
                            m.onBeforeRender = own;
                        else
                            delete m.onBeforeRender;
                    }
                }
                // The opaque draws' motion vectors are done: the rest draws into the colour alone.
                if (taa)
                    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE]);
                // What the sky reads, then what water, soft particles and the reactive mask read.
                const reactive = Boolean(taa?.pass.wantsSnapshot(taa.blended));
                if (taa && this.sky)
                    taa.pass.copy(renderer, null, false);
                if (this.sky) {
                    const depth = taa ? taa.pass.snapshot.textures[1] : main.depthTexture;
                    const inverse = taa ? taa.jittered.clone().invert() : camera.projectionMatrixInverse;
                    this.skyPasses.composite(renderer, main, depth, inverse);
                }
                if (taa && (drawsWater || reactive || (readsSceneDepth && !this.sky)))
                    taa.pass.copy(renderer, null, reactive);
                if (drawsWater) {
                    for (const [m, v] of visible)
                        m.visible = v && Boolean(m.isWaterMaterial);
                    drawScene('main water');
                }
                for (const [m, v] of visible)
                    m.visible = v && m.transparent && !m.isWaterMaterial;
                drawScene('main blended');
            }
            finally {
                for (const [m, v] of visible)
                    m.visible = v;
                if (taa) {
                    renderer.setRenderTarget(main);
                    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
                }
            }
        }
        else {
            drawScene('main');
        }
        renderer.setOpaqueSort(null);
        renderer.setTransparentSort(null);
    }
    dispose() {
        this.#bufferUploads?.dispose();
        this.#unusedSunMap.dispose();
        for (const t of [...this.shadowTargets, ...this.spotShadowTargets, ...this.pointShadowTargets])
            t.dispose();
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
