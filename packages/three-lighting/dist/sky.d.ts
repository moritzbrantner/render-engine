import { BufferGeometry, DataTexture, Matrix4, Mesh, OrthographicCamera, ShaderMaterial, Vector3, Vector4, WebGL3DRenderTarget, WebGLArrayRenderTarget, WebGLCubeRenderTarget, WebGLRenderTarget } from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import type { Camera, IUniform, Object3D, Texture, WebGLRenderer } from 'three';
type Vec3 = readonly [number, number, number];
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
/** A directional light as the sky passes take it: colour × illuminance, towards the light. */
export interface SkyLight {
    directionToLight: Vector3;
    color: Vec3;
    diskSize: number;
    diskIntensity: number;
}
/** One frame's inputs to `SkyPasses.render`. */
export interface SkyFrame {
    groundAlbedo: Vec3;
    /** The directional lights in Bevy's order. */
    lights: readonly SkyLight[];
    worldFromView: Matrix4;
    clipFromView: Matrix4;
    exposure: number;
    /** Whether to filter the environment cubes. */
    environment: boolean;
    reuse?: SkyReuse;
}
type Uniform<T> = IUniform<T>;
/** The uniforms every sky pass shares. */
export interface SkyUniforms {
    [name: string]: IUniform;
    groundAlbedo: Uniform<Vector3>;
    worldToAtmosphere: Uniform<Matrix4>;
    worldFromAtmosphere: Uniform<Matrix4>;
    atmosphereFromWorld: Uniform<Matrix4>;
    worldFromView: Uniform<Matrix4>;
    viewFromClip: Uniform<Matrix4>;
    viewPosition: Uniform<Vector3>;
    viewExposure: Uniform<number>;
    lightColor: Uniform<Vector4[]>;
    lightDirection: Uniform<Vector4[]>;
    lightDisk: Uniform<Vector4[]>;
    lightCount: Uniform<number>;
    mediumDensityLut: Uniform<DataTexture>;
    mediumScatteringLut: Uniform<DataTexture>;
    transmittanceLut: Uniform<Texture>;
    multiscatteringLut: Uniform<Texture>;
    skyViewLut: Uniform<Texture>;
    aerialViewLut: Uniform<Texture>;
}
/** The sky passes' materials. */
export interface SkyMaterials {
    transmittance: ShaderMaterial;
    multiscattering: ShaderMaterial;
    skyView: ShaderMaterial;
    aerialMarch: ShaderMaterial | null;
    environment: ShaderMaterial;
    downsample: ShaderMaterial;
    copyLevel: ShaderMaterial;
    copyFace: ShaderMaterial;
    radiance: ShaderMaterial;
    irradiance: ShaderMaterial;
}
/** Bevy `Atmosphere::earth`: the planet centre this far below the world origin. */
export declare const INNER_RADIUS = 6360000;
export declare const OUTER_RADIUS = 6460000;
export declare const ENVIRONMENT_MIPS: number;
/**
 * The environment cubes are re-filtered when a sky light turns by more than this (radians) or the
 * camera's distance from the planet centre moves by more than `ENVIRONMENT_ALTITUDE_TOLERANCE`
 * metres since the last filter, and when the ground albedo or a light's colour or disc changes at
 * all. Bevy re-filters every frame; within these tolerances the cubes barely change.
 */
export declare const ENVIRONMENT_TURN_TOLERANCE: number;
export declare const ENVIRONMENT_ALTITUDE_TOLERANCE = 100;
/** No reuse beyond unchanged inputs (`Lighting.skyReuse`'s default). */
export declare const NO_SKY_REUSE: Readonly<SkyReuse>;
/** Bevy `extract_atmosphere`: world to atmosphere space, the planet centre at the origin. */
export declare function worldToAtmosphere(): Matrix4;
/**
 * The atmosphere LUTs and the sky's environment cubes of one `Lighting`. `render` updates them
 * for a frame; `composite` blends the sky into the HDR frame.
 */
export declare class SkyPasses {
    #private;
    medium: {
        density: DataTexture;
        scattering: DataTexture;
    };
    transmittance: WebGLRenderTarget;
    multiscattering: WebGLRenderTarget;
    skyView: WebGLRenderTarget;
    aerialView: WebGL3DRenderTarget;
    aerialState: WebGLRenderTarget[];
    source: WebGLArrayRenderTarget;
    scratch: WebGLArrayRenderTarget;
    specular: WebGLCubeRenderTarget;
    diffuse: WebGLCubeRenderTarget;
    atlas: WebGLRenderTarget;
    uniforms: SkyUniforms;
    materials: SkyMaterials;
    compositeMaterial: ShaderMaterial;
    compositeMesh: Mesh<BufferGeometry, ShaderMaterial>;
    compositeCamera: OrthographicCamera;
    quad: FullScreenQuad;
    /** How many times `render` has filtered the environment cubes. */
    environmentFilters: number;
    /** How many fullscreen passes `render` has drawn into the four atmosphere LUTs. */
    lutPasses: number;
    constructor();
    /**
     * Updates the LUTs (and, with `environment`, the environment cubes when their inputs changed)
     * for a frame. A deadline requests cold preparation only, returning false
     * while filtering is incomplete and leaving a live environment untouched.
     * Without a deadline, always finish the current frame before sampling.
     * @param lights the directional lights in Bevy's order: `{ directionToLight, color, diskSize,
     *   diskIntensity }`, colour × illuminance
     */
    render(renderer: WebGLRenderer, { groundAlbedo, lights, worldFromView, clipFromView, exposure, environment, reuse }: SkyFrame, deadline?: number): boolean;
    /**
     * Blends the sky and aerial perspective into `target` (the current MSAA HDR target, its frame
     * stored top row first) after the opaque draws, whose resolved depth is `depthTexture`.
     */
    composite(renderer: WebGLRenderer, target: WebGLRenderTarget, depthTexture: Texture | null, cameraProjectionInverse: Matrix4): void;
    /**
     * Compiles every program `render` and `composite` draw with, drawing nothing
     * (`Lighting.prepare`): `compile(object, camera)` on each pass's mesh. They all draw into
     * render targets, so one bound target stands for theirs. Return the next pass to compile
     * when the budget runs out, or null once the composite is also compiled.
     */
    compile(renderer: WebGLRenderer, compile: (object: Object3D, camera: Camera) => void, next?: number, deadline?: number): number | null;
    dispose(): void;
}
export {};
