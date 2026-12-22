import { UniformsGroup } from 'three';
/** Where the local lights' vec4s start, in floats. */
export declare const LOCAL_LIGHTS: number;
/** The block's name in GLSL. */
export declare const FRAME_BLOCK = "LitFrame";
/** A frame value three writes into the block (`Vector3`, `Vector4`, `Color`, `Matrix4`). */
interface ToArray {
    toArray(array: Float32Array, offset: number): unknown;
}
/** The frame's values by uniform name (`Lighting`'s uniforms) that `FrameBlock.write` reads. */
export interface FrameValues {
    cascadeClipFromWorld: {
        value: ArrayLike<number>;
    };
    worldToAtmosphere: {
        value: ToArray;
    };
    cascadeParams: {
        value: ArrayLike<number>;
    };
    shadowParams: {
        value: ToArray;
    };
    fogColor: {
        value: ToArray;
    };
    fogDirectionalLightColor: {
        value: ToArray;
    };
    fogBe: {
        value: ToArray;
    };
    fogBi: {
        value: ToArray;
    };
    moonDirectionToLight: {
        value: ToArray;
    };
    atmosphere: {
        value: ToArray;
    };
    directionToLight: {
        value: ToArray;
    };
    exposure: {
        value: number;
    };
    sunColor: {
        value: ToArray;
    };
    hasSun: {
        value: number;
    };
    ambientColor: {
        value: ToArray;
    };
    sunShadows: {
        value: number;
    };
    environment: {
        value: ToArray;
    };
    gaussianFilter: {
        value: number;
    };
    moonColor: {
        value: ToArray;
    };
    shadowMapSize: {
        value: number;
    };
    disks: {
        value: ToArray;
    };
    time: {
        value: number;
    };
    waterEffectBits: {
        value: number;
    };
    heightFog: {
        value: {
            color: ArrayLike<number>;
            params: ArrayLike<number>;
            glow: ArrayLike<number>;
            count: number;
            mist: ArrayLike<number>;
        };
    };
    cloudShadows: {
        value: {
            params: ArrayLike<number>;
            cover: ArrayLike<number>;
            drift: ArrayLike<number>;
        };
    };
}
/** The block's size in bytes in a program compiled for `lights` local lights. */
export declare function frameBlockBytes(lights: number): number;
export declare class FrameBlock {
    #private;
    /** The group a material lists in `uniformsGroups`; a new one when the lights outgrow it. */
    group: UniformsGroup | null;
    /** The block's floats. */
    data: Float32Array<ArrayBuffer>;
    /**
     * Writes the frame's values (`Lighting`'s, by uniform name) and the local lights' packed vec4s.
     */
    write(v: FrameValues, lights: readonly ToArray[], pointCount: number, capacity: number): void;
    dispose(): void;
}
export {};
