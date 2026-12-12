import type { Vector4 } from 'three';
import type { Vec3, Vec4 } from './cascades.js';
export type FogFalloffValue = {
    type: 'linear';
    start: number;
    end: number;
} | {
    type: 'exponential';
    density: number;
} | {
    type: 'exponentialSquared';
    density: number;
} | {
    type: 'atmospheric';
    extinction: Vec3;
    inscattering: Vec3;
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
/** Bevy `REVISED_KOSCHMIEDER_CONTRAST_THRESHOLD`. */
export declare const KOSCHMIEDER_CONTRAST_THRESHOLD = 0.05;
/** Fog falloffs (Bevy `FogFalloff`). */
export declare const FogFalloff: {
    linear(start: number, end: number): FogFalloffValue;
    exponential(density: number): FogFalloffValue;
    exponentialSquared(density: number): FogFalloffValue;
    atmospheric(extinction: Vec3, inscattering: Vec3): FogFalloffValue;
    fromVisibility(visibility: number): FogFalloffValue;
    fromVisibilitySquared(visibility: number): FogFalloffValue;
    fromVisibilityColors(visibility: number, extinction: Readonly<Vec4>, inscattering: Readonly<Vec4>): FogFalloffValue;
};
type FogUniforms = Record<'fogColor' | 'fogDirectionalLightColor' | 'fogBe' | 'fogBi', {
    value: Vector4;
}>;
/** Write the distance fog fields read by the lit shader into the existing frame vectors. */
export declare function writeDistanceFog(u: FogUniforms, fog: Fog | null): void;
export {};
