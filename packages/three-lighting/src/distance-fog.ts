import type { Vector4 } from 'three';
import type { Vec3, Vec4 } from './cascades.js';

export type FogFalloffValue =
  | { type: 'linear'; start: number; end: number }
  | { type: 'exponential'; density: number }
  | { type: 'exponentialSquared'; density: number }
  | { type: 'atmospheric'; extinction: Vec3; inscattering: Vec3 };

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
export const KOSCHMIEDER_CONTRAST_THRESHOLD = 0.05;

const koschmieder = (visibility: number, threshold: number): number => -Math.log(threshold) / visibility;

/** Fog falloffs (Bevy `FogFalloff`). */
export const FogFalloff: {
  linear(start: number, end: number): FogFalloffValue;
  exponential(density: number): FogFalloffValue;
  exponentialSquared(density: number): FogFalloffValue;
  atmospheric(extinction: Vec3, inscattering: Vec3): FogFalloffValue;
  fromVisibility(visibility: number): FogFalloffValue;
  fromVisibilitySquared(visibility: number): FogFalloffValue;
  fromVisibilityColors(visibility: number, extinction: Readonly<Vec4>, inscattering: Readonly<Vec4>): FogFalloffValue;
} = {
  linear: (start, end) => ({ type: 'linear', start, end }),
  exponential: (density) => ({ type: 'exponential', density }),
  exponentialSquared: (density) => ({ type: 'exponentialSquared', density }),
  /** @param {number[]} extinction linear RGB @param {number[]} inscattering linear RGB */
  atmospheric: (extinction, inscattering) => ({ type: 'atmospheric', extinction, inscattering }),
  fromVisibility: (visibility) =>
    FogFalloff.exponential(koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD)),
  fromVisibilitySquared: (visibility) =>
    FogFalloff.exponentialSquared(
      Math.sqrt(koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD) / visibility),
    ),
  /** @param {number[]} extinction linear RGBA @param {number[]} inscattering linear RGBA */
  fromVisibilityColors: (visibility, extinction, inscattering) => {
    const k = koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD);
    const E = Math.E;
    const extinctionAlpha = Math.pow(extinction[3], E);
    const inscatteringAlpha = Math.pow(inscattering[3], E);
    return FogFalloff.atmospheric(
      [0, 1, 2].map((i) => Math.pow(1 - extinction[i], E) * k * extinctionAlpha) as Vec3,
      [0, 1, 2].map((i) => Math.pow(inscattering[i], E) * k * inscatteringAlpha) as Vec3,
    );
  },
};

type FogUniforms = Record<'fogColor' | 'fogDirectionalLightColor' | 'fogBe' | 'fogBi', { value: Vector4 }>;

/** Write the distance fog fields read by the lit shader into the existing frame vectors. */
export function writeDistanceFog(u: FogUniforms, fog: Fog | null): void {
  const be = u.fogBe.value;
  const bi = u.fogBi.value;
  if (!fog) {
    bi.set(0, 0, 0, 0);
    return;
  }
  u.fogColor.value.fromArray(fog.color);
  const glow = fog.directionalLightColor;
  if (glow) {
    u.fogDirectionalLightColor.value.fromArray(glow);
  } else {
    u.fogDirectionalLightColor.value.set(0, 0, 0, 0);
  }
  const fl = fog.falloff;
  const exponent = fog.directionalLightExponent ?? 8;
  switch (fl.type) {
    case 'linear':
      be.set(fl.start, fl.end, 0, exponent);
      bi.set(0, 0, 0, 1);
      break;
    case 'exponential':
      be.set(fl.density, 0, 0, exponent);
      bi.set(0, 0, 0, 2);
      break;
    case 'exponentialSquared':
      be.set(fl.density, 0, 0, exponent);
      bi.set(0, 0, 0, 3);
      break;
    case 'atmospheric': {
      const e = fl.extinction;
      const i = fl.inscattering;
      be.set(e[0], e[1], e[2], exponent);
      bi.set(i?.[0] ?? 0, i?.[1] ?? 0, i?.[2] ?? 0, 4);
      break;
    }
    default:
      fl satisfies never;
      throw new Error('Unknown distance fog falloff');
  }
}
