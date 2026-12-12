// Colour grading and debanding (render-engine `grading`, #275): Bevy's `ColorGrading` (white balance,
// hue, exposure and per-section saturation, contrast, lift, gamma and gain before tone mapping,
// saturation after) and `DebandDither`, as Lighting's tone-mapping pass applies them.

/** A section of the frame's grading (render-engine `ColorGradingSection`, Bevy's). */
export interface ColorGradingSection {
  saturation: number;
  contrast: number;
  gamma: number;
  gain: number;
  lift: number;
}

/** The grading's values for the whole frame (render-engine `ColorGradingGlobal`, Bevy's). */
export interface ColorGradingGlobal {
  /** Exposure offset in stops. */
  exposure: number;
  /** White balance: CIE x of the white point moves by −temperature (positive warms). */
  temperature: number;
  /** White balance: its y moves by tint (positive towards magenta). */
  tint: number;
  /** Hue rotation (radians). */
  hue: number;
  /** Saturation after tone mapping. */
  postSaturation: number;
  /** The levels between shadows, midtones and highlights (Bevy's [0.2, 0.7]). */
  midtonesRange: readonly [number, number];
}

/** Lighting.colorGrading (render-engine `ColorGrading`, #275); missing fields the identity's. */
export interface ColorGrading {
  global?: Partial<ColorGradingGlobal>;
  shadows?: Partial<ColorGradingSection>;
  midtones?: Partial<ColorGradingSection>;
  highlights?: Partial<ColorGradingSection>;
}

/** A grading with every field present (`resolveColorGrading`, `lerpColorGrading`). */
export interface ResolvedColorGrading {
  global: ColorGradingGlobal;
  shadows: ColorGradingSection;
  midtones: ColorGradingSection;
  highlights: ColorGradingSection;
}

/** A section's identity (render-engine `ColorGradingSection::default`). */
export const DEFAULT_GRADING_SECTION: Readonly<ColorGradingSection> = Object.freeze({ saturation: 1, contrast: 1, gamma: 1, gain: 1, lift: 0 });

/** The identity (render-engine `ColorGrading::default`). */
export const DEFAULT_COLOR_GRADING: Readonly<ResolvedColorGrading> = Object.freeze({
  global: Object.freeze({ exposure: 0, temperature: 0, tint: 0, hue: 0, postSaturation: 1, midtonesRange: Object.freeze([0.2, 0.7] as [number, number]) }),
  shadows: DEFAULT_GRADING_SECTION,
  midtones: DEFAULT_GRADING_SECTION,
  highlights: DEFAULT_GRADING_SECTION,
});

/** `grading` with every missing field the identity's. */
export function resolveColorGrading(grading: ColorGrading | null | undefined): ResolvedColorGrading {
  const g = grading ?? {};
  const section = (s: Partial<ColorGradingSection> | undefined): ColorGradingSection => ({ ...DEFAULT_GRADING_SECTION, ...s });
  return {
    global: { ...DEFAULT_COLOR_GRADING.global, ...g.global },
    shadows: section(g.shadows),
    midtones: section(g.midtones),
    highlights: section(g.highlights),
  };
}

/** Every value blended linearly from `a` (t = 0) to `b` (t = 1): render-engine `ColorGrading::lerp`. */
export function lerpColorGrading(a: ColorGrading | null | undefined, b: ColorGrading | null | undefined, t: number): ResolvedColorGrading {
  const [x, y] = [resolveColorGrading(a), resolveColorGrading(b)];
  const l = (p: number, q: number) => p + (q - p) * t;
  const section = (p: ColorGradingSection, q: ColorGradingSection): ColorGradingSection => ({
    saturation: l(p.saturation, q.saturation), contrast: l(p.contrast, q.contrast),
    gamma: l(p.gamma, q.gamma), gain: l(p.gain, q.gain), lift: l(p.lift, q.lift),
  });
  return {
    global: {
      exposure: l(x.global.exposure, y.global.exposure),
      temperature: l(x.global.temperature, y.global.temperature),
      tint: l(x.global.tint, y.global.tint),
      hue: l(x.global.hue, y.global.hue),
      postSaturation: l(x.global.postSaturation, y.global.postSaturation),
      midtonesRange: [l(x.global.midtonesRange[0], y.global.midtonesRange[0]), l(x.global.midtonesRange[1], y.global.midtonesRange[1])] as [number, number],
    },
    shadows: section(x.shadows, y.shadows),
    midtones: section(x.midtones, y.midtones),
    highlights: section(x.highlights, y.highlights),
  };
}

// 3×3 matrices as column-major arrays of 9.
const mul = (a: readonly number[], b: readonly number[]): number[] => {
  const out: number[] = new Array(9).fill(0);
  for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) out[c * 3 + r] += a[k * 3 + r] * b[c * 3 + k];
  return out;
};
const RGB_TO_LMS = [0.311692, 0.0905138, 0.00764433, 0.652085, 0.901341, 0.0486554, 0.0362225, 0.00814478, 0.9437];
const LMS_TO_RGB = [4.06305, -0.40791, -0.0118812, -2.93241, 1.40437, -0.0486532, -0.130646, 0.0035363, 1.0605344];
const D65_XY = [0.31272, 0.32903];
const D65_LMS = [0.975538, 1.01648, 1.08475];

/** Bevy's white-balance matrix (column-major), as render-engine `ColorGrading::white_balance`. */
export function whiteBalance(grading: ColorGrading | null | undefined): number[] {
  const g = { ...DEFAULT_COLOR_GRADING.global, ...grading?.global };
  const [x, y] = [D65_XY[0] - g.temperature, D65_XY[1] + g.tint];
  const lms = [
    0.701634 + (-0.051461 + 0.452749 * x) / y,
    1.15856 + (0.045854 - 0.296122 * x) / y,
    -0.904175 + (0.953127 - 0.955206 * x) / y,
  ];
  const scale = [D65_LMS[0] / lms[0], 0, 0, 0, D65_LMS[1] / lms[1], 0, 0, 0, D65_LMS[2] / lms[2]];
  return mul(mul(LMS_TO_RGB, scale), RGB_TO_LMS);
}

/** The flags the shader branches on, as Bevy's pipeline keys: hue, white balance, sections, dither. */
export function gradingFlags(grading: ColorGrading | null | undefined, dither: boolean): [number, number, number, number] {
  const g = resolveColorGrading(grading);
  const plain = (s: ColorGradingSection) => (Object.keys(DEFAULT_GRADING_SECTION) as (keyof ColorGradingSection)[]).every((k) => s[k] === DEFAULT_GRADING_SECTION[k]);
  return [
    g.global.hue !== 0 ? 1 : 0,
    g.global.temperature !== 0 || g.global.tint !== 0 ? 1 : 0,
    [g.shadows, g.midtones, g.highlights].every(plain) ? 0 : 1,
    dither ? 1 : 0,
  ];
}

// GLSL: the grading uniforms and Bevy's tone_mapping terms around the operator.
export const gradingShading: string = /* glsl */ `
uniform mat3 gradingBalance;
uniform vec3 gradingSaturation;
uniform vec3 gradingContrast;
uniform vec3 gradingGamma;
uniform vec3 gradingGain;
uniform vec3 gradingLift;
// x, y the midtones range, z exposure (stops), w hue (radians).
uniform vec4 gradingGlobal;
uniform float gradingPostSaturation;
// Hue rotation, white balance, sectional grading, deband dither.
uniform vec4 gradingFlags;

const float GRADING_PI_2 = 6.283185307179586;
const float FRAC_PI_3 = 1.0471975512;
const float LEVEL_MARGIN = 0.1;
const float LEVEL_MARGIN_DIV = 0.5 / LEVEL_MARGIN;

vec3 powsafe(vec3 color, float power) {
    return pow(abs(color), vec3(power)) * sign(color);
}

// WGSL's %: the remainder truncated towards zero (GLSL's mod floors).
float remTrunc(float x, float y) {
    return x - y * trunc(x / y);
}

vec3 remTrunc(vec3 x, float y) {
    return x - y * trunc(x / y);
}

vec3 hsvToRgb(vec3 hsv) {
    vec3 n = vec3(5.0, 3.0, 1.0);
    vec3 k = remTrunc(n + hsv.x / FRAC_PI_3, 6.0);
    return hsv.z - hsv.z * hsv.y * max(vec3(0.0), min(k, min(4.0 - k, vec3(1.0))));
}

vec3 rgbToHsv(vec3 rgb) {
    float xMax = max(rgb.r, max(rgb.g, rgb.b));
    float xMin = min(rgb.r, min(rgb.g, rgb.b));
    float c = xMax - xMin;
    vec3 swizzle;
    if (xMax == rgb.r) {
        swizzle = vec3(rgb.gb, 0.0);
    } else if (xMax == rgb.g) {
        swizzle = vec3(rgb.br, 2.0);
    } else {
        swizzle = vec3(rgb.rg, 4.0);
    }
    float h = FRAC_PI_3 * fract(((swizzle.x - swizzle.y) / c + swizzle.z) / 6.0) * 6.0;
    float s = xMax > 0.0 ? c / xMax : 0.0;
    return vec3(h, s, xMax);
}

vec3 sectionalColorGrading(vec3 color) {
    float level = (color.r + color.g + color.b) / 3.0;
    vec3 levels = vec3(0.0);
    vec2 range = gradingGlobal.xy;
    if (level < range.x - LEVEL_MARGIN) {
        levels.x = 1.0;
    } else if (level < range.x + LEVEL_MARGIN) {
        levels.y = ((level - range.x) * LEVEL_MARGIN_DIV) + 0.5;
        levels.z = 1.0 - levels.y;
    } else if (level < range.y - LEVEL_MARGIN) {
        levels.y = 1.0;
    } else if (level < range.y + LEVEL_MARGIN) {
        levels.z = ((level - range.y) * LEVEL_MARGIN_DIV) + 0.5;
        levels.y = 1.0 - levels.z;
    } else {
        levels.z = 1.0;
    }
    float contrast = dot(levels, gradingContrast);
    float saturation = dot(levels, gradingSaturation);
    float gamma = dot(levels, gradingGamma);
    float gain = dot(levels, gradingGain);
    float lift = dot(levels, gradingLift);
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    color = luma + saturation * (color - luma);
    color = 0.5 + (color - 0.5) * contrast;
    color = powsafe(color * gain + lift, 1.0 / gamma);
    color = color * powsafe(vec3(2.0), gradingGlobal.z);
    return max(color, vec3(0.0));
}

// Before the operator: hue, white balance, the sections (or the exposure alone).
vec3 gradeBeforeToneMapping(vec3 color) {
    if (gradingFlags.x > 0.5) {
        vec3 hsv = rgbToHsv(color);
        hsv.r = remTrunc(hsv.r + gradingGlobal.w, GRADING_PI_2);
        color = hsvToRgb(hsv);
    }
    if (gradingFlags.y > 0.5) {
        color = max(gradingBalance * color, vec3(0.0));
    }
    if (gradingFlags.z > 0.5) {
        return sectionalColorGrading(color);
    }
    return color * powsafe(vec3(2.0), gradingGlobal.z);
}

// Bevy screen_space_dither (Vlachos, GDC 2015), in gamma space.
vec3 debandDither(vec3 color, vec2 fragCoord) {
    if (gradingFlags.w < 0.5) return color;
    vec3 dither = vec3(dot(vec2(171.0, 231.0), fragCoord));
    dither = fract(dither / vec3(103.0, 71.0, 97.0));
    return powsafe(powsafe(color, 1.0 / 2.2) + (dither - 0.5) / 255.0, 2.2);
}
`;
