/** A section of the frame's grading (render-engine `ColorGradingSection`, Bevy's). */
export interface ColorGradingSection {
  saturation: number;
  contrast: number;
  gamma: number;
  gain: number;
  lift: number;
}

/** Lighting.colorGrading (render-engine `ColorGrading`, #275); missing fields the identity's. */
export interface ColorGrading {
  global?: Partial<{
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
  }>;
  shadows?: Partial<ColorGradingSection>;
  midtones?: Partial<ColorGradingSection>;
  highlights?: Partial<ColorGradingSection>;
}

export const DEFAULT_GRADING_SECTION: Readonly<ColorGradingSection>;
export const DEFAULT_COLOR_GRADING: Readonly<ColorGrading>;
export function resolveColorGrading(grading: ColorGrading | null | undefined): Required<ColorGrading>;
/** Every value blended from `a` (t = 0) to `b` (t = 1) (render-engine `ColorGrading::lerp`). */
export function lerpColorGrading(a: ColorGrading, b: ColorGrading, t: number): Required<ColorGrading>;
/** Bevy's white-balance matrix, column-major (render-engine `ColorGrading::white_balance`). */
export function whiteBalance(grading: ColorGrading): number[];
export function gradingFlags(grading: ColorGrading, dither: boolean): [number, number, number, number];
export const gradingShading: string;
