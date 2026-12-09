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
export declare const DEFAULT_GRADING_SECTION: Readonly<ColorGradingSection>;
/** The identity (render-engine `ColorGrading::default`). */
export declare const DEFAULT_COLOR_GRADING: Readonly<ResolvedColorGrading>;
/** `grading` with every missing field the identity's. */
export declare function resolveColorGrading(grading: ColorGrading | null | undefined): ResolvedColorGrading;
/** Every value blended linearly from `a` (t = 0) to `b` (t = 1): render-engine `ColorGrading::lerp`. */
export declare function lerpColorGrading(a: ColorGrading | null | undefined, b: ColorGrading | null | undefined, t: number): ResolvedColorGrading;
/** Bevy's white-balance matrix (column-major), as render-engine `ColorGrading::white_balance`. */
export declare function whiteBalance(grading: ColorGrading | null | undefined): number[];
/** The flags the shader branches on, as Bevy's pipeline keys: hue, white balance, sections, dither. */
export declare function gradingFlags(grading: ColorGrading | null | undefined, dither: boolean): [number, number, number, number];
export declare const gradingShading: string;
