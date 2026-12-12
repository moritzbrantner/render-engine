/** Bevy `REVISED_KOSCHMIEDER_CONTRAST_THRESHOLD`. */
export const KOSCHMIEDER_CONTRAST_THRESHOLD = 0.05;
const koschmieder = (visibility, threshold) => -Math.log(threshold) / visibility;
/** Fog falloffs (Bevy `FogFalloff`). */
export const FogFalloff = {
    linear: (start, end) => ({ type: 'linear', start, end }),
    exponential: (density) => ({ type: 'exponential', density }),
    exponentialSquared: (density) => ({ type: 'exponentialSquared', density }),
    /** @param {number[]} extinction linear RGB @param {number[]} inscattering linear RGB */
    atmospheric: (extinction, inscattering) => ({ type: 'atmospheric', extinction, inscattering }),
    fromVisibility: (visibility) => FogFalloff.exponential(koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD)),
    fromVisibilitySquared: (visibility) => FogFalloff.exponentialSquared(Math.sqrt(koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD) / visibility)),
    /** @param {number[]} extinction linear RGBA @param {number[]} inscattering linear RGBA */
    fromVisibilityColors: (visibility, extinction, inscattering) => {
        const k = koschmieder(visibility, KOSCHMIEDER_CONTRAST_THRESHOLD);
        const E = Math.E;
        const extinctionAlpha = Math.pow(extinction[3], E);
        const inscatteringAlpha = Math.pow(inscattering[3], E);
        return FogFalloff.atmospheric([0, 1, 2].map((i) => Math.pow(1 - extinction[i], E) * k * extinctionAlpha), [0, 1, 2].map((i) => Math.pow(inscattering[i], E) * k * inscatteringAlpha));
    },
};
/** Write the distance fog fields read by the lit shader into the existing frame vectors. */
export function writeDistanceFog(u, fog) {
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
    }
    else {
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
            fl;
            throw new Error('Unknown distance fog falloff');
    }
}
