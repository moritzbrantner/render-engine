# Height fog and volumetric light shafts

Status: owner decision, 2026-12-07 (#279), lifting D5's "volumetric fog is out of scope".

## Decision

render-engine gains fog beyond Bevy's `DistanceFog`, in two steps, each with a per-profile cost:

1. **Height fog** ([fog](../fog.md#height-fog-279)): fog whose density falls off with height
   above a base level, plus local mist volumes (boxes and spheres), integrated analytically per
   lit fragment before the distance fog and the sky's aerial perspective, with a sun glow. Cheap
   enough for every profile, low included. Bevy has no counterpart, so it is gated by a CPU
   reference (`height_fog::optical_depth`) that the GPU and three-lighting are checked against.
2. **Volumetric sun shafts** ([fog](../fog.md#light-shafts-279)) through the canopy: the height
   fog's sun glow ray-marched in the sun's shadow cascades over the first metres of each view ray,
   so leaves and trunks cut the light, replacing the analytic glow there; off on low, half
   resolution on medium, full on high, stable without TAA (fixed per-pixel offsets and a
   depth-aware blur). Bevy's `VolumetricFog` marches a different medium (its own boxes, with an
   ambient term and a constant light attenuation), so the shafts are gated by tests against the
   analytic glow they replace rather than by the oracle.

## Why

The owner's render plan (2026-12-07) makes mmorpg's Greyhaven look modern, with the Wolfrun forest
ruins (mmorpg#1693) as the art-style reference: shafts of light through the canopy and mist on the
forest floor are central to that look. Distance fog alone cannot put mist in a valley or on a
forest floor while the hills above stay clear.

## Consequences

D5 keeps Bevy's `DistanceFog` term by term; the new fog is an extension next to it, off by
default (frames byte-identical without it). three-lighting ports height fog; where its WebGL 2
lane cannot carry a feature, it reports it unsupported.
