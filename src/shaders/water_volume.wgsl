// ---------------------------------------------------------------- water volume (#230)
//
// The consumer's water volume (`Viewport::set_water_volume`): an axis-aligned box whose top face
// is the flat water surface. Pure helpers, the volume passed in, so the lit module (with
// `water.wgsl`) and the particle module share them. A view ray starts on the camera's near plane
// rather than at the eye, so a camera half under water sees a waterline across the frame that
// matches where the near plane cuts the surface mesh, moving smoothly as the camera crosses.

// Water's index of refraction and dielectric F0 (as `water.wgsl`'s).
const WATER_VOLUME_IOR: f32 = 1.333;
const WATER_VOLUME_F0: f32 = 0.02;
// How far a view ray that leaves the box through nothing drawn (the sky) is followed.
const WATER_VOLUME_FAR: f32 = 1.0e6;

// Where the view ray towards `world` starts: on the near plane, `near` metres along the unit
// `forward` axis from `eye`.
fn water_ray_origin(world: vec3<f32>, eye: vec3<f32>, forward: vec3<f32>, near: f32) -> vec3<f32> {
    let d = world - eye;
    return eye + d * (near / max(dot(d, forward), near));
}

fn water_box_contains(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    return all(p >= lo) && all(p <= hi);
}

// The metres along the unit `dir` from `origin` at which the ray enters and leaves the box,
// clamped to [0, length]; y == x where it misses.
fn water_box_span(origin: vec3<f32>, dir: vec3<f32>, length: f32, lo: vec3<f32>, hi: vec3<f32>) -> vec2<f32> {
    let inv = select(1.0 / dir, vec3(1.0e9), abs(dir) < vec3(1.0e-9));
    let t0 = (lo - origin) * inv;
    let t1 = (hi - origin) * inv;
    let t_near = min(t0, t1);
    let t_far = max(t0, t1);
    let enter = max(max(t_near.x, t_near.y), max(t_near.z, 0.0));
    let leave = min(min(t_far.x, t_far.y), min(t_far.z, length));
    return vec2(enter, max(leave, enter));
}

// Schlick's Fresnel at the flat surface for a ray at `cos_side` (|cos| to the vertical) on its
// own side: from below the light crosses at the refracted angle on the air side, and none
// beyond the critical angle (total internal reflection).
fn water_surface_fresnel(cos_side: f32, from_below: bool) -> f32 {
    var cos_air = cos_side;
    if (from_below) {
        let sin2_air = WATER_VOLUME_IOR * WATER_VOLUME_IOR * (1.0 - cos_side * cos_side);
        if (sin2_air >= 1.0) {
            return 1.0;
        }
        cos_air = sqrt(1.0 - sin2_air);
    }
    return WATER_VOLUME_F0 + (1.0 - WATER_VOLUME_F0) * pow(1.0 - cos_air, 5.0);
}

// What the volume does to the light from `end` reaching `origin`.
struct WaterSight {
    // Per channel, over the metres inside the volume.
    transmittance: vec3<f32>,
    // The share that crosses the top face between them (1 when the segment does not).
    crossing: f32,
    // Where the segment enters the volume and how long it runs inside it (m).
    enter: f32,
    length: f32,
}

fn water_sight(origin: vec3<f32>, end: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, absorption: vec3<f32>) -> WaterSight {
    let d = end - origin;
    let total = length(d);
    var sight: WaterSight;
    sight.transmittance = vec3(1.0);
    sight.crossing = 1.0;
    if (total <= 0.0) {
        return sight;
    }
    let dir = d / total;
    let span = water_box_span(origin, dir, total, lo, hi);
    sight.enter = span.x;
    sight.length = span.y - span.x;
    sight.transmittance = exp(-absorption * sight.length);
    let top = hi.y;
    if ((origin.y - top) * (end.y - top) < 0.0) {
        let at = origin + d * ((top - origin.y) / d.y);
        if (all(at.xz >= lo.xz) && all(at.xz <= hi.xz)) {
            sight.crossing = 1.0 - water_surface_fresnel(abs(dir.y), origin.y < top);
        }
    }
    return sight;
}
