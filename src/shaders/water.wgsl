// ---------------------------------------------------------------- water surface (#200)
//
// Appended to `lit.wgsl` (and its clustered variant): `water_fs` shades a `WaterMaterial`'s
// surface with the lit pass's lights, shadows, environment and fog, and composites what is
// behind it itself. Its part of the main pass runs after the opaque draws and the sky, with the
// depth attached read-only, so it reads the opaque scene's depth (multisampled) and its colour
// (resolved once the sky is drawn), point-sampled like the GLSL port's. Not a Bevy term: Bevy has no water material. The GLSL port
// is `waterFragment` in packages/three-lighting/shaders.js; keep the two in step.

@group(1) @binding(11) var water_scene_depth: texture_depth_multisampled_2d;
@group(1) @binding(12) var water_scene_color: texture_2d<f32>;

// Water's dielectric F0: ((1.333 - 1) / (1.333 + 1))².
const WATER_F0: f32 = 0.02;
// The reflectance giving that F0 in the lit BRDF (0.16 · r² = 0.02).
const WATER_REFLECTANCE: f32 = 0.35355339;
// The smaller ripples' wavelength over the larger ones'.
const WATER_SMALL_SCALE: f32 = 0.31;
// The ripple lattice repeats every 256 cells.
const WATER_LATTICE: i32 = 255;

// A unit gradient per lattice cell (integer hash, the same bits in GLSL ES 3.0).
fn water_hash(cell: vec2<i32>) -> vec2<f32> {
    let c = bitcast<vec2<u32>>(cell & vec2(WATER_LATTICE));
    var n = (c.x * 1597334677u) ^ (c.y * 3812015801u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = n ^ (n >> 13u);
    let angle = f32(n >> 8u) * (6.283185307 / 16777216.0);
    return vec2(cos(angle), sin(angle));
}

// The gradient (d/dq) of 2D gradient noise with a quintic fade: smooth, so normals built from it
// have no creases.
fn water_noise_gradient(q: vec2<f32>) -> vec2<f32> {
    let i = vec2<i32>(floor(q));
    let f = q - floor(q);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let ga = water_hash(i);
    let gb = water_hash(i + vec2(1, 0));
    let gc = water_hash(i + vec2(0, 1));
    let gd = water_hash(i + vec2(1, 1));
    let va = dot(ga, f);
    let vb = dot(gb, f - vec2(1.0, 0.0));
    let vc = dot(gc, f - vec2(0.0, 1.0));
    let vd = dot(gd, f - vec2(1.0, 1.0));
    return ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
        + du * (u.yx * (va - vb - vc + vd) + vec2(vb, vc) - va);
}

// The ripples' height gradient in the flow plane at `p` and `time` (xy), and how much of the
// ripple slope was filtered out as smaller than a pixel (z, 0 to 1). Two scales of noise, each
// moved by the current plus a drift of its own, so the pattern advects smoothly forever (no
// flow-map phase to reset) and still water keeps shimmering. `footprint` is a pixel's size in
// the flow plane.
fn water_ripples(p: vec2<f32>, time: f32, footprint: f32) -> vec3<f32> {
    let strength = material.water_absorption.w;
    let drift = material.water_scattering.w;
    let flow = material.water_flow.xy;
    let large = material.water_flow.z;
    let small = large * WATER_SMALL_SCALE;
    let v1 = flow + drift * vec2(0.8, 0.6);
    let v2 = flow * 1.15 + drift * vec2(-0.6, 0.8);
    // The small scale's lattice is turned by ~37° so the two never line up.
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let q1 = (p - v1 * time) / large;
    let q2 = turn * (p - v2 * time) / small;
    // Each scale fades out where a pixel spans more than a third of its wavelength.
    let fade1 = 1.0 - smoothstep(0.12, 0.35, footprint / large);
    let fade2 = 1.0 - smoothstep(0.12, 0.35, footprint / small);
    let g1 = water_noise_gradient(q1) * (0.6 * fade1);
    let g2 = transpose(turn) * water_noise_gradient(q2) * (0.4 * fade2);
    let lost = 0.6 * (1.0 - fade1) + 0.4 * (1.0 - fade2);
    return vec3((g1 + g2) * strength, lost);
}

// The view distance to the nearest opaque surface behind the water's fragment at `pixel` (its
// samples behind `depth`, reverse Z), as a factor of the surface's own distance minus one;
// negative when nothing was drawn there (the sky). Samples in front of the surface (an exposed
// stone's edge) are skipped, so no halo of their depth reaches the water.
fn water_behind(pixel: vec2<i32>, depth: f32) -> f32 {
    var nearest = -1.0;
    let samples = i32(textureNumSamples(water_scene_depth));
    for (var s = 0; s < samples; s++) {
        let d = textureLoad(water_scene_depth, pixel, s);
        if (d <= depth) {
            nearest = max(nearest, d);
        }
    }
    if (nearest < 0.0) {
        // Every sample is in front: the fragment is at an edge; treat it as touching the bed.
        return 0.0;
    }
    if (nearest <= 0.0) {
        return -1.0;
    }
    // Reverse-Z infinite depth is near / view z, so view z scales by depth / nearest.
    return depth / nearest - 1.0;
}

@fragment
fn water_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Screen derivatives first, in uniform control flow.
    let in_uv = material.water_flow.w > 0.5;
    let p = select(in.world.xz, in.uv, in_uv);
    let dp_dx = dpdx(in.world);
    let dp_dy = dpdy(in.world);
    let dq_dx = dpdx(p);
    let dq_dy = dpdy(p);

    var world_normal = normalize(in.normal);
    if (!is_front) {
        world_normal = -world_normal;
    }
    // The flow coordinates' gradients on the surface (Mikkelsen's surface gradient from screen
    // derivatives), so ripples follow a stream's UVs as they bend and need no tangents.
    let r1 = cross(dp_dy, world_normal);
    let r2 = cross(world_normal, dp_dx);
    let det = dot(dp_dx, r1);
    let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-12);
    let grad_u = (r1 * dq_dx.x + r2 * dq_dy.x) * inv_det;
    let grad_v = (r1 * dq_dx.y + r2 * dq_dy.y) * inv_det;
    let footprint = max(length(dq_dx), length(dq_dy));
    let ripples = water_ripples(p, frame.disks.z, footprint);
    let N = normalize(world_normal - (ripples.x * grad_u + ripples.y * grad_v));

    let to_eye = frame.eye.xyz - in.world;
    let distance = length(to_eye);
    let V = to_eye / distance;
    let NdotV_geometric = max(dot(world_normal, V), 1e-4);
    let NdotV = max(dot(N, V), 1e-4);

    // What is behind the surface, and how much water the light crosses: along the view ray to
    // the bed, plus the bed's depth again for the light coming down to it.
    let pixel = vec2<i32>(in.clip.xy);
    let behind = water_behind(pixel, in.clip.z);
    let has_bed = behind >= 0.0;
    var path: f32;
    var bed = vec3(0.0);
    if (has_bed) {
        let thickness = distance * behind;
        path = thickness * (1.0 + NdotV_geometric);
        // Modest refraction: the ripples bend the view of the bed by up to a metre of water's
        // worth; a bent lookup that lands in front of the surface keeps the straight one.
        let size = vec2<f32>(textureDimensions(water_scene_color));
        var at = in.clip.xy;
        let bend = (frame.view_from_world * vec4(N - world_normal, 0.0)).xy;
        let offset = vec2(bend.x, -bend.y) * material.water_params.y * min(thickness, 1.0) * size.y;
        let bent = clamp(in.clip.xy + offset, vec2(0.5), size - 0.5);
        let bent_depth = textureLoad(water_scene_depth, vec2<i32>(bent), 0);
        if (bent_depth > 0.0 && bent_depth <= in.clip.z) {
            at = bent;
        }
        bed = textureLoad(water_scene_color, vec2<i32>(at), 0).rgb;
    } else {
        let depth = material.water_params.x * in.color.a;
        path = depth / NdotV_geometric + depth;
    }
    let transmittance = exp(-material.water_absorption.xyz * path);

    // The surface: the lit BRDF with water's F0, its roughness raised by the ripples filtered
    // out, over the water body's diffuse scattering in proportion to the light it absorbed.
    var m: MaterialSample;
    m.base_color = vec4(material.water_scattering.rgb * (1.0 - transmittance), 1.0);
    m.emissive = vec3(0.0);
    m.metallic = 0.0;
    m.perceptual_roughness = min(
        material.perceptual_roughness + ripples.z * material.water_absorption.w * 1.5,
        1.0,
    );
    m.reflectance = WATER_REFLECTANCE;
    m.diffuse_occlusion = 1.0;
    let surface = lit_radiance(in, world_normal, N, m);

    // The bed seen through the surface: what the surface does not reflect, attenuated. It is
    // already fogged to its own distance, so fog adds only over the share the water covers.
    let fresnel = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - NdotV, 5.0);
    let through = (1.0 - fresnel) * transmittance * f32(has_bed);
    if (frame.fog_bi.w > 0.5) {
        let fog_alone = apply_fog(vec3(0.0), in.world);
        let fogged = apply_fog(surface, in.world) + through * (bed - fog_alone);
        return vec4(fogged, 1.0);
    }
    return vec4(surface + through * bed, 1.0);
}
