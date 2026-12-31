// ---------------------------------------------------------------- water surface (#200, #229)
//
// Appended to `lit.wgsl` (and its clustered variant): `water_fs` shades a `WaterMaterial`'s
// surface with the lit pass's lights, shadows, environment and fog, and composites what is
// behind it itself. Its part of the main pass runs after the opaque draws and the sky, with the
// depth attached read-only, so it reads the opaque scene's depth (multisampled) and its colour
// (resolved once the sky is drawn), point-sampled like the GLSL port's. Not a Bevy term: Bevy has
// no water material. The GLSL port is `waterFragment` in packages/three-lighting/src/shaders.ts; keep
// the two in step.
//
// Water v2 (#229) adds four effects, each off when its material parameter is zero and each
// switched by the frame's `WaterEffects` bits (`frame.disks.w`, the quality profile's): local
// currents from the mesh's vertex colour (a flow map), small directional waves, shore and
// obstacle foam from the water's depth, and sun caustics on the visible bed.

@group(1) @binding(11) var water_scene_depth: texture_depth_multisampled_2d;
@group(1) @binding(12) var water_scene_color: texture_2d<f32>;

// Water's dielectric F0: ((1.333 - 1) / (1.333 + 1))².
const WATER_F0: f32 = 0.02;
// Further than this from what it lies on (metres), a film of liquid has run past an edge.
const WATER_FILM_GAP: f32 = 0.05;
// The reflectance giving that F0 in the lit BRDF (0.16 · r² = 0.02).
const WATER_REFLECTANCE: f32 = 0.35355339;
// The smaller ripples' wavelength over the larger ones'.
const WATER_SMALL_SCALE: f32 = 0.31;
// The ripple lattice repeats every 256 cells.
const WATER_LATTICE: i32 = 255;
// `WaterEffects` bits in `frame.disks.w`.
const WATER_LOCAL_FLOW: u32 = 1u;
const WATER_WAVES: u32 = 2u;
const WATER_FOAM: u32 = 4u;
const WATER_CAUSTICS: u32 = 8u;
// Capillary-gravity dispersion: g (m/s²) and water's surface tension over its density (m³/s²).
const WATER_GRAVITY: f32 = 9.81;
const WATER_TENSION: f32 = 7.28e-5;
// Water's index of refraction.
const WATER_IOR: f32 = 1.333;
// Foam's diffuse albedo and roughness.
const WATER_FOAM_ALBEDO: f32 = 0.7;
const WATER_FOAM_ROUGHNESS: f32 = 0.85;
// The caustic pattern's mean over the plane (`water_caustic_lines`), so the caustics only move
// light around: their mean modulation of the bed is zero.
const WATER_CAUSTIC_MEAN: f32 = 0.163;

// A unit gradient per lattice cell (integer hash, the same bits in GLSL ES 3.0).
fn water_hash(cell: vec2<i32>) -> vec2<f32> {
    let c = bitcast<vec2<u32>>(cell & vec2(WATER_LATTICE));
    var n = (c.x * 1597334677u) ^ (c.y * 3812015801u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = n ^ (n >> 13u);
    let angle = f32(n >> 8u) * (6.283185307 / 16777216.0);
    return vec2(cos(angle), sin(angle));
}

// 2D gradient noise with a quintic fade: its value (x, about ±0.7) and its gradient d/dq (yz),
// smooth, so normals built from it have no creases.
fn water_noise(q: vec2<f32>) -> vec3<f32> {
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
    let value = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
    let gradient = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
        + du * (u.yx * (va - vb - vc + vd) + vec2(vb, vc) - va);
    return vec3(value, gradient);
}

fn water_effect(bit: u32) -> bool {
    return (u32(frame.disks.w) & bit) != 0u;
}

// The two ripple scales' height gradient with the larger at `x1` and the smaller at `x2` (flow
// plane metres), each faded by its own filter weight.
fn water_ripple_pair(x1: vec2<f32>, x2: vec2<f32>, fade: vec2<f32>) -> vec2<f32> {
    let large = material.water_flow.z;
    let small = large * WATER_SMALL_SCALE;
    // The small scale's lattice is turned by ~37° so the two never line up.
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let g1 = water_noise(x1 / large).yz * (0.6 * fade.x);
    let g2 = transpose(turn) * water_noise(turn * x2 / small).yz * (0.4 * fade.y);
    return g1 + g2;
}

// A local current's flow-map cycle in seconds: within one, the pattern moves at most about 0.4
// of the larger ripples' wavelength at the material's current.
fn water_flow_cycle() -> f32 {
    return clamp(0.4 * material.water_flow.z / max(length(material.water_flow.xy), 0.05), 0.25, 8.0);
}

// The ripples' height gradient in the flow plane at `p` and `time` (xy), and how much of the
// ripple slope was filtered out as smaller than a pixel (z, 0 to 1). Two scales of noise, each
// moved by the current plus a drift of its own, and still water keeps shimmering. `footprint` is
// a pixel's size in the flow plane.
//
// With a uniform current (`speed` < 0) the current translates the pattern forever: no flow-map
// phase to reset. With a local one (`speed` ≥ 0, the vertex colour's factor of the material's
// current) the current varies over the surface, so a translation would shear the pattern without
// bound: the pattern then moves by a flow map instead, two phases half a cycle apart crossfaded
// (each fading out as it jumps back), the cycle start staggered over the surface by a coarse
// noise so nothing pulses in step. Where the local current is zero both phases coincide and the
// water stands still (but for the drift).
fn water_ripples(p: vec2<f32>, time: f32, footprint: f32, speed: f32) -> vec3<f32> {
    let strength = material.water_absorption.w;
    let drift = material.water_scattering.w;
    let flow = material.water_flow.xy;
    let large = material.water_flow.z;
    let small = large * WATER_SMALL_SCALE;
    let d1 = drift * vec2(0.8, 0.6);
    let d2 = drift * vec2(-0.6, 0.8);
    // Each scale fades out where a pixel spans more than a third of its wavelength.
    let fade = vec2(
        1.0 - smoothstep(0.12, 0.35, footprint / large),
        1.0 - smoothstep(0.12, 0.35, footprint / small),
    );
    let lost = 0.6 * (1.0 - fade.x) + 0.4 * (1.0 - fade.y);
    var g: vec2<f32>;
    if (speed < 0.0) {
        g = water_ripple_pair(p - (flow + d1) * time, p - (flow * 1.15 + d2) * time, fade);
    } else {
        let v = flow * speed;
        let cycle = water_flow_cycle();
        let phase = time / cycle + 0.7 * water_noise(p / (3.0 * large)).x;
        let pa = fract(phase);
        let pb = fract(phase + 0.5);
        let wa = 1.0 - abs(2.0 * pa - 1.0);
        // Each restart jumps to a fresh part of the pattern (none where the water stands).
        let jump = vec2(0.37, 0.61) * large * saturate(length(v) / 0.05);
        let ja = jump * floor(phase);
        let jb = jump * floor(phase + 0.5) + vec2(0.5, 0.5) * large * saturate(length(v) / 0.05);
        let ga = water_ripple_pair(
            p - d1 * time - v * (pa * cycle) - ja,
            p - d2 * time - v * (1.15 * pa * cycle) - ja,
            fade,
        );
        let gb = water_ripple_pair(
            p - d1 * time - v * (pb * cycle) - jb,
            p - d2 * time - v * (1.15 * pb * cycle) - jb,
            fade,
        );
        g = wa * ga + (1.0 - wa) * gb;
    }
    return vec3(g * strength, lost);
}

// Small directional waves (#229): four capillary-gravity wavelets around the wave direction
// (`water_waves.zw`, else downstream), their wavelengths from `water_waves.y` down to 0.37 of it,
// each with its own phase speed (ω² = g·k + σ/ρ·k³) and carried by the current, their crests broken
// up by a coarse noise. Their slope sums to `water_waves.x`. Returns the height gradient (xy)
// and the slope filtered out as smaller than a pixel (z), like `water_ripples`.
fn water_waves(p: vec2<f32>, time: f32, footprint: f32) -> vec3<f32> {
    let slope = material.water_waves.x;
    let length0 = material.water_waves.y;
    var dir = material.water_waves.zw;
    if (dot(dir, dir) < 1e-6) {
        let flow = material.water_flow.xy;
        dir = select(vec2(1.0, 0.0), normalize(flow), dot(flow, flow) > 1e-8);
    }
    let side = vec2(-dir.y, dir.x);
    let x = p - material.water_flow.xy * time;
    // The crests' breakup: a coarse noise added to every wavelet's phase.
    let warp = water_noise(x / (2.0 * length0));
    let warp_gradient = 2.2 * warp.yz / (2.0 * length0);
    let spread = array<f32, 4>(-0.45, 0.3, -0.15, 0.5);
    let ratio = array<f32, 4>(1.0, 0.71, 0.53, 0.37);
    let weight = array<f32, 4>(0.4, 0.3, 0.2, 0.1);
    var g = vec2(0.0);
    var lost = 0.0;
    for (var i = 0; i < 4; i++) {
        let wavelength = length0 * ratio[i];
        let k = 6.283185307 / wavelength;
        let omega = sqrt(WATER_GRAVITY * k + WATER_TENSION * k * k * k);
        let d = dir * cos(spread[i]) + side * sin(spread[i]);
        let phase = k * dot(d, x) - omega * time + 2.2 * warp.x + 1.7 * f32(i);
        let fade = 1.0 - smoothstep(0.12, 0.35, footprint / wavelength);
        // Height (slope / k) · sin(phase): its gradient is slope / k · cos(phase) · ∇phase.
        let amplitude = slope * weight[i] * fade / k;
        g += amplitude * cos(phase) * (k * d + warp_gradient);
        lost += weight[i] * (1.0 - fade);
    }
    return vec3(g, lost * slope);
}

// How much of the surface foam covers (0 to 1) at flow-plane `p`, with `depth` metres of water
// above the bed about `reach` metres from where it meets the bed (`water_foam_reach`), and the
// local current `v` (m/s): a band along shores and around exposed stones no deeper than
// `water_effects.y` and no wider than `water_params.w` (both up to 1.6× where the water runs
// fast), broken into patches by two scales of noise carried by the current, so it never draws an
// unbroken ring, and filtered to its mean where a patch is smaller than a pixel. `allow` is the
// vertex's foam factor.
fn water_foam(p: vec2<f32>, time: f32, footprint: f32, depth: f32, reach: f32, v: vec2<f32>, allow: f32) -> f32 {
    let fast = mix(1.0, 1.6, saturate(length(v) / 0.8));
    let shore = (1.0 - smoothstep(0.0, material.water_effects.y * fast, depth))
        * (1.0 - smoothstep(0.0, material.water_params.w * fast, reach));
    let cell = 0.6 * material.water_flow.z;
    let x = p - (material.water_flow.xy + material.water_scattering.w * vec2(0.8, 0.6)) * time;
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let n1 = water_noise(x / cell).x;
    let n2 = water_noise(turn * x / (0.3 * cell)).x;
    let breakup = saturate(0.5 + 1.4 * n1 + 0.6 * n2);
    let near = smoothstep(0.3, 0.75, shore * breakup);
    let far = 0.4 * shore * shore;
    let sharp = 1.0 - smoothstep(0.15, 0.5, footprint / cell);
    return saturate(material.water_effects.x * allow * mix(far, near, sharp));
}

// How far, in metres along the surface, the water at this fragment is from where it meets the
// bed: its depth over how fast the depth grows across the surface (from the quad's screen
// derivatives of `depth` and the surface position). Large on a deep or flat bed, so a wide, very
// shallow shelf foams only at its edge.
fn water_foam_reach(depth: f32, d_dx: f32, d_dy: f32, dp_dx: vec3<f32>, dp_dy: vec3<f32>) -> f32 {
    let slope = max(abs(d_dx) / max(length(dp_dx), 1e-5), abs(d_dy) / max(length(dp_dy), 1e-5));
    return depth / max(slope, 0.02);
}

// The caustic network at flow-plane `c` (0 to 1; `WATER_CAUSTIC_MEAN` on average): the lines
// where two scales of noise, drifting apart, cancel, so they wander and reconnect like the
// focused light under a rippled surface. Filtered to its mean where a line is smaller than a
// pixel.
fn water_caustic_lines(c: vec2<f32>, time: f32, footprint: f32) -> f32 {
    let cell = material.water_effects.w;
    let flow = material.water_flow.xy;
    let wobble = 0.25 * cell;
    let turn = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let a = water_noise((c - (flow + wobble * vec2(0.8, 0.6)) * time) / cell).x;
    let b = water_noise(turn * (c - (flow * 1.1 + wobble * vec2(-0.6, 0.8)) * time) / (0.83 * cell)).x;
    let line = 1.0 - smoothstep(0.0, 0.13, abs(a + b));
    let sharp = 1.0 - smoothstep(0.1, 0.4, footprint / cell);
    return mix(WATER_CAUSTIC_MEAN, line, sharp);
}

// ---------------------------------------------------------------- thick liquids
//
// What `WaterMaterial::{bubbles, marbling, sheen}` draw on a film (`fluid::LiquidSurface`), each off
// at zero, all with the frame's foam bit. They live in world space, not the flow plane, so they
// lie on a wall as they do on a floor; liquid in the air, which would rush through them, has none.

// Four numbers from 0 to 1 per lattice cell (integer hash, the same bits in GLSL ES 3.0).
fn liquid_hash(cell: vec3<i32>) -> vec4<f32> {
    let c = bitcast<vec3<u32>>(cell);
    var n = (c.x * 1597334677u) ^ (c.y * 3812015801u) ^ (c.z * 2798796415u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = n ^ (n >> 13u);
    var m = n * 3266489917u;
    m = m ^ (m >> 16u);
    return vec4(f32(n & 65535u), f32(n >> 16u), f32(m & 65535u), f32(m >> 16u)) / 65535.0;
}

// Smooth noise in space, 0 to 1.
fn liquid_noise(q: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(q));
    let f = q - floor(q);
    let u = f * f * (3.0 - 2.0 * f);
    var value = 0.0;
    for (var k = 0; k < 8; k++) {
        let corner = vec3(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let w = mix(1.0 - u, u, vec3<f32>(corner));
        value += w.x * w.y * w.z * liquid_hash(i + corner).x;
    }
    return value;
}

// Noise folded by noise: the slow swirls of something thick being stirred, 0 to 1.
fn liquid_swirl(at: vec3<f32>, time: f32, scale: f32) -> f32 {
    let q = at / scale;
    let slow = 0.05 * time;
    let fold = vec3(
        liquid_noise(0.8 * q + vec3(slow, 3.1, 7.7)),
        liquid_noise(0.8 * q + vec3(11.3, slow, 5.9)),
        liquid_noise(0.8 * q + vec3(19.7, 2.3, -slow)),
    );
    return liquid_noise(q + 3.0 * fold);
}

// How much of the body's own colour shows at `at`, about 1 on average: bright veins between
// darker, deeper cells, `material.water_liquid.z` of the way.
fn liquid_marble(at: vec3<f32>, time: f32, blur: f32) -> f32 {
    let scale = material.water_flow.z;
    let vein = 1.0 - abs(2.0 * liquid_swirl(at, time, scale) - 1.0);
    let sharp = 1.0 - smoothstep(0.3, 1.0, blur / scale);
    return mix(1.0, 0.3 + 1.5 * smoothstep(0.45, 1.0, vein), material.water_liquid.z * sharp);
}

struct LiquidBubble {
    // Out of the bubble's middle along the surface, 0 at the middle and past the rim.
    dome: vec3<f32>,
    // 0 to 1: its thick rim, and its thin skin within.
    rim: f32,
    skin: f32,
}

// The bubble at `at`, of those up to `size` metres wide that sit in a `share` of the cells of
// a lattice as wide: balls that swell where the surface cuts them, burst and rise anew elsewhere.
fn liquid_bubble(at: vec3<f32>, normal: vec3<f32>, time: f32, size: f32, share: f32) -> LiquidBubble {
    var out: LiquidBubble;
    let q = at / size;
    let base = vec3<i32>(floor(q - 0.5));
    var nearest = 1.0;
    for (var k = 0; k < 8; k++) {
        let cell = base + vec3(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let own = liquid_hash(cell);
        let life = time * (0.35 + 0.45 * own.x) + 8.0 * own.y;
        let now = liquid_hash(cell + vec3(57, 113, 29) * i32(floor(life)));
        if (now.w > share) {
            continue;
        }
        let phase = fract(life);
        let middle = vec3<f32>(cell) + 0.5 + 0.45 * (now.xyz - 0.5);
        let radius = 0.5 * (0.4 + 0.6 * own.z) * sqrt(min(phase / 0.8, 1.0));
        let off = q - middle;
        let d = length(off) / max(radius, 1e-3);
        if (d >= nearest) {
            continue;
        }
        nearest = d;
        // Burst: its skin is gone at once, its rim sinks back.
        let whole = 1.0 - smoothstep(0.8, 0.84, phase);
        let left = 1.0 - smoothstep(0.84, 1.0, phase);
        let along = off - normal * dot(off, normal);
        out.dome = along / max(radius, 1e-3) * d * d * mix(0.4 * left, 1.0, whole)
            * (1.0 - smoothstep(0.94, 1.0, d));
        out.rim = smoothstep(0.66, 0.92, d) * (1.0 - smoothstep(0.92, 1.0, d)) * left;
        out.skin = (1.0 - smoothstep(0.7, 0.95, d)) * whole;
    }
    return out;
}

// The colours of light that a skin of oil a few hundred nanometres thin throws back, in bands
// that wander with its thickness and with the angle it is seen at.
fn liquid_sheen(at: vec3<f32>, time: f32, NdotV: f32) -> vec3<f32> {
    let scale = 1.4 * material.water_flow.z;
    let thick = liquid_swirl(at, 1.6 * time, scale);
    let patches = smoothstep(0.38, 0.75, liquid_noise(at / (2.2 * scale) + vec3(5.3, 0.03 * time, 1.9)));
    // In micrometres there and back, over the wavelength of each colour.
    let way = (0.2 + 2.6 * thick) * (0.55 + 0.45 * NdotV);
    let bands = 0.5 - 0.5 * cos(6.283185307 * way / vec3(0.65, 0.53, 0.44));
    // The hue alone: what all colours share would turn black oil to milk. Thicker, more orders
    // overlap and the hue is lost. Brighter at a glance, as any reflection.
    let hue = bands - min(bands.r, min(bands.g, bands.b));
    return patches * exp(-0.35 * way) * hue * (0.35 + 0.65 * (1.0 - NdotV));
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
    let time = frame.disks.z;

    // The consumer's per-vertex inputs (`WaterMaterial::vertex_inputs`): r the local current as
    // a factor of the material's, g the foam the vertex allows; a is the fallback depth's.
    let inputs = u32(material.water_params.z + 0.5);
    let vertex_inputs = (inputs & 1u) != 0u;
    // The surface of a moving body of liquid (`WaterMaterial::vertex_thickness`): b its thickness.
    let bounded = (inputs & 2u) != 0u;
    let speed = select(1.0, max(in.color.r, 0.0), vertex_inputs);
    let foam_allowed = select(1.0, max(in.color.g, 0.0), vertex_inputs);
    let local_flow = vertex_inputs && water_effect(WATER_LOCAL_FLOW);

    let to_eye = frame.eye.xyz - in.world;
    let distance = length(to_eye);
    let V = to_eye / distance;
    let NdotV_geometric = max(dot(world_normal, V), 1e-4);

    // What is behind the surface, and how deep the water is there: the view ray's length through
    // it to the bed, or the fallback depth where nothing is drawn behind.
    let pixel = vec2<i32>(in.clip.xy);
    let behind = water_behind(pixel, in.clip.z);
    // Behind a bounded body the sky is seen through it as anything else is.
    let has_bed = behind >= 0.0 || bounded;
    var thickness = distance * max(behind, 0.0);
    var past_edge = false;
    if (bounded) {
        let most = max(in.color.b, 0.0) / max(NdotV_geometric, 0.2);
        // A film (alpha 0) lies on what is behind it: past the edge of a step there is none.
        past_edge = in.color.a < 0.5
            && (behind < 0.0 || thickness * NdotV_geometric > in.color.b + WATER_FILM_GAP);
        thickness = select(most, min(thickness, most), behind >= 0.0);
    }
    let depth = select(material.water_params.x * in.color.a, thickness * NdotV_geometric, has_bed);
    // Its screen derivatives, here in uniform control flow, for the foam's reach from the shore.
    let depth_dx = dpdx(depth);
    let depth_dy = dpdy(depth);
    if (past_edge) {
        discard;
    }
    // The pipelines draw both faces (#230); without a water volume a single-sided surface's
    // underside draws nothing, as when it was culled.
    let from_below = !is_front && frame.water_min.w > 0.5;
    if (!is_front && !from_below && (material.flags & MATERIAL_DOUBLE_SIDED) == 0u) {
        discard;
    }

    var ripples = water_ripples(p, time, footprint, select(-1.0, speed, local_flow));
    var roughening = ripples.z * material.water_absorption.w;
    if (water_effect(WATER_WAVES) && material.water_waves.x > 0.0) {
        let waves = water_waves(p, time, footprint);
        // Waves die out where the water thins to nothing at a shore or a stone.
        let calm = smoothstep(0.005, 0.06, depth);
        ripples = vec3(ripples.xy + waves.xy * calm, ripples.z);
        roughening += waves.z * calm;
    }
    var N = normalize(world_normal - (ripples.x * grad_u + ripples.y * grad_v));
    // What a film of thick liquid does by itself (`liquid_bubble`, `liquid_marble`, `liquid_sheen`).
    let film = bounded && in.color.a < 0.5 && water_effect(WATER_FOAM);
    let blur = max(length(dp_dx), length(dp_dy));
    var rim = 0.0;
    var skin = 0.0;
    var marble = 1.0;
    if (film && material.water_liquid.x > 0.0) {
        let size = material.water_liquid.y;
        // Fewer where it runs down a wall.
        let share = material.water_liquid.x * mix(0.35, 1.0, abs(world_normal.y));
        var bubble = liquid_bubble(in.world, world_normal, time, size, share);
        let small = liquid_bubble(in.world + 7.3, world_normal, time, 0.42 * size, share);
        if (small.rim + small.skin > bubble.rim + bubble.skin) {
            bubble = small;
        }
        let sharp = 1.0 - smoothstep(0.1, 0.4, blur / size);
        N = normalize(N + 0.9 * sharp * bubble.dome);
        rim = sharp * bubble.rim;
        skin = sharp * bubble.skin;
    }
    if (film && material.water_liquid.z > 0.0) {
        marble = liquid_marble(in.world, time, blur);
    }
    let NdotV = max(dot(N, V), 1e-4);
    if (from_below) {
        return vec4(water_from_below(in, N, world_normal, NdotV), 1.0);
    }

    var path: f32;
    var bed = vec3(0.0);
    if (has_bed) {
        path = thickness * (1.0 + NdotV_geometric);
        // Modest refraction: the ripples bend the view of the bed by up to a metre of water's
        // worth; a bent lookup that lands in front of the surface keeps the straight one.
        let size = vec2<f32>(textureDimensions(water_scene_color));
        var at = in.clip.xy;
        // A body in the air is a lens: its own shape bends the view, not its ripples alone.
        let flat_normal = select(world_normal, vec3(0.0), bounded && in.color.a > 0.5);
        let bend = (frame.view_from_world * vec4(N - flat_normal, 0.0)).xy;
        let offset = vec2(bend.x, -bend.y) * material.water_params.y * min(thickness, 1.0) * size.y;
        let bent = clamp(in.clip.xy + offset, vec2(0.5), size - 0.5);
        let bent_depth = textureLoad(water_scene_depth, vec2<i32>(bent), 0);
        if ((bent_depth > 0.0 || bounded) && bent_depth <= in.clip.z) {
            at = bent;
        }
        bed = textureLoad(water_scene_color, vec2<i32>(at), 0).rgb;

        // Caustics: the sunlight reaching the bed point, refracted at the flat surface, focused
        // into a moving network by the ripples above it. They move light around (zero mean), only
        // where the sun reaches the bed (its shadow there), fading in over the first centimetres
        // of water and out with depth, where the focus blurs.
        let L = frame.direction_to_light.xyz;
        if (water_effect(WATER_CAUSTICS) && material.water_effects.z > 0.0 && frame.flags.z > 0.5
            && dot(L, world_normal) > 0.0) {
            let bed_point = in.world - V * thickness;
            let down = refract(-L, world_normal, 1.0 / WATER_IOR);
            let entry = bed_point - down * (depth / max(-dot(down, world_normal), 0.05));
            let d = entry - in.world;
            let c = p + vec2(dot(d, grad_u), dot(d, grad_v));
            let cell = material.water_effects.w;
            let lines = water_caustic_lines(c, time, footprint);
            var sun = smoothstep(0.02, 0.3, dot(L, world_normal));
            if (frame.flags.y > 0.5) {
                sun *= sun_shadow(bed_point, world_normal);
            }
            if (cloud_shadows_on()) {
                sun *= cloud_shadow(bed_point);
            }
            let fade = smoothstep(0.01, 0.08, depth) * (1.0 - smoothstep(4.0 * cell, 12.0 * cell, depth));
            bed *= max(1.0 + material.water_effects.z * sun * fade * (lines / WATER_CAUSTIC_MEAN - 1.0), 0.0);
        }
    } else {
        path = depth / NdotV_geometric + depth;
    }
    let transmittance = exp(-material.water_absorption.xyz * path);

    var foam = 0.0;
    if (water_effect(WATER_FOAM) && material.water_effects.x > 0.0) {
        let reach = water_foam_reach(depth, depth_dx, depth_dy, dp_dx, dp_dy);
        foam = water_foam(p, time, footprint, depth, reach, material.water_flow.xy * speed, foam_allowed);
    }

    // The surface: the lit BRDF with water's F0, its roughness raised by the ripples filtered
    // out, over the water body's diffuse scattering in proportion to the light it absorbed;
    // foam is a rough, white diffuse layer over the share it covers.
    var m: MaterialSample;
    var body = material.water_scattering.rgb * (1.0 - transmittance) * marble;
    body += 0.8 * rim * (material.water_scattering.rgb + 0.12);
    if (film && material.water_liquid.w > 0.0) {
        body += 0.9 * material.water_liquid.w * liquid_sheen(in.world, time, NdotV);
    }
    m.base_color = vec4(mix(body, vec3(WATER_FOAM_ALBEDO), foam), 1.0);
    m.emissive = material.emissive.rgb * (1.0 - transmittance) * (1.0 - foam)
        * marble * (1.0 + 0.8 * skin + 1.8 * rim);
    m.metallic = 0.0;
    m.perceptual_roughness = mix(
        min(material.perceptual_roughness + roughening * 1.5, 1.0),
        WATER_FOAM_ROUGHNESS,
        foam,
    );
    m.reflectance = WATER_REFLECTANCE;
    m.diffuse_occlusion = 1.0;
    // Emission is exposed like the rest and left to the caller, as in `lit_fs`.
    let surface = lit_radiance(in, world_normal, N, m) + m.emissive * frame.flags.x;

    // The bed seen through the surface: what the surface does not reflect or the foam cover,
    // attenuated. It is already fogged to its own distance, so fog adds only over the share the
    // water covers.
    let fresnel = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - NdotV, 5.0);
    let through = (1.0 - fresnel) * (1.0 - foam) * (1.0 - 0.6 * rim) * transmittance * f32(has_bed);
    // Local reflections (#228): the mirrored scene, where it has something, in place of the
    // environment's reflection the surface took. It is already fogged over its whole path.
    var local: WaterLocalReflection;
    if (frame.water_reflection.z > 0.5) {
        local = water_local_reflection(in, N, world_normal, V, NdotV, m.perceptual_roughness, foam);
    }
    if (fog_on()) {
        let fog_alone = apply_fog(vec3(0.0), in.world);
        let fogged = apply_fog(surface, in.world) + through * (bed - fog_alone)
            + local.image - (apply_fog(local.environment, in.world) - fog_alone);
        return vec4(fogged, 1.0);
    }
    return vec4(surface + through * bed + local.image - local.environment, 1.0);
}

// ---------------------------------------------------------------- local reflections (#228)
//
// The mirrored scene of the plane nearest the fragment (`renderer/reflection.rs`), drawn from
// the camera's own view through the mirror, so the fragment finds it at its own screen position,
// bent by the ripples' tilt and blurred a little with the roughness. Its alpha is how much of
// the pixel the mirrored scene covers (0 where it saw only sky): there the environment's
// specular reflection, which `lit_radiance` added, is taken out again, weighted the same way
// (water's F0 and the split-sum terms at the surface's roughness), and the mirrored scene put in.

@group(1) @binding(14) var water_reflection_texture: texture_2d_array<f32>;
@group(1) @binding(15) var water_reflection_sampler: sampler;

// How far the ripples' tilt moves the reflection lookup, per unit of view-space tilt, as a share
// of the frame.
const WATER_REFLECTION_BEND: f32 = 0.06;

struct WaterLocalReflection {
    // The mirrored scene's light the surface reflects (exposed, fogged).
    image: vec3<f32>,
    // The environment's reflection it replaces (exposed, unfogged).
    environment: vec3<f32>,
}

fn water_local_reflection(
    in: VertexOut,
    N: vec3<f32>,
    world_normal: vec3<f32>,
    V: vec3<f32>,
    NdotV: f32,
    perceptual_roughness: f32,
    foam: f32,
) -> WaterLocalReflection {
    var out: WaterLocalReflection;
    // The nearest plane within the tolerance.
    var layer = -1;
    var nearest = frame.water_reflection.w;
    let count = i32(frame.water_reflection.z + 0.5);
    for (var i = 0; i < count; i++) {
        let d = abs(in.world.y - frame.water_reflection_heights[i]);
        if (d <= nearest) {
            nearest = d;
            layer = i;
        }
    }
    if (layer < 0) {
        return out;
    }
    let size = vec2<f32>(textureDimensions(water_scene_color));
    let bend = (frame.view_from_world * vec4(N - world_normal, 0.0)).xy;
    let uv = clamp(
        in.clip.xy / size + vec2(bend.x, -bend.y) * WATER_REFLECTION_BEND,
        vec2(0.0),
        vec2(1.0),
    );
    // Five taps, spread with the roughness (a calm surface: one texel of the target).
    let spread = (1.0 + 40.0 * perceptual_roughness * perceptual_roughness)
        / vec2<f32>(textureDimensions(water_reflection_texture));
    var image = 0.4 * textureSampleLevel(water_reflection_texture, water_reflection_sampler, uv, layer, 0.0);
    for (var t = 0; t < 4; t++) {
        let corner = vec2(f32(t & 1), f32(t >> 1u)) * 2.0 - 1.0;
        image += 0.15 * textureSampleLevel(
            water_reflection_texture, water_reflection_sampler, uv + corner * spread, layer, 0.0);
    }
    if (image.a <= 0.0) {
        return out;
    }
    let weight = env_brdf_approx(vec3(WATER_F0), F_AB(perceptual_roughness, NdotV)) * (1.0 - foam);
    var environment = vec3(0.0);
    if (frame.environment.z > 0.5) {
        var R = reflect(-V, N);
        R.z = -R.z;
        environment = textureSampleLevel(
            specular_environment_map, environment_map_sampler, R,
            perceptual_roughness * frame.environment.y).rgb
            * frame.environment.x * frame.flags.x;
    }
    // The target's colour is the mirrored scene times its coverage (cleared to zero), so the
    // filtered colour is already weighted by the filtered alpha.
    out.image = weight * image.rgb;
    out.environment = weight * image.a * environment;
    return out;
}

// ---------------------------------------------------------------- underwater (#230)
//
// The consumer's water volume (`Viewport::set_water_volume`, `water_volume.wgsl`) seen from
// inside. The `underwater` part of the main pass runs after the opaque draws and the sky and
// before the water part, with the depth attached read-only. Where the device has dual-source
// blending it is one fullscreen draw per MSAA sample (`underwater_dual.wgsl`): the frame times the
// water's transmittance along the sample's view ray (from the near plane to its depth, inside the
// box), plus its in-scattered light over what it absorbed, and a thin darkened waterline where
// the near plane meets the surface. Otherwise two draws: the transmittance per sample, then the
// in-scattered light times one minus the pixel's mean transmittance per pixel; both blends are
// linear in the frame, so the resolved pixel is the same. Blended
// draws and particles attenuate themselves (`water_volume_shade`), and the surface seen from
// below composites what is above it (`water_from_below`).

struct UnderwaterVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
    @location(1) @interpolate(perspective, sample) ndc_sample: vec2<f32>,
}

@vertex
fn underwater_vs(@builtin(vertex_index) vertex_index: u32) -> UnderwaterVertex {
    let uv = vec2<f32>(f32(vertex_index >> 1u), f32(vertex_index & 1u)) * 2.0;
    let ndc = uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    return UnderwaterVertex(vec4(ndc, 0.0, 1.0), ndc, ndc);
}

// The view ray through `ndc`, one metre long along the camera's forward axis (the projection's
// scales are the lengths of `clip_from_world`'s first two rows).
fn underwater_ray(ndc: vec2<f32>) -> vec3<f32> {
    let v = frame.view_from_world;
    let c = frame.clip_from_world;
    let right = vec3(v[0].x, v[1].x, v[2].x);
    let up = vec3(v[0].y, v[1].y, v[2].y);
    let sx = length(vec3(c[0].x, c[1].x, c[2].x));
    let sy = length(vec3(c[0].y, c[1].y, c[2].y));
    return frame.camera_forward.xyz + right * (ndc.x / sx) + up * (ndc.y / sy);
}

// Where along `ray` from the near-plane point `origin` it runs inside the volume, up to the
// scene depth `depth` (reverse Z; 0, the sky, is followed far).
fn underwater_span(origin: vec3<f32>, ray: vec3<f32>, depth: f32) -> vec2<f32> {
    let near = frame.water_max.w;
    let len = length(ray);
    let reach = select(WATER_VOLUME_FAR, len * (near / max(depth, 1e-30) - near), depth > 0.0);
    return water_box_span(origin, ray / len, reach, frame.water_min.xyz, frame.water_max.xyz);
}

// The waterline: how much a thin line where the near plane meets the surface darkens the frame
// (about 0.2 % of the frame height wide), from the near-plane point's height over the surface
// in pixels.
fn underwater_waterline(origin: vec3<f32>) -> f32 {
    if (any(origin.xz < frame.water_min.xz) || any(origin.xz > frame.water_max.xz)) {
        return 1.0;
    }
    let v = frame.view_from_world;
    let c = frame.clip_from_world;
    let size = vec2<f32>(textureDimensions(water_scene_depth));
    let sx = length(vec3(c[0].x, c[1].x, c[2].x));
    let sy = length(vec3(c[0].y, c[1].y, c[2].y));
    // d(origin.y) per pixel across and down the frame.
    let per_pixel = frame.water_max.w * length(vec2(v[1].x / sx * 2.0 / size.x, v[1].y / sy * 2.0 / size.y));
    let pixels = abs(origin.y - frame.water_max.y) / max(per_pixel, 1e-9);
    let line = 1.0 - smoothstep(0.0, max(1.5, 0.002 * size.y), pixels);
    return 1.0 - 0.5 * line;
}

// The first draw (per sample): the frame times the transmittance, and the waterline.
@fragment
fn underwater_transmit_fs(in: UnderwaterVertex, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let ray = underwater_ray(in.ndc_sample);
    let origin = frame.eye.xyz + ray * frame.water_max.w;
    var t = vec3(1.0);
    if (water_box_contains(origin, frame.water_min.xyz, frame.water_max.xyz)) {
        let depth = textureLoad(water_scene_depth, vec2<i32>(in.position.xy), i32(sample));
        let span = underwater_span(origin, ray, depth);
        t = exp(-frame.water_absorption.xyz * (span.y - span.x));
    }
    return vec4(t * underwater_waterline(origin), 1.0);
}

// The second draw (per pixel): the in-scattered light over what the water absorbed, taken
// halfway along the first sample's way through the water.
@fragment
fn underwater_scatter_fs(in: UnderwaterVertex) -> @location(0) vec4<f32> {
    let ray = underwater_ray(in.ndc);
    let origin = frame.eye.xyz + ray * frame.water_max.w;
    if (!water_box_contains(origin, frame.water_min.xyz, frame.water_max.xyz)) {
        discard;
    }
    let pixel = vec2<i32>(in.position.xy);
    let samples = i32(textureNumSamples(water_scene_depth));
    var t = vec3(0.0);
    var first = vec2(0.0);
    for (var s = 0; s < samples; s++) {
        let span = underwater_span(origin, ray, textureLoad(water_scene_depth, pixel, s));
        if (s == 0) {
            first = span;
        }
        t += exp(-frame.water_absorption.xyz * (span.y - span.x));
    }
    t /= f32(samples);
    var sight: WaterSight;
    sight.enter = first.x;
    sight.length = first.y - first.x;
    let at = water_scatter_point(origin, origin + ray, sight);
    return vec4(water_inscattering(at) * (1.0 - t), 0.0);
}

// The surface seen from inside the volume: what is above it (already attenuated by the water up
// to the surface by the underwater part) through its Fresnel transmission, none beyond the
// critical angle where it mirrors the water body, the rest deep water's colour at the surface,
// attenuated on its way to the eye like all else in the water: far off it is the colour of the
// water before it, so no line shows where a bed ends. The ripples bend the view through it as they
// bend the view of the bed from above; a bent lookup that lands in front of the surface keeps
// the straight one.
fn water_from_below(in: VertexOut, N: vec3<f32>, world_normal: vec3<f32>, NdotV: f32) -> vec3<f32> {
    let fresnel = water_surface_fresnel(NdotV, true);
    let size = vec2<f32>(textureDimensions(water_scene_color));
    var at = in.clip.xy;
    let bend = (frame.view_from_world * vec4(N - world_normal, 0.0)).xy;
    let offset = vec2(bend.x, -bend.y) * material.water_params.y * size.y;
    let bent = clamp(in.clip.xy + offset, vec2(0.5), size - 0.5);
    if (textureLoad(water_scene_depth, vec2<i32>(bent), 0) <= in.clip.z) {
        at = bent;
    }
    let above = textureLoad(water_scene_color, vec2<i32>(at), 0).rgb;
    let origin = water_view_origin(in.world);
    let sight = water_sight(
        origin, in.world, frame.water_min.xyz, frame.water_max.xyz, frame.water_absorption.xyz);
    let between = water_inscattering(water_scatter_point(origin, in.world, sight));
    let mirrored = mix(between, water_inscattering(in.world), sight.transmittance);
    return (1.0 - fresnel) * above + fresnel * mirrored;
}
