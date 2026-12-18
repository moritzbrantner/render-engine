// ---------------------------------------------------------------- grass that reacts to objects (#590)

// The trample variant of the grass blades' draws (`renderer/trample.rs`'s `trample_source`): the
// main pass's module for the blades with this file appended and the bend inserted into
// `grass.wgsl`'s `grass_vertex`, drawn while the viewport has a trample map (`grass/trample.rs`):
// a toroidal window of push (x, z), crush (m above the ground) and age (s) per texel around the
// eye, stamped by the interactors each frame (`grass_trample.wgsl`). Without a map the blades draw
// through `grass.wgsl` as it is. Group 3 from binding 3: the clustered light assignment's module
// holds its clusters in bindings 0 to 2.

struct GrassTrampleView {
    // x, z of the window's corner (m), its side (m), and 1 while any trail is fresh (0: the map
    // is not read, every blade stands as without interactors).
    window: vec4<f32>,
    // Per species: the trail's tint (rgb) and the recovery (s).
    species: array<vec4<f32>, 8>,
}

@group(3) @binding(3) var<uniform> grass_trample_view: GrassTrampleView;
@group(3) @binding(4) var grass_trample_map: texture_2d<f32>;
@group(3) @binding(5) var grass_trample_sampler: sampler;

// `grass::TrampleBend`: the push's direction, the lean it lays the blade at, how much that takes
// over from the blade's own tilt and how flat the blade lies.
struct GrassTrample {
    dir: vec2<f32>,
    lean: f32,
    weight: f32,
    flat: f32,
}

const GRASS_TRAMPLE_TAKE_OVER: f32 = 0.6;

// `grass::trample_bend` at the blade's root (Jahrmann and Wimmer's sphere collision and recovery,
// I3D 2017): laid at acos(crush / h) from upright while fresh, its tip under the interactor's
// underside, rising as its age nears its species' recovery; pushed away from the interactor's
// axis, along its own facing where the pushes cancel. Nothing outside the window.
fn grass_trample_at(root: vec3<f32>, h: f32, facing: vec2<f32>, species: u32) -> GrassTrample {
    var out: GrassTrample;
    out.dir = facing;
    out.lean = 0.0;
    out.weight = 0.0;
    out.flat = 0.0;
    let v = grass_trample_view.window;
    let n = f32(textureDimensions(grass_trample_map).x);
    let local = (root.xz - v.xy) / v.z;
    // A texel's margin, so the bilinear sample never reaches past the window.
    if (any(local < vec2(1.0 / n)) || any(local > vec2(1.0 - 1.0 / n))) {
        return out;
    }
    // World coordinates wrap onto the map (its sampler repeats): texel w is in slot w mod n.
    let s = textureSampleLevel(grass_trample_map, grass_trample_sampler, root.xz / v.z, 0.0);
    let recovery = grass_trample_view.species[species].w;
    let rise = smoothstep(0.0, recovery, s.w);
    let lean = acos(clamp(max(s.z, 0.0) / max(h, 1e-3), 0.0, 1.0)) * (1.0 - rise);
    if (lean <= 0.0) {
        return out;
    }
    let push = s.xy;
    let dir = push + facing * (1.0 - saturate(4.0 * length(push)));
    if (dot(dir, dir) > 1e-8) {
        out.dir = normalize(dir);
    }
    out.lean = lean;
    out.weight = smoothstep(0.0, GRASS_TRAMPLE_TAKE_OVER, lean);
    out.flat = lean / (0.5 * PI);
    return out;
}

// `grass::TrampleBend::tilt`: the blade's tilt bent towards the push.
fn grass_trample_tilt(tilt: vec2<f32>, tr: GrassTrample) -> vec2<f32> {
    if (tr.weight <= 0.0) {
        return tilt;
    }
    return mix(tilt, tr.dir * tr.lean, tr.weight);
}
