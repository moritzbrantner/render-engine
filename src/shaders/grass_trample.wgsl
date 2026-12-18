// The trample map's stamp (#590, `grass/trample.rs`, `renderer/grass.rs`): one thread per texel
// of the map, the GPU twin of `grass::trample_stamp_texel`. The map is a toroidal window around
// the eye (world texel w in slot w mod n): a texel still in last frame's window keeps its value,
// aged by this frame's advance; one new to the window starts at rest. Then the deepest of the
// frame's interactors over its centre stamps it: its push away from the interactor's axis, its
// crush (the height of the interactor's underside above the ground, the deeper of the two while
// the texel was touched within the merge age) and age 0. Ages advance in whole steps of 1/32 s,
// exact in the map's half floats. The blades read the map in `grass.wgsl`.

const TRAMPLE_REST_CRUSH: f32 = 8.0;
const TRAMPLE_REST_AGE: f32 = 32.0;
const TRAMPLE_MERGE_AGE: f32 = 1.0;
const TRAMPLE_INTERACTORS: u32 = 16u;

struct TrampleStamp {
    // xy: this frame's window's first texel (texels from world (0, 0)); zw: the frame before's.
    window: vec4<i32>,
    // x: texels per side, y: interactors, z: 1 when no texel is kept (the map is new).
    counts: vec4<u32>,
    // x: a texel's side (m), y: the ages' advance this frame (s).
    step: vec4<f32>,
    // Per interactor, three rows: its axis' start and radius; its end and the ground's height at
    // the plane's point; that point (x, z) and the ground's slope (dy/dx, dy/dz).
    interactors: array<vec4<f32>, 48>,
}

@group(0) @binding(0) var<uniform> st: TrampleStamp;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var next: texture_storage_2d<rgba16float, write>;

// `a` mod `n`, in [0, n).
fn trample_wrap(a: vec2<i32>, n: i32) -> vec2<i32> {
    return ((a % n) + n) % n;
}

@compute @workgroup_size(8, 8)
fn stamp(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = st.counts.x;
    if (id.x >= n || id.y >= n) {
        return;
    }
    let ni = i32(n);
    let slot = vec2<i32>(id.xy);
    let origin = st.window.xy;
    let w = origin + trample_wrap(slot - origin, ni);
    var texel = vec4(0.0, 0.0, TRAMPLE_REST_CRUSH, TRAMPLE_REST_AGE);
    let before = st.window.zw;
    if (st.counts.z == 0u && all(w >= before) && all(w < before + vec2(ni))) {
        texel = textureLoad(previous, slot, 0);
        texel.w = min(texel.w + st.step.y, TRAMPLE_REST_AGE);
    }
    let p = (vec2<f32>(w) + 0.5) * st.step.x;
    var best = TRAMPLE_REST_CRUSH;
    var push = vec2(0.0);
    var hit = false;
    for (var k = 0u; k < min(st.counts.y, TRAMPLE_INTERACTORS); k++) {
        let a = st.interactors[3u * k];
        let b = st.interactors[3u * k + 1u];
        let g = st.interactors[3u * k + 2u];
        // The axis' point nearest p on the ground plane (an upright axis' lower end).
        let axis = b.xyz - a.xyz;
        let along = dot(axis.xz, axis.xz);
        var t = select(0.0, 1.0, b.y < a.y);
        if (along > 1e-8) {
            t = clamp(dot(p - a.xz, axis.xz) / along, 0.0, 1.0);
        }
        let c = a.xyz + axis * t;
        let off = p - c.xz;
        let d2 = dot(off, off);
        let r2 = a.w * a.w;
        if (d2 >= r2) {
            continue;
        }
        let bottom = c.y - sqrt(r2 - d2);
        let ground = b.w + dot(g.zw, p - g.xy);
        let crush = max(bottom - ground, 0.0);
        if (crush < best) {
            best = crush;
            push = select(vec2(0.0), off / sqrt(d2), d2 > 1e-8);
            hit = true;
        }
    }
    if (hit) {
        if (texel.w < TRAMPLE_MERGE_AGE && texel.z <= best) {
            texel.w = 0.0;
        } else {
            texel = vec4(push, best, 0.0);
        }
    }
    textureStore(next, slot, texel);
}
