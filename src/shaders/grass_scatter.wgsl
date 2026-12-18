// The scatter's placement (#368, `grass/scatter.rs`, `renderer/scatter.rs`): one thread per
// candidate plant of a scatter job (a tile's square, a scatter species and a lattice level), the
// GPU twin of `grass::scatter`. A kept plant inside the frustum is turned, leaned and scaled and
// written as an instance row of each part of its level (and of the next while they cross-fade),
// with its tint and dither fade (#277), in the lit pass's layout; each part's list gathers its
// rows' indices and counts them into its indexed indirect draw. Over the capacity the plants thin
// evenly as the blades do (#365): `scatter` counts its rows by the share of thinning that would
// still keep them, `scatter_resolve` picks the share that fits, and the next frame keeps it
// (placed again at once when it ran out of room). The module is `lit.wgsl`'s `sampling-hash` and
// `wind-gust` blocks, `grass_common.wgsl`, then this file.

struct ScatterSpecies {
    // x: cell (m), y: drift size (m), z: drifting, w: lushness.
    placement: vec4<f32>,
    // x, y: smallest and largest scale, z: sink (m), w: align.
    shape: vec4<f32>,
    // x: tilt (rad), y: variation, z: near (m), w: distance (m).
    look: vec4<f32>,
    // rgb: tint, a: the share of its channel's coverage it grows in.
    tint: vec4<f32>,
    // xyz: its levels' bounds' centre (mesh frame, m), w: their radius (m).
    bounds: vec4<f32>,
    // Each level's switch distance (m).
    levels: vec4<f32>,
    // Each level's first list, and its parts << 16.
    draws: vec4<u32>,
    // x: scatter channel, y: grass species it gathers in (GRASS_SPECIES: none), z: levels, w: the parts'
    // tangents, bit `level · 8 + part`.
    ids: vec4<u32>,
}

// `lit.wgsl`'s `Instance`.
struct Instance {
    world_from_local: mat4x4<f32>,
    normal_from_local: array<vec4<f32>, 3>,
    flags: vec4<u32>,
}

// As `GrassThin` (#365), for one list of every plant's rows; then the draws.
const SCATTER_BINS: u32 = 768u;
const SCATTER_PER_OCTAVE: f32 = 64.0;
const SCATTER_MARGIN: u32 = 2u;

struct ScatterState {
    // 1 in the re-place, 0 in the first pass.
    redo: u32,
    // 1 when the first pass ran out of room.
    overflow: atomic<u32>,
    // The bin the plants are kept from (0: every plant), set by `scatter_resolve` for the re-place
    // and the next frame; the bin this frame's were kept from.
    cut: u32,
    applied: u32,
    // The rows written.
    rows: atomic<u32>,
    reserved: array<u32, 3>,
    // This frame's rows per bin.
    hist: array<atomic<u32>, 768>,
    // Per list, its indexed indirect draw: `index_count, instance_count, first_index,
    // base_vertex, first_instance`.
    args: array<atomic<u32>>,
}

@group(1) @binding(0) var<uniform> scatter_species: array<ScatterSpecies, 16>;
@group(1) @binding(1) var<storage, read_write> scatter_rows: array<Instance>;
// Under temporal anti-aliasing (#356): each row's model matrix the frame before (the same: a
// plant stands still; its wind moves it in the vertex stage).
@group(1) @binding(2) var<storage, read_write> scatter_previous: array<mat4x4<f32>>;
// Per list, from `list · capacity`, the rows it draws.
@group(1) @binding(3) var<storage, read_write> scatter_visible: array<u32>;
@group(1) @binding(4) var<storage, read_write> state: ScatterState;

const SALT_SCATTER: u32 = 0x85ebca6bu;
const SALT_DRIFT: u32 = 0xc2b2ae35u;
const SALT_DRIFT_TRAITS: u32 = 0x7feb352du;
const SALT_PLANT: u32 = 0x846ca68bu;
const SALT_TILT: u32 = 0x9e3779b1u;
const SCATTER_TAU: f32 = 6.283185307179586;

fn scatter_salt(s: u32, stream: u32) -> u32 {
    return ((s + 1u) * SALT_SCATTER) ^ stream;
}

struct Voronoi {
    d2: f32,
    cell: vec2<i32>,
}

// `scatter::voronoi`: the nearest of the 3 × 3 jittered centres around `q`'s cell.
fn voronoi(q: vec2<f32>, salt: u32) -> Voronoi {
    let qc = vec2<i32>(floor(q));
    var best: Voronoi;
    best.d2 = 3.0e38;
    best.cell = vec2<i32>(0);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dx = -1; dx <= 1; dx++) {
            let k = qc + vec2(dx, dz);
            let h = sampling_hash3(k, salt);
            let c = vec2(f32(k.x) + h.x, f32(k.y) + h.y);
            let d = dot(q - c, q - c);
            if (d < best.d2) {
                best.d2 = d;
                best.cell = k;
            }
        }
    }
    return best;
}

// `scatter::lushness`: how lush grass species `g` grows at `p`, about 1 on average where it is
// full.
fn lushness(tile: GrassTile, at: Located, g: u32, p: vec2<f32>) -> f32 {
    var cov = tile_coverage(tile, at, g);
    if (cov <= 0.0) {
        return 0.0;
    }
    let gs = species[g];
    let edge_noise = gs.surface.w;
    let edge = wind_noise(p / 1.3, species_salt(g, SALT_EDGE));
    cov = clamp((cov - 0.5) * (1.0 + 2.0 * edge_noise) + 0.5 + edge_noise * (edge - 0.5), 0.0, 1.0);
    let clumping = gs.heights.w;
    let v = voronoi(p / gs.heights.z, species_salt(g, SALT_CLUMP));
    let t = sampling_hash3(v.cell, species_salt(g, SALT_CLUMP_TRAITS));
    let tuft = 1.0 - 0.5 * clumping * min(v.d2, 1.0);
    return clump_cover(cov, t.z, v.d2, gs.root_color.w) * tuft * 2.0 * smoothstep(0.2, 0.8, t.x);
}

// `scatter::basis`: the rotation taking +y to the unit `up` the shortest way.
fn scatter_basis(up: vec3<f32>) -> mat3x3<f32> {
    let k = 1.0 / (1.0 + up.y);
    return mat3x3(
        vec3(1.0 - k * up.x * up.x, -up.x, -k * up.x * up.z),
        up,
        vec3(-k * up.x * up.z, -up.z, 1.0 - k * up.z * up.z),
    );
}

// `Appearance::fade_bits`.
fn fade_bits(fade: f32) -> u32 {
    return u32(i32(floor(clamp(fade, -1.0, 1.0) * 32767.0)) + 32768);
}

// Appends the rows of `level`'s parts at `fade` from row `base` on.
fn write_level(
    sp: ScatterSpecies,
    level: u32,
    fade: f32,
    base: u32,
    model: mat4x4<f32>,
    normal: mat3x3<f32>,
    tint: vec3<f32>,
) {
    let packed = sp.draws[level];
    let first = packed & 0xffffu;
    let parts = packed >> 16u;
    let capacity = gf.scatter.z;
    var row: Instance;
    row.world_from_local = model;
    row.normal_from_local = array<vec4<f32>, 3>(
        vec4(normal[0], tint.x),
        vec4(normal[1], tint.y),
        vec4(normal[2], tint.z),
    );
    for (var p = 0u; p < parts; p++) {
        let tangents = (sp.ids.w >> (level * 8u + p)) & 1u;
        row.flags = vec4(tangents, fade_bits(fade) << 16u, 0u, 0u);
        let index = base + p;
        scatter_rows[index] = row;
        if (gf.scatter_groups.z != 0u) {
            scatter_previous[index] = model;
        }
        let list = first + p;
        let slot = atomicAdd(&state.args[5u * list + 1u], 1u);
        scatter_visible[list * capacity + slot] = index;
    }
}

@compute @workgroup_size(64)
fn scatter(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let group = wid.x + wid.y * 65535u;
    if (gf.scatter.y <= gf.scatter.x) {
        return;
    }
    let job = jobs[find_job(group, gf.scatter.x, gf.scatter.y)];
    let k = (group - job.first_group) * 64u + lid;
    if (k >= job.count.x * job.count.y) {
        return;
    }
    // `LevelBlocks::cell`.
    let b = job.start + vec2<i32>(vec2(k % job.count.x, k / job.count.x));
    if (job.level < GRASS_TOP && (b.x & 1) == 0 && (b.y & 1) == 0) {
        return;
    }
    let cell = b << vec2<u32>(job.level);
    let si = job.species;
    let sp = scatter_species[si];
    let tile = tiles[job.tile];
    if (tile.scatter.x == 0xffffffffu) {
        return;
    }

    // `scatter::candidate`.
    let c = sp.placement.x;
    let block = f32(1u << job.level);
    let u = sampling_hash3(cell, scatter_salt(si, SALT_CANDIDATE));
    let p = vec2((f32(cell.x) + u.x * block) * c, (f32(cell.y) + u.y * block) * c);
    let r = job.rect;
    if (p.x < r.x || p.y < r.y || p.x >= r.z || p.y >= r.w) {
        return;
    }
    let at = locate(tile, p);
    let channel = sp.ids.x;
    let a = f32((tile_data[tile.scatter.x + at.base] >> (8u * channel)) & 255u) / 255.0;
    let bb = f32((tile_data[tile.scatter.x + at.base + 1u] >> (8u * channel)) & 255u) / 255.0;
    let cc = f32((tile_data[tile.scatter.x + at.base + at.n] >> (8u * channel)) & 255u) / 255.0;
    let dd = f32((tile_data[tile.scatter.x + at.base + at.n + 1u] >> (8u * channel)) & 255u) / 255.0;
    let bottom = a + (bb - a) * at.f.x;
    let top = cc + (dd - cc) * at.f.x;
    let cov = (bottom + (top - bottom) * at.f.y) * sp.tint.a;
    if (cov <= 0.0) {
        return;
    }
    // Cheap rejections first: a rank above what full coverage would keep at this distance, and
    // the frustum with the largest placement; neither drops a plant the exact test keeps.
    let ground = vec3(p.x, tile_height(tile, at), p.y);
    let d = length(ground - gf.eye.xyz);
    let share = clamp(gf.scatter_view.x, 0.0, 1.0);
    let near = sp.look.z;
    let reach_end = min(sp.look.w, gf.view.y);
    let rr = near / max(d, 1e-3);
    let fall = rr * rr * (1.0 - smoothstep(0.75 * reach_end, reach_end, d));
    let g = grass_rank(job.level, u.z);
    if (g > min(share, share * fall)) {
        return;
    }
    let largest = max(sp.shape.x, sp.shape.y);
    if (!in_frustum(ground, (length(sp.bounds.xyz) + sp.bounds.w) * largest + 0.05)) {
        return;
    }
    // Drifts: coverage picks whole drifts (#340's clumps).
    let v = voronoi(p / sp.placement.y, scatter_salt(si, SALT_DRIFT));
    let t = sampling_hash3(v.cell, scatter_salt(si, SALT_DRIFT_TRAITS));
    var cover = clump_cover(cov, t.z, v.d2, min(2.0 * sp.placement.z, 1.0));
    // A grass species the world has not set (its row all zero: a set one has a clump size) is
    // none, as in `scatter::candidate`.
    if (sp.ids.y < GRASS_SPECIES && species[sp.ids.y].heights.z > 0.0) {
        cover *= 1.0 + sp.placement.w * (lushness(tile, at, sp.ids.y, p) - 1.0);
    }
    cover = clamp(cover, 0.0, 1.0);
    let keep = cover * share;
    var reach = keep * fall;
    var threshold = min(keep, reach);
    if (g > threshold) {
        return;
    }

    // Over the capacity (#365): the first pass counts the plant's rows in its bin, the re-place
    // runs only when it ran out of room. Thinned to a share, the plants of the bins from the cut
    // are kept, dithered as that lower a density dithers them.
    let bin = u32(clamp(
        -log2(max(g / threshold, 1e-30)) * SCATTER_PER_OCTAVE,
        0.0,
        f32(SCATTER_BINS - 1u),
    ));
    // Its bin counts the plant as the full density shows it, whether a cut is in force or not
    // (as the blades' bins do): a cut that counted only what it kept would see room for every
    // plant, lift itself and place twice again the frame after.
    let uncut = smoothstep(0.0, 1.0, (reach - g) / max(0.25 * g, 1e-12));
    let cut = state.cut;
    if (cut != 0u) {
        reach *= exp2(-f32(cut) / SCATTER_PER_OCTAVE);
    }
    let visibility = smoothstep(0.0, 1.0, (reach - g) / max(0.25 * g, 1e-12));

    // Its placement: a turn, the ground's slope by `align` and a lean of its own, a scale.
    let bh = sampling_hash3(cell, scatter_salt(si, SALT_PLANT));
    let w = sampling_hash3(cell, scatter_salt(si, SALT_TILT));
    let yaw = bh.x * SCATTER_TAU;
    let scale = sp.shape.x + (sp.shape.y - sp.shape.x) * bh.y;
    let n = tile_normal(tile, at);
    let lean = sp.look.x * w.x;
    let towards = w.y * SCATTER_TAU;
    let up = normalize(mix(vec3(0.0, 1.0, 0.0), n, sp.shape.w)
        + sin(lean) * vec3(cos(towards), 0.0, sin(towards)));
    let turn = mat3x3(
        vec3(cos(yaw), 0.0, -sin(yaw)),
        vec3(0.0, 1.0, 0.0),
        vec3(sin(yaw), 0.0, cos(yaw)),
    );
    let rotation = scatter_basis(up) * turn;
    let origin = ground - up * (sp.shape.z * scale);
    if (!in_frustum(origin + rotation * (sp.bounds.xyz * scale), sp.bounds.w * scale + 0.05)) {
        return;
    }
    let bright = 1.0 + 0.3 * sp.look.y * (2.0 * w.z - 1.0);
    let warm = sp.look.y * (t.x - 0.5);
    let tint = sp.tint.rgb * vec3(bright * (1.0 + 0.1 * warm), bright, bright * (1.0 - 0.12 * warm));
    // Its level, cross-fading into the next over the last tenth before the switch.
    let last = sp.ids.z - 1u;
    var level = last;
    for (var l = 0u; l < last; l++) {
        if (d < sp.levels[l]) {
            level = l;
            break;
        }
    }
    var blend = 0.0;
    if (level < last) {
        let e = sp.levels[level];
        blend = clamp((d - 0.9 * e) / (0.1 * e), 0.0, 1.0);
    }
    if (state.redo == 0u) {
        var counted = 0u;
        if (uncut * (1.0 - blend) * 32767.0 >= 1.0) {
            counted += sp.draws[level] >> 16u;
        }
        if (uncut * blend * 32767.0 >= 1.0) {
            counted += sp.draws[level + 1u] >> 16u;
        }
        if (counted != 0u) {
            atomicAdd(&state.hist[bin], counted);
        }
    }
    if (bin < cut) {
        return;
    }
    let fade = visibility * (1.0 - blend);
    let next_fade = -visibility * blend;
    let here = abs(fade) * 32767.0 >= 1.0;
    let there = abs(next_fade) * 32767.0 >= 1.0;
    var rows = 0u;
    if (here) {
        rows += sp.draws[level] >> 16u;
    }
    if (there) {
        rows += sp.draws[level + 1u] >> 16u;
    }
    if (rows == 0u) {
        return;
    }
    // Append: rows past the capacity hand theirs back and have `scatter_resolve` thin the
    // plants and place them again.
    let base = atomicAdd(&state.rows, rows);
    if (base + rows > gf.scatter.z) {
        atomicSub(&state.rows, rows);
        atomicOr(&state.overflow, 1u);
        return;
    }
    let model = mat4x4(
        vec4(rotation[0] * scale, 0.0),
        vec4(rotation[1] * scale, 0.0),
        vec4(rotation[2] * scale, 0.0),
        vec4(origin, 1.0),
    );
    let normal = rotation * (1.0 / scale);
    var next = base;
    if (here) {
        write_level(sp, level, fade, next, model, normal, tint);
        next += sp.draws[level] >> 16u;
    }
    if (there) {
        write_level(sp, level + 1u, next_fade, next, model, normal, tint);
    }
}

// `scatter_resolve` (#365's `resolve` for the scatter's one list of rows): one workgroup after
// the first pass, an invocation per three bins.
var<workgroup> scatter_suffix: array<u32, 256>;
var<workgroup> scatter_fit: atomic<u32>;
// The re-place's workgroups along x, y and z, its indirect dispatch: none unless the first pass
// ran out of room.
@group(2) @binding(0) var<storage, read_write> scatter_replace: array<u32, 3>;

@compute @workgroup_size(256)
fn scatter_resolve(@builtin(local_invocation_index) t: u32) {
    let h = vec3(
        atomicLoad(&state.hist[3u * t]),
        atomicLoad(&state.hist[3u * t + 1u]),
        atomicLoad(&state.hist[3u * t + 2u]),
    );
    scatter_suffix[t] = h.x + h.y + h.z;
    if (t == 0u) {
        atomicStore(&scatter_fit, SCATTER_BINS);
    }
    workgroupBarrier();
    for (var o = 1u; o < 256u; o <<= 1u) {
        var v = scatter_suffix[t];
        if (t + o < 256u) {
            v += scatter_suffix[t + o];
        }
        workgroupBarrier();
        scatter_suffix[t] = v;
        workgroupBarrier();
    }
    let capacity = gf.scatter.z;
    var after = 0u;
    if (t + 1u < 256u) {
        after = scatter_suffix[t + 1u];
    }
    var mine = SCATTER_BINS;
    if (after + h.z <= capacity) {
        mine = 3u * t + 2u;
    }
    if (after + h.z + h.y <= capacity) {
        mine = 3u * t + 1u;
    }
    if (after + h.z + h.y + h.x <= capacity) {
        mine = 3u * t;
    }
    atomicMin(&scatter_fit, mine);
    workgroupBarrier();
    let total = scatter_suffix[0];
    let previous = state.cut;
    var cut = 0u;
    if (total > capacity) {
        let fit = clamp(atomicLoad(&scatter_fit), 1u, SCATTER_BINS - 1u);
        cut = min(fit + SCATTER_MARGIN, SCATTER_BINS - 1u);
        if (previous > fit && previous < fit + 2u * SCATTER_MARGIN) {
            cut = previous;
        }
    }
    let redo = atomicLoad(&state.overflow) != 0u && cut != previous;
    // Placed again at the cut: every list starts over.
    if (redo) {
        for (var list = t; list < gf.scatter.w; list += 256u) {
            atomicStore(&state.args[5u * list + 1u], 0u);
        }
    }
    workgroupBarrier();
    if (t == 0u) {
        state.cut = cut;
        state.applied = previous;
        if (redo) {
            state.applied = cut;
            state.redo = 1u;
            atomicStore(&state.rows, 0u);
        }
        scatter_replace[0] = select(0u, gf.scatter_groups.x, redo);
        scatter_replace[1] = select(0u, gf.scatter_groups.y, redo);
        scatter_replace[2] = select(0u, 1u, redo);
    }
}
