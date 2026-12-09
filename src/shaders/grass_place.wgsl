// Grass placement (#298, `grass.rs`, `renderer/grass.rs`): one thread per candidate blade of a
// job (a tile, a species and a lattice level), the GPU twin of `grass::place`. A kept blade
// inside the frustum is shaped for this frame (grown in, widened as its neighbours thin out,
// bent by the wind) and appended to the near or far list, whose instance counts are the grass
// draws' indirect arguments. A list over its capacity thins evenly (#365): `place` counts its
// blades by the share of thinning that would still keep them, `resolve` picks the share that
// fits, and the next frame keeps it (a list that ran out of room is placed again at once). The
// module is this file after `lit.wgsl`'s `sampling-hash` and `wind-gust` blocks.

struct GrassFrame {
    // Frustum planes, inside where dot(xyz, p) + w >= 0: left, right, bottom, top, near.
    planes: array<vec4<f32>, 5>,
    // xyz: the eye, w: `Scene::time` (s).
    eye: vec4<f32>,
    // `GrassView`: near, distance, density, lod distance.
    view: vec4<f32>,
    // The wind (#273): x, z of its direction, strength, gust strength.
    wind: vec4<f32>,
    // x: gust spacing (m), y: gust speed (m/s), z: a pixel's width per metre of distance, w: the
    // frame before's `Scene::time` (s) under temporal anti-aliasing (#356).
    wind_gust: vec4<f32>,
    // x: jobs, y: near capacity, z: far capacity (blades), w: under temporal anti-aliasing (#356)
    // where the far blades' previous tilts start in `previous_tilts` (0 without).
    counts: vec4<u32>,
    // x, y: the placement's workgroups along x and y (the re-place's, #365).
    groups: vec4<u32>,
}

struct GrassSpecies {
    // x: cell (m), y: lean (rad), z: curvature, w: width (m).
    shape: vec4<f32>,
    // x, y: shortest and tallest blade (m), z: clump size (m), w: clumping.
    heights: vec4<f32>,
    root_color: vec4<f32>,
    tip_color: vec4<f32>,
    dry_color: vec4<f32>,
    // x: translucency, y: root occlusion, z: stiffness, w: edge noise.
    surface: vec4<f32>,
    // x: dryness, y: variation, z: perceptual roughness, w: broad blades (#341).
    tone: vec4<f32>,
}

struct GrassTile {
    // x, z of the first sample, size, spacing (m).
    area: vec4<f32>,
    // x: samples per side, y: first height word, z: first coverage word, w: 1 when its cells split
    // along the anti-diagonal (`TileSplit::AntiDiagonal`, #308).
    data: vec4<u32>,
}

struct GrassJob {
    tile: u32,
    species: u32,
    level: u32,
    first_group: u32,
    start: vec2<i32>,
    count: vec2<u32>,
    // The square of the tile it covers, `[xy, zw)` on x and z (m): a tile's squares partition
    // it.
    rect: vec4<f32>,
}

struct GrassBlade {
    root: vec3<f32>,
    // f16 height, f16 width (m).
    size: u32,
    // The facing's angle (unorm16 of a turn) and the canopy it stands in (#341, `canopy_word`).
    facing: u32,
    // snorm16 x, z of the ground normal.
    ground: u32,
    // f16 x, z of the tilt: the lean and the wind's bend (rad) along their directions.
    tilt: u32,
    // species (2 bits), tone (7), blade value (7), dryness (6), lod morph (5), gust (5).
    traits: u32,
}

@group(0) @binding(0) var<uniform> gf: GrassFrame;
@group(0) @binding(1) var<uniform> species: array<GrassSpecies, 4>;
@group(0) @binding(2) var<storage, read> tiles: array<GrassTile>;
@group(0) @binding(3) var<storage, read> tile_data: array<u32>;
@group(0) @binding(4) var<storage, read> jobs: array<GrassJob>;
@group(0) @binding(5) var<storage, read_write> blades: array<GrassBlade>;
// The two indexed indirect draws, near (words 0–4) then far (5–9), `index_count,
// instance_count, first_index, base_vertex, first_instance` each, an instance per batch of
// blades; then the near and far blade counts (10, 11).
@group(0) @binding(6) var<storage, read_write> draws: array<atomic<u32>, 12>;
// Under temporal anti-aliasing (#356): each kept blade's tilt at the frame before's time (f16
// x, z), the near ones from 0, the far ones from `gf.counts.w`, for its motion vectors.
@group(0) @binding(7) var<storage, read_write> previous_tilts: array<u32>;

// Thinning over the capacity (#365), per list (0 near, 1 far). A list keeping the share
// 2^(-c / THIN_PER_OCTAVE) of its blades, as that much lower a density would, keeps the blades
// whose rank is at most that share of their threshold: those of bin c and up, a blade's bin being
// floor(-log2(rank / threshold) · THIN_PER_OCTAVE) (a blade of rank 0 or under a 2^-12 share
// in the last). The same ranks as the distance's thinning, so a list keeps the blades a lower
// density keeps, and a cut kept from frame to frame keeps the same blades.
const THIN_BINS: u32 = 768u;
const THIN_PER_OCTAVE: f32 = 64.0;
// The cut a list over its capacity keeps: this many bins (about 1 % of its blades each) past the
// smallest that fits, so a moving view rarely outgrows the frame before's; and a cut that still
// fits stays while it is within twice that, so a still view's blades stay put.
const THIN_MARGIN: u32 = 2u;

struct GrassThin {
    // The lists the re-place places again (bit 0 near, bit 1 far); 0 in the first pass.
    redo: u32,
    // The lists the first pass ran out of room in.
    overflow: atomic<u32>,
    // Per list, the bin it keeps blades from (0: every blade), set by `resolve` for the re-place
    // and the next frame.
    cut: array<u32, 2>,
    // Per list, the bin this frame's blades were kept from (read back for tools and tests).
    applied: array<u32, 2>,
    reserved: array<u32, 2>,
    // Per list, this frame's blades per bin, near then far (2 × THIN_BINS).
    hist: array<atomic<u32>, 1536>,
}

@group(0) @binding(8) var<storage, read_write> thin: GrassThin;

// The wind's bend of a blade standing at `p` at `time` (#273: the gust field there and the
// blade's own sway and flick, `bh` and `phase` its own), and the gust.
fn blade_bend(p: vec2<f32>, time: f32, bh: vec3<f32>, phase: f32, stiffness: f32) -> vec2<f32> {
    let gust = wind_gust_at(p, time, gf.wind.xy, gf.wind_gust.x, gf.wind_gust.y);
    let strength = gf.wind.z * (1.0 + gf.wind.w * gust);
    let sway = 0.75 + 0.25 * sin(time * 1.3 * (0.8 + 0.4 * bh.z) + phase);
    let flick = 0.08 * sin(time * (3.1 + 1.7 * bh.x) + 2.3 * phase);
    return vec2(strength * (0.55 * sway + flick) / max(stiffness, 0.05), gust);
}

const NEAR_BATCH: u32 = 4096u;
const FAR_BATCH: u32 = 8192u;

const GRASS_TOP: u32 = 4u;
const SALT_SPECIES: u32 = 0x9e3779b9u;
const SALT_CANDIDATE: u32 = 0x1b873593u;
const SALT_BLADE: u32 = 0x2c1b3c6du;
const SALT_CLUMP: u32 = 0x297a2d39u;
const SALT_CLUMP_TRAITS: u32 = 0x6eed0e9du;
const SALT_EDGE: u32 = 0x5bd1e995u;
const SALT_DRY: u32 = 0x68e31da4u;
const SALT_PATCH: u32 = 0x165667b1u;
const SALT_FIELD: u32 = 0x27d4eb2fu;

fn species_salt(s: u32, stream: u32) -> u32 {
    return ((s + 1u) * SALT_SPECIES) ^ stream;
}

// The lattice cell `p` (world x, z) falls in on `tile`, clamped to it, and where in it.
struct Located {
    base: u32,
    n: u32,
    f: vec2<f32>,
}

fn locate(tile: GrassTile, p: vec2<f32>) -> Located {
    let n = tile.data.x;
    let last = f32(n - 2u);
    let local = (p - tile.area.xy) / tile.area.w;
    let c = clamp(floor(local), vec2(0.0), vec2(last));
    var out: Located;
    out.f = clamp(local - c, vec2(0.0), vec2(1.0));
    out.n = n;
    out.base = u32(c.y) * n + u32(c.x);
    return out;
}

fn tile_height(tile: GrassTile, l: Located) -> f32 {
    let o = tile.data.y + l.base;
    let h00 = bitcast<f32>(tile_data[o]);
    let h10 = bitcast<f32>(tile_data[o + 1u]);
    let h01 = bitcast<f32>(tile_data[o + l.n]);
    let h11 = bitcast<f32>(tile_data[o + l.n + 1u]);
    if (tile.data.w == 1u) {
        // From (x + 1, z) to (x, z + 1) (#308).
        if (l.f.x + l.f.y <= 1.0) {
            return h00 + (h10 - h00) * l.f.x + (h01 - h00) * l.f.y;
        }
        return h11 + (h01 - h11) * (1.0 - l.f.x) + (h10 - h11) * (1.0 - l.f.y);
    }
    if (l.f.x >= l.f.y) {
        return h00 + (h10 - h00) * l.f.x + (h11 - h10) * l.f.y;
    }
    return h00 + (h11 - h01) * l.f.x + (h01 - h00) * l.f.y;
}

fn tile_normal(tile: GrassTile, l: Located) -> vec3<f32> {
    let o = tile.data.y + l.base;
    let h00 = bitcast<f32>(tile_data[o]);
    let h10 = bitcast<f32>(tile_data[o + 1u]);
    let h01 = bitcast<f32>(tile_data[o + l.n]);
    let h11 = bitcast<f32>(tile_data[o + l.n + 1u]);
    let s = tile.area.w;
    let dx = ((h10 - h00) * (1.0 - l.f.y) + (h11 - h01) * l.f.y) / s;
    let dz = ((h01 - h00) * (1.0 - l.f.x) + (h11 - h10) * l.f.x) / s;
    return normalize(vec3(-dx, 1.0, -dz));
}

fn coverage_word(tile: GrassTile, k: u32, channel: u32) -> f32 {
    return f32((tile_data[tile.data.z + k] >> (8u * channel)) & 255u) / 255.0;
}

fn tile_coverage(tile: GrassTile, l: Located, channel: u32) -> f32 {
    let a = coverage_word(tile, l.base, channel);
    let b = coverage_word(tile, l.base + 1u, channel);
    let c = coverage_word(tile, l.base + l.n, channel);
    let d = coverage_word(tile, l.base + l.n + 1u, channel);
    let bottom = a + (b - a) * l.f.x;
    let top = c + (d - c) * l.f.x;
    return bottom + (top - bottom) * l.f.y;
}

// `grass::rank`.
fn grass_rank(level: u32, u: f32) -> f32 {
    let top = 1.0 / f32(1u << (2u * min(level, GRASS_TOP)));
    if (level >= GRASS_TOP) {
        return top * u;
    }
    return top * 0.25 * (1.0 + 3.0 * u);
}

// `grass::distance_density`'s parts: the falloff beyond the near distance and the far fade.
fn grass_falloff(d: f32) -> f32 {
    let near = max(gf.view.x, 0.01);
    if (d > near) {
        return (near / d) * (near / d);
    }
    return 1.0;
}

fn grass_fade(d: f32) -> f32 {
    return 1.0 - smoothstep(0.75 * gf.view.y, gf.view.y, d);
}

// The facing word (#341): its angle (unorm16 of a turn) and the canopy it stands in
// (`canopy_word`).
fn grass_facing_word(facing: vec2<f32>, canopy: u32) -> u32 {
    let turn = fract(atan2(facing.y, facing.x) / 6.283185307179586 + 1.0);
    return (u32(turn * 65536.0) & 0xffffu) | (canopy << 16u);
}

// The canopy (#341): its cover (6 bits), the clump's top over 1.6 times the species' tallest
// blade (6) and how far out in the clump (4), rounded.
fn canopy_word(cover: f32, top: f32, edge: f32) -> u32 {
    let c = u32(floor(saturate(cover) * 63.0 + 0.5));
    let t = u32(floor(saturate(top) * 63.0 + 0.5));
    let e = u32(floor(saturate(edge) * 15.0 + 0.5));
    return c | (t << 6u) | (e << 12u);
}

// `grass::clump_depth`, `clump_level` and `clump_cover` (#340).
const CLUMP_RADIAL: f32 = 0.45;
const CLUMP_SOFT: f32 = 0.12;

fn clump_depth(d2: f32) -> f32 {
    return 1.0 - exp(-(3.18 + 3.73 * d2) * d2);
}

fn clump_level(cov: f32) -> f32 {
    let a = 1.0 - CLUMP_RADIAL;
    let b = CLUMP_RADIAL;
    let corner = 0.5 * b / a;
    if (cov <= corner) {
        return sqrt(2.0 * a * b * cov);
    }
    if (cov < 1.0 - corner) {
        return a * cov + 0.5 * b;
    }
    return 1.0 - sqrt(2.0 * a * b * max(1.0 - cov, 0.0));
}

fn clump_cover(cov: f32, clump_rank: f32, d2: f32, clumping: f32) -> f32 {
    if (cov <= 0.0 || cov >= 1.0) {
        return clamp(cov, 0.0, 1.0);
    }
    let v = (1.0 - CLUMP_RADIAL) * clump_rank + CLUMP_RADIAL * clump_depth(d2);
    let soft = CLUMP_SOFT * 4.0 * cov * (1.0 - cov);
    let kept = clamp((clump_level(cov) - v) / max(soft, 1e-6) + 0.5, 0.0, 1.0);
    return cov + (kept - cov) * min(2.0 * clumping, 1.0);
}

fn in_frustum(centre: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < 5u; i++) {
        if (dot(gf.planes[i].xyz, centre) + gf.planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

// The job of workgroup `group`: the last whose first group is not after it.
fn find_job(group: u32) -> u32 {
    var lo = 0u;
    var hi = gf.counts.x;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (jobs[mid].first_group <= group) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

@compute @workgroup_size(64)
fn place(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let group = wid.x + wid.y * 65535u;
    if (gf.counts.x == 0u) {
        return;
    }
    let job = jobs[find_job(group)];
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
    let sp = species[si];
    let tile = tiles[job.tile];

    // `grass::candidate`.
    let c = sp.shape.x;
    let block = f32(1u << job.level);
    let u = sampling_hash3(cell, species_salt(si, SALT_CANDIDATE));
    let p = vec2((f32(cell.x) + u.x * block) * c, (f32(cell.y) + u.y * block) * c);
    let r = job.rect;
    if (p.x < r.x || p.y < r.y || p.x >= r.z || p.y >= r.w) {
        return;
    }
    let at = locate(tile, p);
    var cov = tile_coverage(tile, at, si);
    if (cov <= 0.0) {
        return;
    }
    // Cheap rejections first: ground the edge noise cannot raise above no coverage (`upper`), a
    // rank above the distance's share (a kept clump keeps every blade, #340, and the tuft only
    // lowers it), and the frustum with the tallest blade the species can grow; none drops a blade
    // the exact test keeps.
    let edge_noise = sp.surface.w;
    let root = vec3(p.x, tile_height(tile, at), p.y);
    let d = length(root - gf.eye.xyz);
    let falloff = grass_falloff(d);
    let fade = grass_fade(d);
    let density = clamp(gf.view.z, 0.0, 1.0);
    let g = grass_rank(job.level, u.z);
    let upper = clamp((cov - 0.5) * (1.0 + 2.0 * edge_noise) + 0.5 + 0.5 * edge_noise, 0.0, 1.0);
    if (upper <= 0.0 || g > falloff * fade * density) {
        return;
    }
    let tallest = sp.heights.y * (1.0 + 0.5 * sp.tone.y);
    if (!in_frustum(root + vec3(0.0, 0.5 * tallest, 0.0), 0.6 * tallest + 0.05)) {
        return;
    }
    let edge = wind_noise(p / 1.3, species_salt(si, SALT_EDGE));
    cov = clamp((cov - 0.5) * (1.0 + 2.0 * edge_noise) + 0.5 + edge_noise * (edge - 0.5), 0.0, 1.0);
    let clump_size = sp.heights.z;
    let clumping = sp.heights.w;
    let q = p / clump_size;
    let qc = vec2<i32>(floor(q));
    var best_d = 3.0e38;
    var clump = vec2<i32>(0);
    var centre = vec2(0.0);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dx = -1; dx <= 1; dx++) {
            let kc = qc + vec2(dx, dz);
            let h = sampling_hash3(kc, species_salt(si, SALT_CLUMP));
            let cc = vec2(f32(kc.x) + h.x, f32(kc.y) + h.y);
            let dd = dot(q - cc, q - cc);
            if (dd < best_d) {
                best_d = dd;
                clump = kc;
                centre = cc;
            }
        }
    }
    let edge_share = min(best_d, 1.0);
    let tr = sampling_hash3(clump, species_salt(si, SALT_CLUMP_TRAITS));
    let cover = clump_cover(cov, tr.z, best_d, clumping);
    let tuft = 1.0 - 0.5 * clumping * edge_share;
    let threshold = cover * tuft * falloff * fade * density;
    if (g > threshold) {
        return;
    }
    let bh = sampling_hash3(cell, species_salt(si, SALT_BLADE));
    let height_share = bh.x + (tr.x - bh.x) * clumping;
    let profile = 1.0 - 0.45 * clumping * edge_share;
    let patchy = wind_noise(p / 5.5, species_salt(si, SALT_PATCH));
    // Clumps differ in height (#341); the canopy's top is its clump's centre.
    let scale = (1.0 + 0.8 * clumping * (tr.x - 0.5)) * (0.55 + 0.45 * cov)
        * (1.0 + sp.tone.y * (patchy - 0.5));
    var height = (sp.heights.x + (sp.heights.y - sp.heights.x) * height_share) * profile * scale;
    let canopy_top = (sp.heights.x + (sp.heights.y - sp.heights.x) * mix(0.75, tr.x, clumping))
        * scale;
    if (!in_frustum(root + vec3(0.0, 0.5 * height, 0.0), 0.6 * height + 0.05)) {
        return;
    }

    // This frame's shape: grown in as the rank nears the threshold, shrunk into the ground over
    // the far fade, widened as the neighbours thin out.
    var grow = smoothstep(0.0, 1.0, (threshold - g) / max(0.25 * threshold, 1e-12));
    let sink = mix(0.35, 1.0, fade);
    if (height * grow * sink < 0.004) {
        return;
    }
    let lod = gf.view.w;
    let near = d < lod;
    let list = select(1u, 0u, near);

    // Over the capacity (#365): the first pass counts the blade in its list's bin; the re-place
    // places only the lists that ran out of room. A list thinned to a share keeps the blades of
    // its bins from the cut, shaped as that lower a density shapes them.
    let bin = u32(clamp(
        -log2(max(g / threshold, 1e-30)) * THIN_PER_OCTAVE,
        0.0,
        f32(THIN_BINS - 1u),
    ));
    if (thin.redo == 0u) {
        atomicAdd(&thin.hist[list * THIN_BINS + bin], 1u);
    } else if ((thin.redo & (1u << list)) == 0u) {
        return;
    }
    let cut = thin.cut[list];
    var share = 1.0;
    if (cut != 0u) {
        if (bin < cut) {
            return;
        }
        share = exp2(-f32(cut) / THIN_PER_OCTAVE);
        let kept = threshold * share;
        grow = smoothstep(0.0, 1.0, (kept - g) / max(0.25 * kept, 1e-12));
    }
    height = height * grow * sink;
    if (height < 0.004) {
        return;
    }
    // A quarter wider up close (#341). Never narrower than about a pixel at the blade's
    // distance (`wind_gust.z`: metres per pixel per metre of distance): thinner blades alias and
    // shimmer as the camera moves.
    let widen = 1.0 + 0.25 * (1.0 - smoothstep(0.25 * gf.view.x, gf.view.x, d));
    let width = max(
        sp.shape.w * widen * min(inverseSqrt(max(falloff * (density * share), 0.04)), 5.0),
        1.2 * gf.wind_gust.z * d,
    );
    let angle = bh.y * 6.283185307179586;
    let own = vec2(cos(angle), sin(angle));
    var out_dir = own;
    if (dot(q - centre, q - centre) > 1e-12) {
        out_dir = normalize(q - centre);
    }
    var facing = mix(own, out_dir, 0.7 * clumping);
    if (dot(facing, facing) < 1e-12) {
        facing = own;
    }
    facing = normalize(facing);
    let lean = sp.shape.y * (0.4 + 0.8 * bh.z) * (1.0 + 0.6 * clumping * edge_share);
    var dryness = wind_noise(p / 9.0, species_salt(si, SALT_DRY));
    dryness = smoothstep(0.85 - 0.6 * sp.tone.x, 1.15 - 0.6 * sp.tone.x, dryness);
    let field = wind_noise(p / 23.0, species_salt(si, SALT_FIELD));
    let tone = clamp(0.5 + 0.8 * (tr.y - 0.5) + 1.2 * (patchy - 0.5) + 1.0 * (field - 0.5), 0.0, 1.0);

    // The wind (#273): the gust field at the root and each blade's own sway and flick.
    var tilt = facing * lean;
    var previous_tilt = tilt;
    var gust = 0.0;
    if (gf.wind.z > 0.0) {
        let phase = (bh.z + u.x) * 6.283185307179586;
        let bend = blade_bend(p, gf.eye.w, bh, phase, sp.surface.z);
        gust = bend.y;
        tilt += gf.wind.xy * min(bend.x, 1.2);
        if (gf.counts.w != 0u) {
            let before = blade_bend(p, gf.wind_gust.w, bh, phase, sp.surface.z);
            previous_tilt += gf.wind.xy * min(before.x, 1.2);
        }
    }

    let n = tile_normal(tile, at);
    let morph = smoothstep(0.75 * lod, lod, d);
    var traits = si & 3u;
    traits |= (u32(tone * 127.0) & 127u) << 2u;
    traits |= (u32(bh.x * 127.0) & 127u) << 9u;
    traits |= (u32(dryness * 63.0) & 63u) << 16u;
    traits |= (u32(morph * 31.0) & 31u) << 22u;
    traits |= (u32(gust * 31.0) & 31u) << 27u;
    var blade: GrassBlade;
    blade.root = root;
    blade.size = pack2x16float(vec2(height, width));
    blade.facing = grass_facing_word(facing, canopy_word(cover * tuft, canopy_top / (1.6 * sp.heights.y), edge_share));
    blade.ground = pack2x16snorm(n.xz);
    blade.tilt = pack2x16float(tilt);
    blade.traits = traits;

    // Append: an index past the capacity hands its increment back, so the count ends at the
    // capacity, and has `resolve` thin the list and place it again (#365).
    let counter = select(11u, 10u, near);
    let capacity = select(gf.counts.z, gf.counts.y, near);
    let index = atomicAdd(&draws[counter], 1u);
    if (index >= capacity) {
        atomicSub(&draws[counter], 1u);
        atomicOr(&thin.overflow, 1u << list);
        return;
    }
    // The first blade of a batch opens its instance.
    let batch = select(FAR_BATCH, NEAR_BATCH, near);
    if (index % batch == 0u) {
        atomicMax(&draws[select(6u, 1u, near)], index / batch + 1u);
    }
    blades[select(gf.counts.y + index, index, near)] = blade;
    if (gf.counts.w != 0u) {
        previous_tilts[select(gf.counts.w + index, index, near)] = pack2x16float(previous_tilt);
    }
}

// `resolve` (#365): one workgroup after the first pass, an invocation per three bins of a list.
const RESOLVE_GROUP: u32 = 256u;
var<workgroup> suffix: array<u32, 256>;
var<workgroup> smallest_fit: atomic<u32>;
// The re-place's workgroups along x, y and z, its indirect dispatch: none unless a list ran out
// of room. Its own group, so the re-place (which binds group 0 alone) may read it as arguments.
@group(1) @binding(0) var<storage, read_write> replace_groups: array<u32, 3>;

// Per list: the smallest bin whose blades, and those of every bin after it, fit the list's
// capacity; the cut the list keeps (none when all of its blades fit); and, for a list the first
// pass ran out of room in, the re-place at that cut.
@compute @workgroup_size(256)
fn resolve(@builtin(local_invocation_index) t: u32) {
    var redo = 0u;
    for (var list = 0u; list < 2u; list++) {
        let first = list * THIN_BINS + 3u * t;
        let h = vec3(
            atomicLoad(&thin.hist[first]),
            atomicLoad(&thin.hist[first + 1u]),
            atomicLoad(&thin.hist[first + 2u]),
        );
        suffix[t] = h.x + h.y + h.z;
        if (t == 0u) {
            atomicStore(&smallest_fit, THIN_BINS);
        }
        workgroupBarrier();
        // The blades of this invocation's bins and every one after them.
        for (var o = 1u; o < RESOLVE_GROUP; o <<= 1u) {
            var v = suffix[t];
            if (t + o < RESOLVE_GROUP) {
                v += suffix[t + o];
            }
            workgroupBarrier();
            suffix[t] = v;
            workgroupBarrier();
        }
        let capacity = select(gf.counts.z, gf.counts.y, list == 0u);
        var after = 0u;
        if (t + 1u < RESOLVE_GROUP) {
            after = suffix[t + 1u];
        }
        var mine = THIN_BINS;
        if (after + h.z <= capacity) {
            mine = 3u * t + 2u;
        }
        if (after + h.z + h.y <= capacity) {
            mine = 3u * t + 1u;
        }
        if (after + h.z + h.y + h.x <= capacity) {
            mine = 3u * t;
        }
        atomicMin(&smallest_fit, mine);
        workgroupBarrier();
        if (t == 0u) {
            let total = suffix[0];
            let previous = thin.cut[list];
            var cut = 0u;
            if (total > capacity) {
                // At least the last bin (a list still over keeps its first blades appended).
                let fit = clamp(atomicLoad(&smallest_fit), 1u, THIN_BINS - 1u);
                cut = min(fit + THIN_MARGIN, THIN_BINS - 1u);
                if (previous > fit && previous < fit + 2u * THIN_MARGIN) {
                    cut = previous;
                }
            }
            thin.cut[list] = cut;
            thin.applied[list] = previous;
            if ((atomicLoad(&thin.overflow) & (1u << list)) != 0u && cut != previous) {
                // Placed again at the cut: its counts start over.
                redo |= 1u << list;
                thin.applied[list] = cut;
                atomicStore(&draws[select(6u, 1u, list == 0u)], 0u);
                atomicStore(&draws[select(11u, 10u, list == 0u)], 0u);
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        thin.redo = redo;
        let any = redo != 0u;
        replace_groups[0] = select(0u, gf.groups.x, any);
        replace_groups[1] = select(0u, gf.groups.y, any);
        replace_groups[2] = select(0u, 1u, any);
    }
}
