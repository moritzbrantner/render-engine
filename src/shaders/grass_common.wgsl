// The grass field's shared placement module (#298, #368): the frame, species, tile and job
// tables, the lattice's hashes, the tiles' heights, normals and coverage, the clumps (#340) and
// the frustum, which both the blades' placement (`grass_place.wgsl`) and the scatter's
// (`grass_scatter.wgsl`) read. Each module is `lit.wgsl`'s `sampling-hash` and `wind-gust`
// blocks, this file, then its own.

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
    // x, y: the placement's workgroups along x and y (the re-place's, #365); z: its workgroups
    // in all (#413, `grass_order.wgsl`).
    groups: vec4<u32>,
    // The scatter (#368): x the first of its jobs, y the end of them, z the capacity (instances
    // in all, and per list), w the lists.
    scatter: vec4<u32>,
    // x, y: the scatter's workgroups along x and y; z: 1 when it writes the instances' previous
    // transforms (temporal anti-aliasing, #356).
    scatter_groups: vec4<u32>,
    // x: `GrassView::scatter_density`.
    scatter_view: vec4<f32>,
}

struct GrassSpecies {
    // x: cell (m), y: lean (rad), z: curvature, w: width (m).
    shape: vec4<f32>,
    // x, y: shortest and tallest blade (m), z: clump size (m), w: clumping.
    heights: vec4<f32>,
    // rgb: root colour, w: cover clumping (`GrassSpecies::cover_clumping`).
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
    // x: the first word of its scatter coverage (#368), y: of species 4 to 7's coverage (#591);
    // 0xffffffff without. z: coverage samples per side, w: subdivisions per terrain cell.
    scatter: vec4<u32>,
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


@group(0) @binding(0) var<uniform> gf: GrassFrame;
// `grass::MAX_GRASS_SPECIES` (#591).
const GRASS_SPECIES: u32 = 8u;
@group(0) @binding(1) var<uniform> species: array<GrassSpecies, GRASS_SPECIES>;
@group(0) @binding(2) var<storage, read> tiles: array<GrassTile>;
@group(0) @binding(3) var<storage, read> tile_data: array<u32>;
@group(0) @binding(4) var<storage, read> jobs: array<GrassJob>;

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
    cell: vec2<u32>,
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
    out.cell = vec2<u32>(c);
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

fn coverage_word(k: u32, shift: u32) -> f32 {
    return f32((tile_data[k] >> shift) & 255u) / 255.0;
}

// `TileCell::coverage`: species 0 to 3 read the coverage words, 4 to 7 the second set's (#591),
// none on a tile without it.
fn tile_coverage(tile: GrassTile, l: Located, channel: u32) -> f32 {
    var first = tile.data.z;
    if (channel >= 4u) {
        if (tile.scatter.y == 0xffffffffu) {
            return 0.0;
        }
        first = tile.scatter.y;
    }
    var at = l;
    let scale = tile.scatter.w;
    if (scale > 1u) {
        let offset = l.f * f32(scale);
        let sub = min(vec2<u32>(offset), vec2(scale - 1u));
        at.cell = l.cell * scale + sub;
        at.n = tile.scatter.z;
        at.base = at.cell.y * at.n + at.cell.x;
        at.f = offset - vec2<f32>(sub);
    }
    let k = first + at.base;
    let shift = 8u * (channel & 3u);
    let a = coverage_word(k, shift);
    let b = coverage_word(k + 1u, shift);
    let c = coverage_word(k + at.n, shift);
    let d = coverage_word(k + at.n + 1u, shift);
    let bottom = a + (b - a) * at.f.x;
    let top = c + (d - c) * at.f.x;
    return bottom + (top - bottom) * at.f.y;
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

fn clump_cover(cov: f32, clump_rank: f32, d2: f32, by_clumps: f32) -> f32 {
    if (cov <= 0.0 || cov >= 1.0) {
        return clamp(cov, 0.0, 1.0);
    }
    let v = (1.0 - CLUMP_RADIAL) * clump_rank + CLUMP_RADIAL * clump_depth(d2);
    let soft = CLUMP_SOFT * 4.0 * cov * (1.0 - cov);
    let kept = clamp((clump_level(cov) - v) / max(soft, 1e-6) + 0.5, 0.0, 1.0);
    return cov + (kept - cov) * by_clumps;
}

fn in_frustum(centre: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < 5u; i++) {
        if (dot(gf.planes[i].xyz, centre) + gf.planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

// The job of workgroup `group` among jobs `[first, end)`: the last whose first group is not after
// it.
fn find_job(group: u32, first: u32, end: u32) -> u32 {
    var lo = first;
    var hi = end;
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
