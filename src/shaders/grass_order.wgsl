// The blades' order (#413, `renderer/grass.rs`): the placement (`grass_place.wgsl`) appends each
// workgroup's blades as a run per list, in whatever order the workgroups run, and records the
// runs; these passes lay the runs out in the order of the workgroups (their candidates' order,
// nearest square first), so the drawn lists are the same from placement to placement and so is
// the frame: blades that tie in depth cover each other in the same order. `order_blocks` sums the
// runs per block of 256 workgroups (and maps each slot to its run), `order_top` the blocks, and
// `order` copies each blade to its place. The module is this file after `lit.wgsl`'s
// `sampling-hash` and `wind-gust` blocks and `grass_common.wgsl` (for `gf`).

// The lists as placed: two vectors a blade, the near ones from 0, the far ones from `gf.counts.y`.
@group(0) @binding(5) var<storage, read> placed: array<vec4<u32>>;
// The draws' words (`draws` in `grass_place.wgsl`): the lists' blades at 10 and 11.
@group(0) @binding(6) var<storage, read> placed_counts: array<u32, 12>;
// Their previous tilts under temporal anti-aliasing (#356), the far ones from `gf.counts.w`.
@group(0) @binding(7) var<storage, read_write> placed_tilts: array<u32>;
// Per slot of `placed`, the placement workgroup whose run holds it (`order_blocks`).
@group(0) @binding(8) var<storage, read_write> slot_runs: array<u32>;
// Per placement workgroup g < G (`gf.groups.z`): words 4g..4g+3 its near run's start and length
// then its far run's (`place`); words 4G + 2g, 4G + 2g + 1 the near and far blades of the
// workgroups before it in its block of 256; words 6G + 2b, 6G + 2b + 1 the blocks' totals, then
// the blades of the blocks before b.
@group(0) @binding(9) var<storage, read_write> runs: array<u32>;
// The drawn lists, laid out as `placed`.
@group(0) @binding(10) var<storage, read_write> ordered: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> ordered_tilts: array<u32>;

const ORDER_BLOCK: u32 = 256u;
var<workgroup> scan: array<vec2<u32>, 256>;

// The inclusive prefix sums of `scan` over the workgroup's 256 invocations.
fn scan_inclusive(t: u32) {
    for (var o = 1u; o < ORDER_BLOCK; o <<= 1u) {
        var v = scan[t];
        if (t >= o) {
            v += scan[t - o];
        }
        workgroupBarrier();
        scan[t] = v;
        workgroupBarrier();
    }
}

// One workgroup per block of 256 placement workgroups: each one's offset in its block, and the
// block's total.
@compute @workgroup_size(256)
fn order_blocks(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let groups = gf.groups.z;
    let g = wid.x * ORDER_BLOCK + t;
    var n = vec2(0u);
    if (g < groups) {
        n = vec2(runs[4u * g + 1u], runs[4u * g + 3u]);
    }
    scan[t] = n;
    workgroupBarrier();
    scan_inclusive(t);
    if (g < groups) {
        let before = scan[t] - n;
        runs[4u * groups + 2u * g] = before.x;
        runs[4u * groups + 2u * g + 1u] = before.y;
        // Its runs' slots, for `order`.
        for (var i = 0u; i < n.x; i++) {
            slot_runs[runs[4u * g] + i] = g;
        }
        for (var i = 0u; i < n.y; i++) {
            slot_runs[gf.counts.y + runs[4u * g + 2u] + i] = g;
        }
    }
    if (t == ORDER_BLOCK - 1u) {
        runs[6u * groups + 2u * wid.x] = scan[t].x;
        runs[6u * groups + 2u * wid.x + 1u] = scan[t].y;
    }
}

// One workgroup: the blocks' totals into the blades of the blocks before each, a contiguous span
// of blocks per invocation.
@compute @workgroup_size(256)
fn order_top(@builtin(local_invocation_index) t: u32) {
    let groups = gf.groups.z;
    let blocks = (groups + ORDER_BLOCK - 1u) / ORDER_BLOCK;
    let span = (blocks + ORDER_BLOCK - 1u) / ORDER_BLOCK;
    let first = min(t * span, blocks);
    let end = min(first + span, blocks);
    let base = 6u * groups;
    var sum = vec2(0u);
    for (var b = first; b < end; b++) {
        sum += vec2(runs[base + 2u * b], runs[base + 2u * b + 1u]);
    }
    scan[t] = sum;
    workgroupBarrier();
    scan_inclusive(t);
    var before = scan[t] - sum;
    for (var b = first; b < end; b++) {
        let n = vec2(runs[base + 2u * b], runs[base + 2u * b + 1u]);
        runs[base + 2u * b] = before.x;
        runs[base + 2u * b + 1u] = before.y;
        before += n;
    }
}

// An invocation per slot of the lists as placed (both lists, `gf.counts.y` near ones first; the
// dispatch's rows of 65535 workgroups): its blade copied to its place in the drawn list, the
// reads and writes of neighbouring slots neighbours too (a run is contiguous in both).
@compute @workgroup_size(256)
fn order(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x + id.y * 65535u * ORDER_BLOCK;
    let near = slot < gf.counts.y;
    let list = select(1u, 0u, near);
    let first = select(gf.counts.y, 0u, near);
    let index = slot - first;
    if (index >= placed_counts[10u + list]) {
        return;
    }
    let groups = gf.groups.z;
    let g = slot_runs[slot];
    let dest = runs[6u * groups + 2u * (g / ORDER_BLOCK) + list] + runs[4u * groups + 2u * g + list]
        + index - runs[4u * g + 2u * list];
    ordered[2u * (first + dest)] = placed[2u * slot];
    ordered[2u * (first + dest) + 1u] = placed[2u * slot + 1u];
    if (gf.counts.w != 0u) {
        let tilts = select(gf.counts.w, 0u, near);
        ordered_tilts[tilts + dest] = placed_tilts[tilts + index];
    }
}
