// Opt-in GPU selection and culling of a virtual geometry cut (`renderer/gpu_cut.rs`,
// `docs/virtual-geometry-mode.md`, #195). Two dispatches of one compute pass:
//
// - `select`, one invocation per cluster mesh instance and group: whether the camera's cut
//   draws the group, by the CPU walk's rule (`CutView::select`).
// - `emit`, one per instance, cluster and view: the cut's clusters the view sees
//   (`ClusterTable::visible`), neighbours in the indices joined into one indirect draw.

struct Params {
    eye: vec3<f32>,
    // Output pixels per unit of error at unit distance.
    pixels_per_unit: f32,
    near: f32,
    // The cut's budget in output pixels.
    budget: f32,
    instance_count: u32,
    batch_count: u32,
    // Indirect draws reserved per view.
    args_per_view: u32,
    // Where the instances' rows start in the visible-index buffer.
    visible_base: u32,
    group_items: u32,
    cluster_items: u32,
}

// A cluster mesh instance drawn at a cut.
struct CutInstance {
    world_from_local: mat4x4<f32>,
    // A bit per view: whether the instance draws into it at all (`ShadowCasting`, size).
    views: vec4<u32>,
    // Its mesh's first group and cluster in the tables, and how many clusters.
    groups: u32,
    clusters: u32,
    cluster_count: u32,
    // The mesh's longest chain of groups.
    depth: u32,
    // Its first invocation of `select` and of `emit`.
    first_group_item: u32,
    first_cluster_item: u32,
    // Its draws' count among a view's, and where they start among a view's indirect draws.
    batch: u32,
    args_first: u32,
    // Its mesh in the index and vertex buffers.
    first_index: u32,
    base_vertex: i32,
    // Its largest axis scale.
    scale: f32,
}

struct Group {
    // Mesh-local centre and radius.
    sphere: vec4<f32>,
    error: f32,
    // Among the mesh's groups; NO_PARENT at a root.
    parent: u32,
    flags: u32,
}

struct Cluster {
    // Among the mesh's groups.
    group: u32,
    first_index: u32,
    index_count: u32,
    flags: u32,
}

struct View {
    planes: array<vec4<f32>, 6>,
    // Position and range of a local light.
    sphere: vec4<f32>,
    plane_count: u32,
    has_sphere: u32,
    min_radius: f32,
}

struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

const NO_PARENT: u32 = 0xffffffffu;
const LEAF: u32 = 1u;
const UNREACHABLE: u32 = 2u;
const FOLLOWS: u32 = 1u;
// The most clusters one draw joins, which bounds an invocation's scan.
const RUN: u32 = 64u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cut_instances: array<CutInstance>;
@group(0) @binding(2) var<storage, read> groups: array<Group>;
@group(0) @binding(3) var<storage, read> clusters: array<Cluster>;
@group(0) @binding(4) var<storage, read> views: array<View>;
// Per instance and group: 1 when the cut draws it.
@group(0) @binding(5) var<storage, read_write> selected: array<u32>;
@group(0) @binding(6) var<storage, read_write> draw_args: array<DrawArgs>;
// Per view and batch: the draws written.
@group(0) @binding(7) var<storage, read_write> draw_counts: array<atomic<u32>>;

// `CutView::projected` against the budget: the group's error in output pixels, measured from
// the eye to its sphere.
fn within_budget(instance: u32, group: Group) -> bool {
    let scale = cut_instances[instance].scale;
    let centre = (cut_instances[instance].world_from_local * vec4(group.sphere.xyz, 1.0)).xyz;
    let from_eye = max(distance(centre, params.eye) - group.sphere.w * scale, params.near);
    return group.error * scale * params.pixels_per_unit / from_eye <= params.budget;
}

// The last instance whose first item (of `select` when `of_groups`, else of `emit`) is at or
// before `item`.
fn instance_of(item: u32, of_groups: bool) -> u32 {
    var low = 0u;
    var high = params.instance_count;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        var first = cut_instances[middle].first_cluster_item;
        if of_groups {
            first = cut_instances[middle].first_group_item;
        }
        if first <= item {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

// The walk from the roots draws the first group fine enough on each path down: this one, when
// it is fine enough (or has nothing below it) and no group above it is.
@compute @workgroup_size(64)
fn select(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.group_items {
        return;
    }
    let instance = instance_of(id.x, true);
    let first = cut_instances[instance].groups;
    var group = groups[first + id.x - cut_instances[instance].first_group_item];
    var drawn = (group.flags & UNREACHABLE) == 0u
        && ((group.flags & LEAF) != 0u || within_budget(instance, group));
    let depth = cut_instances[instance].depth;
    for (var above = 1u; drawn && group.parent != NO_PARENT && above < depth; above += 1u) {
        group = groups[first + group.parent];
        drawn = !within_budget(instance, group);
    }
    selected[id.x] = u32(drawn);
}

// Whether the group's sphere, as a box under the instance's transform, lies wholly behind one
// of the view's planes (`Frustum::obb_side`) or out of its light's range.
fn out_of_view(instance: u32, sphere: vec4<f32>, view: u32) -> bool {
    let m = cut_instances[instance].world_from_local;
    let centre = (m * vec4(sphere.xyz, 1.0)).xyz;
    if views[view].has_sphere != 0u {
        let light = views[view].sphere;
        if distance(centre, light.xyz) > light.w + sphere.w * cut_instances[instance].scale {
            return true;
        }
    }
    let x = m[0].xyz * sphere.w;
    let y = m[1].xyz * sphere.w;
    let z = m[2].xyz * sphere.w;
    for (var p = 0u; p < views[view].plane_count; p += 1u) {
        let plane = views[view].planes[p];
        let d = dot(plane.xyz, centre) + plane.w;
        let r = abs(dot(plane.xyz, x)) + abs(dot(plane.xyz, y)) + abs(dot(plane.xyz, z));
        if d + r < -(1e-4 + 1e-5 * (abs(d) + r)) {
            return true;
        }
    }
    return false;
}

// Whether the view draws the instance's cluster `local`: of the cut, and in the view.
fn drawn_in_view(instance: u32, local: u32, view: u32) -> bool {
    let group = clusters[cut_instances[instance].clusters + local].group;
    if selected[cut_instances[instance].first_group_item + group] == 0u {
        return false;
    }
    return !out_of_view(instance, groups[cut_instances[instance].groups + group].sphere, view);
}

// x is the instance's cluster, y the view. The first cluster of a run of drawn clusters whose
// indices follow on writes the run's draw.
@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.cluster_items {
        return;
    }
    let view = id.y;
    let instance = instance_of(id.x, false);
    if ((cut_instances[instance].views[view >> 5u] >> (view & 31u)) & 1u) == 0u {
        return;
    }
    let local = id.x - cut_instances[instance].first_cluster_item;
    if !drawn_in_view(instance, local, view) {
        return;
    }
    let table = cut_instances[instance].clusters;
    let first = clusters[table + local];
    if local % RUN != 0u && (first.flags & FOLLOWS) != 0u
        && drawn_in_view(instance, local - 1u, view) {
        return;
    }
    var index_count = first.index_count;
    let cluster_count = cut_instances[instance].cluster_count;
    for (var next = local + 1u; next < cluster_count && next % RUN != 0u; next += 1u) {
        let cluster = clusters[table + next];
        if (cluster.flags & FOLLOWS) == 0u || !drawn_in_view(instance, next, view) {
            break;
        }
        index_count += cluster.index_count;
    }
    let batch = view * params.batch_count + cut_instances[instance].batch;
    let draw = atomicAdd(&draw_counts[batch], 1u);
    let at = view * params.args_per_view + cut_instances[instance].args_first + draw;
    draw_args[at] = DrawArgs(
        index_count,
        1u,
        cut_instances[instance].first_index + first.first_index,
        cut_instances[instance].base_vertex,
        params.visible_base + instance,
    );
}
