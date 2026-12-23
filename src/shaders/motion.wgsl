// ---------------------------------------------------------------- motion vectors (#356)

// Appended to the main pass's module under temporal anti-aliasing (`renderer/taa.rs`'s
// `motion_source`), which turns the entry points it wraps below into functions and gives
// `VertexOut` and `GrassOut` the frame before's world position: every draw of the opaque part
// writes its motion vector into a second target, Bevy's `(clip − previous clip) · (0.5, −0.5)`
// between this frame's world position and the frame before's, both through their unjittered
// views, per fragment (Bevy's `prepass.wgsl`).

// The material textures' samples, at Bevy's `MipBias` (`frame.temporal.z`): the jitter's average
// sharpens what a lower level would blur.
fn taa_sample(t: texture_2d<f32>, s: sampler, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleBias(t, s, uv, frame.temporal.z);
}

// `taa_sample` of an array slot's layer (#549).
fn taa_sample_layer(t: texture_2d_array<f32>, s: sampler, uv: vec2<f32>, layer: i32) -> vec4<f32> {
    return textureSampleBias(t, s, uv, layer, frame.temporal.z);
}

// The dither patterns' noise (`faded_out`'s interleaved gradient noise, Jimenez 2014) moved by
// this frame's offset (`frame.temporal.y`), so the history averages a fade's pixels.
fn taa_noise(position: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(position) + frame.temporal.y, vec2(0.06711056, 0.00583715))));
}

// Whether a masked fragment of `alpha` on an edge-on fading card (`fade`, #299) stays. An
// alpha-to-coverage material, drawn with the masked pipelines without multisampling, keeps it
// with the probability its coverage would have (`coverage_alpha`), so the history averages
// its edges as MSAA's samples would; others cut out at their cutoff. Called in uniform control
// flow.
fn taa_keeps(alpha: f32, fade: f32, position: vec2<f32>) -> bool {
    if ((material.flags & MATERIAL_ALPHA_TO_COVERAGE) != 0u) {
        return coverage_alpha(alpha, fade) > taa_noise(position);
    }
    return alpha * fade >= material.alpha_cutoff;
}

// Per instance row, its model matrix the frame before, all zero where it is this frame's
// (`renderer/taa.rs`). The skins' palettes the frame before follow this frame's in
// `joint_matrices`, from `frame.previous_eye.w` (its bits) on, laid out alike.
@group(0) @binding(6) var<storage, read> previous_world_from_local: array<mat4x4<f32>>;
// Each grass blade's tilt the frame before (#298, `grass_place.wgsl`), by its index in the list
// drawn.
@group(2) @binding(4) var<storage, read> grass_previous_tilts: array<u32>;

fn previous_model(index: u32) -> mat4x4<f32> {
    let m = previous_world_from_local[index];
    if (m[3].w == 0.0) {
        return instances[index].world_from_local;
    }
    return m;
}

// `skinned_world_from_local` the frame before: its instance's model and its skin's palette then.
fn previous_skinned_model(index: u32, joints: vec4<u32>, weights: vec4<f32>) -> mat4x4<f32> {
    let base = instances[index].flags.z + bitcast<u32>(frame.previous_eye.w);
    let skin = weights.x * joint_matrices[base + joints.x]
        + weights.y * joint_matrices[base + joints.y]
        + weights.z * joint_matrices[base + joints.z]
        + weights.w * joint_matrices[base + joints.w];
    return previous_model(index) * skin;
}

// Where the vertex was the frame before: through that frame's model, bent by the wind at that
// frame's time from that frame's origin (#273).
fn previous_world(in: VertexIn, index: u32, model: mat4x4<f32>, normal: vec3<f32>) -> vec3<f32> {
    return wind_displace_at(
        (model * vec4(in.position, 1.0)).xyz,
        previous_model(index)[3].xyz,
        normal,
        in.color,
        in.wind,
        frame.temporal.x,
    );
}

@vertex
fn lit_vs(in: VertexIn) -> VertexOut {
    var out = lit_vs_current(in);
    let index = visible[in.instance];
    if ((material.flags & MATERIAL_IMPOSTOR) != 0u) {
        // An impostor's card (#388): its corner in the mesh's frame, through the frame before's
        // model.
        let local = transpose(instance_normal_matrix(index)) * (out.world - instances[index].world_from_local[3].xyz);
        out.previous_world = (previous_model(index) * vec4(local, 1.0)).xyz;
        return out;
    }
    out.previous_world = previous_world(in, index, previous_model(index), out.normal);
    return out;
}

@vertex
fn lit_skinned_vs(in: SkinnedVertexIn) -> VertexOut {
    var out = lit_skinned_vs_current(in);
    let index = visible[in.instance];
    let model = previous_skinned_model(index, in.joint_indices, in.joint_weights);
    out.previous_world = previous_world(unskinned(in), index, model, out.normal);
    return out;
}

// Bevy's `calculate_motion_vector`, in UV units.
fn motion_between(world: vec3<f32>, previous_world: vec3<f32>) -> vec2<f32> {
    let clip = frame.unjittered_clip_from_world * vec4(world, 1.0);
    let previous = frame.previous_clip_from_world * vec4(previous_world, 1.0);
    return (clip.xy / clip.w - previous.xy / previous.w) * vec2(0.5, -0.5);
}

struct MotionOut {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec2<f32>,
}

// Opaque draws.
@fragment
fn lit_motion_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionOut {
    return MotionOut(lit_fragment(in, is_front), motion_between(in.world, in.previous_world));
}

// Blended draws, in the transparent part: no motion target.
@fragment
fn lit_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return lit_fragment(in, is_front);
}

@fragment
fn lit_masked_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionOut {
    return MotionOut(lit_masked_fragment(in, is_front), motion_between(in.world, in.previous_world));
}

@fragment
fn lit_coverage_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionOut {
    return MotionOut(lit_coverage_fragment(in, is_front), motion_between(in.world, in.previous_world));
}

@fragment
fn grass_fs(in: GrassOut) -> MotionOut {
    return MotionOut(grass_color(in), motion_between(in.world, in.previous_world));
}

// A pixel depth offset's draws (#382): the motion of the point the view ray met the depth map
// at, `shift` from the mesh's surface, carried with it from the frame before (exact for resting
// and moving instances, close for turning ones).
struct MotionDepthOffsetOut {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec2<f32>,
    @builtin(frag_depth) depth: f32,
}

fn shifted_motion(in: VertexOut, shift: vec3<f32>) -> vec2<f32> {
    return motion_between(in.world + shift, in.previous_world + shift);
}

@fragment
fn lit_motion_depth_offset_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionDepthOffsetOut {
    let p = parallax_march(in);
    return MotionDepthOffsetOut(lit_shaded(p.surface, is_front), shifted_motion(in, p.shift), offset_depth(in, p.shift));
}

@fragment
fn lit_masked_depth_offset_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionDepthOffsetOut {
    let p = parallax_march(in);
    return MotionDepthOffsetOut(shade_cut_out(masked_cut_out(p.surface), is_front), shifted_motion(in, p.shift), offset_depth(in, p.shift));
}

@fragment
fn lit_coverage_depth_offset_fs(in: VertexOut, @builtin(front_facing) is_front: bool) -> MotionDepthOffsetOut {
    let p = parallax_march(in);
    return MotionDepthOffsetOut(shade_cut_out(coverage_cut_out(p.surface), is_front), shifted_motion(in, p.shift), offset_depth(in, p.shift));
}
