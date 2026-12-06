// Shared by the screen-space ambient occlusion passes (#232): Bevy 0.20's `bevy_pbr::ssao`
// (`preprocess_depth.wesl`, `ssao.wesl`, `spatial_denoise.wesl`), whose `View` and settings
// uniforms are one uniform here. `renderer/ssao.rs` prepends this to each pass's source and
// replaces `AO_FORMAT` with the storage format of the AO textures (Bevy's `USE_R16FLOAT`).

const PI: f32 = 3.141592653589793;
const HALF_PI: f32 = 1.57079632679;

struct SsaoView {
    view_from_world: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    // xy: offset (0), zw: size of the scene's targets in pixels (Bevy `View::viewport`).
    viewport: vec4<f32>,
    // x: radius (m), y: constant object thickness (m).
    settings: vec4<f32>,
}

@group(1) @binding(0) var point_clamp_sampler: sampler;
@group(1) @binding(1) var linear_clamp_sampler: sampler;
@group(1) @binding(2) var<uniform> view: SsaoView;

// Bevy `bevy_render::maths::fast_acos`.
fn fast_acos(in_x: f32) -> f32 {
    let x = abs(in_x);
    var res = -0.156583 * x + HALF_PI;
    res *= sqrt(1.0 - x);
    return select(PI - res, res, in_x >= 0.0);
}
