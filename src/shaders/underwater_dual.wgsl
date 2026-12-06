// The underwater part (#230, `water.wgsl`) in one draw where the device has dual-source blending:
// per MSAA sample, the frame times the transmittance (the second source) plus the in-scattered
// light over what the water absorbed (the first), so the frame is read and written once. Appended
// to the underwater module after `enable dual_source_blending;`.

struct UnderwaterDual {
    @location(0) @blend_src(0) inscattered: vec4<f32>,
    @location(0) @blend_src(1) transmittance: vec4<f32>,
}

@fragment
fn underwater_dual_fs(in: UnderwaterVertex, @builtin(sample_index) sample: u32) -> UnderwaterDual {
    let ray = underwater_ray(in.ndc_sample);
    let origin = frame.eye.xyz + ray * frame.water_max.w;
    let line = underwater_waterline(origin);
    if (!water_box_contains(origin, frame.water_min.xyz, frame.water_max.xyz)) {
        return UnderwaterDual(vec4(0.0), vec4(vec3(line), 1.0));
    }
    let depth = textureLoad(water_scene_depth, vec2<i32>(in.position.xy), i32(sample));
    let span = underwater_span(origin, ray, depth);
    let t = exp(-frame.water_absorption.xyz * (span.y - span.x));
    var sight: WaterSight;
    sight.enter = span.x;
    sight.length = span.y - span.x;
    let at = water_scatter_point(origin, origin + ray, sight);
    return UnderwaterDual(vec4(water_inscattering(at) * (1.0 - t), 0.0), vec4(t * line, 1.0));
}
