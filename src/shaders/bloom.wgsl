// HDR bloom (#233): a mip chain of the resolved HDR frame, downsampled with a 13-tap filter and
// upsampled with a 3×3 tent, each level blended into the one above it and the last into the HDR
// frame before tone mapping (`Viewport::set_bloom`). The overlay is drawn after tone mapping, so
// it never blooms.
//
// Ported from Bevy 0.20 `bevy_post_process` (`bloom/bloom.wesl`), MIT or Apache-2.0: its
// uniform-scale path only (no anamorphic bloom), with the viewport always the whole target. The
// blend between levels is the pipelines' constant blend, as in Bevy.
//
// References:
// * [COD] - Next Generation Post Processing in Call of Duty - http://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare
// * [PBB] - Physically Based Bloom - https://learnopengl.com/Guest-Articles/2022/Phys.-Based-Bloom

// The first downsample applies the soft threshold (`Bloom::threshold` above 0).
override USE_THRESHOLD: bool = false;

struct BloomUniforms {
    // threshold, threshold - knee, 2 · knee, 0.25 / knee (Bevy's precomputations).
    threshold_precomputations: vec4<f32>,
}

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var<uniform> uniforms: BloomUniforms;

struct Fullscreen {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn fullscreen_vs(@builtin(vertex_index) index: u32) -> Fullscreen {
    // One triangle covering the target (Bevy's `fullscreen_vertex_shader`).
    let uv = vec2(f32(index >> 1u), f32(index & 1u)) * 2.0;
    return Fullscreen(vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), uv);
}

/// https://catlikecoding.com/unity/tutorials/advanced-rendering/bloom/#3.4
fn soft_threshold(color: vec3<f32>) -> vec3<f32> {
    let brightness = max(color.r, max(color.g, color.b));
    var softness = brightness - uniforms.threshold_precomputations.y;
    softness = clamp(softness, 0.0, uniforms.threshold_precomputations.z);
    softness = softness * softness * uniforms.threshold_precomputations.w;
    var contribution = max(brightness - uniforms.threshold_precomputations.x, softness);
    contribution /= max(brightness, 0.00001); // Prevent division by 0
    return color * contribution;
}

/// Rec. 709 luminance, in linear colour.
fn tonemapping_luminance(v: vec3<f32>) -> f32 {
    return dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// http://graphicrants.blogspot.com/2013/12/tone-mapping.html
fn karis_average(color: vec3<f32>) -> f32 {
    let luma = tonemapping_luminance(color) / 4.0;
    return 1.0 / (1.0 + luma);
}

/// [COD] slide 153. `first`: the first downsample, which reads the frame and weights its groups
/// by the Karis average against fireflies ([COD] slide 168, as in [PBB]).
fn sample_input_13_tap(uv: vec2<f32>, first: bool) -> vec3<f32> {
    let a = textureSample(input_texture, s, uv, vec2<i32>(-2, 2)).rgb;
    let b = textureSample(input_texture, s, uv, vec2<i32>(0, 2)).rgb;
    let c = textureSample(input_texture, s, uv, vec2<i32>(2, 2)).rgb;
    let d = textureSample(input_texture, s, uv, vec2<i32>(-2, 0)).rgb;
    let e = textureSample(input_texture, s, uv).rgb;
    let f = textureSample(input_texture, s, uv, vec2<i32>(2, 0)).rgb;
    let g = textureSample(input_texture, s, uv, vec2<i32>(-2, -2)).rgb;
    let h = textureSample(input_texture, s, uv, vec2<i32>(0, -2)).rgb;
    let i = textureSample(input_texture, s, uv, vec2<i32>(2, -2)).rgb;
    let j = textureSample(input_texture, s, uv, vec2<i32>(-1, 1)).rgb;
    let k = textureSample(input_texture, s, uv, vec2<i32>(1, 1)).rgb;
    let l = textureSample(input_texture, s, uv, vec2<i32>(-1, -1)).rgb;
    let m = textureSample(input_texture, s, uv, vec2<i32>(1, -1)).rgb;

    if first {
        var group0 = (a + b + d + e) * (0.125f / 4.0f);
        var group1 = (b + c + e + f) * (0.125f / 4.0f);
        var group2 = (d + e + g + h) * (0.125f / 4.0f);
        var group3 = (e + f + h + i) * (0.125f / 4.0f);
        var group4 = (j + k + l + m) * (0.5f / 4.0f);
        group0 *= karis_average(group0);
        group1 *= karis_average(group1);
        group2 *= karis_average(group2);
        group3 *= karis_average(group3);
        group4 *= karis_average(group4);
        return group0 + group1 + group2 + group3 + group4;
    }
    var sample = (a + c + g + i) * 0.03125;
    sample += (b + d + f + h) * 0.0625;
    sample += (e + j + k + l + m) * 0.125;
    return sample;
}

/// [COD] slide 162.
fn sample_input_3x3_tent(uv: vec2<f32>) -> vec3<f32> {
    let frag_size = 1.0 / vec2<f32>(textureDimensions(input_texture));
    let x = frag_size.x;
    let y = frag_size.y;

    let a = textureSample(input_texture, s, vec2<f32>(uv.x - x, uv.y + y)).rgb;
    let b = textureSample(input_texture, s, vec2<f32>(uv.x, uv.y + y)).rgb;
    let c = textureSample(input_texture, s, vec2<f32>(uv.x + x, uv.y + y)).rgb;

    let d = textureSample(input_texture, s, vec2<f32>(uv.x - x, uv.y)).rgb;
    let e = textureSample(input_texture, s, vec2<f32>(uv.x, uv.y)).rgb;
    let f = textureSample(input_texture, s, vec2<f32>(uv.x + x, uv.y)).rgb;

    let g = textureSample(input_texture, s, vec2<f32>(uv.x - x, uv.y - y)).rgb;
    let h = textureSample(input_texture, s, vec2<f32>(uv.x, uv.y - y)).rgb;
    let i = textureSample(input_texture, s, vec2<f32>(uv.x + x, uv.y - y)).rgb;

    var sample = e * 0.25;
    sample += (b + d + f + h) * 0.125;
    sample += (a + c + g + i) * 0.0625;

    return sample;
}

@fragment
fn downsample_first(in: Fullscreen) -> @location(0) vec4<f32> {
    var sample = sample_input_13_tap(in.uv, true);
    // Lower bound of 0.0001 is to avoid propagating multiplying by 0.0 through the
    // downscaling and upscaling which would result in black boxes.
    // The upper bound is to prevent NaNs.
    sample = clamp(sample, vec3<f32>(0.0001), vec3<f32>(3.40282347E+37));
    if USE_THRESHOLD {
        sample = soft_threshold(sample);
    }
    return vec4<f32>(sample, 1.0);
}

@fragment
fn downsample(in: Fullscreen) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_input_13_tap(in.uv, false), 1.0);
}

@fragment
fn upsample(in: Fullscreen) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_input_3x3_tent(in.uv), 1.0);
}
