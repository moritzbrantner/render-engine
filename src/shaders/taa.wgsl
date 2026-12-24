// Temporal anti-aliasing (#356, `renderer/taa.rs`): Bevy 0.20's `taa.wesl` (`bevy_anti_alias`)
// with its `TONEMAP` define (an HDR view), ported line for line, plus two additions its Bevy
// preset leaves off: history rejected where the reprojected surface was hidden the frame before
// (disocclusion, from the depth this pass keeps), and a reactive mask that leans on the current
// frame where blended draws, water and particles changed the opaque scene (AMD FSR 2's
// `GenerateReactiveMask`, from the opaque scene the main pass snapshots).
//
// References (Bevy's):
// https://www.elopezr.com/temporal-aa-and-the-quest-for-the-holy-trail
// http://behindthepixels.io/assets/files/TemporalAA.pdf
// http://leiy.cc/publications/TAA/TAA_EG2020_Talk.pdf
// https://advances.realtimerendering.com/s2014/index.html#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING

// Controls how much to blend between the current and past samples.
// Lower numbers = less of the current sample and more of the past sample = more smoothing.
// Values chosen empirically (Bevy's).
const DEFAULT_HISTORY_BLEND_RATE: f32 = 0.1; // Default blend rate to use when no confidence in history
const MIN_HISTORY_BLEND_RATE: f32 = 0.015; // Minimum blend rate allowed, to ensure at least some of the current sample is used

// The reactive mask: the change blended draws made (in the tone-mapped space below) that leans
// fully on the current frame, and how far it leans at most.
const REACTIVE_SCALE: f32 = 4.0;
const REACTIVE_MAX: f32 = 0.9;
// A history pixel the frame before held something at least this much nearer (in reverse-Z
// depth, a share of the distance) than where the camera alone would have moved this pixel's
// surface was hidden then.
const DISOCCLUSION_MARGIN: f32 = 0.1;

struct Taa {
    // This frame's unjittered `world_from_clip`, and the frame before's unjittered
    // `clip_from_world`.
    world_from_clip: mat4x4<f32>,
    previous_clip_from_world: mat4x4<f32>,
    // x 1 when the history is empty (Bevy's `RESET`), y 1 with the disocclusion test, z 1 with the
    // reactive mask this frame, w 1 with the history's depth.
    flags: vec4<f32>,
    // Upscaling (`taa_upscale_fs`): xy this frame's jitter in render pixels, where the sample of a
    // render pixel lies from its centre.
    upscale: vec4<f32>,
}

@group(0) @binding(0) var view_target: texture_2d<f32>;
@group(0) @binding(1) var history: texture_2d<f32>;
// Multisampled like the main pass (sample 0 read), or not (`msaa::single_sample_source`).
@group(0) @binding(2) var motion_vectors: texture_multisampled_2d<f32>;
@group(0) @binding(3) var depth: texture_depth_multisampled_2d;
@group(0) @binding(4) var nearest_sampler: sampler;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var<uniform> taa: Taa;
@group(0) @binding(7) var previous_depth: texture_2d<f32>;
@group(0) @binding(8) var opaque: texture_2d<f32>;

struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Bevy's `fullscreen_vertex_shader`.
@vertex
fn fullscreen_vs(@builtin(vertex_index) vertex_index: u32) -> FullscreenVertexOutput {
    let uv = vec2<f32>(f32(vertex_index >> 1u), f32(vertex_index & 1u)) * 2.0;
    let clip_position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    return FullscreenVertexOutput(clip_position, uv);
}

struct Output {
    @location(0) view_target: vec4<f32>,
    @location(1) history: vec4<f32>,
    // This frame's depth, the next frame's `previous_depth`.
    @location(2) depth: f32,
}

// TAA is ideally applied after tonemapping, but before post processing
// Post processing wants to go before tonemapping, which conflicts
// Solution: Put TAA before tonemapping, tonemap TAA input, apply TAA, invert-tonemap TAA output
// https://advances.realtimerendering.com/s2014/index.html#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING, slide 20
// https://gpuopen.com/learn/optimized-reversible-tonemapper-for-resolve
fn rcp(x: f32) -> f32 { return 1.0 / x; }
fn max3(x: vec3<f32>) -> f32 { return max(x.r, max(x.g, x.b)); }
fn tonemap(color: vec3<f32>) -> vec3<f32> { return color * rcp(max3(color) + 1.0); }
fn reverse_tonemap(color: vec3<f32>) -> vec3<f32> { return color * rcp(1.0 - max3(color)); }

// The following 3 functions are from Playdead (MIT-licensed)
// https://github.com/playdeadgames/temporal/blob/master/Assets/Shaders/TemporalReprojection.shader
fn RGB_to_YCoCg(rgb: vec3<f32>) -> vec3<f32> {
    let y = (rgb.r / 4.0) + (rgb.g / 2.0) + (rgb.b / 4.0);
    let co = (rgb.r / 2.0) - (rgb.b / 2.0);
    let cg = (-rgb.r / 4.0) + (rgb.g / 2.0) - (rgb.b / 4.0);
    return vec3(y, co, cg);
}

fn YCoCg_to_RGB(ycocg: vec3<f32>) -> vec3<f32> {
    let r = ycocg.x + ycocg.y - ycocg.z;
    let g = ycocg.x + ycocg.z;
    let b = ycocg.x - ycocg.y - ycocg.z;
    return saturate(vec3(r, g, b));
}

fn clip_towards_aabb_center(history_color: vec3<f32>, current_color: vec3<f32>, aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> vec3<f32> {
    let p_clip = 0.5 * (aabb_max + aabb_min);
    let e_clip = 0.5 * (aabb_max - aabb_min) + 0.00000001;
    let v_clip = history_color - p_clip;
    let v_unit = v_clip / e_clip;
    let a_unit = abs(v_unit);
    let ma_unit = max3(a_unit);
    if ma_unit > 1.0 {
        return p_clip + (v_clip / ma_unit);
    } else {
        return history_color;
    }
}

fn sample_history(u: f32, v: f32) -> vec3<f32> {
    return textureSample(history, linear_sampler, vec2(u, v)).rgb;
}

fn sample_view_target(uv: vec2<f32>) -> vec3<f32> {
    var sample = textureSample(view_target, nearest_sampler, uv).rgb;
    sample = tonemap(sample);
    return RGB_to_YCoCg(sample);
}

// The texel `uv` falls in, clamped to the target (Bevy's nearest sampler clamps to the edge):
// the depth and motion vectors are loaded, as they may be multisampled.
fn texel(uv: vec2<f32>, size: vec2<f32>) -> vec2<i32> {
    return clamp(vec2<i32>(floor(uv * size)), vec2(0), vec2<i32>(size) - 1);
}

fn sample_depth(uv: vec2<f32>, size: vec2<f32>) -> f32 {
    return textureLoad(depth, texel(uv, size), 0);
}

// Where the camera alone moved the surface at `uv` and reverse-Z `depth` from, in clip space of the
// frame before; the sky (depth 0) a direction, from rotation alone.
fn previous_clip(uv: vec2<f32>, depth: f32) -> vec4<f32> {
    let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return taa.previous_clip_from_world * (taa.world_from_clip * vec4(ndc, depth, 1.0));
}

@fragment
fn taa_fs(@location(0) uv: vec2<f32>) -> Output {
    let texture_size = vec2<f32>(textureDimensions(view_target));
    let texel_size = 1.0 / texture_size;

    // Fetch the current sample
    let original_color = textureSample(view_target, nearest_sampler, uv);
    var current_color = original_color.rgb;
    current_color = tonemap(current_color);
    let own_depth = sample_depth(uv, texture_size);

    var history_confidence: f32;
    if (taa.flags.x > 0.5) {
        history_confidence = 1.0 / MIN_HISTORY_BLEND_RATE;
    } else {
        // Pick the closest motion_vector from 5 samples (reduces aliasing on the edges of moving entities)
        // https://advances.realtimerendering.com/s2014/index.html#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING, slide 27
        let offset = texel_size * 2.0;
        let d_uv_tl = uv + vec2(-offset.x, offset.y);
        let d_uv_tr = uv + vec2(offset.x, offset.y);
        let d_uv_bl = uv + vec2(-offset.x, -offset.y);
        let d_uv_br = uv + vec2(offset.x, -offset.y);
        var closest_uv = uv;
        let d_tl = sample_depth(d_uv_tl, texture_size);
        let d_tr = sample_depth(d_uv_tr, texture_size);
        var closest_depth = own_depth;
        let d_bl = sample_depth(d_uv_bl, texture_size);
        let d_br = sample_depth(d_uv_br, texture_size);
        if d_tl > closest_depth {
            closest_uv = d_uv_tl;
            closest_depth = d_tl;
        }
        if d_tr > closest_depth {
            closest_uv = d_uv_tr;
            closest_depth = d_tr;
        }
        if d_bl > closest_depth {
            closest_uv = d_uv_bl;
            closest_depth = d_bl;
        }
        if d_br > closest_depth {
            closest_uv = d_uv_br;
            closest_depth = d_br;
        }
        var closest_motion_vector = textureLoad(motion_vectors, texel(closest_uv, texture_size), 0).rg;
        // Where nothing was drawn (the sky), the camera's rotation alone moved it: Bevy's prepass
        // writes the sky's motion vector, the main pass here does not draw it.
        if closest_depth == 0.0 {
            let previous = previous_clip(closest_uv, 0.0);
            let ndc = vec2(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
            closest_motion_vector = (ndc - previous.xy / previous.w) * vec2(0.5, -0.5);
        }

        // Reproject to find the equivalent sample from the past
        // Uses 5-sample Catmull-Rom filtering (reduces blurriness)
        // Catmull-Rom filtering: https://gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1
        // Ignoring corners: https://www.activision.com/cdn/research/Dynamic_Temporal_Antialiasing_and_Upsampling_in_Call_of_Duty_v4.pdf#page=68
        // Technically we should renormalize the weights since we're skipping the corners, but it's basically the same result
        let history_uv = uv - closest_motion_vector;
        let sample_position = history_uv * texture_size;
        let texel_center = floor(sample_position - 0.5) + 0.5;
        let f = sample_position - texel_center;
        let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
        let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
        let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
        let w3 = f * f * (-0.5 + 0.5 * f);
        let w12 = w1 + w2;
        let texel_position_0 = (texel_center - 1.0) * texel_size;
        let texel_position_3 = (texel_center + 2.0) * texel_size;
        let texel_position_12 = (texel_center + (w2 / w12)) * texel_size;
        var history_color = sample_history(texel_position_12.x, texel_position_0.y) * w12.x * w0.y;
        history_color += sample_history(texel_position_0.x, texel_position_12.y) * w0.x * w12.y;
        history_color += sample_history(texel_position_12.x, texel_position_12.y) * w12.x * w12.y;
        history_color += sample_history(texel_position_3.x, texel_position_12.y) * w3.x * w12.y;
        history_color += sample_history(texel_position_12.x, texel_position_3.y) * w12.x * w3.y;

        // Constrain past sample with 3x3 YCoCg variance clipping (reduces ghosting)
        // YCoCg: https://advances.realtimerendering.com/s2014/index.html#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING, slide 33
        // Variance clipping: https://developer.download.nvidia.com/gameworks/events/GDC2016/msalvi_temporal_supersampling.pdf
        let s_tl = sample_view_target(uv + vec2(-texel_size.x,  texel_size.y));
        let s_tm = sample_view_target(uv + vec2( 0.0,           texel_size.y));
        let s_tr = sample_view_target(uv + vec2( texel_size.x,  texel_size.y));
        let s_ml = sample_view_target(uv + vec2(-texel_size.x,  0.0));
        let s_mm = RGB_to_YCoCg(current_color);
        let s_mr = sample_view_target(uv + vec2( texel_size.x,  0.0));
        let s_bl = sample_view_target(uv + vec2(-texel_size.x, -texel_size.y));
        let s_bm = sample_view_target(uv + vec2( 0.0,          -texel_size.y));
        let s_br = sample_view_target(uv + vec2( texel_size.x, -texel_size.y));
        let moment_1 = s_tl + s_tm + s_tr + s_ml + s_mm + s_mr + s_bl + s_bm + s_br;
        let moment_2 = (s_tl * s_tl) + (s_tm * s_tm) + (s_tr * s_tr) + (s_ml * s_ml) + (s_mm * s_mm) + (s_mr * s_mr) + (s_bl * s_bl) + (s_bm * s_bm) + (s_br * s_br);
        let mean = moment_1 / 9.0;
        let variance = (moment_2 / 9.0) - (mean * mean);
        let std_deviation = sqrt(max(variance, vec3(0.0)));
        history_color = RGB_to_YCoCg(history_color);
        history_color = clip_towards_aabb_center(history_color, s_mm, mean - std_deviation, mean + std_deviation);
        history_color = YCoCg_to_RGB(history_color);

        // How confident we are that the history is representative of the current frame
        history_confidence = textureSample(history, nearest_sampler, uv).a;
        let pixel_motion_vector = abs(closest_motion_vector) * texture_size;
        if pixel_motion_vector.x < 0.01 && pixel_motion_vector.y < 0.01 {
            // Increment when pixels are not moving
            history_confidence += 10.0;
        } else {
            // Else reset
            history_confidence = 1.0;
        }

        // Blend current and past sample
        // Use more of the history if we're confident in it (reduces noise when there is no motion)
        // https://hhoppe.com/supersample.pdf, section 4.1
        var current_color_factor = clamp(1.0 / history_confidence, MIN_HISTORY_BLEND_RATE, DEFAULT_HISTORY_BLEND_RATE);

        // Reject history when motion vectors point off screen
        if any(saturate(history_uv) != history_uv) {
            current_color_factor = 1.0;
            history_confidence = 1.0;
        }

        // Disocclusion (#356): the history pixel held something clearly nearer than this
        // pixel's surface, moved by the camera alone, would have been.
        if taa.flags.y > 0.5 && taa.flags.w > 0.5 && closest_depth > 0.0 {
            // Or than the nearest surface beside it (#676): the jitter puts an edge or something
            // thin into this pixel one frame and next to it the other, where the taps above, two
            // pixels out, miss it. It was not hidden then.
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    let beside_uv = uv + vec2(f32(x), f32(y)) * texel_size;
                    let beside = sample_depth(beside_uv, texture_size);
                    if beside > closest_depth {
                        closest_uv = beside_uv;
                        closest_depth = beside;
                    }
                }
            }
            let expected = previous_clip(closest_uv, closest_depth);
            let expected_depth = expected.z / expected.w;
            let held = textureLoad(previous_depth, texel(history_uv, texture_size), 0).r;
            if held > expected_depth * (1.0 + DISOCCLUSION_MARGIN) {
                current_color_factor = 1.0;
                history_confidence = 1.0;
            }
        }

        // The reactive mask (#356): where blended draws, water or particles changed the opaque
        // scene, lean on the current frame, their own motion unknown.
        if taa.flags.z > 0.5 {
            let behind = tonemap(textureLoad(opaque, texel(uv, texture_size), 0).rgb);
            let reactive = saturate(max3(abs(current_color - behind)) * REACTIVE_SCALE);
            current_color_factor = mix(current_color_factor, 1.0, reactive * REACTIVE_MAX);
            history_confidence = mix(history_confidence, 1.0, reactive);
        }

        current_color = mix(history_color, current_color, current_color_factor);
    }

    // Write output to history and view target
    var out: Output;
    out.history = vec4(current_color, history_confidence);
    current_color = reverse_tonemap(current_color);
    out.view_target = vec4(current_color, original_color.a);
    out.depth = own_depth;
    return out;
}

// ---------------------------------------------------------------- upscaling

// The resolve with a history of the output's size over a smaller frame (`TemporalAntiAliasing::
// upscale`): temporal upsampling as Unreal Engine 4's (Karis 2014, "High Quality Temporal
// Supersampling", the slides above) and AMD FSR 2's accumulation do it. Each output pixel takes the
// jittered frame's samples by how near they fell to its centre, and leans on them as much as any
// did; over the jitter's phases every output pixel gets samples of its own. The history is
// reprojected, clipped and rejected as in `taa_fs`.

// Blackman-Harris (3.3 pixels wide) as a Gaussian, as Unreal's filter.
fn sample_weight(d: vec2<f32>) -> f32 { return exp(-2.29 * dot(d, d)); }

@fragment
fn taa_upscale_fs(@location(0) uv: vec2<f32>) -> Output {
    let input_size = vec2<f32>(textureDimensions(view_target));
    let output_size = vec2<f32>(textureDimensions(history));
    let ratio = output_size / input_size;
    let jitter = taa.upscale.xy;
    // The output pixel's centre in render pixels, and the render pixel whose sample is nearest.
    let position = uv * input_size;
    let nearest = floor(position - jitter);
    let last = vec2<i32>(input_size) - 1;

    // The 3×3 samples around it: their colours by nearness in output pixels (sharp, the history's
    // supply) and in render pixels (smooth, for a pixel without history), and their variance.
    var sharp = vec4(0.0);
    var smooth_color = vec4(0.0);
    var moment_1 = vec3(0.0);
    var moment_2 = vec3(0.0);
    var closest_depth = 0.0;
    var closest = vec2<i32>(nearest);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let pixel = clamp(vec2<i32>(nearest) + vec2(x, y), vec2(0), last);
            let color = tonemap(textureLoad(view_target, pixel, 0).rgb);
            let away = nearest + vec2(f32(x), f32(y)) + 0.5 + jitter - position;
            sharp += vec4(color, 1.0) * sample_weight(away * ratio);
            smooth_color += vec4(color, 1.0) * sample_weight(away);
            let ycocg = RGB_to_YCoCg(color);
            moment_1 += ycocg;
            moment_2 += ycocg * ycocg;
            // The nearest surface's motion, so that a moving edge takes its own.
            let d = textureLoad(depth, pixel, 0);
            if d > closest_depth {
                closest_depth = d;
                closest = pixel;
            }
        }
    }
    let own = clamp(vec2<i32>(nearest), vec2(0), last);
    let own_depth = textureLoad(depth, own, 0);
    let current_color = smooth_color.rgb / smooth_color.w;
    var resolved = current_color;
    var history_confidence = 1.0;
    let closest_uv = (vec2<f32>(closest) + 0.5 + jitter) / input_size;
    var motion = textureLoad(motion_vectors, closest, 0).rg;
    if closest_depth == 0.0 {
        let previous = previous_clip(closest_uv, 0.0);
        let ndc = vec2(closest_uv.x * 2.0 - 1.0, 1.0 - closest_uv.y * 2.0);
        motion = (ndc - previous.xy / previous.w) * vec2(0.5, -0.5);
    }
    let history_uv = uv - motion;

    var rejected = taa.flags.x > 0.5 || any(saturate(history_uv) != history_uv);
    if taa.flags.y > 0.5 && taa.flags.w > 0.5 && closest_depth > 0.0 {
        let expected = previous_clip(closest_uv, closest_depth);
        let held = textureLoad(previous_depth, texel(history_uv, output_size), 0).r;
        rejected = rejected || held > expected.z / expected.w * (1.0 + DISOCCLUSION_MARGIN);
    }
    if !rejected {
        let mean = moment_1 / 9.0;
        // What stands still may differ more: its samples of a detail finer than a render pixel come
        // over several frames, and a few pixels of one do not span them.
        let still = all(abs(motion) * output_size < vec2(0.01));
        let deviation = select(1.0, 1.5, still) * sqrt(max(moment_2 / 9.0 - mean * mean, vec3(0.0)));
        var history_color = RGB_to_YCoCg(history_catmull_rom(history_uv, output_size));
        history_color = YCoCg_to_RGB(clip_towards_aabb_center(history_color, mean, mean - deviation, mean + deviation));

        // As `taa_fs`: more of the history the longer the pixel stands still.
        history_confidence = textureLoad(history, texel(uv, output_size), 0).a;
        if still {
            history_confidence += 10.0;
        } else {
            history_confidence = 1.0;
        }
        var factor = clamp(1.0 / history_confidence, MIN_HISTORY_BLEND_RATE, DEFAULT_HISTORY_BLEND_RATE);
        // A frame without a sample near this pixel says little about it.
        let near = saturate(sharp.w);
        factor *= near;
        var supply = mix(current_color, sharp.rgb / max(sharp.w, 1e-4), near);
        if taa.flags.z > 0.5 {
            let behind = tonemap(textureLoad(opaque, own, 0).rgb);
            let drawn = tonemap(textureLoad(view_target, own, 0).rgb);
            let reactive = saturate(max3(abs(drawn - behind)) * REACTIVE_SCALE);
            factor = mix(factor, 1.0, reactive * REACTIVE_MAX);
            supply = mix(supply, current_color, reactive);
            history_confidence = mix(history_confidence, 1.0, reactive);
        }
        resolved = mix(history_color, supply, factor);
    }

    var out: Output;
    out.history = vec4(resolved, history_confidence);
    out.view_target = vec4(reverse_tonemap(resolved), textureLoad(view_target, own, 0).a);
    out.depth = own_depth;
    return out;
}

// `taa_fs`'s 5-sample Catmull-Rom of the history, of `size`, at `uv`.
fn history_catmull_rom(uv: vec2<f32>, size: vec2<f32>) -> vec3<f32> {
    let sample_position = uv * size;
    let texel_center = floor(sample_position - 0.5) + 0.5;
    let f = sample_position - texel_center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let p0 = (texel_center - 1.0) / size;
    let p3 = (texel_center + 2.0) / size;
    let p12 = (texel_center + (w2 / w12)) / size;
    var weights = array<f32, 5>(w12.x * w0.y, w0.x * w12.y, w12.x * w12.y, w3.x * w12.y, w12.x * w3.y);
    var points = array<vec2<f32>, 5>(vec2(p12.x, p0.y), vec2(p0.x, p12.y), p12, vec2(p3.x, p12.y), vec2(p12.x, p3.y));
    var color = vec3(0.0);
    var total = 0.0;
    for (var i = 0; i < 5; i++) {
        color += textureSampleLevel(history, linear_sampler, points[i], 0.0).rgb * weights[i];
        total += weights[i];
    }
    // Renormalised for the corners left out: the history is read back every frame.
    return max(color / total, vec3(0.0));
}

// The frame stretched to the output, while the resolve compiles in the background.
@fragment
fn stretch_fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSampleLevel(view_target, linear_sampler, uv, 0.0);
}

// ---------------------------------------------------------------- sharpening

// Bevy 0.20's `robust_contrast_adaptive_sharpening.wesl` (AMD FidelityFX RCAS, MIT), without its
// denoise, over the resolved HDR frame in the resolve's reversible tone-mapped space (Bevy runs it
// after tone mapping, on display values).

@group(0) @binding(0) var sharpen_input: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sharpness: vec4<f32>;

// This is set at the limit of providing unnatural results for sharpening.
const FSR_RCAS_LIMIT = 0.1875;
// -4.0 instead of -1.0 to avoid issues with MSAA.
const peakC = vec2<f32>(10.0, -40.0);

fn sharpen_tap(p: vec2<i32>) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(sharpen_input));
    return tonemap(textureLoad(sharpen_input, clamp(p, vec2(0), size - 1), 0).rgb);
}

@fragment
fn sharpen_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy);
    // Algorithm uses minimal 3x3 pixel neighborhood.
    //    b
    //  d e f
    //    h
    let b = sharpen_tap(p + vec2(0, -1));
    let d = sharpen_tap(p + vec2(-1, 0));
    let e_full = textureLoad(sharpen_input, p, 0);
    let e = tonemap(e_full.rgb);
    let f = sharpen_tap(p + vec2(1, 0));
    let h = sharpen_tap(p + vec2(0, 1));
    // Min and max of ring.
    let mn4 = min(min(b, d), min(f, h));
    let mx4 = max(max(b, d), max(f, h));
    // Limiters
    // 4.0 to avoid issues with MSAA.
    let hitMin = mn4 / (4.0 * mx4);
    let hitMax = (peakC.x - mx4) / (peakC.y + 4.0 * mn4);
    let lobeRGB = max(-hitMin, hitMax);
    let lobe = max(-FSR_RCAS_LIMIT, min(0.0, max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)))) * sharpness.x;
    let sharpened = (lobe * b + lobe * d + lobe * f + lobe * h + e) / (4.0 * lobe + 1.0);
    // Within the neighbourhood, so below 1 and reversible.
    return vec4(reverse_tonemap(clamp(sharpened, min(mn4, e), max(mx4, e))), e_full.a);
}
