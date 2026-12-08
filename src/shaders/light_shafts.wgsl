// ---------------------------------------------------------------- light shafts (#279)
//
// Appended to lit.wgsl's module (`lit_source`) for the light shafts' two fullscreen passes, over
// the frame group and the water part's lighting group: the scene depth at binding 11
// (`water_scene_depth`, multisampled; sample 0) and, in the composite, the march's target at
// binding 12 where the water part reads the scene colour (`water_scene_color`).
//
// The march takes each ray's first `frame.shafts.y` metres in `frame.shafts.x` steps from a
// per-pixel offset (interleaved gradient noise, fixed in screen space so a still view stays
// still), sampling the height fog's density (`height_fog_density`) and one hardware-filtered tap
// of the sun's cascades per step. Its in-scattered light is the analytic sun glow of
// `apply_height_fog` with the sun's visibility at each step in place of the fragment's: unshadowed
// it adds up to the same `glow × (1 − e^-depth)`, which the lit pass leaves to it. It writes the
// light (rgb) and the view distance it reached (a). The composite adds it to the resolved frame
// through a 4×4 tent weighted by how close each texel's distance is to the pixel's, which
// upsamples the half-resolution march and blurs the noise of both.

// Distances stand in for "nothing drawn" by this, within half-float range.
const SHAFTS_FAR: f32 = 60000.0;

@vertex
fn shafts_vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}

// Jimenez 2014's interleaved gradient noise: a blue-ish 0–1 offset per pixel.
fn shafts_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// The world position under a render pixel (`pixel` in pixels, `size` the render size) at
// reverse-Z `depth`, homogeneous.
fn shafts_unproject(pixel: vec2<f32>, size: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    let p = frame.world_from_clip * vec4(ndc, depth, 1.0);
    return p.xyz / p.w;
}

// How far from the eye the surface under a pixel is; `SHAFTS_FAR` where nothing was drawn.
fn shafts_distance(pixel: vec2<f32>, size: vec2<f32>, depth: f32) -> f32 {
    if (depth <= 0.0) {
        return SHAFTS_FAR;
    }
    return min(length(shafts_unproject(pixel, size, depth) - frame.eye.xyz), SHAFTS_FAR);
}

// The sun's visibility at `p`, `view_depth` metres in front of the camera: one hardware 2×2
// tap of the cascade that holds it, lit beyond the last.
fn shafts_sun_visibility(p: vec3<f32>, view_depth: f32) -> f32 {
    if (frame.flags.y < 0.5) {
        return 1.0;
    }
    let count = u32(frame.shadow.w);
    for (var i = 0u; i < count; i++) {
        if (view_depth < frame.cascade_params[i].x) {
            let clip = frame.cascade_clip_from_world[i]
                * vec4(p + frame.shadow.x * frame.direction_to_light.xyz, 1.0);
            let ndc = clip.xyz / clip.w;
            if (any(ndc.xy < vec2(-1.0)) || any(ndc.xy > vec2(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {
                return 1.0;
            }
            return sample_hardware(ndc.xy * vec2(0.5, -0.5) + vec2(0.5), ndc.z, i);
        }
    }
    return 1.0;
}

@fragment
fn shafts_march_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let scale = u32(frame.shafts.z);
    let size = textureDimensions(water_scene_depth);
    let texel = vec2<u32>(position.xy);
    // The nearest surface of the texel's block (reverse Z: the largest depth).
    var depth = 0.0;
    for (var y = 0u; y < scale; y++) {
        for (var x = 0u; x < scale; x++) {
            let q = min(texel * scale + vec2(x, y), size - vec2(1u));
            depth = max(depth, textureLoad(water_scene_depth, vec2<i32>(q), 0));
        }
    }
    let render = vec2<f32>(size);
    let pixel = (vec2<f32>(texel) + 0.5) * f32(scale);
    let distance = shafts_distance(pixel, render, depth);
    let dir = normalize(shafts_unproject(pixel, render, 1.0) - frame.eye.xyz);
    let lobe = pow(max(dot(dir, frame.direction_to_light.xyz), 0.0), frame.height_fog.z);
    // Under 0.2 % of the glow's peak the ray is not worth marching.
    if (lobe < 0.002) {
        return vec4(0.0, 0.0, 0.0, distance);
    }
    let reach = min(distance, frame.shafts.y);
    // Steps of one length, `shaft_distance / frame.shafts.x`: a ray that ends on a near surface
    // takes fewer, but at least 8, or its offsets show as a pattern.
    let most = u32(frame.shafts.x);
    let steps = clamp(u32(ceil(frame.shafts.x * reach / frame.shafts.y)), min(8u, most), most);
    let dt = reach / f32(steps);
    let jitter = shafts_noise(position.xy);
    let forward = dot(dir, frame.camera_forward.xyz);
    var depth_so_far = 0.0;
    var lit = 0.0;
    for (var i = 0u; i < steps; i++) {
        let t = (f32(i) + jitter) * dt;
        let p = frame.eye.xyz + dir * t;
        let step_depth = height_fog_density(p) * dt;
        if (step_depth > 0.0) {
            lit += exp(-depth_so_far) * (1.0 - exp(-step_depth))
                * shafts_sun_visibility(p, t * forward);
            depth_so_far += step_depth;
            // Past e^-6 the rest of the ray adds under 0.25 %.
            if (depth_so_far > 6.0) {
                break;
            }
        }
    }
    let glow = frame.height_fog_glow;
    let sun = frame.sun_color.rgb * frame.flags.x * glow.rgb * glow.a * lobe;
    return vec4(sun * lit, distance);
}

@fragment
fn shafts_composite_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let render = vec2<f32>(textureDimensions(water_scene_depth));
    let depth = textureLoad(water_scene_depth, vec2<i32>(position.xy), 0);
    let distance = shafts_distance(position.xy, render, depth);
    let marched = vec2<i32>(textureDimensions(water_scene_color));
    // The pixel's centre in march texels.
    let centre = position.xy / frame.shafts.z - 0.5;
    let base = vec2<i32>(floor(centre));
    var sum = vec3(0.0);
    var weight = 0.0;
    // At full resolution the centre is on a texel and the tent's fourth row and column weigh
    // nothing: 3×3.
    let last = select(2, 1, frame.shafts.z < 1.5);
    for (var y = -1; y <= last; y++) {
        for (var x = -1; x <= last; x++) {
            let at = base + vec2(x, y);
            let s = textureLoad(water_scene_color, clamp(at, vec2(0), marched - vec2(1)), 0);
            let d = abs(vec2<f32>(at) - centre);
            let tent = max(2.0 - d.x, 0.0) * max(2.0 - d.y, 0.0);
            let similar = exp(-20.0 * abs(s.a - distance) / max(distance, 1e-3));
            let w = tent * (similar + 1e-4);
            sum += s.rgb * w;
            weight += w;
        }
    }
    return vec4(sum / max(weight, 1e-6), 0.0);
}
