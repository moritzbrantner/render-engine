// Screen-space overlay (`Scene::overlay`): quads drawn over the tone-mapped Rgba16Float frame
// before the blit, alpha blended source-over like Bevy UI's nodes over its main texture.
// Rectangles arrive in clip space with a linear RGB colour and straight alpha; no depth, exposure
// or tone mapping applies. A quad's colour tints its image (white for none, Bevy `ImageNode`),
// and its rounded corners are cut by its signed distance, anti-aliased over a pixel as in Bevy
// UI (`ui.wgsl`: `sd_rounded_box`, `antialias`).

@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var image_sampler: sampler;

struct Rectangle {
    @location(0) clip: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) shape: vec3<f32>,
    @location(3) uv: vec4<f32>,
}

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) local: vec2<f32>,
    @location(2) shape: vec3<f32>,
    @location(3) uv: vec2<f32>,
}

@vertex
fn overlay_vs(rect: Rectangle, @builtin(vertex_index) vertex: u32) -> Varyings {
    // Triangle strip order: top left, bottom left, top right, bottom right.
    let corner = vec2<bool>((vertex & 2u) != 0u, (vertex & 1u) != 0u);
    let clip = select(rect.clip.xy, rect.clip.zw, corner);
    let local = select(-rect.shape.xy, rect.shape.xy, corner);
    let uv = select(rect.uv.xy, rect.uv.zw, corner);
    return Varyings(vec4(clip, 0.0, 1.0), rect.color, local, rect.shape, uv);
}

// Signed distance from `point` to a box of half size `half` with corners rounded to `radius`.
fn rounded_box(point: vec2<f32>, half: vec2<f32>, radius: f32) -> f32 {
    let q = abs(point) - half + radius;
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

@fragment
fn overlay_fs(in: Varyings) -> @location(0) vec4<f32> {
    let texel = textureSample(image, image_sampler, in.uv);
    let coverage = saturate(0.5 - rounded_box(in.local, in.shape.xy, in.shape.z));
    let color = in.color * texel;
    return vec4(color.rgb, color.a * coverage);
}
