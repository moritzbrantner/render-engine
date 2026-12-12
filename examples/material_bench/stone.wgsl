// asset-tooling's `stone` material family (`src/procedural-materials.ts`, generator
// `asset-tooling/procedural-materials` version 2: cobble, rock and slate) ported to WGSL for the
// GPU generation evaluation (#214, `examples/material_gpu_gen.rs`, `docs/material-bench.md`).
// Evidence, not an engine shader: the engine never compiles it.
//
// One fragment per texel of a square map. `fs_generate` writes the base colour (sRGB bytes) and
// the glTF ORM map quantised as the CPU's `byte()` does, and the height as a float; `fs_normal`
// takes the normal from the height by the CPU's wrapped central differences; `fs_down*` build the
// mip chain; `fs_evaluate` is the same function evaluated per screen pixel instead of baked
// (height three times for the normal), for its cost. Everything is f32 where the CPU computes in
// f64 and stores f32 fields. The integer hash is exact on every backend; the rest is IEEE f32
// arithmetic, which drivers may contract into fused multiply-adds.
//
// Written so naga translates it to GLSL ES 3.00 for the WebGL 2 page: fragment stages only, and
// no integer `%` on negative operands (GLSL leaves those undefined).

struct Params {
    // size (texels a side), material stream, pattern (0 cobble, 1 rock, 2 slate), low height percentile
    ints: vec4<u32>,
    // cells, gap, rounding, cracks
    shape: vec4<f32>,
    // layers, variation, moss, roughness
    more: vec4<f32>,
    // colour (sRGB 0..1), normalStrength
    colour: vec4<f32>,
    // gap colour (sRGB 0..1), span between height percentiles
    gap_colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
// fs_normal: the height; fs_down*: the level above.
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct FullScreen {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> FullScreen {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: FullScreen;
    out.position = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x, 1.0 - xy.y);
    return out;
}

// --- asset-tooling's deterministic maths ------------------------------------------------------

fn clamp01(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

// JS `a + (b - a) * t`, not WGSL's `mix` (another rounding).
fn mixf(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

// asset-tooling's `smoothstep`, which also runs with a > b.
fn smoothstep_js(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp01((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}

// `((a % m) + m) % m` for the small lattice indices here, on unsigned operands only.
fn imod(a: i32, m: i32) -> i32 {
    return i32(bitcast<u32>(a + m * 1024) % bitcast<u32>(m));
}

// The kit's pcg3d lattice returns three lanes. Worley uses all three from a single hash.
fn cell(x: i32, y: i32, stream: u32) -> vec3<u32> {
    var v = vec3<u32>(bitcast<u32>(x), bitcast<u32>(y), stream) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

fn rnd(x: i32, y: i32, s: u32) -> f32 {
    return f32(cell(x, y, s).x >> 8u) / 16777216.0;
}

const S: f32 = 0.7071067811865476;

// GX[h] * dx + GY[h] * dy for the eight gradients.
fn grad(h: u32, dx: f32, dy: f32) -> f32 {
    switch h {
        case 0u: { return dx; }
        case 1u: { return -dx; }
        case 2u: { return dy; }
        case 3u: { return -dy; }
        case 4u: { return S * dx + S * dy; }
        case 5u: { return -S * dx + S * dy; }
        case 6u: { return S * dx + -S * dy; }
        default: { return -S * dx + -S * dy; }
    }
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn gradient_noise(x: f32, y: f32, px: i32, py: i32, s: u32) -> f32 {
    let fx0 = floor(x);
    let fy0 = floor(y);
    let ix = i32(fx0);
    let iy = i32(fy0);
    let fx = x - fx0;
    let fy = y - fy0;
    let x0 = imod(ix, px);
    let x1 = imod(ix + 1, px);
    let y0 = imod(iy, py);
    let y1 = imod(iy + 1, py);
    let u = fade(fx);
    let v = fade(fy);
    let a = mixf(grad(cell(x0, y0, s).x >> 29u, fx, fy), grad(cell(x1, y0, s).x >> 29u, fx - 1.0, fy), u);
    let b = mixf(grad(cell(x0, y1, s).x >> 29u, fx, fy - 1.0), grad(cell(x1, y1, s).x >> 29u, fx - 1.0, fy - 1.0), u);
    return mixf(a, b, v) * 1.4142135623730951;
}

fn fbm(u: f32, v: f32, fx: i32, fy: i32, octaves: i32, s: u32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    var ax = fx;
    var ay = fy;
    for (var o = 0; o < octaves; o += 1) {
        sum += amp * gradient_noise(u * f32(ax), v * f32(ay), ax, ay, s + u32(o) * 1013u);
        norm += amp;
        amp *= 0.5;
        ax *= 2;
        ay *= 2;
    }
    return sum / norm;
}

fn fbm01(u: f32, v: f32, f: i32, octaves: i32, s: u32) -> f32 {
    return clamp01(0.5 + 0.5 * fbm(u, v, f, f, octaves, s));
}

struct Worley {
    f1: f32,
    f2: f32,
    id: u32,
}

fn worley(u: f32, v: f32, nx: i32, ny: i32, jitter: f32, s: u32) -> Worley {
    let x = u * f32(nx);
    let y = v * f32(ny);
    let cx = floor(x);
    let cy = floor(y);
    // Express neighbouring features relative to this texel, before adding their random offsets.
    let origin = vec2(0.5 * (1.0 - jitter)) - vec2(x - cx, y - cy);
    let cell_scale = jitter / 65536.0;
    var nearest = 1e9;
    var second = 1e9;
    var id = 0u;
    for (var j = -1; j <= 1; j += 1) {
        for (var i = -1; i <= 1; i += 1) {
            let gx = imod(i32(cx) + i, nx);
            let gy = imod(i32(cy) + j, ny);
            let h = cell(gx, gy, s);
            let delta = (origin + vec2<f32>(f32(i), f32(j))) + cell_scale * vec2<f32>(h.xy >> vec2u(16u));
            let distance_squared = dot(delta, delta);
            if distance_squared < nearest {
                second = nearest;
                nearest = distance_squared;
                id = h.z;
            } else if distance_squared < second {
                second = distance_squared;
            }
        }
    }
    return Worley(sqrt(nearest), sqrt(second), id);
}

// --- the stone family -------------------------------------------------------------------------

struct Texel {
    // sRGB colour after the shade, 0..1 (unclamped)
    rgb: vec3<f32>,
    h: f32,
    rough: f32,
}

fn stone(u: f32, v: f32) -> Texel {
    let pattern = p.ints.z;
    let seed = p.ints.y;
    let C = i32(p.shape.x);
    let gap = p.shape.y;
    let rounding = p.shape.z;
    let cracks = p.shape.w;
    let L = i32(p.more.x);
    let variation = p.more.y;
    let moss = p.more.z;
    let roughness = p.more.w;
    let moss_rgb = vec3<f32>(0.27, 0.36, 0.13);
    var rgb = p.colour.xyz;
    var h: f32;
    var shade: f32;
    var rough = roughness;
    var low: f32;
    if pattern == 0u {
        let w = worley(u, v, C, C, 0.8, seed);
        let edge = w.f2 - w.f1;
        let id = w.id;
        let gw = 0.04 + gap * 0.3;
        let inside = smoothstep_js(gw, gw + 0.04 + rounding * 0.35, edge);
        let dome = 1.0 - (1.0 - inside) * (1.0 - inside);
        let tilt = (f32(id >> 24u) / 255.0 - 0.5) * 0.12;
        let surface = 0.06 * fbm(u, v, C * 4, C * 4, 3, seed + 1u);
        let dirt = 0.1 + 0.08 * fbm(u, v, C * 3, C * 3, 2, seed + 2u);
        let stone_h = 0.35 + 0.5 * dome + tilt + surface;
        var k = 0.0;
        if edge > gw {
            k = smoothstep_js(gw, gw + 0.03, edge);
        }
        h = mixf(dirt, stone_h, k);
        let tone = 1.0 + variation * 0.4 * (f32((id >> 16u) & 255u) / 255.0 - 0.5);
        shade = tone * (0.75 + 0.3 * dome) * (1.0 + surface);
        let earth = 0.8 + 0.3 * fbm01(u, v, C * 2, 2, seed + 3u);
        for (var j = 0u; j < 3u; j += 1u) {
            let speck = f32((id >> (12u - 4u * j)) & 15u) / 15.0 - 0.5;
            rgb[j] = mixf(
                p.gap_colour[j] * earth / max(shade, 0.2),
                rgb[j] * (1.0 + variation * 0.12 * speck),
                k,
            );
        }
        rough = mixf(0.95, roughness, k);
        low = 1.0 - k;
    } else if pattern == 1u {
        let wu = 0.08 * fbm(u, v, 2, 2, 3, seed + 4u);
        let wv = 0.08 * fbm(u, v, 2, 2, 3, seed + 5u);
        var ridged = 0.0;
        var amp = 1.0;
        var norm = 0.0;
        var fq = 3;
        for (var o = 0; o < 5; o += 1) {
            let n = gradient_noise((u + wu) * f32(fq), (v + wv) * f32(fq), fq, fq, seed + 6u + u32(o));
            ridged += amp * (1.0 - abs(n));
            norm += amp;
            amp *= 0.5;
            fq *= 2;
        }
        ridged /= norm;
        h = 0.2 + 0.7 * ridged;
        shade = (0.7 + 0.45 * ridged) * (1.0 + variation * 0.3 * fbm(u, v, 3, 3, 3, seed + 7u));
        low = 1.0 - ridged;
    } else {
        let t = v * f32(L) + 0.7 * fbm(u, v, 2, 3, 3, seed + 8u);
        let kf = floor(t);
        let lt = t - kf;
        let bed = imod(i32(kf), L);
        let lip = smoothstep_js(0.0, 0.12, lt) * (1.0 - 0.35 * smoothstep_js(0.85, 1.0, lt));
        h = (0.35 + 0.25 * rnd(bed, 1, seed + 9u) + 0.25 * lt) * lip + 0.05 * fbm(u, v, 12, 12, 3, seed + 10u);
        shade = (1.0 + variation * 0.35 * (rnd(bed, 2, seed + 9u) - 0.5)) * (0.8 + 0.3 * lip)
            * (1.0 + 0.06 * fbm(u, v, 24, 6, 2, seed + 11u));
        low = 1.0 - lip;
    }
    if cracks > 0.0 {
        var w: Worley;
        if pattern == 2u {
            w = worley(u, v, C, max(1, i32(floor(f32(L) / 2.0 + 0.5))), 0.9, seed + 12u);
        } else if pattern == 0u {
            w = worley(u, v, 3 * C, 3 * C, 0.9, seed + 12u);
        } else {
            w = worley(u, v, C, C, 0.9, seed + 12u);
        }
        let crack = smoothstep_js(0.02 + cracks * 0.05, 0.0, w.f2 - w.f1) * cracks;
        if pattern != 0u || low < 0.5 {
            h -= 0.3 * crack;
            shade *= 1.0 - 0.45 * crack;
            low = max(low, crack);
        }
    }
    if moss > 0.0 {
        let m = clamp01(moss * 1.8 * low * smoothstep_js(0.4, 0.75, fbm01(u, v, 5, 4, seed + 13u)));
        for (var j = 0u; j < 3u; j += 1u) {
            rgb[j] = mixf(rgb[j], moss_rgb[j] / max(shade, 0.2), m);
        }
        rough = mixf(rough, 0.95, m);
    }
    return Texel(rgb * shade, clamp01(h), clamp01(rough));
}

// `byte(x) / 255`: Math.round(clamp01(x) * 255), stored exactly by an 8-bit unorm target.
fn quantise(x: f32) -> f32 {
    return floor(clamp01(x) * 255.0 + 0.5) / 255.0;
}

// --- passes -----------------------------------------------------------------------------------

struct Generated {
    @location(0) base_color: vec4<f32>,
    @location(1) orm: vec4<f32>,
    @location(2) height: vec4<f32>,
}

@fragment
fn fs_generate(@builtin(position) at: vec4<f32>) -> Generated {
    // Texel centres: (x + 0.5) / size, rows top first, as asset-tooling's `each`.
    let size = f32(p.ints.x);
    let t = stone(at.x / size, at.y / size);
    var out: Generated;
    // The shipped colour alpha packs the height byte between the kit's measured percentiles.
    let height_byte = floor(clamp01(t.h) * 255.0 + 0.5);
    let alpha = quantise(0.5 + 0.5 * clamp01((height_byte - f32(p.ints.w)) / p.gap_colour.w));
    out.base_color = vec4<f32>(quantise(t.rgb.x), quantise(t.rgb.y), quantise(t.rgb.z), alpha);
    out.orm = vec4<f32>(1.0, quantise(t.rough), 0.0, 1.0);
    // The CPU keeps its fields in a Float32Array: the height is an f32 on both sides.
    out.height = vec4<f32>(t.h, 0.0, 0.0, 1.0);
    return out;
}

fn height_at(x: i32, y: i32) -> f32 {
    let n = i32(p.ints.x);
    return textureLoad(source, vec2<i32>(imod(x, n), imod(y, n)), 0).x;
}

@fragment
fn fs_normal(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let x = i32(at.x);
    let y = i32(at.y);
    // Slopes per tile, so every size has the same relief.
    let k = p.colour.w * f32(p.ints.x) / 64.0;
    let dx = (height_at(x + 1, y) - height_at(x - 1, y)) * 0.5 * k;
    let dy_up = (height_at(x, y - 1) - height_at(x, y + 1)) * 0.5 * k;
    let len = sqrt(dx * dx + dy_up * dy_up + 1.0);
    return vec4<f32>(quantise(0.5 - 0.5 * dx / len), quantise(0.5 - 0.5 * dy_up / len), quantise(0.5 + 0.5 / len), 1.0);
}

// The 2 × 2 box of the level above (bilinear at the shared corner), in the views' encoding: an
// sRGB view filters the base colour in linear light.
@fragment
fn fs_down(in: FullScreen) -> @location(0) vec4<f32> {
    return textureSampleLevel(source, linear_sampler, in.uv, 0.0);
}

@fragment
fn fs_down_normal(in: FullScreen) -> @location(0) vec4<f32> {
    let n = normalize(textureSampleLevel(source, linear_sampler, in.uv, 0.0).xyz * 2.0 - 1.0);
    return vec4<f32>(n * 0.5 + 0.5, 1.0);
}

// Per-pixel evaluation instead of a baked map: four tiles across the view's height, the normal
// from two more height evaluations a texel of a `size` map apart, lit by a fixed light. The
// material function's own cost per covered pixel and layer, without the engine's lighting.
@fragment
fn fs_evaluate(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = at.xy / 720.0 * 4.0;
    let u = fract(uv.x);
    let v = fract(uv.y);
    let e = 1.0 / f32(p.ints.x);
    let t = stone(u, v);
    let hx = stone(fract(u + e), v).h;
    let hy = stone(u, fract(v + e)).h;
    let k = p.colour.w * f32(p.ints.x) / 64.0;
    let n = normalize(vec3<f32>(-(hx - t.h) * k, (hy - t.h) * k, 1.0));
    let lit = max(dot(n, normalize(vec3<f32>(0.4, 0.6, 0.7))), 0.0);
    return vec4<f32>(clamp(t.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * (0.2 + 0.8 * lit), 1.0);
}
