// ---------------------------------------------------------------- procedural grass (#298)

// The grass blades' draws (`renderer/grass.rs`), appended to `lit.wgsl` by `lit_source`: each
// blade the placement (`grass_place.wgsl`) kept is a triangle strip built from its stored shape,
// a quadratic Bezier from its root tilted by its lean and the wind, 7 segments near the camera
// and 3 beyond (folded into the far shape before the switch). It is shaded by the lit pass's
// `lit_radiance`: sun, moon, local lights through either light assignment, shadows, sky,
// environment and Bevy's diffuse transmission, then fog. Group 2 is the grass's own.

struct GrassBladeIn {
    root: vec3<f32>,
    size: u32,
    facing: u32,
    ground: u32,
    tilt: u32,
    traits: u32,
}

struct GrassSpeciesIn {
    shape: vec4<f32>,
    heights: vec4<f32>,
    root_color: vec4<f32>,
    tip_color: vec4<f32>,
    dry_color: vec4<f32>,
    surface: vec4<f32>,
    tone: vec4<f32>,
}

@group(2) @binding(0) var<storage, read> grass_blades: array<GrassBladeIn>;
@group(2) @binding(1) var<uniform> grass_species: array<GrassSpeciesIn, 4>;
// `GrassView`: near, distance, density, lod distance.
@group(2) @binding(2) var<uniform> grass_view: vec4<f32>;
// The placement's draw arguments: words 10 and 11 count the near and far blades.
@group(2) @binding(3) var<storage, read> grass_draws: array<u32, 12>;

struct GrassOut {
    @builtin(position) clip: vec4<f32>,
    // The blade lit and fogged at this vertex. Blades are thin and dense, so their fragments,
    // quads mostly at their edges, only interpolate: the lighting runs once per vertex
    // (15 along a near blade, its two edges apart for the rounded normal).
    @location(0) radiance: vec3<f32>,
}

fn grass_bezier(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, t: f32) -> vec3<f32> {
    let s = 1.0 - t;
    return s * s * p0 + 2.0 * s * t * p1 + t * t * p2;
}

fn grass_width(t: f32) -> f32 {
    return (1.0 - pow(t, 1.8)) * (1.0 - 0.25 * t);
}

fn grass_vertex(vertex: u32, blade_index: u32, segments: u32) -> GrassOut {
    let b = grass_blades[blade_index];
    let size = unpack2x16float(b.size);
    let h = size.x;
    let w = size.y;
    let facing = normalize(unpack2x16snorm(b.facing));
    let gxz = unpack2x16snorm(b.ground);
    let ground = vec3(gxz.x, sqrt(max(1.0 - dot(gxz, gxz), 0.0)), gxz.y);
    let tilt = unpack2x16float(b.tilt);
    let traits = b.traits;
    let species = traits & 3u;
    let tone = f32((traits >> 2u) & 127u) / 127.0;
    let blade_value = f32((traits >> 9u) & 127u) / 127.0;
    let dryness = f32((traits >> 16u) & 63u) / 63.0;
    let morph = f32((traits >> 22u) & 31u) / 31.0;
    let gust = f32((traits >> 27u) & 31u) / 31.0;
    let sp = grass_species[species];
    let root = b.root;

    let to_eye = frame.eye.xyz - root;
    let distance = length(to_eye);
    // Blades seen edge-on turn their plane a little to the camera (Ghost of Tsushima), so the
    // sward stays full from every side; the lean keeps its direction.
    var view = to_eye.xz;
    if (dot(view, view) < 1e-8) {
        view = facing;
    }
    view = normalize(view);
    let facing_view = dot(facing, view);
    let edge_on = 1.0 - abs(facing_view);
    let turned = normalize(facing + view * (select(-1.0, 1.0, facing_view >= 0.0) * 0.6 * edge_on));
    let side = vec3(-turned.y, 0.0, turned.x);

    // The spine: a quadratic Bezier rising from the root at the base lean and curving over to
    // the tip's, scaled to the blade's length.
    let lean = length(tilt);
    var dir = facing;
    if (lean > 1e-4) {
        dir = tilt / lean;
    }
    let curvature = sp.shape.z;
    let a_base = min(lean, 1.35) * (1.0 - 0.7 * curvature);
    let a_tip = min(min(lean, 1.35) * (1.0 + 0.6 * curvature) + 0.25 * curvature, 1.6);
    let base_dir = vec3(dir.x * sin(a_base), cos(a_base), dir.y * sin(a_base));
    let tip_dir = vec3(dir.x * sin(a_tip), cos(a_tip), dir.y * sin(a_tip));
    var p1 = base_dir * (0.5 * h);
    var p2 = p1 + tip_dir * (0.5 * h);
    // Jahrmann and Wimmer's length estimate of a quadratic Bezier.
    let estimate = (2.0 * length(p2) + length(p1) + length(p2 - p1)) / 3.0;
    let scale = h / max(estimate, 1e-6);
    p1 = root + p1 * scale;
    p2 = root + p2 * scale;

    var t = 1.0;
    var across = 0.0;
    if (vertex < 2u * segments) {
        t = f32(vertex / 2u) / f32(segments);
        across = select(-1.0, 1.0, (vertex & 1u) == 1u);
    }
    var spine = grass_bezier(root, p1, p2, t);
    var width = grass_width(t);
    if (segments > 3u && morph > 0.0) {
        // Near the switch, the 7-segment blade folds onto the 3-segment one.
        let j = min(floor(t * 3.0), 2.0);
        let s = t * 3.0 - j;
        let a = grass_bezier(root, p1, p2, j / 3.0);
        let c = grass_bezier(root, p1, p2, (j + 1.0) / 3.0);
        spine = mix(spine, mix(a, c, s), morph);
        width = mix(width, mix(grass_width(j / 3.0), grass_width((j + 1.0) / 3.0), s), morph);
    }
    let world = spine + side * (across * 0.5 * w * width);
    let tangent = normalize(2.0 * (1.0 - t) * (p1 - root) + 2.0 * t * (p2 - p1));
    // Rounded across the blade (Ghost of Tsushima): the normal turns towards each edge.
    let flat_normal = normalize(cross(tangent, side));
    let normal = normalize(flat_normal + side * (0.45 * across));

    // Colour: root to tip; the tone (clump, patch and field) from yellow-green to deep green and
    // the blade's own brightness (fading with distance, so far grass does not sparkle); dry
    // patches; darker at the root. A gust bending the blades brightens them a little
    // (kodiakwhale's wind colour).
    let variation = sp.tone.y;
    let near_share = 1.0 - smoothstep(grass_view.x, 3.0 * grass_view.x, distance);
    var green = mix(sp.root_color.rgb, sp.tip_color.rgb, pow(t, 0.8));
    let hue = mix(vec3(1.2, 1.06, 0.6), vec3(0.85, 1.0, 1.15), tone);
    green *= mix(vec3(1.0), hue, variation);
    let brightness = 1.0 + variation * (0.9 * (tone - 0.5) + 0.35 * near_share * (blade_value - 0.5));
    let dry = mix(sp.dry_color.rgb * 0.6, sp.dry_color.rgb, t);
    var color = mix(green, dry, dryness) * brightness;
    color *= mix(1.0 - sp.surface.y, 1.0, smoothstep(0.0, 0.75, t));
    color *= 1.0 + 0.15 * gust * frame.wind.z;

    // The face towards the camera: the back of a blade shades with its normal turned round.
    let V = normalize(frame.eye.xyz - world);
    var blade_normal = normal;
    if (dot(flat_normal, V) < 0.0) {
        blade_normal = -normal;
    }
    // Up close the blades keep a third of the ground's normal (kodiakwhale's upward normals: a
    // sward shades like the ground under it); with distance all of it, so far grass shades as
    // the terrain beyond it does.
    let up_share = mix(0.35, 1.0, smoothstep(grass_view.x, 0.6 * grass_view.y, distance));
    let N = normalize(mix(blade_normal, ground, up_share));
    var m: MaterialSample;
    m.base_color = vec4(color, 1.0);
    m.metallic = 0.0;
    m.perceptual_roughness = sp.tone.z;
    m.reflectance = 0.35;
    m.diffuse_occlusion = 1.0;
    // Thin blades: Bevy's diffuse transmission through 4 mm, and a forward scatter towards the
    // sun (#274), sharing the front's sun shadow.
    m.translucency = vec4(sp.surface.x, 0.004, 1.5, 6.0);
    if (frame.flags.z > 0.5 && frame.flags.y > 0.5) {
        m.sun_shadow = vec2(sun_shadow(world, ground), 1.0);
    }
    var out: GrassOut;
    out.clip = frame.clip_from_world * vec4(world, 1.0);
    var v: VertexOut;
    v.clip = out.clip;
    v.world = world;
    v.normal = N;
    v.uv = vec2(0.0, t);
    v.color = vec4(1.0);
    var radiance = lit_radiance(v, N, N, m);
    if (fog_on()) {
        radiance = apply_fog(radiance, world);
    }
    out.radiance = radiance;
    return out;
}

// An instance draws a batch of blades (`renderer/grass.rs`'s static index buffer); the last
// batch's blades past the count collapse to a point.
fn grass_batch(vertex: u32, batch: u32, size: u32, count: u32, segments: u32) -> GrassOut {
    let vertices = 2u * segments + 1u;
    let blade = batch * size + vertex / vertices;
    if (blade >= count) {
        var out: GrassOut;
        out.clip = vec4(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    return grass_vertex(vertex % vertices, blade, segments);
}

@vertex
fn grass_near_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) batch: u32) -> GrassOut {
    return grass_batch(vertex, batch, 4096u, grass_draws[10], 7u);
}

@vertex
fn grass_far_vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) batch: u32) -> GrassOut {
    return grass_batch(vertex, batch, 8192u, grass_draws[11], 3u);
}

@fragment
fn grass_fs(in: GrassOut) -> @location(0) vec4<f32> {
    return vec4(in.radiance, 1.0);
}
