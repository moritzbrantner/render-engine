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
// `grass::MAX_GRASS_SPECIES` rows (#591).
@group(2) @binding(1) var<uniform> grass_species: array<GrassSpeciesIn, 8>;
// `GrassView`: near, distance, density, lod distance.
@group(2) @binding(2) var<uniform> grass_view: vec4<f32>;
// The placement's draw arguments: words 10 and 11 count the near and far blades.
@group(2) @binding(3) var<storage, read> grass_draws: array<u32, 12>;

// Grass that reacts to objects (#590, `grass/trample.rs`): the trample map, a toroidal window of
// push (x, z), crush (m above the ground) and age (s) per texel around the eye, stamped by the
// interactors each frame (`grass_trample.wgsl`) and read here per blade vertex.
struct GrassTrampleView {
    // x, z of the window's corner (m), its side (m), and 1 while any trail is fresh (0: the map
    // is not read, every blade stands as without interactors).
    window: vec4<f32>,
    // Per species: the trail's tint (rgb) and the recovery (s).
    species: array<vec4<f32>, 4>,
}

@group(3) @binding(3) var<uniform> grass_trample_view: GrassTrampleView;
@group(3) @binding(4) var grass_trample_map: texture_2d<f32>;
@group(3) @binding(5) var grass_trample_sampler: sampler;

// `grass::TrampleBend`: the push's direction, the lean it lays the blade at, how much that takes
// over from the blade's own tilt and how flat the blade lies.
struct GrassTrample {
    dir: vec2<f32>,
    lean: f32,
    weight: f32,
    flat: f32,
}

const GRASS_TRAMPLE_TAKE_OVER: f32 = 0.6;

// `grass::trample_bend` at the blade's root (Jahrmann and Wimmer's sphere collision and recovery,
// I3D 2017): laid at acos(crush / h) from upright while fresh, its tip under the interactor's
// underside, rising as its age nears its species' recovery; pushed away from the interactor's
// axis, along its own facing where the pushes cancel. Nothing outside the window.
fn grass_trample_at(root: vec3<f32>, h: f32, facing: vec2<f32>, species: u32) -> GrassTrample {
    var out: GrassTrample;
    out.dir = facing;
    out.lean = 0.0;
    out.weight = 0.0;
    out.flat = 0.0;
    let v = grass_trample_view.window;
    let n = f32(textureDimensions(grass_trample_map).x);
    let local = (root.xz - v.xy) / v.z;
    // A texel's margin, so the bilinear sample never reaches past the window.
    if (any(local < vec2(1.0 / n)) || any(local > vec2(1.0 - 1.0 / n))) {
        return out;
    }
    // World coordinates wrap onto the map (its sampler repeats): texel w is in slot w mod n.
    let s = textureSampleLevel(grass_trample_map, grass_trample_sampler, root.xz / v.z, 0.0);
    let recovery = grass_trample_view.species[species].w;
    let rise = smoothstep(0.0, recovery, s.w);
    let lean = acos(clamp(max(s.z, 0.0) / max(h, 1e-3), 0.0, 1.0)) * (1.0 - rise);
    if (lean <= 0.0) {
        return out;
    }
    let push = s.xy;
    let dir = push + facing * (1.0 - saturate(4.0 * length(push)));
    if (dot(dir, dir) > 1e-8) {
        out.dir = normalize(dir);
    }
    out.lean = lean;
    out.weight = smoothstep(0.0, GRASS_TRAMPLE_TAKE_OVER, lean);
    out.flat = lean / (0.5 * PI);
    return out;
}

// `grass::TrampleBend::tilt`: the blade's tilt bent towards the push.
fn grass_trample_tilt(tilt: vec2<f32>, tr: GrassTrample) -> vec2<f32> {
    if (tr.weight <= 0.0) {
        return tilt;
    }
    return mix(tilt, tr.dir * tr.lean, tr.weight);
}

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

// The volume tricks (#341): the canopy's ambient occlusion and the sun's attenuation through it per
// unit of `root_occlusion × cover × depth`, a share of a species' `dryness` growing as single dry
// blades, the clump dome's slope at its edge, and the sun's sheen and its lobe's sharpness.
const GRASS_CANOPY_OCCLUSION: f32 = 2.4;
const GRASS_CANOPY_SUN: f32 = 1.3;
const GRASS_DRY_BLADES: f32 = 0.15;
const GRASS_DOME: f32 = 1.4;
const GRASS_SHEEN: f32 = 1.0;
const GRASS_SHEEN_SHARPNESS: f32 = 10.0;

// The sun's light arriving at `p` (`directional_light` without a surface): its colour through
// the sky's transmittance and the share of its disc above the horizon.
fn grass_sun_at(p: vec3<f32>, L: vec3<f32>) -> vec3<f32> {
    var color = frame.sun_color.rgb;
    if (frame.atmosphere.z > 0.5) {
        let P = atmosphere_clamp_to_surface((frame.world_to_atmosphere * vec4(p, 1.0)).xyz);
        let r = length(P);
        let mu = dot(L, normalize(P));
        color *= sample_atmosphere_transmittance(r, mu) * calculate_visible_sun_ratio(r, mu, frame.disks.x);
    }
    return color;
}

// A blade's shape at one of its vertices (#298), its plane turned a little to `eye`; temporal
// anti-aliasing (#356) shapes it again for the frame before, at that frame's eye and tilt.
struct GrassShape {
    world: vec3<f32>,
    spine: vec3<f32>,
    // The spine's unit tangent and the blade's unit side, across its plane.
    tangent: vec3<f32>,
    side: vec3<f32>,
    // Along the blade (0 root, 1 tip) and across it (−1, 1, 0 at the tip).
    t: f32,
    across: f32,
}

fn grass_shape(
    root: vec3<f32>,
    h: f32,
    w: f32,
    facing: vec2<f32>,
    tilt: vec2<f32>,
    curvature: f32,
    morph: f32,
    eye: vec3<f32>,
    vertex: u32,
    segments: u32,
) -> GrassShape {
    let to_eye = eye - root;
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
    var shape: GrassShape;
    shape.world = world;
    shape.spine = spine;
    shape.tangent = normalize(2.0 * (1.0 - t) * (p1 - root) + 2.0 * t * (p2 - p1));
    shape.side = side;
    shape.t = t;
    shape.across = across;
    return shape;
}

fn grass_vertex(vertex: u32, blade_index: u32, segments: u32) -> GrassOut {
    let b = grass_blades[blade_index];
    let size = unpack2x16float(b.size);
    var h = size.x;
    // The width's sign bit is the species' third (#591).
    var w = abs(size.y);
    // The facing's angle and the canopy the blade stands in (#341, `canopy_word`): the share of
    // blades the ground keeps there, its clump's top and how far out in the clump it stands.
    let turn = f32(b.facing & 0xffffu) / 65536.0 * 6.283185307179586;
    let facing = vec2(cos(turn), sin(turn));
    let canopy = b.facing >> 16u;
    let cover = f32(canopy & 63u) / 63.0;
    let clump_edge = f32((canopy >> 12u) & 15u) / 15.0;
    let gxz = unpack2x16snorm(b.ground);
    let ground = vec3(gxz.x, sqrt(max(1.0 - dot(gxz, gxz), 0.0)), gxz.y);
    var tilt = unpack2x16float(b.tilt);
    let traits = b.traits;
    let species = (traits & 3u) | ((b.size >> 31u) << 2u);
    let tone = f32((traits >> 2u) & 127u) / 127.0;
    let blade_value = f32((traits >> 9u) & 127u) / 127.0;
    let dryness = f32((traits >> 16u) & 63u) / 63.0;
    let morph = f32((traits >> 22u) & 31u) / 31.0;
    let gust = f32((traits >> 27u) & 31u) / 31.0;
    let sp = grass_species[species];
    let root = b.root;
    // A few blades grow broad, a few dry (#341): by the blade's own value, uniform.
    let broad = blade_value < sp.tone.w;
    let dry_blade = blade_value > 1.0 - GRASS_DRY_BLADES * sp.tone.x;
    let canopy_top = f32((canopy >> 6u) & 63u) / 63.0 * 1.6 * sp.heights.y;

    if (broad) {
        w *= 2.2;
        h *= 0.8;
    }
    // Pushed and flattened by what moves through the grass (#590).
    var trample: GrassTrample;
    trample.weight = 0.0;
    trample.flat = 0.0;
    if (grass_trample_view.window.w > 0.5) {
        trample = grass_trample_at(root, h, facing, species);
        tilt = grass_trample_tilt(tilt, trample);
    }
    let to_eye = frame.eye.xyz - root;
    let distance = length(to_eye);
    let shape = grass_shape(root, h, w, facing, tilt, sp.shape.z, morph, frame.eye.xyz, vertex, segments);
    let t = shape.t;
    let spine = shape.spine;
    let side = shape.side;
    let across = shape.across;
    let world = shape.world;
    let tangent = shape.tangent;
    // Rounded across the blade (Ghost of Tsushima): the normal turns towards each edge.
    let flat_normal = normalize(cross(tangent, side));
    let normal = normalize(flat_normal + side * (0.45 * across));

    // The canopy (#341): how deep inside it this vertex is, from its clump's top down (the top
    // shrinks into the ground over the far fade as the blades do), and how dense it is there.
    let fade = 1.0 - smoothstep(0.75 * grass_view.y, grass_view.y, distance);
    let top = max(canopy_top * mix(0.35, 1.0, fade), 0.005);
    // Far off, where a blade is thinner than a pixel, a blade takes its mean depth (its tip's,
    // a third of the way down) rather than darkening root to tip: the clumps' shade stays, the
    // sub-pixel contrast that would shimmer goes.
    let far_blade = smoothstep(grass_view.x, 3.0 * grass_view.x, distance);
    let tip_depth = saturate(1.0 - h / top);
    var depth = mix(saturate(1.0 - (spine.y - root.y) / top), mix(tip_depth, 1.0, 0.35), far_blade);
    if (trample.flat > 0.0) {
        // Laid grass has no canopy over it: its neighbours lie flat too (#590).
        depth *= 1.0 - trample.flat;
    }
    let density = sp.surface.y * cover;
    // Ambient occlusion and the sun's light through the canopy above (Beer–Lambert on the depth,
    // the sun's path slanted by its elevation): dark depths, lit tops.
    let occlusion = exp(-GRASS_CANOPY_OCCLUSION * density * depth);
    let to_sun = frame.direction_to_light.xyz;
    let sun_through = exp(-GRASS_CANOPY_SUN * density * depth / max(to_sun.y, 0.15));

    // Colour: root to tip, tips in the sun turning yellow-green; the tone (clump, patch and
    // field) from yellow-green to deep green and the blade's own brightness (fading with
    // distance, so far grass does not sparkle); dry patches and a few dry blades; broad blades a
    // little darker. A gust bending the blades brightens them (kodiakwhale's wind colour).
    let variation = sp.tone.y;
    let near_share = 1.0 - smoothstep(grass_view.x, 3.0 * grass_view.x, distance);
    var green = mix(sp.root_color.rgb, sp.tip_color.rgb, pow(t, 0.8));
    let sunlit_tip = smoothstep(0.55, 1.0, t) * (1.0 - depth);
    green = mix(green, sp.tip_color.rgb * vec3(1.45, 1.25, 0.7), 0.45 * sunlit_tip);
    let hue = mix(vec3(1.2, 1.06, 0.6), vec3(0.85, 1.0, 1.15), tone);
    green *= mix(vec3(1.0), hue, variation);
    let brightness = 1.0 + variation * (1.2 * (tone - 0.5) + 0.35 * near_share * (blade_value - 0.5));
    let dry = mix(sp.dry_color.rgb * 0.6, sp.dry_color.rgb, t);
    // Single dry and broad blades fade into their neighbours' colour with distance, where they
    // would sparkle.
    let blade_scale = 1.0 - smoothstep(grass_view.x, 3.0 * grass_view.x, distance);
    var dry_share = dryness;
    if (dry_blade) {
        dry_share = max(dry_share, 0.85 * blade_scale);
    }
    var color = mix(green, dry, dry_share) * brightness;
    if (broad) {
        color *= mix(vec3(1.0), vec3(0.8, 0.86, 0.9), blade_scale);
    }
    let gusting = gust * frame.wind.z;
    color *= 1.0 + 0.35 * gusting;
    if (trample.flat > 0.0) {
        // The trail's tint (#590), by how flat the blade lies.
        color *= mix(vec3(1.0), grass_trample_view.species[species].rgb, trample.flat);
    }

    // The face towards the camera: the back of a blade shades with its normal turned round.
    let V = normalize(frame.eye.xyz - world);
    var blade_normal = normal;
    if (dot(flat_normal, V) < 0.0) {
        blade_normal = -normal;
    }
    // Up close the blades keep a third of the canopy's normal (kodiakwhale's upward normals: a
    // sward shades like the ground under it); with distance all of it, so far grass shades as
    // the terrain beyond it does. Near, the canopy is each clump's dome (#341): its normal turns
    // outwards towards the clump's edge, so a clump shades as one soft mound.
    let dome = (1.0 - smoothstep(0.5 * grass_view.x, 2.5 * grass_view.x, distance))
        * GRASS_DOME * sqrt(clump_edge);
    let canopy_normal = normalize(ground + vec3(facing.x, 0.0, facing.y) * dome);
    let up_share = mix(0.35, 1.0, smoothstep(grass_view.x, 0.6 * grass_view.y, distance));
    let N = normalize(mix(blade_normal, canopy_normal, up_share));
    var m: MaterialSample;
    m.base_color = vec4(color, 1.0);
    m.metallic = 0.0;
    m.perceptual_roughness = sp.tone.z;
    m.reflectance = 0.35;
    m.diffuse_occlusion = occlusion;
    // Thin blades: Bevy's diffuse transmission through 4 mm, and a forward scatter towards the
    // sun (#274), sharing the front's sun shadow and the canopy's shade.
    m.translucency = vec4(sp.surface.x, 0.004, 1.5, 6.0);
    var sun_light = 0.0;
    if (frame.flags.z > 0.5) {
        sun_light = sun_through;
        if (frame.flags.y > 0.5) {
            sun_light *= sun_shadow(world, ground);
        }
        m.sun_shadow = vec2(sun_light, 1.0);
    }
    // Cloud shadows (#374): looked up once per vertex, for the lit blade and its sheen.
    var sheen_light = sun_light;
    if (cloud_shadows_on() && frame.flags.z > 0.5) {
        let clouds = cloud_shadow(world);
        m.clouds = vec2(clouds, 1.0);
        sheen_light *= clouds;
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
    if (frame.flags.z > 0.5) {
        // The sun's sheen along the blades (#341): a highlight on the blade's tangent
        // (Kajiya–Kay), on the upper blade, broader with distance so far grass does not sparkle;
        // gusts bending the blades sweep it over the field.
        // Beyond a few metres the blades are thinner than a pixel and their own tangents would
        // sparkle: the sheen turns to an upright blade's, smooth over the field and swept by the
        // gusts. Not the ground's normal: the tile's lattice cells and the terrain's creases would
        // show in it.
        let far_sheen = smoothstep(0.25 * grass_view.x, 1.5 * grass_view.x, distance);
        let sheen_tangent = normalize(mix(tangent, vec3(0.0, 1.0, 0.0), far_sheen));
        let H = normalize(to_sun + V);
        let along = dot(sheen_tangent, H);
        let sharp = mix(GRASS_SHEEN_SHARPNESS, 4.0, far_sheen);
        let lobe = pow(saturate(1.0 - along * along), 0.5 * sharp);
        let lit_face = mix(saturate(0.5 + 0.5 * dot(blade_normal, to_sun)), 1.0, far_sheen);
        let upper = mix(smoothstep(0.35, 1.0, t), 0.5, far_sheen);
        let sheen = GRASS_SHEEN * (1.0 - sp.tone.z) * lobe * lit_face * upper
            * (1.0 + 1.5 * gusting) * sheen_light;
        let tint = mix(vec3(1.0), sp.tip_color.rgb / max(max(sp.tip_color.g, sp.tip_color.r), 1e-3), 0.7);
        radiance += frame.flags.x * grass_sun_at(world, to_sun) * tint * (sheen / PI);
    }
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
