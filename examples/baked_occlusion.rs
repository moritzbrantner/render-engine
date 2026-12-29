//! Baked occlusion evidence (#373, `StandardMaterial::baked_occlusion`): do micro-shadowing and
//! specular occlusion from a baked occlusion map bring a flat, normal-mapped surface closer to the
//! detailed geometry it was baked from?
//!
//! ```text
//! cargo run --release --example baked_occlusion                    # → target/baked_occlusion
//! cargo run --release --example baked_occlusion -- --out <dir>
//! cargo run --release --example baked_occlusion -- --time both     # GPU time of one variant
//! ```
//!
//! Three procedural surfaces stand in for Greyhaven's stone (cobbles, rock, a ruin's brick wall):
//! each a 2 m heightfield of 512² texels, baked here as a high-to-low bake would be: an
//! object-space normal map, an occlusion map (cosine-weighted visibility traced over the
//! heightfield) and a base colour. Each is drawn twice: the detailed geometry (512² vertices,
//! shadowed by the sun's cascades, its indirect light darkened by the same occlusion map, the
//! reference) and a flat quad at the mean height with the maps, as `baseline` (Bevy's use of the
//! map), `micro` (micro-shadowing alone), `specular` (specular occlusion alone) and `both`, under
//! a low (12°) and a high (55°) sun with the Tiergarten environment, from three cameras along an
//! arc. The flat quads take no sun shadows: they have nothing to cast them but acne.
//!
//! Writes per shot `<material>-<sun>-<camera>-<variant>.png` (and the reference without sun
//! shadows, `reference-unshadowed`), per material and sun a sheet (`sheet-<material>-<sun>.png`:
//! reference, baseline, micro, specular, both at the middle camera) and `report.json`, and prints
//! a table. Three measures:
//!
//! - FLIP (mean, over the frame's central half, which the surface fills) of each flat variant
//!   against the reference. It also sees what no shading term can fix: the parallax of the flat
//!   quad and the slopes the camera sees more or less of on the geometry. The rasterised
//!   reference has no specular occlusion of its own (its reflections see the sky through its
//!   crevices too), so it cannot judge the specular term.
//! - The shadow share error, per 16-pixel block: how far a variant's darkening of the baseline
//!   lies from the share of the light the reference's own sun shadows take (the reference over the
//!   reference unshadowed); ratios, so parallax and foreshortening cancel out.
//! - Texel-space truths traced over the heightfield: the sun's direct light (`n·l` times its
//!   visibility along the sun ray) against `n·l` (baseline) and `n·l` times micro-shadowing, and
//!   the visibility of the specular lobe (GGX samples around the reflection, from the middle
//!   camera) against 1 (baseline) and the specular occlusion term. Relative error of the direct
//!   light, absolute of the visibility.
//!
//! `--time <baseline|micro|specular|both>` instead times one variant on the cobbles filling a
//! 1920×1080 frame (low sun, environment, 16 point lights): 300 frames after a warm-up, median
//! and p95 GPU time as one JSON line, for `scripts/gpu-timing.sh ab`. Evidence, not a gate.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::MeshData,
    renderer::Viewport,
    scene::*,
    world::{Instance, MaterialId, MeshId, World},
};
use serde_json::json;
use std::{path::PathBuf, sync::Arc};

/// Texels per side of each heightfield and its maps.
const N: usize = 512;
/// Metres per side of a patch.
const SIZE: f32 = 2.0;
const TEXEL: f32 = SIZE / N as f32;
const SHOT: (u32, u32) = (640, 360);

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

// ---------------------------------------------------------------- procedural surfaces

fn hash(x: i32, y: i32, seed: u32) -> u32 {
    let h = render_engine::material::sampling::pcg3d([x as u32, y as u32, seed]);
    h[0]
}

fn unit(x: i32, y: i32, seed: u32) -> f32 {
    (hash(x, y, seed) >> 8) as f32 / 16_777_216.0
}

/// Smooth value noise in [0, 1].
fn noise(p: Vec2, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let s = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (i.x as i32, i.y as i32);
    let a = unit(x, y, seed);
    let b = unit(x + 1, y, seed);
    let c = unit(x, y + 1, seed);
    let d = unit(x + 1, y + 1, seed);
    a + (b - a) * s.x + (c - a) * s.y + (a - b - c + d) * s.x * s.y
}

fn fbm(p: Vec2, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * noise(p * freq, seed + o);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Cobbles,
    Rock,
    Bricks,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Cobbles, Kind::Rock, Kind::Bricks];

    fn name(self) -> &'static str {
        match self {
            Kind::Cobbles => "cobbles",
            Kind::Rock => "rock",
            Kind::Bricks => "bricks",
        }
    }

    fn roughness(self) -> f32 {
        match self {
            Kind::Cobbles => 0.5,
            Kind::Rock => 0.65,
            Kind::Bricks => 0.75,
        }
    }

    /// A wall faces the camera; the others lie on the ground.
    fn wall(self) -> bool {
        self == Kind::Bricks
    }

    /// Height (m) and linear albedo at patch coordinates `p` (m, from the corner).
    fn surface(self, p: Vec2) -> (f32, Vec3) {
        match self {
            Kind::Cobbles => {
                // Jittered cells of about 16 cm; rounded stones, mortar 1.2 cm wide between them.
                let cell = 0.16;
                let q = p / cell;
                let base = q.floor();
                let (mut f1, mut f2, mut id) = (f32::MAX, f32::MAX, (0, 0));
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let c = base + Vec2::new(dx as f32, dy as f32);
                        let (cx, cy) = (c.x as i32, c.y as i32);
                        let site = c + Vec2::new(
                            0.15 + 0.7 * unit(cx, cy, 11),
                            0.15 + 0.7 * unit(cx, cy, 12),
                        );
                        let d = (q - site).length() * cell;
                        if d < f1 {
                            f2 = f1;
                            f1 = d;
                            id = (cx, cy);
                        } else if d < f2 {
                            f2 = d;
                        }
                    }
                }
                let edge = 0.5 * (f2 - f1);
                let t = ((edge - 0.006) / 0.035).clamp(0.0, 1.0);
                let dome = (1.0 - (1.0 - t) * (1.0 - t)).sqrt();
                let top = 0.022 + 0.01 * unit(id.0, id.1, 13);
                let grit = 0.0015 * fbm(p * 60.0, 3, 14);
                let tint = 0.28 + 0.14 * unit(id.0, id.1, 15);
                let stone =
                    Vec3::new(tint, tint * 0.97, tint * 0.92) * (0.85 + 0.3 * fbm(p * 25.0, 3, 16));
                let mortar = Vec3::new(0.22, 0.19, 0.15);
                let h = top * dome + grit;
                (h, mortar.lerp(stone, t.min(0.3) / 0.3))
            }
            Kind::Rock => {
                // Ridged noise with a few cracks.
                let mut h = 0.0;
                let (mut amp, mut freq) = (0.045, 1.6);
                for o in 0..5 {
                    let n = noise(p * freq, 21 + o);
                    let ridge = 1.0 - (2.0 * n - 1.0).abs();
                    h += amp * ridge * ridge;
                    amp *= 0.5;
                    freq *= 2.1;
                }
                let crack = (fbm(p * 2.5, 3, 30) - 0.5).abs();
                h -= 0.03 * (1.0 - (crack / 0.03).min(1.0));
                let tone = 0.3 + 0.12 * fbm(p * 7.0, 4, 31);
                (h, Vec3::new(tone, tone * 0.95, tone * 0.88))
            }
            Kind::Bricks => {
                // Running bond: 22 × 7.5 cm bricks, 1.2 cm joints recessed 1.8 cm.
                let (len, high, joint) = (0.22, 0.075, 0.012);
                let row = (p.y / (high + joint)).floor();
                let shift = if row as i32 % 2 == 0 { 0.0 } else { 0.5 };
                let col = (p.x / (len + joint) + shift).floor();
                let lx = (p.x / (len + joint) + shift - col) * (len + joint);
                let ly = (p.y / (high + joint) - row) * (high + joint);
                let d = (lx - joint * 0.5)
                    .min(len + joint * 0.5 - lx)
                    .min(ly - joint * 0.5)
                    .min(high + joint * 0.5 - ly);
                let (bx, by) = (col as i32, row as i32);
                let bevel = (d / 0.008).clamp(0.0, 1.0);
                let face = 0.018 + 0.004 * unit(bx, by, 41) + 0.002 * fbm(p * 40.0, 3, 42);
                let h = if d > 0.0 { face * bevel.sqrt() } else { 0.0 };
                let red = 0.35 + 0.12 * unit(bx, by, 43);
                let brick =
                    Vec3::new(red, red * 0.45, red * 0.3) * (0.85 + 0.3 * fbm(p * 20.0, 3, 44));
                let mortar = Vec3::new(0.42, 0.4, 0.36);
                (h, if d > 0.0 { brick } else { mortar })
            }
        }
    }
}

/// A baked patch: its heightfield and the maps a bake from it gives.
struct Patch {
    height: Vec<f32>,
    max_height: f32,
    // The flat quad lies at the mean height, as a bake's averaged cage would.
    mean_height: f32,
    normal: Vec<Vec3>,
    albedo: Vec<Vec3>,
    occlusion: Vec<f32>,
}

impl Patch {
    fn new(kind: Kind) -> Self {
        let (mut height, mut albedo) = (vec![0.0; N * N], vec![Vec3::ZERO; N * N]);
        for j in 0..N {
            for i in 0..N {
                let p = Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * TEXEL;
                let (h, a) = kind.surface(p);
                height[j * N + i] = h;
                albedo[j * N + i] = a;
            }
        }
        let max_height = height.iter().copied().fold(f32::MIN, f32::max);
        let mean_height = height.iter().sum::<f32>() / height.len() as f32;
        let at = |i: isize, j: isize| {
            height[(j.clamp(0, N as isize - 1) as usize) * N + i.clamp(0, N as isize - 1) as usize]
        };
        let normal = (0..N * N)
            .map(|k| {
                let (i, j) = ((k % N) as isize, (k / N) as isize);
                let dx = (at(i + 1, j) - at(i - 1, j)) / (2.0 * TEXEL);
                let dz = (at(i, j + 1) - at(i, j - 1)) / (2.0 * TEXEL);
                Vec3::new(-dx, 1.0, -dz).normalize()
            })
            .collect();
        let mut patch = Self {
            height,
            max_height,
            mean_height,
            normal,
            albedo,
            occlusion: Vec::new(),
        };
        patch.occlusion = patch.bake_occlusion();
        patch
    }

    /// Local position of texel `k` (x and z centred on the patch, y its height).
    fn position(&self, k: usize) -> Vec3 {
        let (i, j) = (k % N, k / N);
        Vec3::new(
            (i as f32 + 0.5) * TEXEL - SIZE * 0.5,
            self.height[k],
            (j as f32 + 0.5) * TEXEL - SIZE * 0.5,
        )
    }

    /// Bilinear height at local x, z.
    fn sample(&self, x: f32, z: f32) -> f32 {
        let fx = ((x + SIZE * 0.5) / TEXEL - 0.5).clamp(0.0, (N - 1) as f32);
        let fz = ((z + SIZE * 0.5) / TEXEL - 0.5).clamp(0.0, (N - 1) as f32);
        let (i, j) = (fx.floor() as usize, fz.floor() as usize);
        let (i1, j1) = ((i + 1).min(N - 1), (j + 1).min(N - 1));
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let h = |i: usize, j: usize| self.height[j * N + i];
        let a = h(i, j) + (h(i1, j) - h(i, j)) * tx;
        let b = h(i, j1) + (h(i1, j1) - h(i, j1)) * tx;
        a + (b - a) * tz
    }

    /// Whether the heightfield blocks the ray from `p` along `dir` (unit) within `reach` m of
    /// horizontal travel.
    fn blocked(&self, p: Vec3, dir: Vec3, reach: f32) -> bool {
        let flat = Vec2::new(dir.x, dir.z).length();
        if dir.y >= 0.0 && flat < 1e-4 {
            return false;
        }
        let step = TEXEL * 0.75;
        let mut s = step;
        while s <= reach {
            let q = p + dir * (s / flat.max(1e-4));
            if q.y > self.max_height {
                return false;
            }
            if self.sample(q.x, q.z) > q.y + 0.0004 {
                return true;
            }
            s += step;
        }
        false
    }

    /// Cosine-weighted visibility over the hemisphere around each texel's normal, traced over the
    /// heightfield (128 rays out to 25 cm), lightly blurred: the occlusion map.
    fn bake_occlusion(&self) -> Vec<f32> {
        const RAYS: usize = 128;
        let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
        let raw = par_map(N * N, |k| {
            let n = self.normal[k];
            let (t, b) = n.any_orthonormal_pair();
            let p = self.position(k);
            let rot = unit(k as i32, 0, 77) * std::f32::consts::TAU;
            let open = (0..RAYS)
                .filter(|&r| {
                    let u = (r as f32 + 0.5) / RAYS as f32;
                    let phi = r as f32 * golden + rot;
                    let rad = u.sqrt();
                    let d = t * (rad * phi.cos()) + b * (rad * phi.sin()) + n * (1.0 - u).sqrt();
                    !self.blocked(p, d, 0.25)
                })
                .count();
            open as f32 / RAYS as f32
        });
        // 3 × 3 box to take the ray noise out.
        (0..N * N)
            .map(|k| {
                let (i, j) = ((k % N) as isize, (k / N) as isize);
                let mut sum = 0.0;
                for dj in -1..=1 {
                    for di in -1..=1 {
                        let (x, y) = (
                            (i + di).clamp(0, N as isize - 1),
                            (j + dj).clamp(0, N as isize - 1),
                        );
                        sum += raw[y as usize * N + x as usize];
                    }
                }
                sum / 9.0
            })
            .collect()
    }
}

/// `f(0..count)` over the machine's threads.
fn par_map(count: usize, f: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = count.div_ceil(threads);
    let mut out = vec![0.0; count];
    std::thread::scope(|s| {
        for (c, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, v) in part.iter_mut().enumerate() {
                    *v = f(c * chunk + k);
                }
            });
        }
    });
    out
}

// ---------------------------------------------------------------- textures and meshes

fn texture(srgb: bool, texel: impl Fn(usize) -> [u8; 4]) -> TextureData {
    let mut levels = vec![(0..N * N).flat_map(&texel).collect::<Vec<u8>>()];
    let mut s = N;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = Vec::with_capacity(half * half * 4);
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| {
                        u32::from(prev[((2 * y + dy) * s + 2 * x + dx) * 4 + c])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: N as u32,
        height: N as u32,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Sampler::default()
        },
    }
}

fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    byte(if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    })
}

/// A grid of `cells`² quads over the patch at the texels' heights (`detailed`) or flat.
fn grid(patch: &Patch, detailed: bool) -> MeshData {
    let mut mesh = MeshData::default();
    let side = if detailed { N } else { 2 };
    for j in 0..side {
        for i in 0..side {
            let uv = if detailed {
                Vec2::new((i as f32 + 0.5) / N as f32, (j as f32 + 0.5) / N as f32)
            } else {
                Vec2::new(i as f32, j as f32)
            };
            let (p, n) = if detailed {
                let k = j * N + i;
                (patch.position(k), patch.normal[k])
            } else {
                (
                    Vec3::new((uv.x - 0.5) * SIZE, patch.mean_height, (uv.y - 0.5) * SIZE),
                    Vec3::Y,
                )
            };
            mesh.positions.push(p);
            mesh.normals.push(n);
            mesh.uvs.push(uv);
        }
    }
    let side = side as u32;
    for j in 0..side - 1 {
        for i in 0..side - 1 {
            let a = j * side + i;
            // Counter-clockwise seen from +y.
            mesh.indices
                .extend([a, a + side, a + 1, a + 1, a + side, a + side + 1]);
        }
    }
    mesh
}

// ---------------------------------------------------------------- scenes

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Reference,
    Baseline,
    Micro,
    Specular,
    Both,
}

impl Variant {
    const ALL: [Variant; 5] = [
        Variant::Reference,
        Variant::Baseline,
        Variant::Micro,
        Variant::Specular,
        Variant::Both,
    ];

    fn name(self) -> &'static str {
        match self {
            Variant::Reference => "reference",
            Variant::Baseline => "baseline",
            Variant::Micro => "micro",
            Variant::Specular => "specular",
            Variant::Both => "both",
        }
    }

    fn parse(s: &str) -> Self {
        *Self::ALL
            .iter()
            .find(|v| v.name() == s)
            .unwrap_or_else(|| panic!("unknown variant {s}: baseline, micro, specular or both"))
    }

    fn baked(self) -> Option<BakedOcclusion> {
        let (micro_shadowing, specular_occlusion) = match self {
            Variant::Reference | Variant::Baseline => return None,
            Variant::Micro => (true, false),
            Variant::Specular => (false, true),
            Variant::Both => (true, true),
        };
        Some(BakedOcclusion {
            micro_shadowing,
            specular_occlusion,
        })
    }
}

/// The patch's frame in the world: a ground patch as is, a wall turned to face +z, 1 m up.
fn world_from_local(kind: Kind) -> Mat4 {
    if kind.wall() {
        Mat4::from_translation(Vec3::Y) * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
    } else {
        Mat4::IDENTITY
    }
}

/// Towards the sun, in the patch's frame: `elevation`° above its plane, from the left.
fn to_sun_local(elevation: f32) -> Vec3 {
    let (e, a) = (elevation.to_radians(), (-60f32).to_radians());
    Vec3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos())
}

/// The camera `azimuth`° along the arc.
fn eye(kind: Kind, azimuth: f32) -> (Vec3, Vec3) {
    let target = world_from_local(kind).transform_point3(Vec3::ZERO);
    let (el, az): (f32, f32) = (
        if kind.wall() { 10f32 } else { 40f32 }.to_radians(),
        azimuth.to_radians(),
    );
    let d = 1.4;
    (
        target + d * Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos()),
        target,
    )
}

fn tiergarten() -> EnvironmentMap {
    let cube = |bytes: &[u8]| Arc::new(Cubemap::from_ktx2(bytes).expect("committed cube map"));
    EnvironmentMap {
        diffuse: cube(include_bytes!("../assets/ibl/tiergarten_diffuse.ktx2")),
        specular: cube(include_bytes!("../assets/ibl/tiergarten_specular.ktx2")),
        intensity: 2000.0,
    }
}

/// The shot's scene; with `shadows`, the sun's cascades (the flat quads have nothing to cast them,
/// only acne to gain, so they go without).
fn scene(
    eye: Vec3,
    target: Vec3,
    to_sun: Vec3,
    environment: &EnvironmentMap,
    shadows: bool,
) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.05,
            ev100: 13.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.3, 0.4, 0.6),
        sun: Some(Sun {
            direction: -to_sun,
            color: Vec3::ONE,
            illuminance: 40_000.0,
            // Tight cascades and small biases so the reference's centimetre crevices shadow.
            shadows: shadows.then_some(SunShadows {
                num_cascades: 2,
                first_cascade_far_bound: 3.5,
                max_distance: 10.0,
                depth_bias: 0.002,
                normal_bias: 1.0,
                ..SunShadows::DEFAULT
            }),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes {
            directional: 4096,
            ..ShadowMapSizes::default()
        },
        environment: Some(environment.clone()),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// A patch's meshes and materials in a world.
struct Added {
    flat: MeshId,
    detailed: Option<MeshId>,
    materials: Vec<(Variant, MaterialId)>,
}

fn add(world: &mut World, kind: Kind, patch: &Patch, detailed: bool) -> Added {
    let base = world.add_texture(&texture(true, |k| {
        let a = patch.albedo[k];
        [srgb(a.x), srgb(a.y), srgb(a.z), 255]
    }));
    let normal = world.add_texture(&texture(false, |k| {
        let n = patch.normal[k] * 0.5 + 0.5;
        [byte(n.x), byte(n.y), byte(n.z), 255]
    }));
    let occlusion = world.add_texture(&texture(false, |k| {
        let o = byte(patch.occlusion[k]);
        [o, o, o, 255]
    }));
    let materials = Variant::ALL
        .iter()
        .map(|&v| {
            let flat = v != Variant::Reference;
            let m = StandardMaterial {
                base_color_texture: Some(base),
                perceptual_roughness: kind.roughness(),
                occlusion_texture: Some(occlusion),
                normal_map_texture: flat.then_some(normal),
                normal_map_space: NormalMapSpace::Object,
                baked_occlusion: v.baked(),
                ..StandardMaterial::default()
            };
            (v, world.add_material(&m))
        })
        .collect();
    Added {
        flat: world.add_mesh(&grid(patch, false)),
        detailed: detailed.then(|| world.add_mesh(&grid(patch, true))),
        materials,
    }
}

fn instance(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

// ---------------------------------------------------------------- measures

/// FLIP mean over the frame's central half (the surface fills it) of `test` against `reference`.
fn flip(reference: &[u8], test: &[u8]) -> f64 {
    let (w, h) = (SHOT.0 / 2, SHOT.1 / 2);
    let crop = |rgba: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for y in SHOT.1 / 4..SHOT.1 / 4 + h {
            for x in SHOT.0 / 4..SHOT.0 / 4 + w {
                let k = ((y * SHOT.0 + x) * 4) as usize;
                out.extend_from_slice(&rgba[k..k + 3]);
            }
        }
        out
    };
    let error = nv_flip::flip(
        &nv_flip::FlipImageRgb8::with_data(w, h, &crop(reference)),
        &nv_flip::FlipImageRgb8::with_data(w, h, &crop(test)),
        nv_flip::DEFAULT_PIXELS_PER_DEGREE,
    );
    f64::from(nv_flip::FlipPool::from_image(&error).mean())
}

/// The mean linear luminance of each 16 × 16 pixel block over the frame's central half (about a
/// stone each).
fn blocks(rgba: &[u8]) -> Vec<f64> {
    let linear = |c: u8| {
        let c = f64::from(c) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut out = Vec::new();
    for by in (SHOT.1 / 4..SHOT.1 * 3 / 4).step_by(16) {
        for bx in (SHOT.0 / 4..SHOT.0 * 3 / 4).step_by(16) {
            let mut sum = 0.0;
            for y in by..by + 16 {
                for x in bx..bx + 16 {
                    let k = ((y * SHOT.0 + x) * 4) as usize;
                    sum += 0.2126 * linear(rgba[k])
                        + 0.7152 * linear(rgba[k + 1])
                        + 0.0722 * linear(rgba[k + 2]);
                }
            }
            out.push(sum / 256.0);
        }
    }
    out
}

/// How far a flat variant's darkening (`test` over `baseline`, per block) lies from the share of
/// the light the reference's own shadows take (`shadowed` over `open`, the reference without sun
/// shadows): the mean absolute difference of the two ratios. Ratios, not luminances, so the
/// geometry's foreshortened slopes (which the camera sees more or less of than a flat quad's
/// texels) and the quad's parallax cancel out. The baseline's error is the shadows' share itself.
fn shadow_share_error(shadowed: &[u8], open: &[u8], baseline: &[u8], test: &[u8]) -> f64 {
    let [s, o, b, t] = [shadowed, open, baseline, test].map(blocks);
    let n = s.len() as f64;
    (0..s.len())
        .map(|i| (s[i] / o[i].max(1e-6) - t[i] / b[i].max(1e-6)).abs())
        .sum::<f64>()
        / n
}

/// Over the patch's inner texels (a 10 % margin off its edges): the direct light's relative error
/// against the traced truth for the baseline and micro-shadowing (and their bias), and the
/// specular lobe's visibility error for the baseline (1) and the specular occlusion term.
struct Texels {
    direct_baseline: f64,
    direct_micro: f64,
    bias_baseline: f64,
    bias_micro: f64,
    specular_baseline: f64,
    specular_term: f64,
}

fn texels(patch: &Patch, kind: Kind, to_sun: Vec3, eye: Vec3) -> Texels {
    let local_eye = world_from_local(kind).inverse().transform_point3(eye);
    let alpha = kind.roughness() * kind.roughness();
    let inner = |k: usize| {
        let (i, j) = (k % N, k / N);
        let m = N / 10;
        (m..N - m).contains(&i) && (m..N - m).contains(&j)
    };
    // Per texel: truth, baseline, micro direct light; specular truth and term.
    let rows: Vec<[f32; 5]> = {
        let truth = par_map(N * N, |k| {
            let nl = patch.normal[k].dot(to_sun).max(0.0);
            if nl > 0.0 && !patch.blocked(patch.position(k), to_sun, 1.5) {
                nl
            } else {
                0.0
            }
        });
        let specular = par_map(N * N, |k| {
            if !inner(k) {
                return 1.0;
            }
            let p = patch.position(k);
            let n = patch.normal[k];
            let v = (local_eye - p).normalize();
            let (t, b) = n.any_orthonormal_pair();
            let (mut open, mut total) = (0.0, 0.0);
            for s in 0..32u32 {
                let (u1, u2) = (
                    (s as f32 + 0.5) / 32.0,
                    (s.reverse_bits() as f32) / 4_294_967_296.0,
                );
                let cos = ((1.0 - u1) / (1.0 + (alpha * alpha - 1.0) * u1)).sqrt();
                let sin = (1.0 - cos * cos).sqrt();
                let phi = std::f32::consts::TAU * u2;
                let h = t * (sin * phi.cos()) + b * (sin * phi.sin()) + n * cos;
                let l = 2.0 * v.dot(h) * h - v;
                let nl = n.dot(l);
                if nl <= 0.0 {
                    continue;
                }
                total += nl;
                if !patch.blocked(p, l, 0.5) {
                    open += nl;
                }
            }
            if total > 0.0 { open / total } else { 1.0 }
        });
        (0..N * N)
            .map(|k| {
                let nl = patch.normal[k].dot(to_sun).max(0.0);
                let ao = patch.occlusion[k];
                let p = patch.position(k);
                let geometric_nv = (local_eye - p).normalize().y.max(1e-4);
                [
                    truth[k],
                    nl,
                    nl * BakedOcclusion::micro_shadowing(nl, ao),
                    specular[k],
                    BakedOcclusion::specular_occlusion(geometric_nv, ao, alpha),
                ]
            })
            .collect()
    };
    let (mut sum, mut e_b, mut e_m, mut s_b, mut s_m, mut v_b, mut v_t, mut count) = (
        0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize,
    );
    for (k, r) in rows.iter().enumerate() {
        if !inner(k) {
            continue;
        }
        let [truth, base, micro, spec, term] = r.map(f64::from);
        sum += truth;
        e_b += (base - truth).abs();
        e_m += (micro - truth).abs();
        s_b += base - truth;
        s_m += micro - truth;
        v_b += (1.0 - spec).abs();
        v_t += (term - spec).abs();
        count += 1;
    }
    let n = count as f64;
    Texels {
        direct_baseline: e_b / sum,
        direct_micro: e_m / sum,
        bias_baseline: s_b / sum,
        bias_micro: s_m / sum,
        specular_baseline: v_b / n,
        specular_term: v_t / n,
    }
}

// ---------------------------------------------------------------- main

const SUNS: [(&str, f32); 2] = [("low", 12.0), ("high", 55.0)];
const CAMERAS: [f32; 3] = [-25.0, 0.0, 25.0];

fn main() {
    if let Some(variant) = arg("--time") {
        time(Variant::parse(&variant));
        return;
    }
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "target/baked_occlusion".into()));
    std::fs::create_dir_all(&out).expect("output directory");
    let gpu = Headless::new().expect("a wgpu adapter");
    let environment = tiergarten();
    let mut report = Vec::new();
    println!(
        "| material | sun | FLIP baseline / micro / specular / both | shadow share err baseline → micro | texel direct err baseline → micro (bias) | texel specular visibility err baseline → term |"
    );
    println!("| --- | --- | --- | --- | --- | --- |");
    for kind in Kind::ALL {
        let started = std::time::Instant::now();
        let patch = Patch::new(kind);
        eprintln!(
            "{}: baked in {:.1} s",
            kind.name(),
            started.elapsed().as_secs_f32()
        );
        let mut world = World::new(gpu.renderer());
        let added = add(&mut world, kind, &patch, true);
        let frame = world_from_local(kind);
        let mut viewport = Viewport::new(gpu.renderer(), SHOT.0, SHOT.1);
        let detailed = added.detailed.unwrap();
        let reference = added.materials[0].1;
        for (sun_name, elevation) in SUNS {
            let local_sun = to_sun_local(elevation);
            let to_sun = frame.transform_vector3(local_sun).normalize();
            // Per camera: FLIP of each flat variant against the reference, and the shadow share
            // error of the baseline and micro-shadowing.
            let mut flips = vec![[0.0f64; 4]; CAMERAS.len()];
            let mut shares = vec![[0.0f64; 2]; CAMERAS.len()];
            let mut middle = Vec::new();
            for (c, &azimuth) in CAMERAS.iter().enumerate() {
                let (eye, target) = eye(kind, azimuth);
                let mut render = |mesh, material, shadows: bool, name: &str| {
                    let scene = scene(eye, target, to_sun, &environment, shadows);
                    let rgba = gpu
                        .render(
                            &mut viewport,
                            &world,
                            &scene,
                            &[instance(mesh, material, frame)],
                        )
                        .expect("render")
                        .rgba;
                    let path = out.join(format!("{}-{sun_name}-{c}-{name}.png", kind.name()));
                    image::save_buffer(
                        &path,
                        &rgba,
                        SHOT.0,
                        SHOT.1,
                        image::ExtendedColorType::Rgba8,
                    )
                    .expect("write png");
                    rgba
                };
                let open = render(detailed, reference, false, "reference-unshadowed");
                let shots: Vec<Vec<u8>> = added
                    .materials
                    .iter()
                    .map(|&(v, material)| {
                        let reference = v == Variant::Reference;
                        let mesh = if reference { detailed } else { added.flat };
                        render(mesh, material, reference, v.name())
                    })
                    .collect();
                for i in 0..4 {
                    flips[c][i] = flip(&shots[0], &shots[i + 1]);
                }
                shares[c] = [
                    shadow_share_error(&shots[0], &open, &shots[1], &shots[1]),
                    shadow_share_error(&shots[0], &open, &shots[1], &shots[2]),
                ];
                if c == 1 {
                    middle = shots;
                }
            }
            // The sheet: the five variants at the middle camera side by side.
            let mut sheet = image::RgbaImage::new(SHOT.0 * 5, SHOT.1);
            for (i, rgba) in middle.iter().enumerate() {
                let tile = image::RgbaImage::from_raw(SHOT.0, SHOT.1, rgba.clone()).unwrap();
                image::imageops::replace(&mut sheet, &tile, i64::from(SHOT.0) * i as i64, 0);
            }
            sheet
                .save(out.join(format!("sheet-{}-{sun_name}.png", kind.name())))
                .expect("write sheet");
            let t = texels(&patch, kind, local_sun, eye(kind, 0.0).0);
            let cameras = CAMERAS.len() as f64;
            let flip_means = (0..4)
                .map(|i| format!("{:.4}", flips.iter().map(|f| f[i]).sum::<f64>() / cameras))
                .collect::<Vec<_>>()
                .join(" / ");
            let share = |i: usize| shares.iter().map(|s| s[i]).sum::<f64>() / cameras;
            println!(
                "| {} | {sun_name} | {flip_means} | {:.3} → {:.3} | {:.3} → {:.3} ({:+.3} → {:+.3}) | {:.3} → {:.3} |",
                kind.name(),
                share(0),
                share(1),
                t.direct_baseline,
                t.direct_micro,
                t.bias_baseline,
                t.bias_micro,
                t.specular_baseline,
                t.specular_term,
            );
            report.push(json!({
                "material": kind.name(),
                "sun": sun_name,
                "sun_elevation_deg": elevation,
                "cameras": CAMERAS.iter().zip(flips.iter().zip(&shares)).map(|(az, (f, s))| json!({
                    "azimuth_deg": az,
                    "flip": { "baseline": f[0], "micro": f[1], "specular": f[2], "both": f[3] },
                    "shadow_share_error": { "baseline": s[0], "micro": s[1] },
                })).collect::<Vec<_>>(),
                "texels": {
                    "direct_relative_error": { "baseline": t.direct_baseline, "micro": t.direct_micro },
                    "direct_relative_bias": { "baseline": t.bias_baseline, "micro": t.bias_micro },
                    "specular_visibility_error": { "baseline": t.specular_baseline, "term": t.specular_term },
                },
            }));
        }
    }
    let info = gpu.device.adapter_info();
    let json =
        json!({ "adapter": info.name, "backend": format!("{:?}", info.backend), "shots": report });
    std::fs::write(
        out.join("report.json"),
        serde_json::to_string_pretty(&json).unwrap(),
    )
    .expect("write report");
    eprintln!("wrote {}", out.display());
}

/// `--time`: one variant on the cobbles filling a 1920×1080 frame under 16 point lights.
fn time(variant: Variant) {
    assert!(variant != Variant::Reference, "time a flat variant");
    let gpu = Headless::new().expect("a wgpu adapter");
    let patch = Patch::new(Kind::Cobbles);
    let mut world = World::new(gpu.renderer());
    let added = add(&mut world, Kind::Cobbles, &patch, false);
    let material = added
        .materials
        .iter()
        .find(|(v, _)| *v == variant)
        .unwrap()
        .1;
    // 5 × 5 patches, 10 m square, under a camera 3 m up looking down the middle.
    let instances: Vec<Instance> = (0..25)
        .map(|i| {
            let at = Vec3::new(
                (i % 5) as f32 * SIZE - 4.0,
                0.0,
                (i / 5) as f32 * SIZE - 6.0,
            );
            instance(added.flat, material, Mat4::from_translation(at))
        })
        .collect();
    let mut scene = scene(
        Vec3::new(0.0, 3.0, 2.0),
        Vec3::new(0.0, 0.0, -2.0),
        to_sun_local(12.0),
        &tiergarten(),
        false,
    );
    scene.clear_color = Vec3::ZERO;
    // Sixteen torches over the cobbles: micro-shadowing runs per light.
    scene.point_lights = (0..16)
        .map(|i| PointLight {
            position: Vec3::new((i % 4) as f32 * 2.5 - 3.75, 0.4, (i / 4) as f32 * 2.5 - 7.0),
            color: Vec3::new(1.0, 0.7, 0.4),
            intensity: 20_000.0,
            range: 5.0,
            radius: 0.05,
            shadows: None,
        })
        .collect();
    let mut viewport = Viewport::new(gpu.renderer(), 1920, 1080);
    let times = gpu
        .gpu_frame_times(&mut viewport, &mut world, &scene, &instances, 300, None)
        .expect("GPU timestamps");
    let mut total = times.total.clone();
    total.sort_by(f64::total_cmp);
    let q = |p: f64| total[((total.len() - 1) as f64 * p).round() as usize];
    let info = gpu.device.adapter_info();
    println!(
        "{}",
        json!({
            "variant": variant.name(),
            "adapter": info.name,
            "frames": total.len(),
            "median_ms": q(0.5),
            "p95_ms": q(0.95),
        })
    );
}
