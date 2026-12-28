//! Vegetation benchmark (#298, `docs/vegetation.md`): worldgen's synthetic valley (amplified,
//! eroded and scattered by worldgen with sun, soil and canopy competition, worldgen#137) with
//! asset-tooling's Greyhaven tree, pine and nature kits, rendered at named poses (meadow, forest
//! edge, dense woodland, the slope, close, ground-level, elevated, mmorpg's game camera, under a
//! crown and against a low sun) in two modes:
//!
//! - `before`: what the engine's consumers draw today: asset-tooling's meadow-kit card patches
//!   (2 × 1 m, scattered by the same coverage, kit LOD to 40 m and cut off at 60 m) and the kit
//!   trees with their kit materials (masked cards, still, hard LOD switches);
//! - `after`: the GPU grass field (#298) on worldgen's per-species coverage, and the same trees
//!   with alpha-to-coverage, translucency, edge-on card fades (#299), wind, dithered LOD
//!   cross-fades and their crowns' volume (#342), the far sun cascades cast through the kits'
//!   crown hulls.
//!
//! ```text
//! bash scripts/fetch-kits.sh greyhaven-trees greyhaven-pines greyhaven-nature greyhaven-meadow surface-detail greyhaven-forest-floor river-stones
//! cargo run --release --example vegetation                       # stills, both modes
//! cargo run --release --example vegetation -- --time             # + GPU and CPU timing per pose
//! cargo run --release --example vegetation -- --record meadow    # wind frames (after)
//! cargo run --release --example vegetation -- --stability        # sub-pixel shimmer per pose
//! cargo run --release --example vegetation -- --aa taa             # temporal anti-aliasing (#356)
//! cargo run --release --example vegetation -- --quality medium   # a profile's grass view
//! cargo run --release --example vegetation -- --max-blades 60000 # lists thinned over a cap (#365)
//! cargo run --release --example vegetation -- --no-crown --no-proxies   # after, without #342
//! cargo run --release --example vegetation -- --no-scatter         # after, without the scatter (#368)
//! cargo run --release --example vegetation -- --no-patches         # before, without its meadow patches
//! cargo run --release --example vegetation -- --impostors 220       # after, the kits' impostors from 220 m (#388)
//! cargo run --release --example vegetation -- --impostor-gate 220   # far, elevated: mesh, hull, impostor and FLIP
//! ```
//!
//! `--impostors <m>` draws the kits' octahedral impostors (#388) from that distance on in the after
//! mode, in place of the mesh levels that would start there, cross-faded from the level before;
//! `--impostor-gate <m>` renders the far and elevated poses (or `--pose`) with every tree from that
//! distance on at full detail, as today, as its impostor and left out, and reports FLIP against
//! full detail over the pixels those trees cover (`target/vegetation/impostor-gate/`).
//!
//! Writes `target/vegetation/<pose>.<mode>.png` and `target/vegetation/report.json`. Evidence,
//! not a gate.

#[path = "vegetation/scatter.rs"]
mod scatter;
#[path = "vegetation/valley.rs"]
mod valley;

use glam::{Mat4, Quat, Vec2, Vec3};
use render_engine::{
    grass::{GrassView, ScatterSpecies},
    headless::Headless,
    material::{
        AlphaMode, Axis, FoliageVolume, HexTiling, MacroVariation, Mapping, Sampler, Sampling,
        StandardMaterial, Stochastic, TextureData,
    },
    renderer::{Msaa, TemporalAntiAliasing, Viewport},
    scene::*,
    wind::Wind,
    world::{Appearance, Instance, MaterialId, MeshId, ShadowCasting, TextureId, World},
};
use render_engine_kits::{
    Dir, Kit, Loader, Model as KitModel,
    presets::{self, Plant},
    surface::SurfaceDetailSet,
};
use serde_json::{Value as Json, json};
use std::{path::Path, time::Instant};
use valley::Valley;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Before,
    After,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Before => "before",
            Mode::After => "after",
        }
    }
}

/// A deterministic value in [0, 1) per key and stream.
fn hash(key: &str, stream: u32) -> f32 {
    let mut h: u32 = 0x811c_9dc5 ^ stream.wrapping_mul(0x9e37_79b9);
    for b in key.bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// A tileable grey ground detail texture `size` texels square: value-noise octaves (clods and
/// litter) and sparse dark specks (pebbles, twigs), sRGB-encoded, with its mean in linear light
/// (the material divides by it, so the ground keeps its vertex colours on average).
fn detail_texture(size: u32) -> (TextureData, f32) {
    let n = size as usize;
    let lattice = |x: usize, y: usize, period: usize, salt: u32| {
        let (x, y) = ((x % period) as u32, (y % period) as u32);
        let mut h = x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0x85eb_ca6b) ^ salt;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        (h >> 8) as f32 / 16_777_216.0
    };
    let noise = |x: f32, y: f32, period: usize, salt: u32| {
        let (ix, iy) = (x.floor() as usize, y.floor() as usize);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (s(fx), s(fy));
        let a = lattice(ix, iy, period, salt);
        let b = lattice(ix + 1, iy, period, salt);
        let c = lattice(ix, iy + 1, period, salt);
        let d = lattice(ix + 1, iy + 1, period, salt);
        (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy
    };
    let mut rgba = Vec::with_capacity(n * n * 4);
    let mut sum = 0.0f64;
    for y in 0..n {
        for x in 0..n {
            let mut v = 0.0;
            let mut amplitude = 0.5;
            for (octave, period) in [8usize, 16, 32, 64, 128].into_iter().enumerate() {
                let f = period as f32 / n as f32;
                v += amplitude * noise(x as f32 * f, y as f32 * f, period, octave as u32 * 7919);
                amplitude *= 0.55;
            }
            let speck = lattice(x, y, n, 0x5eed);
            let pebble = if speck > 0.985 { 0.55 } else { 1.0 };
            let linear = ((0.35 + 0.9 * (v - 0.45)) * pebble).clamp(0.05, 1.0);
            sum += f64::from(linear);
            let srgb = (if linear <= 0.003_130_8 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            } * 255.0)
                .round() as u8;
            rgba.extend([srgb, srgb, srgb, 255]);
        }
    }
    let texture = TextureData {
        width: size,
        height: size,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: render_engine_kits::texture::box_mips(rgba, size, size, true),
        sampler: Sampler::default(),
    };
    (texture, (sum / (n * n) as f64) as f32)
}

/// One level of a model: each part's mesh with its before and after material, and how it casts
/// in the after mode.
struct Level {
    parts: Vec<(MeshId, MaterialId, MaterialId, ShadowCasting)>,
}

/// A tree, shrub or rock with its levels and the distances where each coarser one takes over.
struct Model {
    levels: Vec<Level>,
    switch: Vec<f32>,
    /// Its kit's octahedral impostor (#388), drawn after its mesh levels under `--impostors`.
    impostor: Option<Level>,
}

/// A placed model: the one the before mode draws and the after mode's (one of the kit's individuals of
/// that tree, asset-tooling#987, when the kit has them).
struct Placed {
    model: usize,
    after_model: usize,
    world_from_local: Mat4,
    origin: Vec3,
    tint: Vec3,
}

/// asset-tooling's shared tiling bark normals (its `surface-detail` set, asset-tooling#1007):
/// broadleaf and conifer.
fn bark_detail(world: &mut World, loader: &mut Loader, dir: &Path) -> [TextureId; 2] {
    let kit = open(dir);
    let set = SurfaceDetailSet::read(&kit).unwrap_or_else(|e| panic!("{e}"));
    ["bark-broadleaf", "bark-conifer"].map(|map| {
        loader
            .texture(world, &kit, &set.maps[map].texture)
            .unwrap_or_else(|e| panic!("{e}"))
    })
}

/// A kit, read from `target/kits/<release>` through `render-engine-kits` (#347).
fn open(dir: &Path) -> Kit<Dir> {
    Kit::open(Dir(dir.to_owned()))
        .unwrap_or_else(|e| panic!("{e} (run `bash scripts/fetch-kits.sh` first)"))
}

/// `key`'s mesh levels in `kit`, finest first (`default`, `lod1`, …; its last mesh level is the
/// crown hull the far cascades cast; the impostor, #388, is loaded on its own).
fn load_levels(world: &mut World, loader: &mut Loader, kit: &Kit<Dir>, key: &str) -> Vec<KitModel> {
    kit.lod_variants(key)
        .into_iter()
        .filter(|&v| v != "impostor")
        .map(|v| {
            loader
                .model(world, kit, key, v)
                .unwrap_or_else(|e| panic!("{e}"))
        })
        .collect()
}

/// A kit model's levels, with after-mode materials when `wind`; `bark` the detail map of its bark,
/// on every level but the last (a hull and the trunk, far beyond the detail's fade).
///
/// The after mode also gives the plants their crown (#342): the ellipsoid their kit declares
/// (`declared`, asset-tooling#1023), else one inscribed in the full-detail level's leaf cards'
/// bounds (the nature kit's bushes), whose normals, shade, sheen and rim the cards and the
/// coarsest level take, and whose shade alone the bark inside does. And the far sun cascades cast
/// less: in the last the trunk casts the coarsest level (the kit's crown hull) in the cards'
/// place, solid and cheap where its texels are coarse; in the one before it the full detail casts
/// the next level's cards and bark, which keep the dappled shadows the game camera sees.
/// The kit's `impostor` level (#388) takes the same treatment and casts itself everywhere.
#[allow(clippy::too_many_arguments)]
fn model(
    world: &mut World,
    levels: Vec<KitModel>,
    switch: &[f32],
    wind: bool,
    bark: Option<TextureId>,
    crown: bool,
    declared: Option<(Vec3, Vec3)>,
    impostor: Option<KitModel>,
) -> Model {
    let count = levels.len();
    let cards = |m: &StandardMaterial| matches!(m.alpha_mode, AlphaMode::Mask(_));
    // The crown its kit declares (asset-tooling#1023), else the box of its leaf cards.
    let fitted = levels[0]
        .parts
        .iter()
        .filter(|p| cards(&p.standard))
        .map(|p| (p.min, p.max))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        .map(|(min, max)| FoliageVolume::from_bounds(min, max));
    let crown = declared
        .map(|(centre, radii)| FoliageVolume::crown(centre, radii))
        .or(fitted)
        .filter(|_| wind && crown);
    // The coarsest level stands in for the cards in the last sun cascade, when it has none
    // itself; in the one before it the full detail casts the next level's cards and bark.
    let hull = (wind && count >= 3 && !levels[count - 1].parts.iter().any(|p| cards(&p.standard)))
        .then(|| levels[count - 1].parts[0].mesh);
    let coarser = |leaves: bool| {
        levels[1.min(count - 1)]
            .parts
            .iter()
            .find(|p| cards(&p.standard) == leaves)
            .map(|p| p.mesh)
    };
    let (coarser_cards, coarser_bark) = (coarser(true), coarser(false));
    // The impostor (#388) with the plant's crown, casting itself everywhere.
    let impostor = impostor.filter(|_| wind).map(|imp| Level {
        parts: imp
            .parts
            .iter()
            .map(|part| {
                let plant = Plant {
                    crown,
                    ..Plant::of(&levels[0], &imp)
                };
                let after = world.add_material(&presets::foliage(&part.standard, &plant, None));
                (part.mesh, part.material, after, ShadowCasting::ALL)
            })
            .collect(),
    });
    Model {
        impostor,
        levels: levels
            .iter()
            .enumerate()
            .map(|(level, prop)| Level {
                parts: prop
                    .parts
                    .iter()
                    .map(|part| {
                        let (mesh, before, m) = (part.mesh, part.material, &part.standard);
                        let bark = bark.filter(|_| level + 1 < count.max(2));
                        // The kits' foliage treatment (`render-engine-kits`, #347): the crown's
                        // shade alone on the bark inside it, all of it on cards and hulls.
                        let plant = Plant {
                            crown,
                            ..Plant::of(&levels[0], prop)
                        };
                        let after = if wind {
                            world.add_material(&presets::foliage(m, &plant, bark))
                        } else {
                            before
                        };
                        let shadow = match hull {
                            Some(hull) if level + 1 < count => {
                                let next = match (level, cards(m)) {
                                    (0, true) => coarser_cards,
                                    (0, false) => coarser_bark,
                                    _ => None,
                                };
                                let far = usize::from(HULL_CASCADE);
                                // The cascade before the hull's casts the next level.
                                let before_far = |c: usize| next.filter(|_| c + 1 == far);
                                if cards(m) {
                                    // The cards stop before the hull's cascade.
                                    ShadowCasting {
                                        sun_cascades: HULL_CASCADE,
                                        proxies: std::array::from_fn(before_far),
                                        ..ShadowCasting::ALL
                                    }
                                } else {
                                    ShadowCasting {
                                        proxies: std::array::from_fn(|c| {
                                            if c >= far { Some(hull) } else { before_far(c) }
                                        }),
                                        ..ShadowCasting::ALL
                                    }
                                }
                            }
                            _ => ShadowCasting::ALL,
                        };
                        (mesh, before, after, shadow)
                    })
                    .collect(),
            })
            .collect(),
        switch: switch.to_vec(),
    }
}

/// The sun cascade (0 the nearest) from which the kits' crown hull casts in place of the cards
/// (#342): the last of the default four, 61 to 150 m. The one before it casts the next level.
const HULL_CASCADE: u8 = 3;

struct Bench {
    world: World,
    valley: Valley,
    ground: Vec<Instance>,
    models: Vec<Model>,
    placed: Vec<Placed>,
    /// The before mode's meadow patches: the model (kit LOD 0 and 1) and where.
    patches: Vec<Placed>,
    load_ms: f64,
    /// Whether the after mode's cards leave the far sun cascades to their hull (#342).
    proxies: bool,
    /// From how far (m) the after mode draws the kits' impostors (#388, `--impostors`).
    impostors: Option<f32>,
    /// The after mode's plants and stones through the grass (#368), set on the world unless
    /// `--no-scatter`.
    scatter: Vec<ScatterSpecies>,
}

/// The asset key worldgen names, as kit entries to pick from.
fn candidates(asset: &str) -> (&'static str, &'static [&'static str]) {
    match asset {
        "greyhaven.nature.tree.broadleaf" => (
            "greyhaven-trees",
            &[
                "greyhaven-trees.kit.oak",
                "greyhaven-trees.kit.beech",
                "greyhaven-trees.kit.alder",
                "greyhaven-trees.kit.birch",
                "greyhaven-trees.kit.oak-young",
                "greyhaven-trees.kit.beech-young",
            ],
        ),
        "greyhaven.nature.tree.conifer" => (
            "greyhaven-pines",
            &[
                "greyhaven-pines.kit.scots-pine",
                "greyhaven-pines.kit.spruce",
                "greyhaven-pines.kit.spruce-young",
                "greyhaven-pines.kit.scots-pine-windswept",
                "greyhaven-pines.kit.spruce-pole",
            ],
        ),
        a if a.starts_with("greyhaven.nature.bush.") => (
            "greyhaven-nature",
            &[
                "greyhaven.nature.bush.1",
                "greyhaven.nature.bush.2",
                "greyhaven.nature.bush.3",
            ],
        ),
        a if a.contains("rock") || a.contains("stone") => (
            "greyhaven-nature",
            &[
                "greyhaven.nature.rock.1",
                "greyhaven.nature.rock.2",
                "greyhaven.nature.rock.3",
            ],
        ),
        _ => ("", &[]),
    }
}

impl Bench {
    /// `crown`: whether the after mode's plants take their crown volume (#342); `proxies`: whether
    /// their cards leave the far cascades to the hull.
    fn build(gpu: &Headless, crown: bool, proxies: bool, scattered: bool) -> Self {
        let valley = Valley::build();
        let start = Instant::now();
        let mut world = World::new(gpu.renderer());
        world.set_grass_species(&valley::SPECIES);
        // The ground's hue comes from its vertex colours (soil, litter, grass); a procedural
        // grey detail texture (normalised to a mean of 1) breaks it up, world-mapped every 3 m
        // with hex tiling and macro variation so it never repeats.
        let (detail, mean) = detail_texture(256);
        let detail = world.add_texture(&detail);
        let ground_material = world.add_material(&StandardMaterial {
            base_color: (Vec3::ONE / mean).extend(1.0),
            base_color_texture: Some(detail),
            perceptual_roughness: 0.95,
            sampling: Some(Sampling {
                mapping: Mapping::WorldPlanar {
                    up: Axis::Y,
                    metres_per_tile: 3.0,
                },
                stochastic: Stochastic::Hex(HexTiling::default()),
                macro_variation: MacroVariation::NOISE,
            }),
            ..StandardMaterial::default()
        });
        let mut ground = Vec::new();
        for (c, r) in valley.tile_corners() {
            world.add_grass_tile(&valley.tile(c, r));
            let mesh = world.add_mesh(&valley.ground_mesh(c, r));
            ground.push(Instance {
                mesh,
                material: ground_material,
                world_from_local: Mat4::IDENTITY,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            });
        }
        let root = Path::new("target/kits");
        let mut loader = Loader::default();
        let [broadleaf_bark, conifer_bark] =
            bark_detail(&mut world, &mut loader, &root.join("surface-detail"));
        let mut kits: std::collections::HashMap<&str, Kit<Dir>> = Default::default();
        let mut models = Vec::new();
        let mut index: std::collections::HashMap<String, usize> = Default::default();
        let mut placed = Vec::new();
        // Ground-level cameras stand in the open: nothing placed right at them or in the first
        // metres of their view.
        let cameras: Vec<(Vec2, Vec2)> = poses(&valley)
            .iter()
            // The canopy and backlit poses frame their tree on purpose.
            .filter(|p| p.name != "canopy" && p.name != "backlit")
            .filter(|p| p.eye.y - valley.height_at(Vec2::new(p.eye.x, p.eye.z)) < 3.0)
            .map(|p| {
                let forward = Vec2::new(p.target.x - p.eye.x, p.target.z - p.eye.z).normalize();
                (Vec2::new(p.eye.x, p.eye.z), forward)
            })
            .collect();
        let blocks = |at: Vec2| {
            cameras.iter().any(|&(eye, forward)| {
                let along = (at - eye).dot(forward).clamp(0.0, 14.0);
                (at - (eye + forward * along)).length() < 2.5 + 0.1 * along
                    || (at - eye).length() < 4.0
            })
        };
        for p in &valley.placements {
            let (kit_name, keys) = candidates(&p.asset);
            let at = Vec2::new(p.position[0] as f32, p.position[2] as f32) / 100.0;
            if keys.is_empty() || blocks(at) {
                continue;
            }
            let key = keys[(hash(&p.id, 1) * keys.len() as f32) as usize % keys.len()];
            let kit = kits
                .entry(kit_name)
                .or_insert_with(|| open(&root.join(kit_name)));
            // The after mode: one of the kit's individuals of that tree (`<key>-2`, `<key>-3`), when it has
            // them; the before mode draws the first, as the games do.
            let individual = 1 + (hash(&p.id, 4) * 3.0) as usize % 3;
            let after_key = Some(format!("{key}-{individual}"))
                .filter(|k| individual > 1 && kit.has(k, "default"))
                .unwrap_or_else(|| key.to_owned());
            let mut model_of = |key: &str| {
                *index.entry(key.to_owned()).or_insert_with(|| {
                    let levels = load_levels(&mut world, &mut loader, kit, key);
                    let impostor = kit.has(key, "impostor").then(|| {
                        loader
                            .model(&mut world, kit, key, "impostor")
                            .unwrap_or_else(|e| panic!("{e}"))
                    });
                    // The kits' screen-size LOD at about these distances (greyhaven-trees.md).
                    let switch: &[f32] = if kit_name == "greyhaven-nature" {
                        &[40.0, 120.0]
                    } else {
                        &[60.0, 220.0]
                    };
                    let bark = match kit_name {
                        "greyhaven-trees" => Some(broadleaf_bark),
                        "greyhaven-pines" => Some(conifer_bark),
                        _ => None,
                    };
                    models.push(model(
                        &mut world,
                        levels,
                        switch,
                        kit_name != "greyhaven-nature" || key.contains("bush"),
                        bark,
                        crown,
                        kit.piece(key)
                            .and_then(|p| p.crown())
                            .map(|c| (c.center, c.radii)),
                        impostor,
                    ));
                    models.len() - 1
                })
            };
            let (model, after_model) = (model_of(key), model_of(&after_key));
            let origin = Vec3::new(
                p.position[0] as f32,
                p.position[1] as f32,
                p.position[2] as f32,
            ) / 100.0;
            let yaw = f32::from(p.yaw) / 65_536.0 * std::f32::consts::TAU;
            let scale = Vec3::new(p.scale[0] as f32, p.scale[1] as f32, p.scale[2] as f32) / 1000.0;
            // Each individual a little lighter or darker, warmer or cooler.
            let v = 0.88 + 0.24 * hash(&p.id, 2);
            let warm = hash(&p.id, 3) - 0.5;
            placed.push(Placed {
                model,
                after_model,
                world_from_local: Mat4::from_scale_rotation_translation(
                    scale,
                    Quat::from_rotation_y(yaw),
                    origin,
                ),
                origin,
                tint: Vec3::new(v * (1.0 + 0.08 * warm), v, v * (1.0 - 0.1 * warm)),
            });
        }
        // The after mode's flowers, ferns and stones through the grass (#368).
        let scatter = scatter::species(&mut world, &mut loader, root);
        if scattered {
            world.set_grass_scatter(&scatter);
        }
        // The before mode's grass: meadow-kit patches on a jittered 1.6 m lattice, kept by the
        // same coverage and picked by its dominant species.
        let meadow = open(&root.join("greyhaven-meadow"));
        let mut patch_models = std::collections::HashMap::new();
        let mut patches = Vec::new();
        let cell = 1.6;
        let size = valley.size();
        let (nx, nz) = ((size.x / cell) as i32, (size.y / cell) as i32);
        for j in 0..nz {
            for i in 0..nx {
                let key = format!("{i}:{j}");
                let p = valley.origin
                    + Vec2::new(i as f32 + hash(&key, 4), j as f32 + hash(&key, 5)) * cell;
                let cov = valley.coverage_at(p);
                let total = (cov[0] + cov[1] + cov[2]).min(1.0);
                if hash(&key, 6) >= total * 0.9 {
                    continue;
                }
                let dominant = (0..3).max_by(|&a, &b| cov[a].total_cmp(&cov[b])).unwrap();
                let flower = hash(&key, 7);
                let entry = match dominant {
                    0 if flower < 0.12 => [
                        "greyhaven-meadow.kit.flowers-mixed",
                        "greyhaven-meadow.kit.flowers-yellow",
                        "greyhaven-meadow.kit.flowers-white",
                        "greyhaven-meadow.kit.flowers-red",
                    ][(flower * 33.0) as usize % 4],
                    0 if flower < 0.55 => "greyhaven-meadow.kit.grass-clump",
                    0 => "greyhaven-meadow.kit.grass-tall",
                    1 => "greyhaven-meadow.kit.grass-short",
                    _ => "greyhaven-meadow.kit.grass-dry",
                };
                let m = *patch_models.entry(entry).or_insert_with(|| {
                    let levels = load_levels(&mut world, &mut loader, &meadow, entry);
                    models.push(model(
                        &mut world,
                        levels,
                        &[40.0, 60.0],
                        false,
                        None,
                        false,
                        None,
                        None,
                    ));
                    models.len() - 1
                });
                let origin = Vec3::new(p.x, valley.height_at(p), p.y);
                patches.push(Placed {
                    model: m,
                    after_model: m,
                    world_from_local: Mat4::from_scale_rotation_translation(
                        Vec3::splat(0.9 + 0.3 * hash(&key, 8)),
                        Quat::from_rotation_y(hash(&key, 9) * std::f32::consts::TAU),
                        origin,
                    ),
                    origin,
                    tint: Vec3::ONE,
                });
            }
        }
        Self {
            world,
            valley,
            ground,
            models,
            placed,
            patches,
            load_ms: start.elapsed().as_secs_f64() * 1e3,
            proxies,
            impostors: None,
            scatter,
        }
    }

    /// This frame's instances for an eye at `eye`: the ground, the placed models at their level
    /// for the distance (after: cross-faded over the last 8 % before a switch), and in the
    /// before mode the meadow patches (their last level cut off).
    fn instances(&self, mode: Mode, eye: Vec3) -> Vec<Instance> {
        self.instances_with(mode, eye, true)
    }

    /// [`Self::instances`], the before mode's meadow patches left out without `patches`.
    fn instances_with(&self, mode: Mode, eye: Vec3, patches: bool) -> Vec<Instance> {
        self.instances_far(mode, eye, patches, None)
    }

    /// [`Self::instances_with`], the placed models from `gate.0` metres on drawn as `gate.1`
    /// says (`--impostor-gate`, #388).
    fn instances_far(
        &self,
        mode: Mode,
        eye: Vec3,
        patches: bool,
        gate: Option<(f32, Far)>,
    ) -> Vec<Instance> {
        let mut out = self.ground.clone();
        let model = |p: &Placed| {
            if mode == Mode::After {
                p.after_model
            } else {
                p.model
            }
        };
        let push = |p: &Placed, level: &Level, fade: f32, out: &mut Vec<Instance>| {
            for &(mesh, before, after, shadow) in &level.parts {
                out.push(Instance {
                    mesh,
                    material: if mode == Mode::After { after } else { before },
                    world_from_local: p.world_from_local,
                    skin: None,
                    shadow: if mode == Mode::After && self.proxies {
                        shadow
                    } else {
                        ShadowCasting::ALL
                    },
                    appearance: Appearance {
                        tint: if mode == Mode::After {
                            p.tint
                        } else {
                            Vec3::ONE
                        },
                        fade,
                    },
                    previous_world_from_local: None,
                });
            }
        };
        for p in &self.placed {
            let m = &self.models[model(p)];
            let d = (p.origin - eye).length();
            match gate.filter(|g| d >= g.0).map(|g| g.1) {
                Some(Far::Mesh) => {
                    push(p, &m.levels[0], 1.0, &mut out);
                    continue;
                }
                Some(Far::Impostor) if m.impostor.is_some() => {
                    push(p, m.impostor.as_ref().unwrap(), 1.0, &mut out);
                    continue;
                }
                Some(Far::Without) => continue,
                _ => {}
            }
            // Its mesh levels, then (after mode, `--impostors`) its impostor from that distance
            // on, in place of the mesh levels that would start there.
            let mut levels: Vec<&Level> = m.levels.iter().collect();
            let mut switch = m.switch.clone();
            if let (Mode::After, Some(from), Some(impostor)) =
                (mode, self.impostors, m.impostor.as_ref())
            {
                let keep = switch.iter().filter(|&&s| s < from).count();
                switch.truncate(keep);
                levels.truncate(keep + 1);
                switch.push(from);
                levels.push(impostor);
            }
            let level = switch
                .iter()
                .filter(|&&s| d >= s)
                .count()
                .min(levels.len() - 1);
            let next = switch.get(level).copied();
            match (mode, next) {
                (Mode::After, Some(s)) if level + 1 < levels.len() && d > 0.92 * s => {
                    let t = ((d - 0.92 * s) / (0.08 * s)).clamp(0.0, 1.0);
                    push(p, levels[level], 1.0 - t, &mut out);
                    push(p, levels[level + 1], -t, &mut out);
                }
                _ => push(p, levels[level], 1.0, &mut out),
            }
        }
        if mode == Mode::Before && patches {
            for p in &self.patches {
                let d = (p.origin - eye).length();
                let m = &self.models[p.model];
                if d < m.switch[1] {
                    let level = usize::from(d >= m.switch[0]).min(m.levels.len() - 1);
                    push(p, &m.levels[level], 1.0, &mut out);
                }
            }
        }
        out
    }
}

/// How `--impostor-gate` (#388) draws the placed models beyond the impostors' distance: at full
/// detail, as today (their last mesh level, the crown hull), as their impostor, or not at all
/// (the mask of where they are).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Far {
    Mesh,
    Today,
    Impostor,
    Without,
}

/// A named camera.
struct Pose {
    name: &'static str,
    /// What it shows.
    about: &'static str,
    eye: Vec3,
    target: Vec3,
    /// Hours on the default day cycle.
    hour: f32,
}

fn poses(v: &Valley) -> Vec<Pose> {
    let at = |x: f32, z: f32, above: f32| Vec3::new(x, v.height_at(Vec2::new(x, z)) + above, z);
    // mmorpg's game camera (#341): 12 m over the ground, pitched 0.42 rad down, across the
    // meadow towards the forest edge.
    let game_eye = at(138.0, 166.0, 12.0);
    let (pitch, heading) = (0.42f32, Vec2::new(-58.0, -45.0).normalize());
    let game_view = Vec3::new(
        heading.x * pitch.cos(),
        -pitch.sin(),
        heading.y * pitch.cos(),
    );
    vec![
        Pose {
            name: "meadow",
            about: "ground level across the valley meadow towards the forest edge",
            eye: at(118.0, 150.0, 1.7),
            target: at(60.0, 105.0, 3.0),
            hour: 9.5,
        },
        Pose {
            name: "close",
            about: "close to the grass at knee height",
            eye: at(122.0, 170.0, 0.55),
            target: at(116.0, 162.0, 0.0),
            hour: 9.5,
        },
        Pose {
            name: "forest_edge",
            about: "the meadow meeting the woodland on the western slope",
            eye: at(96.0, 118.0, 1.7),
            target: at(70.0, 80.0, 4.0),
            hour: 16.5,
        },
        Pose {
            name: "woodland",
            about: "inside the dense woodland, its floor grass under the crowns",
            eye: at(40.0, 62.0, 1.7),
            target: at(22.0, 40.0, 3.0),
            hour: 11.0,
        },
        Pose {
            name: "slope",
            about: "up the sunny eastern hillside and its dry grass",
            eye: at(150.0, 110.0, 1.7),
            target: at(200.0, 120.0, 12.0),
            hour: 15.0,
        },
        Pose {
            name: "elevated",
            about: "from 25 m over the valley: patches, clearings and edges",
            eye: at(150.0, 215.0, 25.0),
            target: at(70.0, 110.0, 0.0),
            hour: 10.0,
        },
        Pose {
            name: "far",
            about: "the whole valley from the eastern ridge: distant grass into terrain",
            eye: at(236.0, 232.0, 32.0),
            target: at(60.0, 70.0, 0.0),
            hour: 10.5,
        },
        Pose {
            name: "game",
            about: "mmorpg's game camera over the meadow: 12 m up, 0.42 rad down",
            eye: game_eye,
            target: game_eye + game_view * 30.0,
            hour: 10.0,
        },
        Pose {
            name: "canopy",
            about: "under the meadow's oak, looking up its trunk into the crown",
            eye: at(101.6, 117.2, 1.6),
            target: at(98.2, 114.1, 7.5),
            hour: 9.5,
        },
        Pose {
            name: "backlit",
            about: "the meadow's oak against a low sun (13°): its rim glows, its core stays dark",
            eye: at(120.0, 125.0, 1.7),
            target: at(98.2, 114.1, 8.0),
            hour: 17.0,
        },
    ]
}

fn scene(pose: &Pose, time: f32) -> Scene {
    let to_sun = DayCycle::default().to_sun(pose.hour);
    Scene {
        camera: Camera {
            eye: pose.eye,
            target: pose.target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.05,
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -to_sun,
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows {
                max_distance: 150.0,
                ..SunShadows::default()
            }),
        }),
        moon: None,
        sky: Some(Sky::default()),
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time,
    }
}

fn save(frame: &render_engine::headless::Frame, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::save_buffer(
        path,
        &frame.rgba,
        frame.width,
        frame.height,
        image::ExtendedColorType::Rgba8,
    )
    .unwrap();
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Sets the viewport up for `mode` under `view`.
fn configure(viewport: &mut Viewport, mode: Mode, view: GrassView, wind: bool) {
    viewport.set_grass((mode == Mode::After).then_some(view));
    viewport.set_wind((wind && mode == Mode::After).then_some(Wind::default()));
}

/// The anti-aliasing a run renders with (`--aa`, #356): the main pass's 4× MSAA (`msaa`, the
/// default), temporal anti-aliasing without it (`taa`, Bevy's configuration) or over it
/// (`taa-msaa`), or the first upscaling a frame rendered at `--render-scale` (`upscale`).
#[derive(Clone, Copy, PartialEq)]
enum Aa {
    Msaa,
    Taa,
    TaaMsaa,
    Upscale,
}

impl Aa {
    fn parse(s: Option<&str>) -> Self {
        match s {
            None | Some("msaa") => Aa::Msaa,
            Some("taa") => Aa::Taa,
            Some("taa-msaa") => Aa::TaaMsaa,
            Some("upscale") => Aa::Upscale,
            Some(other) => panic!("--aa {other}: msaa, taa, taa-msaa or upscale"),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Aa::Msaa => "msaa",
            Aa::Taa => "taa",
            Aa::TaaMsaa => "taa-msaa",
            Aa::Upscale => "upscale",
        }
    }

    /// What the run's files add to their names: nothing for MSAA, as before.
    fn suffix(self) -> String {
        match self {
            Aa::Msaa => String::new(),
            _ => format!(".{}", self.name()),
        }
    }

    fn apply(self, viewport: &mut Viewport, renderer: &render_engine::renderer::Renderer) {
        viewport.set_msaa(
            renderer,
            if matches!(self, Aa::Taa | Aa::Upscale) {
                Msaa::Off
            } else {
                Msaa::Sample4
            },
        );
        viewport.set_temporal_anti_aliasing(
            renderer,
            match self {
                Aa::Msaa => None,
                Aa::Upscale => Some(TemporalAntiAliasing::UPSCALE),
                _ => Some(TemporalAntiAliasing::DEFAULT),
            },
        );
    }

    /// Frames drawn at a still pose before the one that counts: temporal anti-aliasing's history
    /// settling (its blend falls to 1.5 % within a few frames, so the first frame's share is
    /// below 15 % after 128).
    fn settle(self) -> usize {
        if self == Aa::Msaa { 0 } else { 128 }
    }
}

/// The CPU time of `prepare` and `encode` (ms per frame) and the submit's.
fn cpu_ms(
    gpu: &Headless,
    viewport: &mut Viewport,
    b: &Bench,
    scene: &Scene,
    instances: &[Instance],
    frames: usize,
) -> f64 {
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vegetation target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: render_engine::headless::COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let r = gpu.renderer();
    median(
        (0..frames)
            .map(|_| {
                let start = Instant::now();
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                r.prepare(viewport, &b.world, scene, instances);
                r.encode(&mut encoder, viewport, &b.world, &view, None);
                gpu.queue.submit([encoder.finish()]);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                ms
            })
            .collect(),
    )
}

/// Fragment shader invocations per pixel of the main pass, where the device counts them: its lit
/// parts (opaque and transparent), and the alpha-masked draws' depth prepass (#327).
fn overdraw(
    gpu: &Headless,
    viewport: &mut Viewport,
    b: &Bench,
    scene: &Scene,
    instances: &[Instance],
) -> Option<(f64, f64)> {
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
    {
        return None;
    }
    let query_set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("fragment statistics"),
        ty: wgpu::QueryType::PipelineStatistics(
            wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS,
        ),
        count: 3,
    });
    let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("statistics resolve"),
        size: 24,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("statistics readback"),
        size: 24,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    viewport.set_fragment_statistics(Some(query_set.clone()));
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("statistics target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: render_engine::headless::COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let r = gpu.renderer();
    r.prepare(viewport, &b.world, scene, instances);
    let parts = 3;
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    r.encode(&mut encoder, viewport, &b.world, &view, None);
    encoder.resolve_query_set(&query_set, 0..parts, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 24);
    gpu.queue.submit([encoder.finish()]);
    viewport.set_fragment_statistics(None);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let words: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().expect("mapped")).to_vec();
    let per_pixel = |w: u64| w as f64 / f64::from(WIDTH * HEIGHT);
    Some((per_pixel(words[0] + words[1]), per_pixel(words[2])))
}

/// How much the vegetation shimmers under the smallest motion: the mean 8-bit channel difference
/// between consecutive frames of a slow pan, the camera turning by a quarter pixel a frame, over
/// `PAN` frames (`aa`'s history settled at the pose first). Without temporal anti-aliasing each
/// pair is the frame and the same frame turned by a quarter pixel, as this metric was before
/// (#298).
fn shimmer(
    gpu: &Headless,
    viewport: &mut Viewport,
    b: &Bench,
    pose: &Pose,
    instances: &[Instance],
    aa: Aa,
) -> f64 {
    const PAN: usize = 8;
    let s = scene(pose, 0.0);
    let forward = (pose.target - pose.eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let pixel = 2.0 * (s.camera.fov_y * 0.5).tan() / HEIGHT as f32;
    let distance = (pose.target - pose.eye).length();
    viewport.reset_temporal_history();
    for _ in 0..aa.settle() {
        gpu.render(viewport, &b.world, &s, instances).unwrap();
    }
    let mut frames = Vec::with_capacity(PAN + 1);
    for k in 0..=PAN {
        let mut moved = s.clone();
        moved.camera.target += right * (0.25 * k as f32 * pixel * distance);
        frames.push(
            gpu.render(viewport, &b.world, &moved, instances)
                .unwrap()
                .rgba,
        );
    }
    frames
        .windows(2)
        .map(|pair| {
            pair[0]
                .iter()
                .zip(&pair[1])
                .map(|(x, y)| f64::from(x.abs_diff(*y)))
                .sum::<f64>()
                / pair[0].len() as f64
        })
        .sum::<f64>()
        / PAN as f64
}

/// The impostor gate (#388, `--impostor-gate <m>`): the pose with every placed model from
/// `from` metres on at full detail (the mesh), as today (its last mesh level, the crown hull),
/// as its impostor, and left out. FLIP (the oracle's) of today's and the impostor's frame
/// against the mesh's, over the pixels those models cover (where the mesh's frame differs from
/// the frame without them) and over the whole frame; the frames and the impostor's FLIP map
/// under `target/vegetation/impostor-gate/`.
fn impostor_gate(
    gpu: &Headless,
    viewport: &mut Viewport,
    bench: &mut Bench,
    pose: &Pose,
    from: f32,
    aa: Aa,
    view: GrassView,
) -> Json {
    let impostors = bench.impostors.take();
    configure(viewport, Mode::After, view, true);
    let s = scene(pose, 1.5);
    let dir = Path::new("target/vegetation/impostor-gate");
    let mut frames = Vec::new();
    for far in [Far::Mesh, Far::Today, Far::Impostor, Far::Without] {
        let instances = bench.instances_far(Mode::After, pose.eye, true, Some((from, far)));
        viewport.reset_temporal_history();
        for _ in 0..aa.settle() {
            gpu.render(viewport, &bench.world, &s, &instances).unwrap();
        }
        let frame = gpu.render(viewport, &bench.world, &s, &instances).unwrap();
        let name = format!("{far:?}").to_lowercase();
        save(&frame, &dir.join(format!("{}.{name}.png", pose.name)));
        frames.push(frame);
    }
    bench.impostors = impostors;
    let (w, h) = (frames[0].width, frames[0].height);
    let rgb = |f: &render_engine::headless::Frame| -> Vec<u8> {
        f.rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect()
    };
    let mask: Vec<bool> = frames[0]
        .rgba
        .chunks(4)
        .zip(frames[3].rgba.chunks(4))
        .map(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
        .collect();
    let covered = mask.iter().filter(|m| **m).count();
    let flip = |test: &render_engine::headless::Frame, map: Option<&str>| {
        let error = nv_flip::flip(
            &nv_flip::FlipImageRgb8::with_data(w, h, &rgb(&frames[0])),
            &nv_flip::FlipImageRgb8::with_data(w, h, &rgb(test)),
            nv_flip::DEFAULT_PIXELS_PER_DEGREE,
        );
        if let Some(name) = map {
            let heat = error.apply_color_lut(&nv_flip::magma_lut());
            image::save_buffer(
                dir.join(format!("{}.{name}.png", pose.name)),
                &heat.to_vec(),
                w,
                h,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
        }
        let values = error.to_vec();
        let masked: f64 = values
            .iter()
            .zip(&mask)
            .filter(|(_, m)| **m)
            .map(|(v, _)| f64::from(*v))
            .sum();
        json!({
            "covered": if covered > 0 { masked / covered as f64 } else { f64::NAN },
            "frame": f64::from(nv_flip::FlipPool::from_image(&error).mean()),
        })
    };
    let models = bench
        .placed
        .iter()
        .filter(|p| (p.origin - pose.eye).length() >= from)
        .count();
    json!({
        "pose": pose.name,
        "from": from,
        "models": models,
        "covered_pixels": covered,
        "today_flip": flip(&frames[1], Some("today.flip")),
        "impostor_flip": flip(&frames[2], Some("impostor.flip")),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let mut view = match value("--quality").as_deref() {
        Some("low") => GrassView::LOW,
        Some("medium") => GrassView::MEDIUM,
        _ => GrassView::HIGH,
    };
    // A lower blade cap, to see and time lists thinning over it (#365).
    if let Some(n) = value("--max-blades") {
        view.max_blades = n.parse().expect("--max-blades <blades>");
    }
    let modes: Vec<Mode> = match value("--mode").as_deref() {
        Some("before") => vec![Mode::Before],
        Some("after") => vec![Mode::After],
        _ => vec![Mode::Before, Mode::After],
    };
    let only = value("--pose");
    let gpu = Headless::new().expect("a wgpu adapter");
    // The crown volume and the hull shadows (#342), on unless turned off to compare.
    let scattered = !flag("--no-scatter");
    let mut bench = Bench::build(&gpu, !flag("--no-crown"), !flag("--no-proxies"), scattered);
    // The kits' impostors (#388) from this distance on, in the after mode.
    bench.impostors = value("--impostors").map(|m| m.parse().expect("--impostors <metres>"));
    let out = Path::new("target/vegetation");
    std::fs::create_dir_all(out).unwrap();
    println!(
        "valley {}×{} samples at {} m; worldgen {:.0} ms; load {:.0} ms; {} placed, {} patches",
        bench.valley.columns,
        bench.valley.rows,
        bench.valley.step,
        bench.valley.generation_ms,
        bench.load_ms,
        bench.placed.len(),
        bench.patches.len()
    );
    let means: Vec<String> = (0..3)
        .map(|k| {
            let v = &bench.valley.scatter;
            format!(
                "{:.3}",
                v.iter().map(|c| f64::from(c[k])).sum::<f64>() / (255.0 * v.len() as f64)
            )
        })
        .collect();
    println!(
        "scatter: {} species, coverage means (flowers, woodland floor, stones) {}",
        bench.scatter.len(),
        means.join(", ")
    );
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let aa = Aa::parse(value("--aa").as_deref());
    aa.apply(&mut viewport, gpu.renderer());
    let mut suffix = aa.suffix();
    if let Some(s) = value("--render-scale") {
        let scale = s.parse().expect("--render-scale <0.25 to 1>");
        viewport.set_render_scale(gpu.renderer(), scale);
        suffix += &format!(".s{s}");
    }
    if let Some(n) = value("--max-blades") {
        suffix += &format!(".cap{n}");
    }
    if !scattered {
        suffix += ".no-scatter";
    }
    // The before mode without its meadow patches, to time what the scatter replaces (#368).
    let patches = !flag("--no-patches");
    if !patches {
        suffix += ".no-patches";
    }
    if let Some(m) = value("--impostors") {
        suffix += &format!(".impostors{m}");
    }
    let mut report = Vec::new();

    if flag("--maps") {
        // worldgen's fields top-down, one pixel per sample: the grass species' coverage (red
        // meadow, green woodland floor, blue dry grass), the soil and the canopy's shade.
        let v = &bench.valley;
        let (w, h) = (v.columns as u32, v.rows as u32);
        let grass: Vec<u8> = v
            .grass
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect();
        let field = |f: &[f32]| -> Vec<u8> {
            f.iter()
                .flat_map(|&x| {
                    let g = (x.clamp(0.0, 1.0) * 255.0) as u8;
                    [g, g, g, 255]
                })
                .collect()
        };
        for (name, data) in [
            ("map-grass", grass),
            ("map-soil", field(&v.soil)),
            ("map-canopy", field(&v.canopy)),
        ] {
            image::save_buffer(
                out.join(format!("{name}.png")),
                &data,
                w,
                h,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        }
        let n = v.grass.len() as f32;
        let covered = v
            .grass
            .iter()
            .filter(|c| c[0] as u32 + c[1] as u32 + c[2] as u32 > 128)
            .count();
        println!("covered over half: {:.0} %", 100.0 * covered as f32 / n);
        return;
    }

    if let Some(m) = value("--impostor-gate") {
        let from: f32 = m.parse().expect("--impostor-gate <metres>");
        let mut gate = Vec::new();
        for pose in poses(&bench.valley) {
            let wanted = only
                .as_deref()
                .map_or(pose.name == "far" || pose.name == "elevated", |o| {
                    o == pose.name
                });
            if wanted {
                let entry = impostor_gate(&gpu, &mut viewport, &mut bench, &pose, from, aa, view);
                println!("{entry}");
                gate.push(entry);
            }
        }
        std::fs::write(
            out.join(format!("impostor-gate{suffix}.json")),
            serde_json::to_string_pretty(&Json::Array(gate)).unwrap(),
        )
        .unwrap();
        return;
    }

    if let Some(name) = value("--record") {
        // Wind frames at 30 fps for four seconds, after mode.
        let pose = poses(&bench.valley)
            .into_iter()
            .find(|p| p.name == name)
            .expect("a pose");
        configure(&mut viewport, Mode::After, view, true);
        let instances = bench.instances(Mode::After, pose.eye);
        let dir = out.join(format!("record-{name}{suffix}"));
        // Temporal anti-aliasing's history settled at the first frame (#356).
        for _ in 0..aa.settle() {
            gpu.render(&mut viewport, &bench.world, &scene(&pose, 0.0), &instances)
                .unwrap();
        }
        for k in 0..120 {
            let frame = gpu
                .render(
                    &mut viewport,
                    &bench.world,
                    &scene(&pose, k as f32 / 30.0),
                    &instances,
                )
                .unwrap();
            save(&frame, &dir.join(format!("{k:04}.png")));
        }
        println!("{} frames in {}", 120, dir.display());
        return;
    }

    for pose in poses(&bench.valley) {
        if only.as_deref().is_some_and(|o| o != pose.name) {
            continue;
        }
        for &mode in &modes {
            configure(&mut viewport, mode, view, true);
            let instances = bench.instances_with(mode, pose.eye, patches);
            let s = scene(&pose, 1.5);
            // A new pose is a camera cut; temporal anti-aliasing settles at it (#356).
            viewport.reset_temporal_history();
            for _ in 0..aa.settle() {
                gpu.render(&mut viewport, &bench.world, &s, &instances)
                    .unwrap();
            }
            let frame = gpu
                .render(&mut viewport, &bench.world, &s, &instances)
                .unwrap();
            save(
                &frame,
                &out.join(format!("{}.{}{suffix}.png", pose.name, mode.name())),
            );
            let counts = pollster::block_on(gpu.renderer().read_grass_counts(&viewport));
            let plants = pollster::block_on(gpu.renderer().read_grass_scatter(&viewport));
            let work = viewport.grass_work();
            let mut entry = json!({
                "pose": pose.name,
                "about": pose.about,
                "mode": mode.name(),
                "aa": aa.name(),
                "instances": instances.len(),
                "grass": {
                    "tiles": work.tiles,
                    "jobs": work.jobs,
                    "candidates": work.candidates,
                    "near_blades": counts.map(|c| c.near),
                    "far_blades": counts.map(|c| c.far),
                    // The share each list kept under `--max-blades` (#365; 1 within it).
                    "near_share": counts.map(|c| c.near_share),
                    "far_share": counts.map(|c| c.far_share),
                    "vertices": counts.map(|c| 15 * u64::from(c.near) + 7 * u64::from(c.far)),
                    "triangles": counts.map(|c| 13 * u64::from(c.near) + 5 * u64::from(c.far)),
                },
                // The plants and stones through the grass (#368).
                "scatter": {
                    "candidates": work.scatter_candidates,
                    "instances": plants.as_ref().map(|p| p.rows),
                    "share": plants.as_ref().map(|p| p.share),
                },
                "memory": {
                    "grass_world_bytes": if mode == Mode::After { bench.world.grass_memory() } else { 0 },
                    "grass_viewport_bytes": viewport.memory().grass_bytes,
                },
            });
            if flag("--time") {
                let frames = 200;
                if let Ok(t) = gpu.gpu_frame_times(
                    &mut viewport,
                    &mut bench.world,
                    &s,
                    &instances,
                    frames,
                    None,
                ) {
                    let labels = viewport.pass_labels();
                    let per_pass = |label: &str| {
                        median(
                            t.passes
                                .iter()
                                .map(|p| {
                                    labels
                                        .iter()
                                        .zip(p)
                                        .filter(|(l, _)| **l == label)
                                        .map(|(_, v)| v)
                                        .sum::<f64>()
                                })
                                .collect(),
                        )
                    };
                    entry["gpu_ms"] = json!({
                        "frame": median(t.total.clone()),
                        "grass_place": per_pass("grass"),
                        "lit_opaque": per_pass("lit opaque"),
                        "shadows": per_pass("shadow"),
                        // Temporal anti-aliasing's resolve (#356; 0 without).
                        "taa": per_pass("taa"),
                    });
                }
                // The grass's whole cost: the same frame without it (the blades draw inside
                // the opaque part).
                if mode == Mode::After {
                    viewport.set_grass(None);
                    if let Ok(t) = gpu.gpu_frame_times(
                        &mut viewport,
                        &mut bench.world,
                        &s,
                        &instances,
                        frames,
                        None,
                    ) {
                        let without = median(t.total.clone());
                        entry["gpu_ms"]["without_grass"] = json!(without);
                        entry["gpu_ms"]["grass"] =
                            json!(entry["gpu_ms"]["frame"].as_f64().unwrap_or(0.0) - without);
                    }
                    entry["fragments_per_pixel_without_grass"] =
                        json!(overdraw(&gpu, &mut viewport, &bench, &s, &instances).map(|f| f.0));
                    viewport.set_grass(Some(view));
                    // The scatter's (#368): the same frame without its plants and stones.
                    if scattered {
                        bench.world.set_grass_scatter(&[]);
                        if let Ok(t) = gpu.gpu_frame_times(
                            &mut viewport,
                            &mut bench.world,
                            &s,
                            &instances,
                            frames,
                            None,
                        ) {
                            let without = median(t.total.clone());
                            entry["gpu_ms"]["without_scatter"] = json!(without);
                            entry["gpu_ms"]["scatter"] =
                                json!(entry["gpu_ms"]["frame"].as_f64().unwrap_or(0.0) - without);
                            let labels = viewport.pass_labels();
                            let per_pass = |label: &str| {
                                median(
                                    t.passes
                                        .iter()
                                        .map(|p| {
                                            labels
                                                .iter()
                                                .zip(p)
                                                .filter(|(l, _)| **l == label)
                                                .map(|(_, v)| v)
                                                .sum::<f64>()
                                        })
                                        .collect(),
                                )
                            };
                            entry["gpu_ms"]["grass_place_without_scatter"] =
                                json!(per_pass("grass"));
                            entry["gpu_ms"]["lit_opaque_without_scatter"] =
                                json!(per_pass("lit opaque"));
                        }
                        let scatter = bench.scatter.clone();
                        bench.world.set_grass_scatter(&scatter);
                    }
                }
                // The meadow-kit card patches the scatter replaces: the same frame without them.
                if mode == Mode::Before {
                    let without = bench.instances_with(mode, pose.eye, false);
                    if let Ok(t) = gpu.gpu_frame_times(
                        &mut viewport,
                        &mut bench.world,
                        &s,
                        &without,
                        frames,
                        None,
                    ) {
                        let without = median(t.total.clone());
                        entry["gpu_ms"]["without_patches"] = json!(without);
                        entry["gpu_ms"]["patches"] =
                            json!(entry["gpu_ms"]["frame"].as_f64().unwrap_or(0.0) - without);
                    }
                }
                entry["cpu_ms"] = json!(cpu_ms(&gpu, &mut viewport, &bench, &s, &instances, 100));
                if let Some((lit, prepass)) = overdraw(&gpu, &mut viewport, &bench, &s, &instances)
                {
                    entry["fragments_per_pixel"] = json!(lit);
                    entry["prepass_fragments_per_pixel"] = json!(prepass);
                }
            }
            if flag("--stability") {
                configure(&mut viewport, mode, view, false);
                entry["shimmer"] =
                    json!(shimmer(&gpu, &mut viewport, &bench, &pose, &instances, aa));
            }
            println!("{entry}");
            report.push(entry);
        }
    }
    std::fs::write(
        out.join(format!("report{suffix}.json")),
        serde_json::to_string_pretty(&Json::Array(report)).unwrap(),
    )
    .unwrap();
}
