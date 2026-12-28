//! The scene of the first-draw benchmark (#335): a plain ground and boxes from the first frame,
//! and at frame [`REVEAL`] a kit that draws with every other kind of variant coming into view
//! together: double-sided masked cards in the wind, alpha-to-coverage cards, a blended pane, a
//! rock with a detail normal, moss and wetness (uniform branches of the lit shader, no variant of
//! their own), a skinned figure, a pond of water, a mirrored and a fading copy, particles, a
//! patch of grass (#298; with motion vectors under temporal anti-aliasing, #371) and a point
//! light casting shadows. Shared by the native `first_draws` example and the browser's
//! (`web/examples/first_draws`).

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    layered::*,
    material::*,
    mesh::{MeshData, Shape},
    particles::*,
    renderer::{Msaa, ParticleWarmup, Renderer, TemporalAntiAliasing, Viewport, Warmup},
    scene::*,
    wgpu,
    wind::{FoliageWind, Wind, WindWeights},
    world::{Appearance, Instance, ShadowCasting, World},
};

pub const WIDTH: u32 = 960;
pub const HEIGHT: u32 = 540;
/// The frame the kit comes into view on.
pub const REVEAL: u32 = 60;
/// The simulation step: a 60 Hz game.
pub const DT: f32 = 1.0 / 60.0;

/// The scene's content: what the first frame draws, the kit, its emitter and its grass.
pub struct Built {
    pub base: Vec<Instance>,
    pub kit: Vec<Instance>,
    pub emitter: Emitter,
    pub grass: GrassTile,
}

impl Built {
    /// The instances frame `frame` draws.
    pub fn instances(&self, frame: u32) -> Vec<Instance> {
        let mut all = self.base.clone();
        if frame >= REVEAL {
            all.extend_from_slice(&self.kit);
        }
        all
    }
}

/// What the game would name once its kits are loaded: [`Warmup::of`] the world with the kit,
/// plus what only the scene decides (the listed mirrored and fading copies, the point light's
/// shadows, the emitter and the grass added at the reveal).
pub fn warmup(world: &World) -> Warmup {
    Warmup {
        mirrored: true,
        masked: true,
        local_shadows: true,
        particles: ParticleWarmup::ALL,
        grass: true,
        ..Warmup::of(world)
    }
}

/// The viewport's wind, grass view and anti-aliasing (`--aa`, `?aa=`): `msaa` (4× MSAA, the
/// default) or `taa` (temporal anti-aliasing over a single-sampled main pass, #356, as Bevy runs
/// it), set before the warm-up so it compiles the variants the frames draw with (#371).
pub fn configure(viewport: &mut Viewport, renderer: &Renderer, aa: &str) {
    viewport.set_wind(Some(Wind::default()));
    viewport.set_grass(Some(GrassView::MEDIUM));
    match aa {
        "msaa" => {}
        "taa" => {
            viewport.set_msaa(renderer, Msaa::Off);
            viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
        }
        _ => panic!("aa: msaa|taa"),
    }
}

/// The ground's material (`--ground`, `?ground=`): `plain` (the default), or a four-layer
/// layered surface projected in the world, as worldgen's ground is (#549): `layered` without and
/// `hex` with hex tiling on every layer (#550, #563). Layered surfaces draw with the same pipeline
/// variants as other materials, so the three compile the same pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ground {
    Plain,
    Layered,
    Hex,
}

impl Ground {
    pub fn parse(name: &str) -> Self {
        match name {
            "plain" => Self::Plain,
            "layered" => Self::Layered,
            "hex" => Self::Hex,
            _ => panic!("ground: plain|layered|hex"),
        }
    }
}

/// A 64² repeating layer of hashed noise, mipmapped: a colour (sRGB, height in alpha, as
/// asset-tooling's terrain set encodes it) or a tangent-space normal map.
fn noise_layer(seed: u32, normal: bool) -> TextureData {
    const SIZE: u32 = 64;
    let hash = |mut v: u32| {
        v ^= v >> 16;
        v = v.wrapping_mul(0x7feb_352d);
        v ^= v >> 15;
        v = v.wrapping_mul(0x846c_a68b);
        v ^ (v >> 16)
    };
    let mut level: Vec<u8> = (0..SIZE * SIZE)
        .flat_map(|i| {
            let h = hash(i * 7919 + seed * 104_729);
            let byte = |shift: u32| ((h >> shift) & 255) as u8;
            if normal {
                let slope = |b: u8| (f32::from(b) / 255.0 - 0.5) * 0.8;
                let n = Vec3::new(slope(byte(0)), slope(byte(8)), 1.0).normalize() * 0.5 + 0.5;
                [n.x, n.y, n.z, 1.0].map(|c| (c * 255.0).round() as u8)
            } else {
                let tone = 60 + byte(0) / 4;
                [tone, tone + 20 + (seed as u8) * 10, tone, byte(24)]
            }
        })
        .collect();
    let mut levels = vec![level.clone()];
    let mut size = SIZE;
    while size > 1 {
        let half = size / 2;
        let at = |l: &[u8], x: u32, y: u32, c: u32| u32::from(l[((y * size + x) * 4 + c) as usize]);
        level = (0..half * half * 4)
            .map(|i| {
                let (x, y, c) = (i / 4 % half * 2, i / 4 / half * 2, i % 4);
                let sum = at(&level, x, y, c)
                    + at(&level, x + 1, y, c)
                    + at(&level, x, y + 1, c)
                    + at(&level, x + 1, y + 1, c);
                ((sum + 2) / 4) as u8
            })
            .collect();
        levels.push(level.clone());
        size = half;
    }
    TextureData {
        width: SIZE,
        height: SIZE,
        format: if normal {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            wgpu::TextureFormat::Rgba8UnormSrgb
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// The ground's layered surface: grass, forest litter, gravel and rock in the world's frame, each
/// overlay by a channel of the ground's mask, weighted by height with `hex`.
fn layered_ground(world: &mut World, hex: bool) -> LayeredSurface {
    let library = LayerLibrary {
        colors: world.add_texture_array(&[0, 1, 2, 3].map(|k| noise_layer(k, false))),
        normals: Some(world.add_texture_array(&[0, 1, 2, 3].map(|k| noise_layer(10 + k, true)))),
    };
    let layer = |k: u32, metres: f32| SurfaceLayer {
        normal: Some(k),
        stochastic: if hex {
            Stochastic::Hex(HexTiling {
                weight: HexWeight::HeightAlpha,
                seed: k + 1,
                ..HexTiling::default()
            })
        } else {
            Stochastic::None
        },
        ..SurfaceLayer::new(k, metres)
    };
    let mut surface = LayeredSurface {
        projection: LayerProjection::World,
        ..LayeredSurface::new(library, layer(0, 2.0))
    };
    for (k, channel) in [(1, Channel::R), (2, Channel::G), (3, Channel::B)] {
        surface = surface.with(Overlay {
            layer: layer(k, 1.5 + 0.5 * k as f32),
            cover: Cover::mask(channel),
        });
    }
    surface
}

/// A 4 × 4 normal map of ridges, for the rock's detail normal.
fn ridges() -> TextureData {
    let texels = (0..16)
        .flat_map(|i| {
            let slope = if i % 4 < 2 { 0.6 } else { -0.6 };
            let n = Vec3::new(slope, 0.0, 1.0).normalize() * 0.5 + 0.5;
            [n.x, n.y, n.z]
                .map(|c| (c * 255.0).round() as u8)
                .into_iter()
                .chain([255])
        })
        .collect();
    TextureData {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![texels],
        sampler: Sampler::default(),
    }
}

/// Uploads the meshes and materials into `world`, the ground's of `ground`.
pub fn build(world: &mut World, ground_kind: Ground) -> Built {
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let card = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::ONE)));
    let mut ground_mesh = MeshData::shape(Shape::Plane(Vec2::splat(30.0)));
    // Each overlay of a layered ground covers about half of what is below it.
    ground_mesh.surface_mask = vec![[128, 128, 128, 0]; ground_mesh.positions.len()];
    let ground = world.add_mesh(&ground_mesh);
    let mut figure = MeshData::shape(Shape::Cuboid(Vec3::new(0.5, 1.6, 0.3)));
    figure.joints = vec![[1, 0, 0, 0]; figure.positions.len()];
    figure.weights = vec![Vec4::X; figure.positions.len()];
    let figure = world.add_mesh(&figure);
    let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_rotation_y(0.4)]);
    let detail = world.add_texture(&ridges());

    let plain = |rgb: Vec3| StandardMaterial {
        base_color: rgb.extend(1.0),
        perceptual_roughness: 0.8,
        ..StandardMaterial::default()
    };
    let ground_material = match ground_kind {
        Ground::Plain => plain(Vec3::new(0.35, 0.4, 0.3)),
        Ground::Layered | Ground::Hex => StandardMaterial {
            layered: Some(layered_ground(world, ground_kind == Ground::Hex)),
            ..StandardMaterial::default()
        },
    };
    let ground_material = world.add_material(&ground_material);
    let box_material = world.add_material(&plain(Vec3::new(0.6, 0.55, 0.5)));
    let leaf = |alpha_mode| StandardMaterial {
        base_color: Vec4::new(0.25, 0.5, 0.2, 0.8),
        alpha_mode,
        double_sided: true,
        wind: Some(FoliageWind {
            sway: 0.2,
            height: 1.5,
            branch: 0.1,
            flutter: 0.05,
            weights: WindWeights::Height,
        }),
        ..StandardMaterial::default()
    };
    let leaves = world.add_material(&leaf(AlphaMode::Mask(0.5)));
    let grass = world.add_material(&leaf(AlphaMode::AlphaToCoverage));
    let glass = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.6, 0.8, 0.9, 0.35),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.1,
        ..StandardMaterial::default()
    });
    let rock = world.add_material(&StandardMaterial {
        detail_normal: Some(DetailNormal::new(detail, 6.0)),
        moss: Some(Moss::FOREST),
        wetness: Some(Wetness::SOAKED),
        ..plain(Vec3::new(0.5, 0.5, 0.48))
    });
    let water = world.add_water_material(&WaterMaterial::default());
    world.set_grass_species(&[GrassSpecies::MEADOW]);

    let instance = |mesh, material, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Appearance::default(),
        previous_world_from_local: None,
    };
    let at = |x: f32, y: f32, z: f32| Mat4::from_translation(Vec3::new(x, y, z));
    let mut base = vec![instance(ground, ground_material, Mat4::IDENTITY)];
    for i in 0..6 {
        let angle = i as f32 * std::f32::consts::TAU / 6.0;
        base.push(instance(
            cube,
            box_material,
            at(5.0 * angle.cos(), 0.5, 5.0 * angle.sin()),
        ));
    }
    let upright = |x: f32, z: f32, turn: f32, size: f32| {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(size),
            Quat::from_rotation_y(turn) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            Vec3::new(x, size * 0.5, z),
        )
    };
    let mut kit = Vec::new();
    for k in 0..4 {
        let turn = k as f32 * 0.8;
        kit.push(instance(card, leaves, upright(-2.0, -1.0, turn, 1.6)));
        kit.push(instance(card, grass, upright(1.5, -2.0, turn, 0.8)));
    }
    kit.push(instance(card, glass, upright(0.0, 1.5, 0.3, 1.4)));
    kit.push(instance(
        cube,
        rock,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.4, 0.8, 1.1),
            Quat::from_rotation_y(0.5),
            Vec3::new(2.5, 0.4, 1.0),
        ),
    ));
    kit.push(Instance {
        skin: Some(skin),
        ..instance(figure, box_material, at(-0.5, 0.8, -0.2))
    });
    kit.push(instance(
        ground,
        water,
        Mat4::from_scale_rotation_translation(
            Vec3::new(0.12, 1.0, 0.1),
            Quat::IDENTITY,
            Vec3::new(-2.5, 0.03, 2.0),
        ),
    ));
    kit.push(instance(
        cube,
        rock,
        Mat4::from_scale_rotation_translation(
            Vec3::new(-0.8, 0.6, 0.8),
            Quat::from_rotation_y(-0.3),
            Vec3::new(0.8, 0.3, 3.0),
        ),
    ));
    kit.push(Instance {
        appearance: Appearance {
            fade: 0.6,
            ..Appearance::default()
        },
        ..instance(cube, box_material, at(-3.2, 0.5, -0.2))
    });
    Built {
        base,
        kit,
        grass: grass_patch(),
        emitter: Emitter {
            capacity: 256,
            spawner: Spawner::rate(80.0),
            seed: 11,
            init: vec![
                InitModifier::PositionSphere {
                    center: Vec3::new(0.0, 0.3, 0.0),
                    radius: 0.4,
                    dimension: ShapeDimension::Volume,
                },
                InitModifier::Velocity(Value::Uniform {
                    min: Vec3::new(-0.2, 0.4, -0.2),
                    max: Vec3::new(0.2, 1.0, 0.2),
                }),
                InitModifier::Lifetime(Value::Const(2.0)),
                InitModifier::Size(Value::Const(0.08)),
                InitModifier::Color(Value::Const(Vec4::new(1.0, 0.7, 0.4, 0.8))),
            ],
            accel: Vec3::ZERO,
            size_over_life: None,
            color_over_life: None,
            orient: Orient::CameraPlane,
            texture: None,
            roundness: 1.0,
            depth_fade: 0.0,
            blend: ParticleBlend::Alpha,
            lighting: Some(ParticleLighting {
                perceptual_roughness: 0.8,
                metallic: 0.0,
                reflectance: 0.5,
            }),
            fog: false,
            active: true,
            cosmetic: false,
        },
    }
}

/// A flat 8 m patch of meadow grass around the kit, on the ground (`y = 0`).
fn grass_patch() -> GrassTile {
    let samples = 9;
    let n = (samples * samples) as usize;
    GrassTile {
        origin: Vec2::splat(-4.0),
        size: 8.0,
        samples,
        heights: vec![0.0; n],
        coverage: vec![[200, 0, 0, 0]; n],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    }
}

/// Frame `frame`'s view: a camera circling the scene, the sun, and from the reveal on the
/// shadowed point light.
pub fn scene(frame: u32) -> Scene {
    let t = frame as f32 * DT;
    let angle = 0.6 + t * 0.15;
    Scene {
        camera: Camera {
            eye: Vec3::new(9.0 * angle.cos(), 4.0, 9.0 * angle.sin()),
            target: Vec3::new(0.0, 0.6, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::new(0.35, 0.5, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 40_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 2_000.0,
        },
        point_lights: if frame >= REVEAL {
            vec![PointLight {
                position: Vec3::new(0.5, 2.0, 0.5),
                color: Vec3::new(1.0, 0.8, 0.6),
                intensity: 400_000.0,
                range: 10.0,
                radius: 0.1,
                shadows: Some(LightShadows::POINT),
            }]
        } else {
            Vec::new()
        },
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: t,
    }
}
