//! First draws in the browser (#322): the stall worldgen#154 measured on WebGPU. A plain ruin
//! draws first; then a dressed one replaces it, as when detail maps arrive mid-flight: detail
//! normals, moss and wetness from a mask, a triplanar boulder, a cut-out double-sided card, a
//! blended pane and a water surface, under the sun's shadows. The page times every frame
//! (`prepare`, `encode`, submit and the readback, which waits for the browser's GPU process) with
//! pipelines compiled on the frame (`async=0`) or in the background
//! (`Renderer::set_async_pipelines`), with or without the declared warm-up (`warm=1`).

use render_engine::{
    glam::{Mat4, Quat, Vec2, Vec3, Vec4},
    material::*,
    mesh::{MeshData, Shape},
    scene::{Ambient, Camera, Scene, ShadowFilter, ShadowMapSizes, Sun, SunShadows, Tonemapping},
    wgpu,
    world::{Instance, MaterialId, MeshId, TextureId, World},
};

pub const WIDTH: u32 = 256;
pub const HEIGHT: u32 = 160;
const TEXELS: u32 = 64;

pub fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(-0.3, 1.6, 3.0),
            target: Vec3::new(0.2, 0.4, -2.0),
            up: Vec3::Y,
            fov_y: 55f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.55, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.6, -0.35, -0.5).normalize(),
            color: Vec3::new(1.0, 0.9, 0.78),
            illuminance: 40_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 2_500.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// A `TEXELS`² data texture with its mip chain, each texel from `f(x, y)` in 0..1.
fn data(f: impl Fn(f32, f32) -> [u8; 4]) -> TextureData {
    let mut levels = Vec::new();
    let mut size = TEXELS;
    while size >= 1 {
        let mut level = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                level.extend(f(
                    (x as f32 + 0.5) / size as f32,
                    (y as f32 + 0.5) / size as f32,
                ));
            }
        }
        levels.push(level);
        size /= 2;
    }
    TextureData {
        width: TEXELS,
        height: TEXELS,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels,
        sampler: Sampler::default(),
    }
}

/// Tangent-space bumps, and a mask: moss in R, puddles in G, card cut-out in A.
fn maps(world: &mut World) -> (TextureId, TextureId) {
    let tau = std::f32::consts::TAU;
    let detail = world.add_texture(&data(|u, v| {
        let (dx, dy) = (0.4 * (u * tau * 4.0).cos(), 0.4 * (v * tau * 3.0).cos());
        let n = Vec3::new(dx, dy, 1.0).normalize() * 0.5 + 0.5;
        [
            (n.x * 255.0) as u8,
            (n.y * 255.0) as u8,
            (n.z * 255.0) as u8,
            255,
        ]
    }));
    let mask = world.add_texture(&data(|u, v| {
        let moss = (0.5 + 0.5 * (u * tau * 2.0).sin() * (v * tau).cos()) * 255.0;
        let puddle = if (u - 0.5).hypot(v - 0.5) < 0.3 {
            255
        } else {
            0
        };
        let cut = if (u * 6.0).fract() < 0.7 { 255 } else { 0 };
        [moss as u8, puddle, 0, cut]
    }));
    (detail, mask)
}

fn placed(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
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

/// The ruin's stone, plain or dressed with every surface feature.
fn stone(dressed: Option<(TextureId, TextureId)>, ground: bool) -> StandardMaterial {
    let base = StandardMaterial {
        base_color: Vec4::new(0.45, 0.43, 0.4, 1.0),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    };
    let Some((detail, mask)) = dressed else {
        return base;
    };
    StandardMaterial {
        detail_normal: Some(DetailNormal::new(detail, 4.0)),
        moss: Some(Moss {
            mask: SurfaceMask::Texture(Channel::R),
            ..Moss::FOREST
        }),
        wetness: Some(Wetness {
            mask: SurfaceMask::Texture(if ground { Channel::G } else { Channel::R }),
            ..Wetness::SOAKED
        }),
        surface_mask_texture: Some(mask),
        ..base
    }
}

/// A world of the ruin, plain or dressed, with its instances and the materials it adds.
pub struct Ruin {
    pub world: World,
    pub instances: Vec<Instance>,
    pub materials: Vec<StandardMaterial>,
}

pub fn ruin(renderer: &render_engine::renderer::Renderer, dressed: bool) -> Ruin {
    let mut world = World::new(renderer);
    let maps = dressed.then(|| maps(&mut world));
    let mut materials = Vec::new();
    let mut instances = Vec::new();
    let mut add = |world: &mut World, mesh: MeshId, material: StandardMaterial, m: Mat4| {
        let id = world.add_material(&material);
        materials.push(material);
        instances.push(placed(mesh, id, m));
    };
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    add(&mut world, ground, stone(maps, true), Mat4::IDENTITY);
    let block = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    for (size, at, yaw) in [
        (Vec3::new(1.6, 0.9, 0.7), Vec3::new(-1.4, 0.45, -3.2), 0.1),
        (Vec3::new(1.4, 0.8, 0.7), Vec3::new(0.2, 0.4, -3.6), -0.05),
        (Vec3::new(1.2, 0.5, 0.8), Vec3::new(1.6, 0.25, -2.2), 0.7),
    ] {
        let m = Mat4::from_scale_rotation_translation(size, Quat::from_rotation_y(yaw), at);
        add(&mut world, block, stone(maps, false), m);
    }
    let boulder = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 0.8,
        sectors: 24,
        stacks: 12,
    }));
    let mut rock = stone(maps, false);
    if dressed {
        rock.sampling = Some(Sampling {
            mapping: Mapping::Triplanar {
                metres_per_tile: 3.0,
                sharpness: 4.0,
                skip_below: 0.05,
            },
            ..Sampling::default()
        });
    }
    add(
        &mut world,
        boulder,
        rock,
        Mat4::from_translation(Vec3::new(-2.0, 0.4, -1.6)),
    );
    if let Some((_, mask)) = maps {
        let card = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(1.2))));
        let upright = Quat::from_rotation_x(90f32.to_radians());
        add(
            &mut world,
            card,
            StandardMaterial {
                base_color_texture: Some(mask),
                base_color: Vec4::new(0.3, 0.5, 0.2, 1.0),
                alpha_mode: AlphaMode::Mask(0.5),
                double_sided: true,
                ..StandardMaterial::default()
            },
            Mat4::from_rotation_translation(upright, Vec3::new(1.0, 0.7, -1.2)),
        );
        add(
            &mut world,
            card,
            StandardMaterial {
                base_color: Vec4::new(0.6, 0.7, 0.8, 0.4),
                alpha_mode: AlphaMode::Blend,
                ..StandardMaterial::default()
            },
            Mat4::from_rotation_translation(upright, Vec3::new(-0.7, 0.7, -0.6)),
        );
        let water = world.add_water_material(&WaterMaterial::default());
        instances.push(placed(
            world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(2.5)))),
            water,
            Mat4::from_translation(Vec3::new(0.8, 0.05, -0.4)),
        ));
    }
    Ruin {
        world,
        instances,
        materials,
    }
}
