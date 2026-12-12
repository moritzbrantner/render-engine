//! The mirror fixture's content (`tests/fixtures/mirror/`): a small courtyard through the public
//! API, as a consumer composes one, touching each kind of thing the WebGL 2 World mirrors:
//! textures with mip chains and samplers, a normal-mapped mesh with tangents, an instanced field
//! with tints, a fading instance, a shadow proxy, a blended sphere, a double-sided masked card
//! with wind, water, and a scene with a shadowed sun, a point light and fog.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    layered::{Cover, LayerChannel, LayerLibrary, LayeredSurface, Overlay, SurfaceLayer},
    material::{AlphaMode, StandardMaterial, TextureData, WaterMaterial},
    mesh::{MeshData, Shape},
    scene::{
        Ambient, Camera, Fog, FogFalloff, PointLight, Scene, ShadowFilter, ShadowMapSizes, Sun,
        SunShadows, Tonemapping,
    },
    wgpu,
    wind::FoliageWind,
    world::{Appearance, Instance, InstanceId, MaterialId, MeshId, ShadowCasting, World},
};

/// An `n` × `n` RGBA8 texture and its mip chain, texel `(x, y)` from `f`.
fn texture(n: u32, srgb: bool, f: impl Fn(u32, u32) -> [u8; 4]) -> TextureData {
    let mut levels = vec![
        (0..n * n)
            .flat_map(|i| f(i % n, i / n))
            .collect::<Vec<u8>>(),
    ];
    let mut size = n;
    while size > 1 {
        let prev = levels.last().unwrap();
        let half = size / 2;
        let mut next = Vec::with_capacity((half * half * 4) as usize);
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: u32, dy: u32| {
                        u32::from(prev[(((2 * y + dy) * size + 2 * x + dx) * 4 + c) as usize])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        size = half;
    }
    TextureData {
        width: n,
        height: n,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Default::default(),
    }
}

fn at(p: Vec3) -> Mat4 {
    Mat4::from_translation(p)
}

fn instance(mesh: MeshId, material: MaterialId, m: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow: ShadowCasting::default(),
        appearance: Appearance::default(),
        previous_world_from_local: None,
    }
}

/// The handles [`edit`] changes.
pub struct Built {
    stones: Vec<InstanceId>,
    faded: InstanceId,
    lamp: (InstanceId, MaterialId),
    glass: MaterialId,
    ground: MeshId,
    foliage: MaterialId,
}

pub fn build(world: &mut World) -> Built {
    let checker = world.add_texture(&texture(16, true, |x, y| {
        if (x / 4 + y / 4) % 2 == 0 {
            [200, 190, 170, 255]
        } else {
            [90, 110, 80, 255]
        }
    }));
    // Ridges along u: the normal tilts in ±x.
    let ridges = world.add_texture(&texture(16, false, |x, _| {
        let tilt = if (x / 2) % 2 == 0 { 160 } else { 96 };
        [tilt, 128, 230, 255]
    }));
    let leaves = world.add_texture(&texture(16, true, |x, y| {
        let inside = (x as i32 - 8).pow(2) + (y as i32 - 8).pow(2) < 40;
        [60, 140, 50, if inside { 255 } else { 0 }]
    }));

    let mut ground = MeshData::shape(Shape::Plane(Vec2::splat(24.0)));
    ground.uvs = ground
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0)
        .collect();
    for uv in &mut ground.uvs {
        *uv += 0.5;
    }
    let ground = world.add_mesh(&ground);
    let mut cube = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    // Each face's UVs from the two axes across it, for the normal map's tangents.
    cube.uvs = cube
        .positions
        .iter()
        .zip(&cube.normals)
        .map(|(p, n)| match n.abs().max_position() {
            0 => Vec2::new(p.z, p.y),
            1 => Vec2::new(p.x, p.z),
            _ => Vec2::new(p.x, p.y),
        } + 0.5)
        .collect();
    cube.generate_tangents().expect("tangents for the cube");
    let cube = world.add_mesh(&cube);
    let small = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let sphere = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 0.8,
        sectors: 24,
        stacks: 12,
    }));
    let card = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::new(1.5, 2.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::new(6.0, 4.0))));

    let ground_material = world.add_material(&StandardMaterial {
        base_color_texture: Some(checker),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    });
    let stone = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.8, 0.8, 0.85, 1.0),
        normal_map_texture: Some(ridges),
        perceptual_roughness: 0.55,
        metallic: 0.1,
        ..StandardMaterial::default()
    });
    let glass = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.3, 0.5, 0.9, 0.5),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.2,
        ..StandardMaterial::default()
    });
    let foliage = world.add_material(&StandardMaterial {
        base_color_texture: Some(leaves),
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: true,
        wind: Some(FoliageWind::grass(2.0)),
        ..StandardMaterial::default()
    });
    let lamp = world.add_material(&StandardMaterial {
        base_color: Vec4::new(1.0, 0.9, 0.6, 1.0),
        emissive: Vec3::new(4000.0, 3000.0, 1500.0),
        ..StandardMaterial::default()
    });
    let water = world.add_water_material(&WaterMaterial::default());
    // A layered patch (#549): two colour layers in a texture array, the second over the first
    // where the second mask stream's red is high.
    let colors = world.add_texture_array(&[
        texture(16, true, |x, y| {
            [120 + (x * 4) as u8, 100, 70 + (y * 4) as u8, 255]
        }),
        texture(16, true, |x, _| [60, 140 + (x * 5) as u8, 60, 255]),
    ]);
    let mut patch = MeshData::shape(Shape::Plane(Vec2::new(4.0, 4.0)));
    patch.surface_mask = vec![[0, 0, 0, 0]; patch.positions.len()];
    patch.surface_mask_1 = patch
        .positions
        .iter()
        .map(|p| [if p.x > 0.0 { 255 } else { 0 }, 0, 0, 0])
        .collect();
    let patch = world.add_mesh(&patch);
    let layered = world.add_material(&StandardMaterial {
        layered: Some(LayeredSurface {
            overlays: [
                Some(Overlay {
                    layer: SurfaceLayer::new(1, 1.0),
                    cover: Cover::mask(LayerChannel::R1),
                }),
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..LayeredSurface::new(
                LayerLibrary {
                    colors,
                    normals: None,
                },
                SurfaceLayer::new(0, 1.5),
            )
        }),
        ..StandardMaterial::default()
    });

    world.add_instance(instance(ground, ground_material, Mat4::IDENTITY));
    let mut stones = Vec::new();
    // A field of tinted stones, one batch.
    for i in 0..3 {
        for j in 0..3 {
            let tint = Vec3::new(1.0, 0.7 + 0.15 * i as f32, 0.6 + 0.2 * j as f32);
            stones.push(world.add_instance(Instance {
                appearance: Appearance { tint, fade: 1.0 },
                ..instance(
                    cube,
                    stone,
                    Mat4::from_rotation_translation(
                        Quat::from_rotation_y(0.3 * (i + 2 * j) as f32),
                        Vec3::new(-4.0 + 2.5 * i as f32, 0.5, -5.0 + 2.5 * j as f32),
                    ),
                )
            }));
        }
    }
    // Half faded in, casting a smaller cube's shadow.
    let faded = world.add_instance(Instance {
        appearance: Appearance {
            tint: Vec3::ONE,
            fade: 0.5,
        },
        shadow: ShadowCasting::proxy(small),
        ..instance(cube, stone, at(Vec3::new(3.5, 0.5, 1.0)))
    });
    world.add_instance(instance(sphere, glass, at(Vec3::new(0.0, 1.2, 2.0))));
    world.add_instance(instance(sphere, glass, at(Vec3::new(-3.0, 1.0, 2.5))));
    world.add_instance(instance(
        card,
        foliage,
        Mat4::from_rotation_translation(
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            Vec3::new(2.0, 1.0, -1.5),
        ),
    ));
    // Mirrored in x (a negative determinant): the winding turns, as on a device.
    world.add_instance(instance(
        cube,
        stone,
        at(Vec3::new(4.5, 0.5, -3.5)) * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.2)),
    ));
    let lamp_instance = world.add_instance(Instance {
        shadow: ShadowCasting::NONE,
        ..instance(small, lamp, at(Vec3::new(-1.5, 2.5, -1.0)))
    });
    world.add_instance(instance(water_plane, water, at(Vec3::new(-4.0, 0.05, 6.0))));
    world.add_instance(instance(patch, layered, at(Vec3::new(5.0, 0.02, 5.0))));
    Built {
        stones,
        faded,
        lamp: (lamp_instance, lamp),
        glass,
        ground,
        foliage,
    }
}

/// A frame's worth of edits on [`build`]'s world: a stone moved into another cell and one
/// removed, the faded stone whole again, the glass made opaque (its spheres leave their batches
/// of one), a larger ground, the foliage on a new texture and the lamp gone.
pub fn edit(world: &mut World, built: &Built) {
    let moved = world.instance(built.stones[0]);
    world.set_instance(
        built.stones[0],
        Instance {
            world_from_local: at(Vec3::new(-70.0, 0.5, -3.0)) * Mat4::from_scale(Vec3::splat(1.5)),
            ..moved
        },
    );
    world.set_instance(
        built.stones[0],
        Instance {
            world_from_local: at(Vec3::new(6.0, 0.75, -3.0)) * Mat4::from_scale(Vec3::splat(1.5)),
            ..world.instance(built.stones[0])
        },
    );
    world.remove_instance(built.stones[4]);
    let faded = world.instance(built.faded);
    world.set_instance(
        built.faded,
        Instance {
            appearance: Appearance::DEFAULT,
            ..faded
        },
    );
    world.set_material(
        built.glass,
        &StandardMaterial {
            base_color: Vec4::new(0.3, 0.5, 0.9, 1.0),
            perceptual_roughness: 0.2,
            ..StandardMaterial::default()
        },
    );
    let mut ground = MeshData::shape(Shape::Plane(Vec2::splat(30.0)));
    ground.uvs = ground
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0 + 0.5)
        .collect();
    world.set_mesh(built.ground, &ground);
    let autumn = world.add_texture(&texture(16, true, |x, y| {
        let inside = (x as i32 - 8).pow(2) + (y as i32 - 8).pow(2) < 50;
        [190, 110, 40, if inside { 255 } else { 0 }]
    }));
    world.set_material(
        built.foliage,
        &StandardMaterial {
            base_color_texture: Some(autumn),
            alpha_mode: AlphaMode::Mask(0.5),
            double_sided: true,
            wind: Some(FoliageWind::grass(2.0)),
            ..StandardMaterial::default()
        },
    );
    world.remove_texture(autumn);
    world.remove_instance(built.lamp.0);
    world.remove_material(built.lamp.1);
}

pub fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(9.0, 7.0, 11.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.4, 0.55, 0.8),
        sun: Some(Sun {
            direction: Vec3::new(-0.4, -1.0, -0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows {
                num_cascades: 2,
                max_distance: 40.0,
                first_cascade_far_bound: 12.0,
                ..SunShadows::default()
            }),
        }),
        point_lights: vec![PointLight {
            position: Vec3::new(-1.5, 3.2, -1.0),
            color: Vec3::new(1.0, 0.8, 0.5),
            intensity: 200_000.0,
            range: 12.0,
            radius: 0.1,
            shadows: None,
        }],
        shadow_maps: ShadowMapSizes {
            directional: 1024,
            point: 256,
        },
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 400.0,
        },
        fog: Some(Fog {
            color: Vec4::new(0.5, 0.6, 0.7, 1.0),
            directional_light_color: Vec4::ZERO,
            directional_light_exponent: 8.0,
            falloff: FogFalloff::Exponential { density: 0.01 },
        }),
        moon: None,
        sky: None,
        spot_lights: Vec::new(),
        environment: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}
