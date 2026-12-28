//! Anisotropic filtering of material textures (#262): a checkered ground seen at eye level, at
//! the default (1, the frames as before), at the world's level and with a texture's own clamp.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

/// A 64 × 64 checker of 8-texel squares with its box-filtered mip chain.
fn checker(sampler: Sampler) -> TextureData {
    let size = 64u32;
    let mut levels = vec![
        (0..size * size)
            .flat_map(|i| {
                let (x, y) = (i % size, i / size);
                let v = if (x / 8 + y / 8) % 2 == 0 { 230 } else { 25 };
                [v, v, v, 255]
            })
            .collect::<Vec<u8>>(),
    ];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = Vec::with_capacity((half * half * 4) as usize);
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: u32, dy: u32| {
                        u32::from(prev[(((2 * y + dy) * s + 2 * x + dx) * 4 + c) as usize])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: size,
        height: size,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels,
        sampler,
    }
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.7, 0.0),
            target: Vec3::new(0.0, 0.9, -12.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.2, 0.3, 0.5),
        sun: Some(Sun {
            direction: Vec3::new(0.3, -1.0, -0.2).normalize(),
            color: Vec3::ONE,
            illuminance: 10_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 500.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

#[test]
fn anisotropy_follows_the_world_unless_a_texture_sets_its_own() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // 200 m of ground, the checker repeating every metre.
    let mut ground = MeshData::shape(Shape::Plane(Vec2::splat(200.0)));
    ground.uvs = ground
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z))
        .collect();
    let ground = world.add_mesh(&ground);
    let follows = world.add_texture(&checker(Sampler::default()));
    let own = |world: &mut World, level| {
        let texture = world.add_texture(&checker(Sampler {
            anisotropy_clamp: Some(level),
            ..Sampler::default()
        }));
        world.add_material(&StandardMaterial {
            base_color_texture: Some(texture),
            perceptual_roughness: 1.0,
            ..StandardMaterial::default()
        })
    };
    let material = world.add_material(&StandardMaterial {
        base_color_texture: Some(follows),
        perceptual_roughness: 1.0,
        ..StandardMaterial::default()
    });
    let (own_1, own_16) = (own(&mut world, 1), own(&mut world, 16));
    let s = scene();
    let mut viewport = Viewport::new(gpu.renderer(), 160, 96);
    let mut frame = |world: &World, material| {
        let instance = Instance {
            mesh: ground,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(&mut viewport, world, &s, &[instance])
            .unwrap()
            .rgba
    };

    assert_eq!(world.texture_anisotropy(), 1);
    let trilinear = frame(&world, material);
    assert_eq!(
        frame(&world, own_1),
        trilinear,
        "a clamp of 1 is the default"
    );
    let sixteen = frame(&world, own_16);
    assert_ne!(sixteen, trilinear, "16× is sharper towards the horizon");

    let before = world.work();
    world.set_texture_anisotropy(16);
    let work = world.work() - before;
    // The following texture's sampler is created again and its material bound again; nothing
    // is uploaded.
    assert_eq!((work.texture_uploads, work.material_builds), (0, 1));
    assert_eq!(work.upload_bytes, 0);
    assert_eq!(frame(&world, material), sixteen, "the world's level");
    assert_eq!(frame(&world, own_1), trilinear, "a texture keeps its own");
    // A texture added now takes the world's level at once.
    let later = world.add_texture(&checker(Sampler::default()));
    let later = world.add_material(&StandardMaterial {
        base_color_texture: Some(later),
        perceptual_roughness: 1.0,
        ..StandardMaterial::default()
    });
    assert_eq!(frame(&world, later), sixteen);

    world.set_texture_anisotropy(1);
    assert_eq!(frame(&world, material), trilinear, "back to the default");
    // Out-of-range levels are clamped, and nearest filtering never samples anisotropically.
    world.set_texture_anisotropy(64);
    assert_eq!(world.texture_anisotropy(), 16);
    let nearest = Sampler {
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        anisotropy_clamp: Some(16),
        ..Sampler::default()
    };
    assert_eq!(nearest.anisotropy(16), 1);
    assert_eq!(Sampler::default().anisotropy(0), 1);
}
