//! Alpha-to-coverage (#276): under the main pass's 4× MSAA a soft-edged cut-out covers its edge
//! pixels partially where `AlphaMode::Mask` covers them all or nothing; the SSAO prepass and the
//! shadows take it through their masked pipelines. Bevy parity is the oracle's
//! `alpha_to_coverage_grass`.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Viewport},
    scene::*,
    world::*,
};

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 6.0, 0.001),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(0.3, -1.0, 0.2).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(20.0)),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 300.0,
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

/// A disc of alpha 1 inside radius 0.3 of the texture, falling to 0 by 0.4.
fn disc() -> TextureData {
    let size = 64u32;
    let mut levels = vec![Vec::new()];
    for y in 0..size {
        for x in 0..size {
            let p = (Vec2::new(x as f32, y as f32) + 0.5) / size as f32 - 0.5;
            let a = ((0.4 - p.length()) / 0.1).clamp(0.0, 1.0);
            levels[0].extend([255, 255, 255, (a * 255.0).round() as u8]);
        }
    }
    let mut s = size as usize;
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
        width: size,
        height: size,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels,
        sampler: Sampler::default(),
    }
}

#[test]
fn coverage_softens_the_cut_out_edge() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut plane = MeshData::shape(Shape::Plane(Vec2::splat(4.0)));
    plane.uvs = plane
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0 + 0.5)
        .collect();
    let quad = world.add_mesh(&plane);
    let texture = world.add_texture(&disc());
    let material = |world: &mut World, alpha_mode| {
        world.add_material(&StandardMaterial {
            base_color: Vec4::ONE,
            base_color_texture: Some(texture),
            alpha_mode,
            unlit: true,
            ..StandardMaterial::default()
        })
    };
    let masked = material(&mut world, AlphaMode::Mask(0.5));
    let covered = material(&mut world, AlphaMode::AlphaToCoverage);
    let mut viewport = Viewport::new(gpu.renderer(), 96, 96);
    let frame = |viewport: &mut Viewport, material| {
        let instance = Instance {
            mesh: quad,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(viewport, &world, &scene(), &[instance])
            .unwrap()
            .rgba
    };
    // Pixels neither background nor the disc's full colour: the edge's partial coverage.
    let partial = |rgba: &[u8]| {
        let full = rgba.chunks(4).map(|p| p[0]).max().unwrap();
        rgba.chunks(4)
            .filter(|p| p[0] > 8 && p[0] + 8 < full)
            .count()
    };
    let (mask, coverage) = (frame(&mut viewport, masked), frame(&mut viewport, covered));
    // MSAA already softens the masked edge's geometry a little; coverage much more.
    assert!(
        partial(&coverage) > 2 * partial(&mask) + 20,
        "coverage {} mask {}",
        partial(&coverage),
        partial(&mask)
    );
    // With SSAO the prepass draws it through the masked prepass pipeline.
    viewport
        .set_ambient_occlusion(gpu.renderer(), Some(AmbientOcclusion::DEFAULT))
        .unwrap();
    let _ = frame(&mut viewport, covered);
}
