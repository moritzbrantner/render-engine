//! Pipelines compile on first use (#245): `Renderer::new` and `Viewport::new` compile none of
//! the main-pass, water, shadow or tone-mapping variants, a frame compiles only the ones it
//! draws with, and `Renderer::warm_up` compiles the ones a consumer names ahead, without
//! changing the frame.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless,
    material::{StandardMaterial, WaterMaterial},
    mesh::{MeshData, Shape},
    renderer::{LightAssignment, Viewport, Warmup},
    scene::*,
    world::{Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (160, 90);

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(3.0, 2.5, 5.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::new(0.2, 0.3, 0.5),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 2_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

#[test]
fn pipelines_compile_on_first_use_and_warm_up_ahead() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    assert_eq!(
        renderer.compiled_pipelines(),
        0,
        "Renderer::new and Viewport::new compile no variant"
    );

    let mut world = World::new(renderer);
    let material = world.add_material(&StandardMaterial::default());
    let instance = |mesh, at| Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
    };
    let instances = vec![
        instance(
            world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE))),
            Vec3::new(0.0, 0.5, 0.0),
        ),
        instance(
            world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0)))),
            Vec3::ZERO,
        ),
    ];
    let scene = scene();
    let lazy = gpu
        .render(&mut viewport, &world, &scene, &instances)
        .expect("frame");
    // Rigid, single-sided and opaque: one lit, one sun shadow and one tone-mapping variant.
    assert_eq!(renderer.compiled_pipelines(), 3);

    // Every variant this viewport can draw with, then none again.
    let compiled = renderer.warm_up(&viewport, &Warmup::ALL);
    assert!(compiled > 30, "warm-up compiled {compiled}");
    assert_eq!(renderer.warm_up(&viewport, &Warmup::ALL), 0);
    let warmed = gpu
        .render(&mut viewport, &world, &scene, &instances)
        .expect("frame");
    assert_eq!(
        lazy.rgba, warmed.rgba,
        "the frame is the same after a warm-up"
    );

    // `Warmup::of` reads the world: a water material adds the water variants.
    assert_eq!(
        Warmup::of(&world),
        Warmup::default(),
        "an opaque, rigid world needs only the base variants"
    );
    world.add_water_material(&WaterMaterial::default());
    assert!(Warmup::of(&world).water);

    // The other light assignment has variants of its own.
    let before = renderer.compiled_pipelines();
    viewport
        .set_light_assignment(renderer, LightAssignment::PerFragment)
        .expect("per-fragment is always available");
    assert_eq!(renderer.compiled_pipelines(), before);
    assert!(renderer.warm_up(&viewport, &Warmup::default()) > 0);
}

/// #322: a game declares the materials it will add later (`Warmup::materials`), with surface
/// features that are branches of the lit shader (detail normals, moss, wetness) and alpha and
/// face variants that are pipelines of their own; after the warm-up the frame that first draws
/// them compiles nothing, and the frame is the one a lazy renderer draws.
#[test]
fn declared_materials_compile_before_their_first_draw() {
    use render_engine::material::{AlphaMode, DetailNormal, Moss, TextureData, Wetness};
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let declared = |world: &mut World| {
        let bumps = world.add_texture(&TextureData {
            width: 1,
            height: 1,
            format: render_engine::wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![vec![128, 140, 255, 255]],
            sampler: Default::default(),
        });
        [
            StandardMaterial {
                detail_normal: Some(DetailNormal::new(bumps, 4.0)),
                moss: Some(Moss::FOREST),
                wetness: Some(Wetness::SOAKED),
                ..StandardMaterial::default()
            },
            StandardMaterial {
                alpha_mode: AlphaMode::Mask(0.5),
                double_sided: true,
                moss: Some(Moss::FOREST),
                ..StandardMaterial::default()
            },
            StandardMaterial {
                base_color: glam::Vec4::new(0.5, 0.6, 0.7, 0.5),
                alpha_mode: AlphaMode::Blend,
                ..StandardMaterial::default()
            },
        ]
    };
    assert_eq!(
        Warmup::default().materials(&declared(&mut World::new(gpu.renderer()))),
        Warmup {
            masked: true,
            double_sided: true,
            blended: true,
            ..Warmup::default()
        },
        "surface features add no variant; alpha modes and faces do"
    );
    let frame = |warm: bool| {
        let gpu = Headless::new().expect("a wgpu adapter");
        let renderer = gpu.renderer();
        let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
        let mut world = World::new(renderer);
        let materials = declared(&mut world);
        if warm {
            renderer.warm_up(&viewport, &Warmup::default().materials(&materials));
        }
        let before = renderer.compiled_pipelines();
        let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let instances: Vec<Instance> = materials
            .iter()
            .enumerate()
            .map(|(i, m)| Instance {
                mesh: cube,
                material: world.add_material(m),
                world_from_local: Mat4::from_translation(Vec3::new(i as f32 * 1.5 - 1.5, 0.5, 0.0)),
                skin: None,
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
            })
            .collect();
        let rgba = gpu
            .render(&mut viewport, &world, &scene(), &instances)
            .expect("frame")
            .rgba;
        // Natively the background compiles of #322 change nothing.
        renderer.set_async_pipelines(true);
        assert_eq!(renderer.pipelines_compiling(), 0);
        (rgba, renderer.compiled_pipelines() - before)
    };
    let (lazy, compiled_lazily) = frame(false);
    let (warmed, compiled_on_the_frame) = frame(true);
    assert!(compiled_lazily > 3, "the frame compiled {compiled_lazily}");
    assert_eq!(compiled_on_the_frame, 0, "the warm-up covered the frame");
    assert_eq!(lazy, warmed, "the frame is the same after the warm-up");
}
