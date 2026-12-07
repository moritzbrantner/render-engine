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
