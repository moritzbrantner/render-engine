//! The water material (#200) on whatever adapter is available: its Beer–Lambert transmission and
//! Fresnel against the analytical values, its part of the main pass, no shadows, and ripples that
//! move with the scene's time, under both light assignments.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::{Frame, Headless},
    material::*,
    mesh::*,
    renderer::{LightAssignment, Viewport},
    scene::*,
    world::*,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn scene(eye: Vec3, sun: bool) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target: Vec3::ZERO,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: sun.then(|| Sun {
            direction: Vec3::new(0.3, -1.0, 0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: if sun { 2000.0 } else { 0.0 },
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn at(mesh: MeshId, material: MaterialId, translation: Vec3) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(translation),
        skin: None,
        shadow: Default::default(),
    }
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 4].try_into().unwrap()
}

/// A still, mirror-flat, non-scattering water material with these absorption coefficients.
fn clear_water(absorption: Vec3) -> WaterMaterial {
    WaterMaterial {
        absorption,
        scattering: Vec3::ZERO,
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        refraction: 0.0,
        ..WaterMaterial::default()
    }
}

#[test]
fn shallow_water_transmits_the_bed_by_beer_lambert_and_fresnel() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let bed_color = Vec3::new(0.6, 0.5, 0.4);
    let unlit = |color: Vec3| StandardMaterial {
        unlit: true,
        ..StandardMaterial::color(color)
    };
    let bed = world.add_material(&unlit(bed_color));
    let absorption = Vec3::new(0.8, 0.3, 0.1);
    let water = world.add_water_material(&clear_water(absorption));
    // No light at all: the surface reflects nothing, so the frame is the bed seen through it.
    let eye = Vec3::new(0.0, 4.0, 3.0);
    let scene = scene(eye, false);
    let depth = 0.5;
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let through = gpu
        .render(
            &mut viewport,
            &world,
            &scene,
            &[
                at(plane, bed, Vec3::new(0.0, -depth, 0.0)),
                at(plane, water, Vec3::ZERO),
            ],
        )
        .unwrap();
    assert!(viewport.pass_labels().contains(&"water"));
    assert_eq!(
        viewport.memory().water_texture_bytes,
        u64::from(WIDTH * HEIGHT) * 8
    );

    // The centre pixel's ray: cos θ = 0.8 to the surface normal, so it crosses depth / 0.8 of
    // water, and the light reaching the bed crosses the depth again.
    let n_dot_v = eye.y / eye.length();
    let thickness = depth / n_dot_v;
    let path = thickness * (1.0 + n_dot_v);
    let fresnel = 0.02 + 0.98 * (1.0 - n_dot_v).powi(5);
    let expected = bed_color * (1.0 - fresnel) * (-absorption * path).exp();
    let reference = world.add_material(&unlit(expected));
    let mut plain = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let analytic = gpu
        .render(
            &mut plain,
            &world,
            &scene,
            &[at(plane, reference, Vec3::new(0.0, -depth, 0.0))],
        )
        .unwrap();
    assert!(!plain.pass_labels().contains(&"water"));
    assert_eq!(plain.memory().water_texture_bytes, 0);
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    let got = pixel(&through, cx, cy);
    let want = pixel(&analytic, cx, cy);
    for k in 0..3 {
        assert!(
            got[k].abs_diff(want[k]) <= 2,
            "channel {k}: through water {got:?}, analytical {want:?}"
        );
    }
    // And red, absorbed most, is darker relative to the bed than blue.
    let bed_only = gpu
        .render(
            &mut plain,
            &world,
            &scene,
            &[at(plane, bed, Vec3::new(0.0, -depth, 0.0))],
        )
        .unwrap();
    let bare = pixel(&bed_only, cx, cy);
    assert!(f32::from(got[0]) / f32::from(bare[0]) < f32::from(got[2]) / f32::from(bare[2]));
}

#[test]
fn water_casts_no_shadow_and_its_ripples_move_with_time() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let gravel = world.add_material(&StandardMaterial::color(Vec3::new(0.35, 0.3, 0.25)));
    let water = world.add_water_material(&WaterMaterial {
        flow: Vec2::new(0.4, 0.0),
        ripple_scale: 0.8,
        ripple_strength: 0.12,
        ..WaterMaterial::default()
    });
    let eye = Vec3::new(0.0, 3.0, 6.0);
    let instances = [
        at(plane, gravel, Vec3::new(0.0, -0.4, 0.0)),
        at(cube, gravel, Vec3::new(1.5, 0.0, 0.0)),
        at(plane, water, Vec3::ZERO),
    ];
    for assignment in [
        LightAssignment::PerFragment,
        LightAssignment::Clustered(Default::default()),
    ] {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        if viewport
            .set_light_assignment(gpu.renderer(), assignment)
            .is_err()
        {
            continue;
        }
        let mut lit = scene(eye, true);
        let early = gpu.render(&mut viewport, &world, &lit, &instances).unwrap();
        let with_water = viewport.work();
        lit.time = 1.5;
        let later = gpu.render(&mut viewport, &world, &lit, &instances).unwrap();
        // The current moves the ripples: the water changes, the frame keeps its size.
        let changed = early
            .rgba
            .chunks(4)
            .zip(later.rgba.chunks(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            changed > (WIDTH * HEIGHT / 10) as usize,
            "{changed} pixels moved"
        );
        // The water adds no shadow draw: the same as without it.
        let mut dry = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        dry.set_light_assignment(gpu.renderer(), assignment)
            .unwrap();
        gpu.render(&mut dry, &world, &lit, &instances[..2]).unwrap();
        assert_eq!(with_water.shadow_draws, dry.work().shadow_draws);
        assert_eq!(with_water.draws, dry.work().draws + 1);
    }
}
