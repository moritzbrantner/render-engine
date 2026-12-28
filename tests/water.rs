//! The water material (#200) on whatever adapter is available: its Beer–Lambert transmission and
//! Fresnel against the analytical values, its part of the main pass, no shadows, and ripples that
//! move with the scene's time, under both light assignments.

use glam::{Mat4, Vec2, Vec3, Vec4};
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
            up: Vec3::Y,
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
        appearance: Default::default(),
        previous_world_from_local: None,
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

// ---------------------------------------------------------------- Water v2 (#229)

/// A plane whose every vertex has this colour: the water's per-vertex inputs.
fn coloured_plane(size: f32, colour: Vec4) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(size)));
    mesh.colors = vec![colour; mesh.positions.len()];
    mesh
}

fn changed_pixels(a: &Frame, b: &Frame) -> usize {
    a.rgba
        .chunks(4)
        .zip(b.rgba.chunks(4))
        .filter(|(a, b)| a != b)
        .count()
}

fn largest_difference(a: &Frame, b: &Frame) -> u8 {
    a.rgba
        .iter()
        .zip(&b.rgba)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// Every v2 parameter set, on a stream-like material.
fn water_v2() -> WaterMaterial {
    WaterMaterial {
        flow: Vec2::new(0.4, 0.0),
        ripple_scale: 0.8,
        ripple_strength: 0.1,
        waves: 0.04,
        wave_length: 0.3,
        foam: 0.8,
        foam_depth: 0.05,
        foam_width: 0.4,
        caustics: 0.4,
        caustic_scale: 0.4,
        vertex_inputs: true,
        ..WaterMaterial::default()
    }
}

/// Without the v2 effects, a v2 material is the water as before them (the low tier's cheap
/// fallback): with them switched off per viewport it renders exactly as the same material with
/// their parameters at zero, which renders the same with them switched on.
#[test]
fn switching_the_v2_effects_off_is_the_water_without_them() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&coloured_plane(30.0, Vec4::new(0.3, 1.0, 1.0, 1.0)));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let gravel = world.add_material(&StandardMaterial::color(Vec3::new(0.35, 0.3, 0.25)));
    let v2 = world.add_water_material(&water_v2());
    let v1 = world.add_water_material(&WaterMaterial {
        waves: 0.0,
        foam: 0.0,
        caustics: 0.0,
        vertex_inputs: false,
        ..water_v2()
    });
    let mut lit = scene(Vec3::new(0.0, 3.0, 6.0), true);
    lit.time = 2.3;
    let frame = |water, effects| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_effects(effects);
        let instances = [
            at(plane, gravel, Vec3::new(0.0, -0.3, 0.0)),
            at(cube, gravel, Vec3::new(1.5, 0.0, 0.0)),
            at(plane, water, Vec3::ZERO),
        ];
        gpu.render(&mut viewport, &world, &lit, &instances).unwrap()
    };
    let off = frame(v2, WaterEffects::NONE);
    assert_eq!(off.rgba, frame(v1, WaterEffects::NONE).rgba);
    assert_eq!(off.rgba, frame(v1, WaterEffects::ALL).rgba);
    // And with them on, the v2 material differs (the cube's shore foams, the bed has caustics).
    assert!(changed_pixels(&off, &frame(v2, WaterEffects::ALL)) > (WIDTH * HEIGHT / 10) as usize);
}

/// Foam forms only where the water is shallow: over a flat bed deeper than `foam_depth` it adds
/// nothing; over a bed a centimetre down (within `foam_width` of it) it whitens the lit surface.
#[test]
fn foam_follows_the_water_depth() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    let bed = world.add_material(&StandardMaterial::color(Vec3::new(0.2, 0.18, 0.15)));
    let foam = |foam| WaterMaterial {
        foam,
        foam_depth: 0.05,
        foam_width: 4.0,
        ..clear_water(Vec3::new(0.5, 0.2, 0.18))
    };
    let foaming = world.add_water_material(&foam(1.0));
    let plain = world.add_water_material(&foam(0.0));
    let lit = scene(Vec3::new(0.0, 3.0, 3.0), true);
    let render = |water, depth: f32| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        let instances = [
            at(plane, bed, Vec3::new(0.0, -depth, 0.0)),
            at(plane, water, Vec3::ZERO),
        ];
        gpu.render(&mut viewport, &world, &lit, &instances).unwrap()
    };
    assert_eq!(render(foaming, 0.5).rgba, render(plain, 0.5).rgba);
    let mean = |f: &Frame| f.rgba.iter().map(|&c| f64::from(c)).sum::<f64>() / f.rgba.len() as f64;
    let (white, clear) = (render(foaming, 0.01), render(plain, 0.01));
    assert!(
        mean(&white) > mean(&clear) + 10.0,
        "foam {} over clear {}",
        mean(&white),
        mean(&clear)
    );
}

/// Caustics move the sun's light around on the bed without adding any: over a sunlit shallow
/// bed the frame's mean stays within a few percent while its spread grows; without a sun they
/// change nothing.
#[test]
fn caustics_redistribute_the_sun_on_the_bed() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(60.0))));
    let bed = world.add_material(&StandardMaterial::color(Vec3::new(0.3, 0.28, 0.24)));
    let caustic = |caustics| WaterMaterial {
        caustics,
        caustic_scale: 0.8,
        ..clear_water(Vec3::new(0.3, 0.12, 0.1))
    };
    // Restrained contrast and a darker exposure keep the frame off the display transform's
    // shoulder, where the mean of the displayed values would drop with their spread.
    let with = world.add_water_material(&caustic(0.15));
    let without = world.add_water_material(&caustic(0.0));
    let (w, h) = (256, 192);
    let render = |water, sun| {
        let mut viewport = Viewport::new(gpu.renderer(), w, h);
        let mut s = scene(Vec3::new(0.0, 5.0, 0.5), sun);
        s.camera.ev100 = 14.0;
        s.sun = s.sun.map(|sun| Sun {
            shadows: None,
            ..sun
        });
        let instances = [
            at(plane, bed, Vec3::new(0.0, -0.4, 0.0)),
            at(plane, water, Vec3::ZERO),
        ];
        gpu.render(&mut viewport, &world, &s, &instances).unwrap()
    };
    assert_eq!(render(with, false).rgba, render(without, false).rgba);
    let stats = |f: &Frame| {
        let luma: Vec<f64> = f
            .rgba
            .chunks(4)
            .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
            .collect();
        let mean = luma.iter().sum::<f64>() / luma.len() as f64;
        let var = luma.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / luma.len() as f64;
        (mean, var.sqrt())
    };
    let (caustic_mean, caustic_spread) = stats(&render(with, true));
    let (plain_mean, plain_spread) = stats(&render(without, true));
    assert!(
        (caustic_mean / plain_mean - 1.0).abs() < 0.04,
        "mean {caustic_mean} against {plain_mean}"
    );
    assert!(
        caustic_spread > plain_spread + 5.0,
        "spread {caustic_spread} against {plain_spread}"
    );
}

/// Local currents (#229): where the vertex colour's current is zero the ripples stand still
/// (the flow map's phases coincide), at the full current they move, and with local currents
/// switched off the material's current moves them whatever the vertex colour says.
#[test]
fn local_currents_follow_the_vertex_colour() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let slack = world.add_mesh(&coloured_plane(30.0, Vec4::new(0.0, 1.0, 1.0, 1.0)));
    let running = world.add_mesh(&coloured_plane(30.0, Vec4::ONE));
    let floor = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    let gravel = world.add_material(&StandardMaterial::color(Vec3::new(0.35, 0.3, 0.25)));
    let water = world.add_water_material(&WaterMaterial {
        flow: Vec2::new(0.5, 0.0),
        ripple_scale: 0.8,
        ripple_strength: 0.12,
        ripple_drift: 0.0,
        vertex_inputs: true,
        ..WaterMaterial::default()
    });
    let moved = |surface, effects| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_effects(effects);
        let instances = [
            at(floor, gravel, Vec3::new(0.0, -0.4, 0.0)),
            at(surface, water, Vec3::ZERO),
        ];
        let mut lit = scene(Vec3::new(0.0, 3.0, 6.0), true);
        lit.time = 0.4;
        let early = gpu.render(&mut viewport, &world, &lit, &instances).unwrap();
        lit.time = 3.1;
        let later = gpu.render(&mut viewport, &world, &lit, &instances).unwrap();
        (
            largest_difference(&early, &later),
            changed_pixels(&early, &later),
        )
    };
    let (still, _) = moved(slack, WaterEffects::ALL);
    assert!(still <= 1, "slack water changed by {still}");
    let (_, flowing) = moved(running, WaterEffects::ALL);
    assert!(
        flowing > (WIDTH * HEIGHT / 10) as usize,
        "{flowing} pixels moved"
    );
    let (_, uniform) = moved(slack, WaterEffects::NONE);
    assert!(
        uniform > (WIDTH * HEIGHT / 10) as usize,
        "{uniform} pixels moved"
    );
}

/// Small waves (#229) change the surface and move with time; their effect bit switches them off.
#[test]
fn waves_move_and_switch_off() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    let gravel = world.add_material(&StandardMaterial::color(Vec3::new(0.35, 0.3, 0.25)));
    let waves = |waves| WaterMaterial {
        waves,
        // Long enough to stay sharp at this resolution.
        wave_length: 1.5,
        ripple_strength: 0.0,
        ..WaterMaterial::default()
    };
    let wavy = world.add_water_material(&waves(0.15));
    let flat = world.add_water_material(&waves(0.0));
    let render = |water, effects, time| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_effects(effects);
        let mut lit = scene(Vec3::new(0.0, 3.0, 6.0), true);
        lit.time = time;
        let instances = [
            at(plane, gravel, Vec3::new(0.0, -0.4, 0.0)),
            at(plane, water, Vec3::ZERO),
        ];
        gpu.render(&mut viewport, &world, &lit, &instances).unwrap()
    };
    let still = render(flat, WaterEffects::ALL, 0.0);
    let early = render(wavy, WaterEffects::ALL, 0.0);
    assert!(changed_pixels(&still, &early) > (WIDTH * HEIGHT / 10) as usize);
    let later = render(wavy, WaterEffects::ALL, 0.7);
    assert!(
        changed_pixels(&early, &later) > (WIDTH * HEIGHT / 10) as usize,
        "{} pixels moved",
        changed_pixels(&early, &later)
    );
    let off = WaterEffects {
        waves: false,
        ..WaterEffects::ALL
    };
    assert_eq!(render(wavy, off, 0.0).rgba, still.rgba);
}
