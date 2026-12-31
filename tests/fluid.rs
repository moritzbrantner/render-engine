//! Moving liquid and steam (`render_engine::fluid`): what a surface costs when little moves, and
//! what its material makes of a body in the air, a film past an edge and a glow.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    fluid::{Blob, LiquidSurface, LiquidSurfaceConfig, Lying, Puff, Steam},
    headless::{Frame, Headless},
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

/// Straight along −z from `z` metres, unlit.
fn scene(z: f32, clear_color: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, z),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color,
        sun: None,
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn instance(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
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

/// A plane of `size` facing +z, its vertex colour `color`.
fn pane(size: f32, color: Vec4) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(size)));
    let turn = Mat4::from_rotation_x(90f32.to_radians());
    for p in &mut mesh.positions {
        *p = turn.transform_point3(*p);
    }
    for n in &mut mesh.normals {
        *n = turn.transform_vector3(*n);
    }
    mesh.colors = vec![color; mesh.positions.len()];
    mesh
}

fn unlit(color: Vec3) -> StandardMaterial {
    StandardMaterial {
        unlit: true,
        ..StandardMaterial::color(color)
    }
}

/// Flat, scattering nothing: what comes through it is known in closed form.
fn still(absorption: Vec3, glow: Vec3) -> WaterMaterial {
    WaterMaterial {
        absorption,
        scattering: Vec3::ZERO,
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        refraction: 0.0,
        foam: 0.0,
        glow,
        ..WaterMaterial::liquid()
    }
}

fn centre(frame: &Frame) -> [u8; 3] {
    let i = ((HEIGHT / 2 * WIDTH + WIDTH / 2) * 4) as usize;
    frame.rgba[i..i + 3].try_into().unwrap()
}

fn near(got: [u8; 3], want: [u8; 3]) {
    for k in 0..3 {
        assert!(got[k].abs_diff(want[k]) <= 2, "{got:?}, not {want:?}");
    }
}

fn droplet(position: Vec3, lying: Option<Lying>) -> Blob {
    Blob {
        position,
        radius: 0.031,
        velocity: Vec3::ZERO,
        lying,
        foam: 0.0,
    }
}

/// A square puddle of `n` × `n` droplets on y = 0.
fn puddle(n: i32) -> Vec<Blob> {
    (0..n * n)
        .map(|i| {
            let at = Vec3::new((i % n) as f32, 0.0, (i / n) as f32) * 0.12;
            let lying = Lying {
                point: at,
                normal: Vec3::Y,
                depth: 0.008,
            };
            droplet(at + 0.031 * Vec3::Y, Some(lying))
        })
        .collect()
}

#[test]
fn liquid_at_rest_keeps_its_meshes_and_a_moving_drop_costs_its_own_chunk() {
    let mut world = World::mirrored();
    let material = world.add_water_material(&WaterMaterial::liquid());
    let mut surface = LiquidSurface::new(material, LiquidSurfaceConfig::default());
    let mut blobs = puddle(30);
    surface.update(&mut world, &blobs);
    let first = surface.work();
    assert_eq!(first.rebuilt, first.chunks);
    assert!(first.triangles > 1000);

    let before = world.work();
    surface.update(&mut world, &blobs);
    assert_eq!(surface.work().rebuilt, 0);
    assert_eq!(surface.work().triangles, first.triangles);
    let after = world.work();
    assert_eq!(after.mesh_builds, before.mesh_builds);
    assert_eq!(after.mesh_rewrites, before.mesh_rewrites);

    // A drop above it, moving: the puddle's chunks stay.
    blobs.push(droplet(Vec3::new(1.0, 1.0, 1.0), None));
    surface.update(&mut world, &blobs);
    assert_eq!(surface.work().rebuilt, 1);
    blobs.last_mut().unwrap().position.y = 0.9;
    surface.update(&mut world, &blobs);
    assert_eq!(surface.work().rebuilt, 1);
    // One droplet of the puddle moves: what is near it is meshed again.
    blobs[0].lying.as_mut().unwrap().depth = 0.012;
    surface.update(&mut world, &blobs);
    assert!((1..=8).contains(&surface.work().rebuilt));

    // What cannot be drawn is left out, and an empty liquid leaves nothing behind.
    surface.update(&mut world, &[droplet(Vec3::NAN, None)]);
    assert_eq!(surface.work(), Default::default());
}

#[test]
fn a_puddle_creeping_everywhere_is_meshed_a_few_chunks_at_a_time_and_all_in_turn() {
    let mut world = World::mirrored();
    let material = world.add_water_material(&WaterMaterial::liquid());
    let config = LiquidSurfaceConfig {
        films: 4,
        ..Default::default()
    };
    let mut surface = LiquidSurface::new(material, config);
    let mut blobs = puddle(30);
    surface.update(&mut world, &blobs);
    let chunks = surface.work().chunks;
    assert_eq!(surface.work().rebuilt, chunks);
    for b in &mut blobs {
        b.lying.as_mut().unwrap().depth = 0.012;
    }
    // Then it rests: every chunk gets its turn, once.
    let (mut updates, mut rebuilt) = (0, 0);
    loop {
        surface.update(&mut world, &blobs);
        let work = surface.work();
        assert!(work.rebuilt <= 4);
        assert_eq!(work.chunks, chunks);
        rebuilt += work.rebuilt;
        updates += 1;
        if work.waiting == 0 {
            break;
        }
    }
    assert!(updates > 4);
    assert_eq!(rebuilt, chunks);
    surface.update(&mut world, &blobs);
    assert_eq!(surface.work().rebuilt, 0);
}

#[test]
fn a_body_in_the_air_is_as_thick_as_it_is_not_as_far_as_what_is_behind_it() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let thickness = 0.05;
    let wall = world.add_mesh(&pane(40.0, Vec4::ONE));
    let body = world.add_mesh(&pane(40.0, Vec4::new(1.0, 0.0, thickness, 1.0)));
    let absorption = Vec3::new(4.0, 12.0, 1.0);
    let color = Vec3::new(0.6, 0.5, 0.4);
    let clear = world.add_material(&unlit(color));
    let water = world.add_water_material(&still(absorption, Vec3::ZERO));
    // The wall stands 5 m behind; the view is square on, so light crosses the body twice.
    let expected = color * 0.98 * (-absorption * 2.0 * thickness).exp();
    let reference = world.add_material(&unlit(expected));
    let back = Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0));
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let mut draw = |scene: &Scene, instances: &[Instance]| {
        centre(&gpu.render(&mut viewport, &world, scene, instances).unwrap())
    };
    let night = scene(3.0, Vec3::ZERO);
    let through = draw(
        &night,
        &[
            instance(wall, clear, back),
            instance(body, water, Mat4::IDENTITY),
        ],
    );
    near(through, draw(&night, &[instance(wall, reference, back)]));

    // Nothing behind it: the sky (here the clear colour) is seen through it the same way.
    let dusk = |color: Vec3| scene(3.0, color);
    let through = draw(&dusk(color), &[instance(body, water, Mat4::IDENTITY)]);
    near(through, draw(&dusk(expected), &[]));
}

#[test]
fn a_film_past_an_edge_is_not_drawn_and_a_glow_follows_the_thickness() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let film = world.add_mesh(&pane(40.0, Vec4::new(1.0, 0.0, 0.01, 0.0)));
    let body = world.add_mesh(&pane(40.0, Vec4::new(1.0, 0.0, 0.01, 1.0)));
    let wall = world.add_mesh(&pane(40.0, Vec4::ONE));
    let grey = world.add_material(&unlit(Vec3::splat(0.3)));
    let glow = Vec3::new(2000.0, 8000.0, 500.0);
    let absorption = Vec3::splat(60.0);
    let acid = world.add_water_material(&still(absorption, glow));
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let view = scene(3.0, Vec3::ZERO);
    let behind = |z: f32| Mat4::from_translation(Vec3::new(0.0, 0.0, -z));
    let mut draw = |instances: &[Instance]| {
        centre(&gpu.render(&mut viewport, &world, &view, instances).unwrap())
    };
    let bare = draw(&[instance(wall, grey, behind(0.5))]);
    let on = draw(&[
        instance(wall, grey, behind(0.01)),
        instance(film, acid, Mat4::IDENTITY),
    ]);
    assert!(on[1] > bare[1] + 20, "the film glows on its wall: {on:?}");
    let past = draw(&[
        instance(wall, grey, behind(0.5)),
        instance(film, acid, Mat4::IDENTITY),
    ]);
    near(past, bare);
    let flying = draw(&[
        instance(wall, grey, behind(0.5)),
        instance(body, acid, Mat4::IDENTITY),
    ]);
    near(flying, on);
}

#[test]
fn moving_liquid_asks_for_no_mirror_plane() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let level = world.add_water_material(&WaterMaterial::default());
    let liquid = world.add_water_material(&WaterMaterial::liquid());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let mut view = scene(3.0, Vec3::ZERO);
    view.camera.eye.y = 1.0;
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let mut passes = |world: &World, listed: &[Instance]| {
        gpu.render(&mut viewport, world, &view, listed).unwrap();
        (viewport.pass_labels().iter())
            .filter(|l| l.contains("water reflection"))
            .count()
    };
    let at = |material| instance(plane, material, Mat4::IDENTITY);
    assert!(passes(&world, &[at(level)]) > 0);
    assert_eq!(passes(&world, &[at(liquid)]), 0);
    let kept = world.add_instance(at(liquid));
    assert_eq!(passes(&world, &[]), 0);
    // In place, either way.
    world.set_water_material(liquid, &WaterMaterial::default());
    assert!(passes(&world, &[]) > 0);
    world.remove_instance(kept);
}

#[test]
fn steam_hides_what_is_behind_it() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let wall = world.add_mesh(&pane(40.0, Vec4::ONE));
    let white = world.add_material(&unlit(Vec3::splat(0.8)));
    let back = [instance(
        wall,
        white,
        Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
    )];
    // Soot in the dark: it only takes light away.
    let mut soot = Steam::new(&mut world, 64, Vec3::splat(0.02));
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let view = scene(3.0, Vec3::ZERO);
    let mut draw = |world: &mut World, soot: &mut Steam, puffs: &[Puff]| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, 1.0 / 60.0, None);
        soot.update(world, &mut encoder, puffs);
        gpu.queue.submit([encoder.finish()]);
        centre(&gpu.render(&mut viewport, world, &view, &back).unwrap())[0]
    };
    let puff = |extinction| Puff {
        id: 3,
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        radius: 0.6,
        extinction,
        age: 1.0,
    };
    let bare = draw(&mut world, &mut soot, &[]);
    let thin = draw(&mut world, &mut soot, &[puff(0.8)]);
    let thick = draw(&mut world, &mut soot, &[puff(6.0)]);
    assert!(bare > thin && thin > thick, "{bare} {thin} {thick}");
    assert!(thick < bare / 2);
    assert_eq!(draw(&mut world, &mut soot, &[]), bare);
    soot.remove(&mut world);
}

#[test]
fn a_film_seethes_and_shimmers_by_itself_and_liquid_in_the_air_does_not() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let film = world.add_mesh(&pane(40.0, Vec4::new(1.0, 0.0, 0.02, 0.0)));
    let body = world.add_mesh(&pane(40.0, Vec4::new(1.0, 0.0, 0.02, 1.0)));
    let wall = world.add_mesh(&pane(40.0, Vec4::ONE));
    let grey = world.add_material(&unlit(Vec3::splat(0.3)));
    let plain = still(Vec3::splat(60.0), Vec3::new(2000.0, 8000.0, 500.0));
    let looks = [
        WaterMaterial {
            bubbles: 0.8,
            bubble_size: 0.4,
            ..plain
        },
        WaterMaterial {
            marbling: 1.0,
            ripple_scale: 0.5,
            ..plain
        },
        WaterMaterial {
            sheen: 1.0,
            ripple_scale: 0.5,
            ..plain
        },
    ];
    let plain = world.add_water_material(&plain);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let mut lit = scene(3.0, Vec3::ZERO);
    lit.ambient.brightness = 5000.0;
    let mut draw = |world: &World, mesh, material, time, effects| {
        viewport.set_water_effects(effects);
        let behind = Mat4::from_translation(Vec3::new(0.0, 0.0, -0.02));
        let drawn = [
            instance(wall, grey, behind),
            instance(mesh, material, Mat4::IDENTITY),
        ];
        let view = Scene {
            time,
            ..lit.clone()
        };
        gpu.render(&mut viewport, world, &view, &drawn)
            .unwrap()
            .rgba
    };
    let differing = |a: &[u8], b: &[u8]| {
        let pixels = a.chunks(4).zip(b.chunks(4));
        pixels.filter(|(a, b)| a != b).count()
    };
    // Bubbles are few on something upright.
    let some = (WIDTH * HEIGHT / 50) as usize;
    let calm = draw(&world, film, plain, 0.0, WaterEffects::ALL);
    let flying = draw(&world, body, plain, 0.0, WaterEffects::ALL);
    for look in looks {
        let look = world.add_water_material(&look);
        let early = draw(&world, film, look, 0.0, WaterEffects::ALL);
        let shows = differing(&calm, &early);
        assert!(shows > some, "{shows} pixels show it");
        let later = draw(&world, film, look, 4.0, WaterEffects::ALL);
        assert!(differing(&early, &later) > some, "it moves");
        let off = draw(&world, film, look, 0.0, WaterEffects::NONE);
        assert_eq!(differing(&calm, &off), 0);
        let air = draw(&world, body, look, 0.0, WaterEffects::ALL);
        assert_eq!(differing(&flying, &air), 0);
    }
}
