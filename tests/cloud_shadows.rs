//! Cloud shadows (#374): on the GPU, a lit surface takes the share of the sun
//! `cloud_shadows::visibility` gives it; under an even overcast the sun's direct light on lit
//! surfaces, translucent leaves, grass blades and water dims exactly once, as a dimmer sun would,
//! and nothing else does (ambient light, the moon, a point light); off, and without coverage or
//! shade, frames are byte-identical to frames without them.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    cloud_shadows::{CloudShadows, visibility},
    grass::{GrassSpecies, GrassTile, TileSplit},
    headless::Headless,
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const SIZE: u32 = 65;
const TIME: f32 = 47.0;

fn to_sun() -> Vec3 {
    Vec3::new(0.3, 0.8, -0.2).normalize()
}

fn sun(illuminance: f32) -> Sun {
    Sun {
        direction: -to_sun(),
        color: Vec3::ONE,
        illuminance,
        shadows: Some(SunShadows::single_cascade(60.0)),
    }
}

fn scene(eye: Vec3, target: Vec3, sun: Option<Sun>) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.3, 0.4, 0.6),
        sun,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: TIME,
        moon: None,
        sky: None,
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

fn centre(rgba: &[u8]) -> [u8; 4] {
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    rgba[i..i + 4].try_into().unwrap()
}

/// Ground points across clouds and clear sky: each, seen at the centre of the frame, draws as the
/// clear frame with the sun dimmed by the reference's visibility there.
#[test]
fn the_shade_follows_the_reference() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(8000.0))));
    let material = world.add_material(&StandardMaterial {
        perceptual_roughness: 1.0,
        ..StandardMaterial::color(Vec3::new(0.4, 0.35, 0.3))
    });
    let instances = [instance(plane, material, Mat4::IDENTITY)];
    let clouds = CloudShadows::default();
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut seen = Vec::new();
    for i in 0..14 {
        let p = Vec3::new(i as f32 * 211.0 - 1500.0, 0.0, i as f32 * 89.0 - 600.0);
        let v = visibility(&clouds, p, to_sun(), TIME);
        let at = scene(p + Vec3::new(0.0, 30.0, 20.0), p, Some(sun(20_000.0)));
        viewport.set_cloud_shadows(Some(clouds));
        let shaded = centre(
            &gpu.render(&mut viewport, &world, &at, &instances)
                .unwrap()
                .rgba,
        );
        viewport.set_cloud_shadows(None);
        let dimmed = scene(at.camera.eye, p, Some(sun(20_000.0 * v)));
        let want = centre(
            &gpu.render(&mut viewport, &world, &dimmed, &instances)
                .unwrap()
                .rgba,
        );
        assert!(
            shaded.iter().zip(&want).all(|(a, b)| a.abs_diff(*b) <= 1),
            "at {p}: {shaded:?} against {want:?} (visibility {v})"
        );
        seen.push(v);
    }
    // Move the layer across the plane. An overcast still fades over its last 100 m.
    for (coverage, height, expected) in [
        (0.5, 0.0, 1.0),
        (0.5, -1.0, 1.0),
        (1.0, 50.0, 0.625),
        (1.2, 100.0, 0.25),
    ] {
        let c = CloudShadows {
            coverage,
            height,
            shade: 0.75,
            ..clouds
        };
        let p = Vec3::ZERO;
        assert_eq!(visibility(&c, p, to_sun(), TIME), expected);
        let at = scene(Vec3::new(0.0, 30.0, 20.0), p, Some(sun(20_000.0)));
        viewport.set_cloud_shadows(Some(c));
        let shaded = centre(
            &gpu.render(&mut viewport, &world, &at, &instances)
                .unwrap()
                .rgba,
        );
        viewport.set_cloud_shadows(None);
        let dimmed = scene(at.camera.eye, p, Some(sun(20_000.0 * expected)));
        let want = centre(
            &gpu.render(&mut viewport, &world, &dimmed, &instances)
                .unwrap()
                .rgba,
        );
        assert!(
            shaded.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1),
            "{c:?} {shaded:?} {want:?}"
        );
    }
    let lo = seen.iter().copied().fold(1.0, f32::min);
    let hi = seen.iter().copied().fold(0.0, f32::max);
    assert!(
        lo < 0.6 && hi > 0.99,
        "the points span shade and sun: {seen:?}"
    );
}

/// A 16 m tile of meadow on flat ground at `y`.
fn meadow(origin: Vec2, y: f32) -> GrassTile {
    let samples = 17;
    let n = (samples * samples) as usize;
    GrassTile {
        origin,
        size: 16.0,
        samples,
        heights: vec![y; n],
        coverage: vec![[255, 0, 0, 0]; n],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    }
}

/// Under an even overcast (coverage 1), every sunlit thing dims as under a sun `1 − shade` as
/// bright: the clouds apply once, to the sun alone. Without the sun they change nothing.
#[test]
fn an_overcast_dims_the_sun_once_and_nothing_else() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(60.0))));
    let card = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(3.0))));
    let ball = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 1.0,
        sectors: 32,
        stacks: 16,
    }));
    let soil = world.add_material(&StandardMaterial::color(Vec3::new(0.3, 0.22, 0.12)));
    let leaf = world.add_material(&StandardMaterial {
        double_sided: true,
        translucency: Some(Translucency {
            forward_scatter: 2.0,
            forward_scatter_exponent: 4.0,
            ..Translucency::default()
        }),
        ..StandardMaterial::color(Vec3::new(0.2, 0.5, 0.1))
    });
    let shiny = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.3,
        ..StandardMaterial::color(Vec3::new(0.7, 0.7, 0.75))
    });
    let water = world.add_water_material(&WaterMaterial {
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        ..WaterMaterial::default()
    });
    world.set_grass_species(&[GrassSpecies::MEADOW]);
    world.add_grass_tile(&meadow(Vec2::new(-16.0, -10.0), 0.0));
    let instances = [
        instance(plane, soil, Mat4::IDENTITY),
        instance(
            card,
            leaf,
            Mat4::from_translation(Vec3::new(3.0, 1.6, -4.0))
                * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ),
        instance(
            ball,
            shiny,
            Mat4::from_translation(Vec3::new(-3.0, 1.0, -4.0)),
        ),
        instance(
            plane,
            water,
            Mat4::from_translation(Vec3::new(7.0, 0.3, -6.0)) * Mat4::from_scale(Vec3::splat(0.1)),
        ),
    ];
    let overcast = CloudShadows {
        coverage: 1.0,
        shade: 0.6,
        ..CloudShadows::default()
    };
    let with_others = |sun: Option<Sun>| {
        let mut s = scene(Vec3::new(0.0, 4.0, 9.0), Vec3::new(0.0, 0.5, -4.0), sun);
        s.ambient.brightness = 400.0;
        s.moon = Some(Moon {
            direction: Vec3::new(-0.2, -0.5, -0.4).normalize(),
            color: Vec3::new(0.8, 0.85, 1.0),
            illuminance: 2_000.0,
        });
        s.point_lights.push(PointLight {
            position: Vec3::new(-1.0, 2.0, -1.0),
            color: Vec3::new(1.0, 0.7, 0.4),
            intensity: 400_000.0,
            range: 20.0,
            ..PointLight::default()
        });
        s
    };
    let mut viewport = Viewport::new(gpu.renderer(), 160, 96);
    viewport.set_water_effects(WaterEffects::NONE);
    let mut render = |clouds: Option<CloudShadows>, sun: Option<Sun>| {
        viewport.set_cloud_shadows(clouds);
        gpu.render(&mut viewport, &world, &with_others(sun), &instances)
            .unwrap()
            .rgba
    };
    let clear = render(None, Some(sun(30_000.0)));
    let cloudy = render(Some(overcast), Some(sun(30_000.0)));
    let dimmer = render(None, Some(sun(30_000.0 * (1.0 - overcast.shade))));
    let worst = cloudy
        .iter()
        .zip(&dimmer)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(worst <= 1, "the overcast against a dimmer sun: {worst}");
    let changed = cloudy
        .iter()
        .zip(&clear)
        .filter(|(a, b)| a.abs_diff(**b) > 10)
        .count();
    assert!(
        changed > cloudy.len() / 3,
        "the clouds shade the frame: {changed}"
    );
    // Without a sun: the moon, the point light and the ambient light as they were.
    assert_eq!(render(Some(overcast), None), render(None, None));
    // Off: no coverage or no shade draws as no clouds.
    for off in [
        CloudShadows {
            coverage: 0.0,
            ..CloudShadows::default()
        },
        CloudShadows {
            shade: 0.0,
            ..CloudShadows::default()
        },
    ] {
        assert_eq!(render(Some(off), Some(sun(30_000.0))), clear);
    }
}

/// CPU reference cost per point and GPU lit-pass time on a full-screen plane.
#[test]
#[ignore = "release benchmark under the GPU timing lease"]
fn time_cloud_visibility() {
    use std::{hint::black_box, time::Instant};

    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(800.0))));
    let material = world.add_material(&StandardMaterial::color(Vec3::splat(0.5)));
    let draws = [instance(plane, material, Mat4::IDENTITY)];
    let mut viewport = Viewport::new(gpu.renderer(), 960, 540);
    let mut light = sun(20_000.0);
    light.shadows = None;
    let scene = scene(Vec3::new(0.0, 40.0, 2.0), Vec3::ZERO, Some(light));
    for (name, coverage, height) in [
        ("partial", 0.5, 1200.0),
        ("overcast", 1.0, 50.0),
        ("above", 0.5, -1.0),
    ] {
        let c = CloudShadows {
            coverage,
            height,
            ..Default::default()
        };
        let median_ns = |sample: &mut dyn FnMut(Vec3) -> f32| {
            let mut cpu = [0.0; 9];
            for ns in &mut cpu {
                let start = Instant::now();
                for i in 0..8192 {
                    let p = Vec3::new(i as f32 * 0.7, 0.0, i as f32 * -0.3);
                    black_box(sample(p));
                }
                *ns = start.elapsed().as_secs_f64() * 1e9 / 8192.0;
            }
            cpu.sort_by(f64::total_cmp);
            cpu[4]
        };
        let visibility_ns = median_ns(&mut |p| visibility(black_box(&c), p, to_sun(), TIME));
        let cover_ns = median_ns(&mut |p| {
            render_engine::cloud_shadows::cover(black_box(&c), Vec2::new(p.x, p.z), TIME)
        });
        viewport.set_cloud_shadows(Some(c));
        let times = gpu
            .gpu_frame_times(&mut viewport, &mut world, &scene, &draws, 60, None)
            .unwrap();
        let lit = viewport
            .pass_labels()
            .iter()
            .position(|name| *name == "lit")
            .unwrap();
        let mut ms: Vec<_> = times.passes.iter().map(|frame| frame[lit]).collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "case={name} visibility_ns={visibility_ns:.2} cover_ns={cover_ns:.2} lit_ms={:.4}",
            ms[ms.len() / 2]
        );
    }
}
