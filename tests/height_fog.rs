//! Height fog and mist volumes (#279): on the GPU, a fogged surface draws the colour
//! `height_fog::optical_depth` gives it, for a level view through the layer and a steep one
//! across its base and through mist volumes; fog of zero density draws exactly as without; the
//! sun glow brightens the fog towards the sun.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    height_fog::{HeightFog, MistEvaluation, MistShape, MistVolume, optical_depth},
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const SIZE: u32 = 65;

fn scene(eye: Vec3, target: Vec3, sun: Option<Sun>) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            fov_y: 30f32.to_radians(),
            near: 0.1,
            ev100: 10.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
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
        time: 0.0,
        moon: None,
        sky: None,
    }
}

/// The centre pixel of a frame of a large unlit plane, `transform`ed, in `color`.
fn centre(
    gpu: &Headless,
    fog: Option<HeightFog>,
    scene: &Scene,
    transform: Mat4,
    color: Vec3,
) -> [u8; 4] {
    centre_by(gpu, fog, MistEvaluation::Grid, scene, transform, color)
}

/// [`centre`] with the mist volumes integrated by `evaluation` (#301).
fn centre_by(
    gpu: &Headless,
    fog: Option<HeightFog>,
    evaluation: MistEvaluation,
    scene: &Scene,
    transform: Mat4,
    color: Vec3,
) -> [u8; 4] {
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(400.0))));
    let material = world.add_material(&StandardMaterial {
        base_color: color.extend(1.0),
        unlit: true,
        double_sided: true,
        ..StandardMaterial::default()
    });
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    viewport.set_height_fog(fog);
    viewport.set_mist_evaluation(evaluation);
    assert_eq!(viewport.mist_evaluation(), evaluation);
    let frame = gpu
        .render(
            &mut viewport,
            &world,
            scene,
            &[Instance {
                mesh: plane,
                material,
                world_from_local: transform,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            }],
        )
        .unwrap();
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    frame.rgba[i..i + 4].try_into().unwrap()
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1)
}

#[test]
fn fogged_surfaces_take_the_references_colour() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let surface = Vec3::new(0.05, 0.4, 0.1);
    let fog_color = Vec3::new(0.7, 0.75, 0.8);
    let cases = [
        // Level through the layer, 1 m above its base, at a wall 30 m away.
        (
            HeightFog::new(fog_color, 0.04, 0.0, 0.25),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, -30.0),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -30.0))
                * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ),
        // Steeply down across the base, through a sphere and a soft box of mist, onto the ground.
        (
            HeightFog::new(fog_color, 0.03, 2.0, 0.3)
                .with_volume(MistVolume {
                    shape: MistShape::Sphere {
                        center: Vec3::new(0.5, 4.0, -6.0),
                        radius: 3.0,
                    },
                    density: 0.25,
                })
                .with_volume(MistVolume {
                    shape: MistShape::Box {
                        min: Vec3::new(-10.0, -1.0, -20.0),
                        max: Vec3::new(10.0, 2.5, -10.0),
                        falloff: 0.5,
                        edge: 1.5,
                    },
                    density: 0.2,
                }),
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::new(0.0, 0.0, -15.0),
            Mat4::IDENTITY,
        ),
    ];
    for (fog, eye, target, transform) in cases {
        let s = scene(eye, target, None);
        let t = (-optical_depth(&fog, eye, target, f32::INFINITY)).exp();
        assert!((0.1..0.9).contains(&t), "a telling transmittance: {t}");
        let reference = centre(
            &gpu,
            None,
            &s,
            transform,
            surface * t + fog_color * (1.0 - t),
        );
        // The mist grid (#301) and the per-fragment reference alike.
        for evaluation in [MistEvaluation::Grid, MistEvaluation::PerFragment] {
            let fogged = centre_by(&gpu, Some(fog.clone()), evaluation, &s, transform, surface);
            assert!(
                close(fogged, reference),
                "{evaluation:?}: {fogged:?} vs {reference:?} (t = {t})"
            );
        }
        let fogged = centre(&gpu, Some(fog), &s, transform, surface);
        assert!(!close(fogged, centre(&gpu, None, &s, transform, surface)));
    }
}

#[test]
fn clear_fog_draws_as_without_and_the_sun_glow_brightens_towards_the_sun() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let wall = Mat4::from_translation(Vec3::new(0.0, 0.0, -30.0))
        * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let s = scene(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, -30.0), None);
    let surface = Vec3::new(0.2, 0.3, 0.1);
    assert_eq!(
        centre(
            &gpu,
            Some(HeightFog::new(Vec3::ONE, 0.0, 0.0, 0.0)),
            &s,
            wall,
            surface
        ),
        centre(&gpu, None, &s, wall, surface),
    );

    let fog = HeightFog::new(Vec3::splat(0.2), 0.05, 0.0, 0.2)
        .with_sun_glow(Vec4::new(1.0, 0.8, 0.5, 1.0), 8.0);
    let sun = |direction: Vec3| {
        Some(Sun {
            direction: direction.normalize(),
            color: Vec3::ONE,
            illuminance: 1000.0,
            shadows: None,
        })
    };
    // The sun ahead (shining towards the camera) and behind it.
    let towards = scene(
        s.camera.eye,
        s.camera.target,
        sun(Vec3::new(0.0, -0.1, 1.0)),
    );
    let away = scene(
        s.camera.eye,
        s.camera.target,
        sun(Vec3::new(0.0, -0.1, -1.0)),
    );
    let glow = centre(&gpu, Some(fog.clone()), &towards, wall, surface);
    let plain = centre(&gpu, Some(fog), &away, wall, surface);
    assert!(
        glow[0] > plain[0] + 10 && glow[0] > glow[2],
        "{glow:?} vs {plain:?}"
    );
}

/// The mist grid (#301) draws a whole frame as the per-fragment reference does: a ground and
/// boxes at several distances seen through a hard and a soft box and two spheres of mist, some
/// round the camera, some across its view; the grid fills one pass, holds 64 slices per tile, 72
/// tiles down, and goes with the volumes.
#[test]
fn the_mist_grid_draws_the_frame_as_each_fragment_would() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let (width, height) = (256, 144);
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(400.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(1.0))));
    let material = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.3, 0.5, 0.2, 1.0),
        unlit: true,
        double_sided: true,
        ..StandardMaterial::default()
    });
    let instance = |mesh, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut instances = vec![instance(plane, Mat4::IDENTITY)];
    for (i, z) in [-4.0f32, -9.0, -15.0, -24.0, -40.0, -70.0]
        .into_iter()
        .enumerate()
    {
        let x = (i as f32 - 2.5) * 2.0;
        instances.push(instance(
            cube,
            Mat4::from_translation(Vec3::new(x, 1.0, z)) * Mat4::from_scale(Vec3::splat(2.0)),
        ));
    }
    let fog = HeightFog::new(Vec3::new(0.7, 0.75, 0.8), 0.0, 0.0, 0.0)
        .with_volume(MistVolume {
            // Round the camera, hard-faced, thinning with height.
            shape: MistShape::Box {
                min: Vec3::new(-30.0, -1.0, -30.0),
                max: Vec3::new(30.0, 4.0, 5.0),
                falloff: 0.5,
                edge: 0.0,
            },
            density: 0.05,
        })
        .with_volume(MistVolume {
            shape: MistShape::Box {
                min: Vec3::new(5.0, -1.0, -50.0),
                max: Vec3::new(25.0, 6.0, -35.0),
                falloff: 0.2,
                edge: 2.0,
            },
            density: 0.15,
        })
        .with_volume(MistVolume {
            shape: MistShape::Sphere {
                center: Vec3::new(-2.0, 0.5, -12.0),
                radius: 4.0,
            },
            density: 0.3,
        })
        .with_volume(MistVolume {
            shape: MistShape::Sphere {
                center: Vec3::new(6.0, 1.0, -20.0),
                radius: 2.5,
            },
            density: 0.4,
        });
    let s = scene(Vec3::new(0.0, 2.0, 2.0), Vec3::new(0.0, 0.5, -20.0), None);
    let render = |fog: Option<HeightFog>, evaluation| {
        let mut viewport = Viewport::new(gpu.renderer(), width, height);
        viewport.set_height_fog(fog);
        viewport.set_mist_evaluation(evaluation);
        let frame = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
        (
            frame,
            viewport.pass_labels(),
            viewport.memory().mist_grid_bytes,
        )
    };
    let (grid, labels, bytes) = render(Some(fog.clone()), MistEvaluation::Grid);
    assert!(labels.contains(&"mist grid"), "{labels:?}");
    let tiles = 128 * 72; // 72 down, square across
    assert_eq!(bytes, tiles * 64 * 2, "64 half floats a tile");
    let (reference, labels, bytes) = render(Some(fog.clone()), MistEvaluation::PerFragment);
    assert!(
        !labels.contains(&"mist grid") && bytes == 0,
        "{labels:?}, {bytes}"
    );
    let (plain, labels, bytes) = render(None, MistEvaluation::Grid);
    assert!(
        !labels.contains(&"mist grid") && bytes == 0,
        "{labels:?}, {bytes}"
    );
    assert!(
        difference(&reference, &plain).0 > 5.0,
        "the mist is telling"
    );
    let (mean, largest, share) = difference(&grid, &reference);
    if let Ok(dir) = std::env::var("HEIGHT_FOG_TEST_DUMP") {
        for (name, frame) in [("grid", &grid), ("per_fragment", &reference)] {
            image::save_buffer(
                format!("{dir}/{name}.png"),
                &frame.rgba,
                width,
                height,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        }
    }
    assert!(
        mean < 0.3 && share < 0.01,
        "grid against per fragment: {mean:.3} levels on average, at most {largest}, {:.2} % of pixels by more than 2",
        share * 100.0
    );
}

/// The mean absolute difference per channel, the largest, and the share of pixels differing by
/// more than 2 levels in a channel.
fn difference(
    a: &render_engine::headless::Frame,
    b: &render_engine::headless::Frame,
) -> (f64, u8, f64) {
    let (mut sum, mut largest, mut moved) = (0u64, 0u8, 0u64);
    for (pa, pb) in a.rgba.chunks(4).zip(b.rgba.chunks(4)) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap();
        sum += (0..3)
            .map(|c| u64::from(pa[c].abs_diff(pb[c])))
            .sum::<u64>();
        largest = largest.max(d);
        moved += u64::from(d > 2);
    }
    let pixels = (a.rgba.len() / 4) as f64;
    (sum as f64 / (pixels * 3.0), largest, moved as f64 / pixels)
}
