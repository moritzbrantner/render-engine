//! Colour grading and debanding (#275): the identity grading draws frames exactly as without, a
//! grade and the dither change them, blends run from one grade to the other, and white balance at
//! zero is the identity. Bevy parity is the oracle's `color_grading_emerald_amber` and
//! `color_grading_hue`.

use glam::{Mat3, Mat4, Vec2, Vec3};
use render_engine::{
    grading::*, headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

#[test]
fn white_balance_at_zero_is_the_identity_and_lerp_runs_between_grades() {
    let m = ColorGrading::default().white_balance();
    assert!(m.abs_diff_eq(Mat3::IDENTITY, 2e-3), "{m}");
    let warm = ColorGrading {
        global: ColorGradingGlobal {
            temperature: 0.02,
            exposure: 1.0,
            ..ColorGradingGlobal::default()
        },
        ..ColorGrading::default()
    };
    let w = warm.white_balance() * Vec3::ONE;
    assert!(w.x > w.z, "warmer: {w}");
    assert_eq!(
        ColorGrading::default().lerp(&warm, 0.0),
        ColorGrading::default()
    );
    assert_eq!(ColorGrading::default().lerp(&warm, 1.0), warm);
    assert_eq!(
        ColorGrading::default().lerp(&warm, 0.5).global.exposure,
        0.5
    );
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(3.0, 3.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 11.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.3, 0.45, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.5, -1.0, 0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 10_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 1000.0,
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
fn identity_changes_nothing_and_a_grade_and_dither_do() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(6.0))));
    let material = world.add_material(&StandardMaterial::default());
    let instance = Instance {
        mesh,
        material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let frame = |viewport: &mut Viewport| {
        gpu.render(viewport, &world, &scene(), &[instance])
            .unwrap()
            .rgba
    };
    let plain = frame(&mut viewport);
    let identity = ColorGrading::with_identical_sections(Default::default(), Default::default());
    viewport.set_color_grading(identity);
    assert_eq!(viewport.color_grading(), ColorGrading::default());
    assert_eq!(frame(&mut viewport), plain);
    viewport.set_color_grading(ColorGrading {
        global: ColorGradingGlobal {
            temperature: 0.02,
            hue: 0.3,
            post_saturation: 1.2,
            ..ColorGradingGlobal::default()
        },
        midtones: ColorGradingSection {
            contrast: 1.2,
            ..ColorGradingSection::default()
        },
        ..ColorGrading::default()
    });
    let graded = frame(&mut viewport);
    assert_ne!(graded, plain);
    viewport.set_deband_dither(true);
    assert!(viewport.deband_dither());
    let dithered = frame(&mut viewport);
    // ±½ of an 8-bit step: a few levels at most, on many pixels.
    let changed = dithered.iter().zip(&graded).filter(|(a, b)| a != b).count();
    assert!(changed > 100, "{changed}");
    assert!(
        dithered
            .iter()
            .zip(&graded)
            .all(|(a, b)| a.abs_diff(*b) <= 2)
    );
    // Back to the identity, the frame is the plain one again.
    viewport.set_deband_dither(false);
    viewport.set_color_grading(ColorGrading::default());
    assert_eq!(frame(&mut viewport), plain);
}

fn night_grade() -> ColorGrading {
    ColorGrading::with_identical_sections(
        ColorGradingGlobal {
            temperature: -0.035,
            tint: 0.008,
            exposure: -1.0,
            post_saturation: 0.85,
            ..Default::default()
        },
        ColorGradingSection {
            lift: 0.05,
            gamma: 1.1,
            ..Default::default()
        },
    )
}

#[test]
fn a_blended_night_grade_draws_like_the_explicit_intermediate_grade() {
    let gpu = Headless::new().unwrap();
    let world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let mut frame = |grade| {
        viewport.set_color_grading(grade);
        gpu.render(&mut viewport, &world, &scene(), &[])
            .unwrap()
            .rgba
    };
    let plain = frame(ColorGrading::default());
    let blended = frame(ColorGrading::default().lerp(&night_grade(), 0.5));
    let explicit = frame(ColorGrading::with_identical_sections(
        ColorGradingGlobal {
            temperature: -0.0175,
            tint: 0.004,
            exposure: -0.5,
            post_saturation: 0.925,
            ..Default::default()
        },
        ColorGradingSection {
            lift: 0.025,
            gamma: 1.05,
            ..Default::default()
        },
    ));
    assert_ne!(blended, plain);
    assert_eq!(blended, explicit);
}

#[test]
#[ignore = "release color grading benchmark"]
fn time_color_grading_transitions() {
    use std::{hint::black_box, time::Instant};
    let day = ColorGrading::default();
    let night = night_grade();
    let mut samples = Vec::new();
    for trial in 0..18 {
        let start = Instant::now();
        for i in 0..32768 {
            let grade = black_box(&day).lerp(black_box(&night), (i % 256) as f32 / 255.0);
            black_box((grade.white_balance(), grade));
        }
        if trial >= 7 {
            samples.push(start.elapsed());
        }
    }
    samples.sort_unstable();
    println!(
        "grade and balance {:.1} ns/update",
        samples[5].as_secs_f64() * 1e9 / 32768.0
    );

    let gpu = Headless::new().unwrap();
    let world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let scene = scene();
    let mut samples = Vec::new();
    for i in 0..40 {
        let start = Instant::now();
        viewport.set_color_grading(day.lerp(&night, (i % 8) as f32 / 7.0));
        viewport.set_deband_dither(i % 2 == 0);
        let frame = gpu.render(&mut viewport, &world, &scene, &[]).unwrap();
        if i >= 9 {
            samples.push(start.elapsed());
        }
        black_box(frame.rgba);
    }
    samples.sort_unstable();
    println!(
        "transition and 64x64 readback {:.3} ms/frame",
        samples[15].as_secs_f64() * 1e3
    );
}

#[test]
fn interpolation_keeps_the_three_grading_sections_independent() {
    fn section(k: f32) -> ColorGradingSection {
        ColorGradingSection {
            saturation: k,
            contrast: k + 1.0,
            gamma: k + 2.0,
            gain: k + 3.0,
            lift: k + 4.0,
        }
    }
    let grade = |k| ColorGrading {
        global: ColorGradingGlobal {
            exposure: k,
            temperature: k + 1.0,
            tint: k + 2.0,
            hue: k + 3.0,
            post_saturation: k + 4.0,
            midtones_range: Vec2::new(k + 5.0, k + 6.0),
        },
        shadows: section(k + 7.0),
        midtones: section(k + 12.0),
        highlights: section(k + 17.0),
    };
    assert_eq!(grade(1.0).lerp(&grade(5.0), 0.25), grade(2.0));
}
