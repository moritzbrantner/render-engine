//! Per-instance tint and dither fade (#277): the tint multiplies the base colour per instance,
//! a fade keeps its share of pixels with the complement for `t − 1` (LOD cross-fades cover each
//! pixel once), and a fading caster's shadow fades along.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Viewport},
    scene::*,
    world::*,
};

#[test]
fn a_fade_and_its_complement_keep_each_pixel_once() {
    for k in 0..=20 {
        let t = k as f32 / 20.0;
        let mut kept = 0;
        for i in 0..1000 {
            let noise = i as f32 / 1000.0;
            let a = fade_keeps(t, noise);
            let b = fade_keeps(t - 1.0, noise);
            assert!(a != b, "{t} {noise}");
            kept += usize::from(a);
        }
        assert!((kept as f32 - t * 1000.0).abs() <= 1.0, "{t}: {kept}");
    }
    assert!(Appearance::default() == Appearance::DEFAULT);
}

fn scene(eye: Vec3, sun: bool) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: sun.then(|| Sun {
            direction: Vec3::new(1.0, -0.5, 0.0).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(30.0)),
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

fn instance(mesh: MeshId, material: MaterialId, m: Mat4, appearance: Appearance) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow: Default::default(),
        appearance,
        previous_world_from_local: None,
    }
}

#[test]
fn tint_multiplies_fades_dither_and_complements_cover_once() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // A quad filling the view from above.
    let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let unlit = |world: &mut World, c: Vec3| {
        world.add_material(&StandardMaterial {
            base_color: c.extend(1.0),
            unlit: true,
            ..StandardMaterial::default()
        })
    };
    let white = unlit(&mut world, Vec3::ONE);
    let red = unlit(&mut world, Vec3::X);
    let blue = unlit(&mut world, Vec3::Z);
    let (w, h) = (64usize, 64usize);
    let mut viewport = Viewport::new(gpu.renderer(), w as u32, h as u32);
    let eye = Vec3::new(0.0, 5.0, 0.001);
    let mut frame = |world: &World, instances: &[Instance]| {
        gpu.render(&mut viewport, world, &scene(eye, false), instances)
            .unwrap()
            .rgba
    };
    let at = Mat4::IDENTITY;
    // Default appearance: as white as without; a tint halves red and green.
    let plain = frame(&world, &[instance(quad, white, at, Appearance::DEFAULT)]);
    let tinted = frame(
        &world,
        &[instance(
            quad,
            white,
            at,
            Appearance {
                tint: Vec3::new(0.5, 0.5, 1.0),
                fade: 1.0,
            },
        )],
    );
    let centre = (h / 2 * w + w / 2) * 4;
    let (p, t) = (&plain[centre..centre + 3], &tinted[centre..centre + 3]);
    assert!(
        // Tone mapping mixes the channels a little: blue stays near, red and green drop.
        p[0] == p[2] && t[0] + 30 < p[0] && t[0].abs_diff(t[1]) <= 1 && t[2] + 5 >= p[2],
        "{p:?} {t:?}"
    );
    // A complementary pair: red at 0.3 and blue at −0.7 on the same plane cover every pixel
    // once, about 30 % red.
    let pair = frame(
        &world,
        &[
            instance(
                quad,
                red,
                at,
                Appearance {
                    fade: 0.3,
                    ..Appearance::DEFAULT
                },
            ),
            instance(
                quad,
                blue,
                at,
                Appearance {
                    fade: -0.7,
                    ..Appearance::DEFAULT
                },
            ),
        ],
    );
    let (mut reds, mut blues) = (0, 0);
    for p in pair.chunks(4) {
        match (p[0] > 128, p[2] > 128) {
            (true, false) => reds += 1,
            (false, true) => blues += 1,
            other => panic!("pixel {p:?} ({other:?})"),
        }
    }
    let share = reds as f32 / (reds + blues) as f32;
    assert!((share - 0.3).abs() < 0.05, "red share {share}");
}

#[test]
fn a_fading_caster_fades_its_shadow_and_the_prepass_dithers() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let wall = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.5, 4.0, 4.0))));
    let grey = world.add_material(&StandardMaterial::default());
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    // Looking down next to a wall out of view whose shadow falls into it.
    let eye = Vec3::new(0.0, 10.0, 0.01);
    let brightness = |viewport: &mut Viewport, fade: Option<f32>| {
        let mut instances = vec![instance(ground, grey, Mat4::IDENTITY, Appearance::DEFAULT)];
        if let Some(fade) = fade {
            instances.push(instance(
                wall,
                grey,
                Mat4::from_translation(Vec3::new(-6.0, 2.0, 0.0)),
                Appearance {
                    fade,
                    ..Appearance::DEFAULT
                },
            ));
        }
        let rgba = gpu
            .render(viewport, &world, &scene(eye, true), &instances)
            .unwrap()
            .rgba;
        rgba.iter().map(|&c| f64::from(c)).sum::<f64>() / rgba.len() as f64
    };
    let (open, half, whole) = (
        brightness(&mut viewport, None),
        brightness(&mut viewport, Some(0.5)),
        brightness(&mut viewport, Some(1.0)),
    );
    assert!(
        open > half + 2.0 && half > whole + 2.0,
        "{open} {half} {whole}"
    );
    // The SSAO prepass draws the fading caster through its masked pipeline.
    viewport
        .set_ambient_occlusion(gpu.renderer(), Some(AmbientOcclusion::DEFAULT))
        .unwrap();
    let _ = brightness(&mut viewport, Some(0.5));
}

#[test]
fn a_fading_blended_instance_fades_its_alpha() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let glass = world.add_material(&StandardMaterial {
        base_color: Vec4::new(1.0, 1.0, 1.0, 1.0),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..StandardMaterial::default()
    });
    let mut viewport = Viewport::new(gpu.renderer(), 32, 32);
    let eye = Vec3::new(0.0, 5.0, 0.001);
    let mut centre = |fade| {
        let rgba = gpu
            .render(
                &mut viewport,
                &world,
                &scene(eye, false),
                &[instance(
                    quad,
                    glass,
                    Mat4::IDENTITY,
                    Appearance {
                        fade,
                        ..Appearance::DEFAULT
                    },
                )],
            )
            .unwrap()
            .rgba;
        rgba[(16 * 32 + 16) * 4]
    };
    let (whole, half, other_half) = (centre(1.0), centre(0.5), centre(-0.5));
    // ±0.5 round down to one step apart.
    assert!(half.abs_diff(other_half) <= 1, "{half} {other_half}");
    assert!(half > 60 && half + 30 < whole, "{half} {whole}");
}
