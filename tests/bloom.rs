//! HDR bloom (#233): `Viewport::set_bloom`. Off (the default) and at intensity 0 the frame is
//! unchanged; emissive light spreads around its source, more with more intensity; a threshold
//! leaves a scene without bright light alone; the overlay never blooms; and the mip chain follows
//! resizes and render scales and is freed when bloom is turned off. The energy check reads the
//! HDR target, inside the crate (`renderer::bloom`'s tests).

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{Bloom, BloomComposite, Viewport, bloom_format},
    scene::*,
    world::{Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (256, 144);

/// A dark room: one emissive cube left of centre and a dim grey floor, under a black sky. The
/// HUD bar sits on the right, away from the cube's glow.
fn scene(hud: bool) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 6.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 0.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::ZERO,
        sun: None,
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.2,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: if hud {
            vec![OverlayQuad::new(
                Vec2::new(200.0, 20.0),
                Vec2::new(40.0, 12.0),
                Vec4::new(1.0, 1.0, 1.0, 1.0),
            )]
        } else {
            Vec::new()
        },
        time: 0.0,
    }
}

struct Fixture {
    gpu: Headless,
    world: World,
    instances: Vec<Instance>,
}

fn fixture() -> Option<Fixture> {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return None;
    };
    let mut world = World::new(gpu.renderer());
    let glow = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
        // Exposed at EV100 0: about 4 in the HDR frame, a torch flame or a spell.
        emissive: Vec3::new(6.0, 4.0, 1.5),
        ..StandardMaterial::default()
    });
    let floor = world.add_material(&StandardMaterial::default());
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let instance = |mesh, material, at| Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let instances = vec![
        instance(cube, glow, Vec3::new(-1.0, 0.6, 0.0)),
        instance(ground, floor, Vec3::ZERO),
    ];
    Some(Fixture {
        gpu,
        world,
        instances,
    })
}

fn render(f: &Fixture, viewport: &mut Viewport, hud: bool) -> Frame {
    f.gpu
        .render(viewport, &f.world, &scene(hud), &f.instances)
        .unwrap()
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 4].try_into().unwrap()
}

/// Sum of the RGB bytes of the pixels outside the cube's own
/// pixels (`exclude`), where only glow can add light.
fn halo(frame: &Frame, exclude: &Frame) -> u64 {
    let mut sum = 0;
    for y in 0..frame.height {
        for x in 0..frame.width {
            let unlit = pixel(exclude, x, y);
            // Pixels the cube covers are bright without bloom; the halo is around them.
            if unlit[0] > 40 {
                continue;
            }
            let p = pixel(frame, x, y);
            sum += u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
        }
    }
    sum
}

#[test]
fn off_and_zero_intensity_leave_the_frame_unchanged() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut plain = Viewport::new(renderer, SIZE.0, SIZE.1);
    assert_eq!(plain.bloom(), None);
    let reference = render(&f, &mut plain, true);
    assert_eq!(plain.memory().bloom_texture_bytes, 0);
    assert!(!plain.pass_labels().iter().any(|l| l.starts_with("bloom")));

    let mut zero = Viewport::new(renderer, SIZE.0, SIZE.1);
    zero.set_bloom(
        renderer,
        Some(Bloom {
            intensity: 0.0,
            ..Bloom::NATURAL
        }),
    );
    assert_eq!(render(&f, &mut zero, true).rgba, reference.rgba);

    // On, then off again: the chain is gone and the frame is the plain one.
    let mut toggled = Viewport::new(renderer, SIZE.0, SIZE.1);
    toggled.set_bloom(renderer, Some(Bloom::NATURAL));
    assert_ne!(render(&f, &mut toggled, true).rgba, reference.rgba);
    toggled.set_bloom(renderer, None);
    assert_eq!(toggled.memory().bloom_texture_bytes, 0);
    assert!(toggled.bloom_mip_sizes().is_empty());
    assert_eq!(render(&f, &mut toggled, true).rgba, reference.rgba);
}

#[test]
fn emissive_light_glows_more_with_more_intensity() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut plain = Viewport::new(renderer, SIZE.0, SIZE.1);
    let off = render(&f, &mut plain, false);
    let glow = |bloom| {
        let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
        viewport.set_bloom(renderer, Some(bloom));
        render(&f, &mut viewport, false)
    };
    let natural = glow(Bloom::NATURAL);
    let strong = glow(Bloom {
        intensity: 0.4,
        ..Bloom::NATURAL
    });
    let emissive = glow(Bloom::EMISSIVE);
    let (h_off, h_natural, h_strong, h_emissive) = (
        halo(&off, &off),
        halo(&natural, &off),
        halo(&strong, &off),
        halo(&emissive, &off),
    );
    assert!(h_natural > h_off + h_off / 10, "{h_off} → {h_natural}");
    assert!(h_strong > h_natural, "{h_natural} → {h_strong}");
    assert!(h_emissive > h_off, "{h_off} → {h_emissive}");
    // The cube's brightest pixel loses light to its glow when energy is conserved.
    let sum = |frame: &Frame, (x, y)| {
        let p = pixel(frame, x, y);
        u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
    };
    let brightest = (0..SIZE.1)
        .flat_map(|y| (0..SIZE.0).map(move |x| (x, y)))
        .max_by_key(|&at| sum(&off, at))
        .unwrap();
    assert!(sum(&off, brightest) > 300, "{brightest:?}");
    assert!(sum(&strong, brightest) < sum(&off, brightest));
}

#[test]
fn a_threshold_leaves_a_scene_without_bright_light_alone() {
    let Some(mut f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    // Without the emissive cube only the dim floor is left: nothing exposed reaches the knee.
    f.instances.clear();
    let ground = f
        .world
        .add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let floor = f.world.add_material(&StandardMaterial::default());
    f.instances.push(Instance {
        mesh: ground,
        material: floor,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    });
    let mut plain = Viewport::new(renderer, SIZE.0, SIZE.1);
    let reference = render(&f, &mut plain, false);
    let mut thresholded = Viewport::new(renderer, SIZE.0, SIZE.1);
    thresholded.set_bloom(renderer, Some(Bloom::EMISSIVE));
    assert_eq!(Bloom::EMISSIVE.composite, BloomComposite::Additive);
    assert_eq!(render(&f, &mut thresholded, false).rgba, reference.rgba);
}

#[test]
fn the_overlay_never_blooms() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut plain = Viewport::new(renderer, SIZE.0, SIZE.1);
    let off = render(&f, &mut plain, true);
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_bloom(
        renderer,
        Some(Bloom {
            intensity: 0.6,
            ..Bloom::NATURAL
        }),
    );
    let on = render(&f, &mut viewport, true);
    let without_hud = render(&f, &mut viewport, false);
    let in_bar = |x, y| (200..240).contains(&x) && (20..32).contains(&y);
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            if in_bar(x, y) {
                // The bar's pixels, edges included, exactly as without bloom: crisp and white.
                assert_eq!(pixel(&on, x, y), pixel(&off, x, y), "({x}, {y})");
            } else {
                // Everywhere else the bar adds nothing: no glow around the HUD.
                assert_eq!(pixel(&on, x, y), pixel(&without_hud, x, y), "({x}, {y})");
            }
        }
    }
}

#[test]
fn the_chain_follows_resizes_and_render_scales() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut viewport = Viewport::new(renderer, 1920, 1080);
    let bloom = Bloom::NATURAL;
    viewport.set_bloom(renderer, Some(bloom));
    assert_eq!(viewport.bloom(), Some(bloom));
    let sizes = viewport.bloom_mip_sizes();
    assert_eq!(sizes.len(), bloom.mip_count() as usize);
    assert_eq!(sizes[0], (910, 512));
    assert_eq!(sizes[7], (7, 4));
    // Rg11b10Ufloat where the device renders it (4 bytes), else Rgba16Float (8).
    let texel = match bloom_format(f.gpu.device.features()) {
        render_engine::wgpu::TextureFormat::Rg11b10Ufloat => 4,
        _ => 8,
    };
    let bytes: u64 = sizes.iter().map(|&(w, h)| u64::from(w * h) * texel).sum();
    assert_eq!(viewport.memory().bloom_texture_bytes, bytes);
    assert!(bytes < 5 << 20, "{bytes} bytes");

    // A resize rebuilds the chain at the new aspect; the render scale does not change its height.
    viewport.resize(renderer, 640, 640);
    assert_eq!(viewport.bloom_mip_sizes()[0], (512, 512));
    viewport.set_render_scale(renderer, 0.5);
    assert_eq!(viewport.bloom_mip_sizes()[0], (512, 512));
    let frame = render(&f, &mut viewport, true);
    assert_eq!((frame.width, frame.height), (640, 640));

    // The quality control: a smaller first level, fewer levels, a quarter of the memory.
    viewport.set_bloom(
        renderer,
        Some(Bloom {
            max_mip_dimension: 256,
            ..bloom
        }),
    );
    assert_eq!(viewport.bloom_mip_sizes().len(), 7);
    assert_eq!(viewport.bloom_mip_sizes()[0], (256, 256));
    render(&f, &mut viewport, true);
}

#[test]
fn without_rg11b10_renderable_the_chain_falls_back_to_rgba16float() {
    use render_engine::wgpu;
    let Ok(gpu) = Headless::without(wgpu::Features::RG11B10UFLOAT_RENDERABLE) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    assert_eq!(
        bloom_format(gpu.device.features()),
        wgpu::TextureFormat::Rgba16Float
    );
    let renderer = gpu.renderer();
    let world = World::new(renderer);
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_bloom(renderer, Some(Bloom::EMISSIVE));
    let frame = gpu
        .render(&mut viewport, &world, &scene(true), &[])
        .unwrap();
    assert_eq!((frame.width, frame.height), SIZE);
    let bytes: u64 = viewport
        .bloom_mip_sizes()
        .iter()
        .map(|&(w, h)| u64::from(w * h) * 8)
        .sum();
    assert_eq!(viewport.memory().bloom_texture_bytes, bytes);
}

fn next_look(i: usize) -> Bloom {
    let preset = if i.is_multiple_of(2) {
        Bloom::EMISSIVE
    } else {
        Bloom::NATURAL
    };
    Bloom {
        max_mip_dimension: 128,
        ..preset
    }
}

#[test]
fn edited_looks_match_fresh_viewports() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut edited = Viewport::new(renderer, SIZE.0, SIZE.1);
    let mut previous = Vec::new();
    for look in [
        Some(next_look(0)),
        Some(next_look(1)),
        Some(Bloom {
            intensity: 0.4,
            ..next_look(1)
        }),
        Some(Bloom {
            threshold: 1.8,
            ..next_look(0)
        }),
        Some(Bloom {
            max_mip_dimension: 129,
            ..next_look(0)
        }),
        None,
        Some(next_look(0)),
    ] {
        edited.set_bloom(renderer, look);
        let mut fresh = Viewport::new(renderer, SIZE.0, SIZE.1);
        fresh.set_bloom(renderer, look);
        assert_eq!(edited.bloom(), look);
        assert_eq!(edited.bloom_mip_sizes(), fresh.bloom_mip_sizes());
        let frame = render(&f, &mut edited, false);
        assert!(
            frame.rgba != previous,
            "the transition should change this scene"
        );
        assert!(
            frame.rgba == render(&f, &mut fresh, false).rgba,
            "edited and fresh differ for {look:?}"
        );
        previous = frame.rgba;
    }
}

#[test]
#[ignore = "release bloom settings and rendered-frame benchmark"]
fn time_bloom_updates() {
    use std::{hint::black_box, time::Instant};
    let f = fixture().expect("benchmark needs a GPU");
    let renderer = f.gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_bloom(renderer, Some(next_look(0)));
    black_box(render(&f, &mut viewport, false));
    for (name, look) in [
        ("held", (|_| next_look(0)) as fn(usize) -> Bloom),
        ("intensity", |i| Bloom {
            intensity: 0.15 + (i % 2) as f32 * 0.1,
            ..next_look(0)
        }),
        ("preset", next_look),
    ] {
        let mut elapsed = std::time::Duration::ZERO;
        for _ in 0..16 {
            let start = Instant::now();
            for i in 0..32 {
                viewport.set_bloom(renderer, Some(black_box(look(i))));
                black_box(viewport.bloom());
            }
            elapsed += start.elapsed();
            // Submit queued uploads and release completed resources between batches.
            renderer.queue().submit([]);
            renderer
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        println!(
            "{name}: {:.3} us/update",
            elapsed.as_secs_f64() * 1e6 / 512.0
        );
    }
    let start = Instant::now();
    for i in 0..64 {
        viewport.set_bloom(renderer, Some(next_look(i)));
        black_box(render(&f, &mut viewport, false));
    }
    println!(
        "changing preset incl. readback: {:.3} ms/frame",
        start.elapsed().as_secs_f64() * 1e3 / 64.0
    );
    for dimension in [4, 64, 512] {
        viewport.set_bloom(
            renderer,
            Some(Bloom {
                max_mip_dimension: dimension,
                ..Bloom::EMISSIVE
            }),
        );
        let start = Instant::now();
        for _ in 0..8192 {
            black_box(viewport.bloom_mip_sizes());
            black_box(viewport.memory().bloom_texture_bytes);
        }
        println!(
            "{dimension}px mip sizes and viewport memory: {:.3} us/query pair",
            start.elapsed().as_secs_f64() * 1e6 / 8192.0
        );
    }
}
