//! Screen-space ambient occlusion (#232): `Viewport::set_ambient_occlusion`. Off (the default),
//! and turned off again, the frame is unchanged; it darkens the ambient light where a cube meets
//! the floor and leaves open floor alone; it never touches direct light; its targets follow
//! resizes and render scales and are freed when it is turned off; and a device without R16Float
//! storage falls back to R32Float, one without either reports it unsupported.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{
        AmbientOcclusion, AmbientOcclusionQuality, AmbientOcclusionUnsupported, Viewport, look_at,
        renderer_limits,
    },
    scene::*,
    world::{Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (256, 144);

/// A grey cube on a grey floor, seen from above and in front, lit by `ambient` cd/m² of uniform
/// ambient light and, with `sun`, a sun from the upper left.
fn scene(ambient: f32, sun: bool) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.5, 4.0),
            target: Vec3::new(0.0, 0.3, 0.0),
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 0.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::ZERO,
        sun: sun.then(|| Sun {
            direction: Vec3::new(0.5, -1.0, -0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 1.5,
            shadows: None,
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: ambient,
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

struct Fixture {
    gpu: Headless,
    world: World,
    instances: Vec<Instance>,
}

/// One test at a time, as in `tests/bloom.rs`: run in parallel on their own devices, tests
/// stalled under machine load on the RTX 3060 Ti (#233).
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn fixture_on(gpu: Headless) -> Fixture {
    let mut world = World::new(gpu.renderer());
    let grey = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.6, 0.6, 0.6, 1.0),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    });
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(1.0))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let instance = |mesh, at| Instance {
        mesh,
        material: grey,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
    };
    Fixture {
        gpu,
        world,
        instances: vec![
            instance(cube, Vec3::new(0.0, 0.5, 0.0)),
            instance(ground, Vec3::ZERO),
        ],
    }
}

fn fixture() -> Option<Fixture> {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return None;
    };
    if let Err(e) = gpu.renderer().supports_ambient_occlusion() {
        eprintln!("skipped: {e}");
        return None;
    }
    Some(fixture_on(gpu))
}

fn render(f: &Fixture, viewport: &mut Viewport, scene: &Scene) -> Frame {
    f.gpu
        .render(viewport, &f.world, scene, &f.instances)
        .unwrap()
}

fn luma(frame: &Frame, x: u32, y: u32) -> u32 {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 3].iter().map(|&c| u32::from(c)).sum()
}

/// The row of the floor 5 cm in front of the cube's front face, on the centre column.
fn contact_row(frame: &Frame) -> u32 {
    let cam = scene(0.0, false).camera;
    let v = look_at(cam.eye, cam.target).transform_point3(Vec3::new(0.0, 0.0, 0.55));
    let ndc_y = v.y / -v.z / (cam.fov_y * 0.5).tan();
    ((1.0 - ndc_y) * 0.5 * frame.height as f32) as u32
}

/// Writes `frame` to `$SSAO_TEST_DUMP/<name>.png` when that is set, to look at.
fn dump(frame: &Frame, name: &str) {
    if let Ok(dir) = std::env::var("SSAO_TEST_DUMP") {
        image::save_buffer(
            format!("{dir}/{name}.png"),
            &frame.rgba,
            frame.width,
            frame.height,
            image::ExtendedColorType::Rgba8,
        )
        .unwrap();
    }
}

#[test]
fn off_leaves_the_frame_unchanged() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let scene = scene(1.0, true);
    let plain = render(&f, &mut Viewport::new(r, SIZE.0, SIZE.1), &scene);

    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    viewport.set_ambient_occlusion(r, None).unwrap();
    assert_eq!(render(&f, &mut viewport, &scene).rgba, plain.rgba);

    viewport
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    assert_ne!(
        render(&f, &mut viewport, &scene).rgba,
        plain.rgba,
        "ambient occlusion changes an ambient-lit frame"
    );
    viewport.set_ambient_occlusion(r, None).unwrap();
    assert_eq!(viewport.ambient_occlusion(), None);
    assert_eq!(viewport.memory().ambient_occlusion_texture_bytes, 0);
    assert_eq!(
        render(&f, &mut viewport, &scene).rgba,
        plain.rgba,
        "turned off again, the frame is the plain one"
    );
}

#[test]
fn it_darkens_the_contact_more_than_the_open_floor() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let scene = scene(1.0, false);
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    let plain = render(&f, &mut viewport, &scene);
    viewport
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    let occluded = render(&f, &mut viewport, &scene);
    dump(&plain, "contact_off");
    dump(&occluded, "contact_on");

    let x = SIZE.0 / 2;
    let contact = contact_row(&plain);
    let (before, after) = (luma(&plain, x, contact), luma(&occluded, x, contact));
    assert!(
        after * 20 < before * 19,
        "the floor at the cube's foot darkens by more than 5 % (sRGB): {before} -> {after}"
    );
    // Open floor in the near corners, far from the cube, darkens a little too, as in Bevy (its
    // visibility bitmask marks at least one sector wherever a horizon range is not empty), but
    // under 5 % and well below the contact.
    for (x, y) in [(8, SIZE.1 - 8), (SIZE.0 - 8, SIZE.1 - 8)] {
        let (open_before, open_after) = (luma(&plain, x, y), luma(&occluded, x, y));
        assert!(
            open_after <= open_before && open_after * 20 > open_before * 19,
            "open floor at ({x}, {y}): {open_before} -> {open_after}"
        );
        assert!(
            (before - after) * 2 > (open_before - open_after) * 3,
            "the contact ({before} -> {after}) darkens 1.5× the open floor ({open_before} -> {open_after})"
        );
    }
}

#[test]
fn direct_light_is_untouched() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    // Only the sun: no ambient light and no environment map for the occlusion to darken.
    let scene = scene(0.0, true);
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    let plain = render(&f, &mut viewport, &scene);
    viewport
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    assert_eq!(render(&f, &mut viewport, &scene).rgba, plain.rgba);
}

#[test]
fn targets_follow_the_render_size_and_report_their_memory() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let scene = scene(1.0, false);
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    let settings = AmbientOcclusion {
        quality: AmbientOcclusionQuality::Low,
        ..AmbientOcclusion::default()
    };
    viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
    assert_eq!(viewport.ambient_occlusion(), Some(settings));
    render(&f, &mut viewport, &scene);
    let labels = viewport.pass_labels();
    for label in ["ssao prepass", "ssao depth", "ssao", "ssao denoise"] {
        assert!(labels.contains(&label), "{label} in {labels:?}");
    }
    let at_full = viewport.memory().ambient_occlusion_texture_bytes;
    // Depth 4, normals 4, depth chain 2 or 4 (five levels), noisy and denoised 2 or 4, depth
    // differences 4 bytes a pixel.
    let pixels = u64::from(SIZE.0 * SIZE.1);
    assert!(
        at_full >= pixels * 18 && at_full <= pixels * 26,
        "{at_full} bytes for {pixels} pixels"
    );

    viewport.set_render_scale(r, 0.5);
    let frame = render(&f, &mut viewport, &scene);
    assert_eq!((frame.width, frame.height), SIZE);
    let at_half = viewport.memory().ambient_occlusion_texture_bytes;
    assert!(
        at_half * 3 < at_full && at_half * 5 > at_full,
        "a quarter of the pixels: {at_half} of {at_full}"
    );

    viewport.resize(r, 128, 72);
    viewport.set_render_scale(r, 1.0);
    render(&f, &mut viewport, &scene);
    assert_eq!(viewport.ambient_occlusion(), Some(settings));
    assert!(viewport.memory().ambient_occlusion_texture_bytes * 3 < at_full);
}

#[test]
fn the_depth_chain_falls_back_and_reports_unsupported_devices() {
    let _serial = serial();
    // Without the adapter's own format features R16Float cannot be a storage texture: the chain
    // is R32Float where that is filterable, and still darkens the contact.
    let Ok(gpu) = Headless::without(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    match gpu.renderer().supports_ambient_occlusion() {
        Err(AmbientOcclusionUnsupported::DepthFormat) => assert!(
            !gpu.adapter_features
                .contains(wgpu::Features::FLOAT32_FILTERABLE),
            "filterable R32Float is the fallback"
        ),
        Err(e) => eprintln!("skipped the fallback: {e}"),
        Ok(()) => {
            let f = fixture_on(gpu);
            let r = f.gpu.renderer();
            let scene = scene(1.0, false);
            let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
            let plain = render(&f, &mut viewport, &scene);
            viewport
                .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
                .unwrap();
            let occluded = render(&f, &mut viewport, &scene);
            let (x, y) = (SIZE.0 / 2, contact_row(&plain));
            assert!(luma(&occluded, x, y) * 20 < luma(&plain, x, y) * 19);
        }
    }

    let Ok(gpu) = Headless::without(
        wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | wgpu::Features::FLOAT32_FILTERABLE,
    ) else {
        return;
    };
    let r = gpu.renderer();
    let err = r.supports_ambient_occlusion().unwrap_err();
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    assert_eq!(
        viewport.set_ambient_occlusion(r, Some(AmbientOcclusion::default())),
        Err(err)
    );
    assert_eq!(viewport.ambient_occlusion(), None);
}

#[test]
fn limits_ask_for_the_storage_textures_where_the_adapter_has_them() {
    let adapter = |n| wgpu::Limits {
        max_storage_textures_per_shader_stage: n,
        ..wgpu::Limits::default()
    };
    assert_eq!(
        renderer_limits(&adapter(8)).max_storage_textures_per_shader_stage,
        5
    );
    assert_eq!(
        renderer_limits(&adapter(4)).max_storage_textures_per_shader_stage,
        4
    );
    let limits = renderer_limits(&adapter(8));
    assert_eq!(
        wgpu::Limits {
            max_storage_textures_per_shader_stage: 4,
            ..limits
        },
        wgpu::Limits::default()
    );
}
