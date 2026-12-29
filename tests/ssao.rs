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
        AmbientOcclusion, AmbientOcclusionDepth, AmbientOcclusionQuality,
        AmbientOcclusionUnsupported, Viewport, look_at, renderer_limits,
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
            up: Vec3::Y,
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
        previous_world_from_local: None,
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
    let v = look_at(cam.eye, cam.target, cam.up).transform_point3(Vec3::new(0.0, 0.0, 0.55));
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

    // A resize between requesting a look and preparing it must carry the latest request.
    let settings = AmbientOcclusion {
        thickness: 0.4,
        ..settings
    };
    viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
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

    // A window dragged almost shut: a target too small for five levels of depth still draws.
    viewport.resize(r, 12, 9);
    for depth in [
        AmbientOcclusionDepth::Prepass,
        AmbientOcclusionDepth::MainPass,
    ] {
        let small = AmbientOcclusion { depth, ..settings };
        viewport.set_ambient_occlusion(r, Some(small)).unwrap();
        for _ in 0..2 {
            let frame = render(&f, &mut viewport, &scene);
            assert_eq!((frame.width, frame.height), (12, 9));
        }
    }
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

/// The mean absolute difference per channel between two frames, and the share of pixels
/// differing by more than 8 levels in a channel.
fn difference(a: &Frame, b: &Frame) -> (f64, f64) {
    let (mut sum, mut moved) = (0u64, 0u64);
    for (pa, pb) in a.rgba.chunks(4).zip(b.rgba.chunks(4)) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap();
        sum += (0..3)
            .map(|c| u64::from(pa[c].abs_diff(pb[c])))
            .sum::<u64>();
        moved += u64::from(d > 8);
    }
    let pixels = (a.rgba.len() / 4) as f64;
    (sum as f64 / (pixels * 3.0), moved as f64 / pixels)
}

/// From the main pass's depth (#301): the first frame has no occlusion yet and no prepass is
/// drawn; from the second on, a still view darkens the contact as the prepass does.
#[test]
fn from_the_main_pass_depth_it_darkens_the_contact_from_the_second_frame() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let scene = scene(1.0, false);
    let plain = render(&f, &mut Viewport::new(r, SIZE.0, SIZE.1), &scene);
    let mut prepass = Viewport::new(r, SIZE.0, SIZE.1);
    prepass
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    let from_prepass = render(&f, &mut prepass, &scene);

    let settings = AmbientOcclusion {
        depth: AmbientOcclusionDepth::MainPass,
        ..AmbientOcclusion::default()
    };
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
    assert_eq!(
        render(&f, &mut viewport, &scene).rgba,
        plain.rgba,
        "the first frame has no depth to work from"
    );
    assert!(
        viewport
            .pass_labels()
            .iter()
            .all(|l| !l.starts_with("ssao")),
        "{:?}",
        viewport.pass_labels()
    );
    let occluded = render(&f, &mut viewport, &scene);
    let labels = viewport.pass_labels();
    assert!(!labels.contains(&"ssao prepass"), "{labels:?}");
    for label in ["ssao depth", "ssao", "ssao denoise"] {
        assert!(labels.contains(&label), "{label} in {labels:?}");
    }
    dump(&occluded, "main_pass_on");
    dump(&from_prepass, "prepass_on");

    let x = SIZE.0 / 2;
    let contact = contact_row(&plain);
    let (before, after) = (luma(&plain, x, contact), luma(&occluded, x, contact));
    assert!(
        after * 20 < before * 19,
        "the floor at the cube's foot darkens by more than 5 % (sRGB): {before} -> {after}"
    );
    for (x, y) in [(8, SIZE.1 - 8), (SIZE.0 - 8, SIZE.1 - 8)] {
        let (open_before, open_after) = (luma(&plain, x, y), luma(&occluded, x, y));
        assert!(
            open_after <= open_before && open_after * 20 > open_before * 19,
            "open floor at ({x}, {y}): {open_before} -> {open_after}"
        );
    }
    // The same occlusion as the prepass's, but along the cube's silhouette (sample 0 of the MSAA
    // depth against the prepass's pixel centres) and the frame's edges.
    let (mean, moved) = difference(&occluded, &from_prepass);
    assert!(
        mean < 0.5 && moved < 0.01,
        "against the prepass: {mean:.3} levels on average, {:.2} % of pixels move by more than 8",
        moved * 100.0
    );
    // No prepass targets, and the AO texture keeps the depth (8 bytes): depth chain 2 or 4
    // (five levels), noisy 2 or 4, AO 8, depth differences 4 bytes a pixel.
    let pixels = u64::from(SIZE.0 * SIZE.1);
    let bytes = viewport.memory().ambient_occlusion_texture_bytes;
    assert!(
        bytes >= pixels * 16 && bytes <= pixels * 22,
        "{bytes} bytes for {pixels} pixels"
    );
}

/// From the main pass's depth (#301), a moving camera reprojects the previous frame's occlusion:
/// after a sidestep the contact still darkens.
#[test]
fn from_the_main_pass_depth_it_follows_a_moving_camera() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let still = scene(1.0, false);
    let mut moved = still.clone();
    moved.camera.eye += Vec3::new(0.15, 0.0, 0.0);
    moved.camera.target += Vec3::new(0.15, 0.0, 0.0);
    let mut prepass = Viewport::new(r, SIZE.0, SIZE.1);
    prepass
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    let from_prepass = render(&f, &mut prepass, &moved);

    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    viewport
        .set_ambient_occlusion(
            r,
            Some(AmbientOcclusion {
                depth: AmbientOcclusionDepth::MainPass,
                ..AmbientOcclusion::default()
            }),
        )
        .unwrap();
    render(&f, &mut viewport, &still);
    let reprojected = render(&f, &mut viewport, &moved);
    dump(&reprojected, "main_pass_moved");
    let plain = render(&f, &mut Viewport::new(r, SIZE.0, SIZE.1), &moved);
    let (x, contact) = (SIZE.0 / 2, contact_row(&plain));
    let (before, after) = (luma(&plain, x, contact), luma(&reprojected, x, contact));
    assert!(
        after * 20 < before * 19,
        "the contact still darkens by more than 5 %: {before} -> {after}"
    );
    let (mean, share) = difference(&reprojected, &from_prepass);
    assert!(
        mean < 1.0 && share < 0.02,
        "against the prepass at the new view: {mean:.3} levels on average, {:.2} % of pixels move by more than 8",
        share * 100.0
    );
}

/// From the main pass's depth (#301), what a moving object uncovers takes the occlusion of the
/// surface beside it: without any for a frame, it shone out in the object's shape, a ghost behind
/// a running figure that temporal anti-aliasing then kept.
#[test]
fn from_the_main_pass_depth_a_moving_object_leaves_no_ghost() {
    let _serial = serial();
    let Some(mut f) = fixture() else { return };
    let r = f.gpu.renderer();
    // The cube in front of a wall, where the wall meets the floor.
    let mut wall = f.instances[0];
    wall.world_from_local = Mat4::from_scale_rotation_translation(
        Vec3::new(20.0, 6.0, 1.0),
        glam::Quat::IDENTITY,
        Vec3::new(0.0, 3.0, -2.0),
    );
    f.instances.push(wall);
    // Told apart from them by its colour: the light is even.
    f.instances[0].material = f.world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.6, 0.1, 0.1, 1.0),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    });
    let scene = scene(1.0, false);
    let prepass_view = |f: &Fixture| {
        let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
        viewport
            .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
            .unwrap();
        render(f, &mut viewport, &scene)
    };
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    viewport
        .set_ambient_occlusion(
            r,
            Some(AmbientOcclusion {
                depth: AmbientOcclusionDepth::MainPass,
                ..AmbientOcclusion::default()
            }),
        )
        .unwrap();
    let plain = |f: &Fixture| render(f, &mut Viewport::new(r, SIZE.0, SIZE.1), &scene);
    let covered = plain(&f);
    render(&f, &mut viewport, &scene);
    render(&f, &mut viewport, &scene);
    f.instances[0].world_from_local = Mat4::from_translation(Vec3::new(0.4, 0.5, 0.0));
    let uncovered = plain(&f);
    let actual = render(&f, &mut viewport, &scene);
    let expected = prepass_view(&f);
    dump(&actual, "main_pass_ghost");
    dump(&expected, "prepass_ghost");
    let cube = f.instances.remove(0);
    let empty = plain(&f);
    f.instances.insert(0, cube);

    // Where the cube was and is no more: how much lighter than the prepass's the wall and floor
    // are, against without any occlusion.
    let (mut pixels, mut lighter, mut none) = (0i64, 0i64, 0i64);
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            if luma(&covered, x, y) != luma(&empty, x, y)
                && luma(&uncovered, x, y) == luma(&empty, x, y)
            {
                let wanted = i64::from(luma(&expected, x, y));
                pixels += 1;
                lighter += i64::from(luma(&actual, x, y)) - wanted;
                none += i64::from(luma(&uncovered, x, y)) - wanted;
            }
        }
    }
    eprintln!("{pixels} pixels uncovered: {lighter} levels lighter, {none} without occlusion");
    assert!(pixels > 100, "the cube uncovers {pixels} pixels");
    assert!(
        lighter.abs() * 4 < none,
        "what the cube uncovers is {lighter} levels lighter, {none} without occlusion"
    );
}

fn ao_look(i: usize, depth: AmbientOcclusionDepth) -> AmbientOcclusion {
    if i.is_multiple_of(2) {
        AmbientOcclusion {
            depth,
            radius: 1.2,
            thickness: 0.4,
            ..AmbientOcclusion::DEFAULT
        }
    } else {
        AmbientOcclusion {
            depth,
            quality: AmbientOcclusionQuality::Low,
            ..AmbientOcclusion::DEFAULT
        }
    }
}

#[test]
fn edited_look_uses_the_same_depth_as_a_warmed_reference() {
    let _serial = serial();
    let Some(f) = fixture() else { return };
    let r = f.gpu.renderer();
    let still = scene(1.0, false);
    let mut moved = still.clone();
    moved.camera.eye.x += 0.25;
    moved.camera.target.x += 0.25;
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    for depth in [
        AmbientOcclusionDepth::Prepass,
        AmbientOcclusionDepth::MainPass,
    ] {
        viewport
            .set_ambient_occlusion(r, Some(ao_look(0, depth)))
            .unwrap();
        render(&f, &mut viewport, &still);
        for i in 1..=4 {
            let settings = ao_look(i, depth);
            let (last, now) = if i % 2 == 1 {
                (&still, &moved)
            } else {
                (&moved, &still)
            };
            let mut reference = Viewport::new(r, SIZE.0, SIZE.1);
            reference.set_ambient_occlusion(r, Some(settings)).unwrap();
            render(&f, &mut reference, last);
            // Preparing a camera that never draws must not make it the source of the depth.
            let mut skipped = still.clone();
            skipped.camera.eye.x += 3.0;
            r.prepare(&mut viewport, &f.world, &skipped, &f.instances);
            // Several menu/look edits can arrive before the next prepared frame.
            viewport
                .set_ambient_occlusion(
                    r,
                    Some(AmbientOcclusion {
                        radius: 2.0,
                        ..settings
                    }),
                )
                .unwrap();
            viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
            assert_eq!(viewport.ambient_occlusion(), Some(settings));
            let actual = render(&f, &mut viewport, now);
            let expected = render(&f, &mut reference, now);
            assert!(
                actual.rgba == expected.rgba,
                "history or settings lost on {depth:?} edit {i}"
            );
            assert!(viewport.pass_labels().contains(&"ssao"));
        }
    }
}

#[test]
#[ignore = "release viewport settings and frame benchmark"]
fn time_ssao_updates() {
    use std::{hint::black_box, time::Instant};
    let _serial = serial();
    let f = fixture().expect("benchmark needs an SSAO-capable GPU");
    let r = f.gpu.renderer();
    let scene = scene(1.0, false);
    for depth in [
        AmbientOcclusionDepth::Prepass,
        AmbientOcclusionDepth::MainPass,
    ] {
        let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
        for i in 0..3 {
            viewport
                .set_ambient_occlusion(r, Some(ao_look(i, depth)))
                .unwrap();
            black_box(render(&f, &mut viewport, &scene));
        }
        for kind in ["held", "radius", "quality"] {
            let start = Instant::now();
            for i in 0..256 {
                let mut settings = ao_look(0, depth);
                match kind {
                    "radius" => settings.radius += (i % 2) as f32 * 0.2,
                    "quality" => settings.quality = ao_look(i, depth).quality,
                    _ => {}
                }
                viewport
                    .set_ambient_occlusion(r, Some(black_box(settings)))
                    .unwrap();
                black_box(viewport.ambient_occlusion());
            }
            println!(
                "{depth:?} {kind} {:.3} us/update",
                start.elapsed().as_secs_f64() * 1e6 / 256.0
            );
        }
        let start = Instant::now();
        for i in 0..64 {
            // Eight frames per look include the transition and seven steady frames.
            viewport
                .set_ambient_occlusion(r, Some(ao_look(i / 8, depth)))
                .unwrap();
            black_box(render(&f, &mut viewport, &scene));
        }
        println!(
            "{depth:?} rendered {:.3} ms/frame",
            start.elapsed().as_secs_f64() * 1e3 / 64.0
        );
    }
}
