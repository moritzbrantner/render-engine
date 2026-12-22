use super::*;
use glam::{Vec2, Vec4};
use render_engine::world::TextureId;

fn images(world: &mut World) -> [TextureId; 2] {
    [[255, 0, 0, 255], [0, 255, 0, 255]].map(|rgba| {
        world.add_texture(&TextureData {
            width: 1,
            height: 1,
            format: wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![rgba.to_vec()],
            sampler: Default::default(),
        })
    })
}

fn grid(quads: u32, runs: u32, cols: u32, images: [TextureId; 2]) -> Vec<OverlayQuad> {
    (0..quads)
        .map(|i| {
            let center = Vec2::new((i % cols * 4 + 2) as f32, (i / cols * 4 + 2) as f32);
            let image = images[((i * runs / quads) % 2) as usize];
            OverlayQuad::centered(center, Vec2::splat(4.0), Vec4::ONE)
                .rounded(1.0)
                .with_image(OverlayImage::whole(image))
        })
        .collect()
}

#[test]
fn overlay_upload_follows_quads_and_draws_follow_image_runs() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let images = images(&mut world);
    let mut view = Viewport::new(gpu.renderer(), 64, 64);
    let target = encode_target(&gpu, 64, 64);
    let mut scene = scene(Lights::None);
    let encode = |view: &mut Viewport, scene: &Scene| {
        gpu.renderer().prepare(view, &world, scene, &[]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let work = gpu
            .renderer()
            .encode(&mut encoder, view, &world, &target, None);
        gpu.queue.submit([encoder.finish()]);
        (view.work().upload_bytes, work.draws)
    };
    encode(&mut view, &scene);
    let empty = encode(&mut view, &scene);
    let mut largest = 0;
    for quads in [16, 64, 256] {
        for runs in [1, 4, 16] {
            scene.overlay = grid(quads, runs, 16, images);
            let (bytes, draws) = encode(&mut view, &scene);
            let uploaded = bytes - empty.0;
            assert_eq!(draws - empty.1, runs);
            largest = largest.max(uploaded.div_ceil(u64::from(quads)));
            record(
                "hud-overlay",
                json!({"quads":quads,"image_runs":runs}),
                json!({"upload_bytes":uploaded,"draws":draws-empty.1}),
            );
            let frame = gpu.render(&mut view, &world, &scene, &[]).unwrap();
            for i in 0..quads {
                let x = i % 16 * 4 + 2;
                let y = i / 16 * 4 + 2;
                let at = (4 * (y * frame.width + x)) as usize;
                let expected = if (i * runs / quads).is_multiple_of(2) {
                    [255, 0, 0]
                } else {
                    [0, 255, 0]
                };
                assert_eq!(
                    frame.rgba[at..at + 3],
                    expected,
                    "quad {i} of {quads}, {runs} runs"
                );
            }
        }
    }
    scene.overlay.clear();
    assert_eq!(encode(&mut view, &scene), empty);
    assert!(largest <= 60, "{largest} bytes per quad");
}

#[test]
fn overlay_writes_only_the_changed_span_and_rebuilds_after_growth() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let images = images(&mut world);
    let mut view = Viewport::new(gpu.renderer(), 64, 64);
    let mut scene = scene(Lights::None);
    let render = |view: &mut Viewport, scene: &Scene| {
        let frame = gpu.render(view, &world, scene, &[]).unwrap();
        (view.work().upload_bytes, frame.rgba)
    };
    render(&mut view, &scene);
    let (base, empty) = render(&mut view, &scene);
    scene.overlay = grid(4, 1, 16, images);
    let (initial, first) = render(&mut view, &scene);
    assert_eq!(initial - base, 4 * 60);
    assert_ne!(first, empty);
    let (steady, repeated) = render(&mut view, &scene);
    assert_eq!(steady, base);
    assert_eq!(repeated, first);

    // Crossing the initial 256-byte buffer size must restore the unchanged prefix.
    scene.overlay = grid(16, 1, 16, images);
    let (grown, full) = render(&mut view, &scene);
    assert_eq!(grown - base, 16 * 60);
    let centre = |x: usize| (2 * 64 + x) * 4;
    assert_eq!(full[centre(2)..centre(2) + 3], [255, 0, 0]);
    scene.overlay[8].image = Some(OverlayImage::whole(images[1]));
    let (rebound, green) = render(&mut view, &scene);
    assert_eq!(rebound, base);
    assert_eq!(green[centre(34)..centre(34) + 3], [0, 255, 0]);

    scene.overlay[8].color = Vec4::ZERO;
    let (one, hidden) = render(&mut view, &scene);
    assert_eq!(one - base, 60);
    assert_eq!(
        hidden[centre(34)..centre(34) + 4],
        empty[centre(34)..centre(34) + 4]
    );
    scene.overlay[1].corner_radius = 0.0;
    scene.overlay[4].image.as_mut().unwrap().uv_min.x = 0.25;
    assert_eq!(render(&mut view, &scene).0 - base, 4 * 60);
    scene.overlay.truncate(4);
    assert_eq!(render(&mut view, &scene).0, base);
    scene.overlay.clear();
    assert_eq!(render(&mut view, &scene), (base, empty));
    view.resize(gpu.renderer(), 128, 64);
    scene.overlay = grid(4, 1, 16, images);
    let (_, resized) = render(&mut view, &scene);
    let mut fresh = Viewport::new(gpu.renderer(), 128, 64);
    assert_eq!(resized, render(&mut fresh, &scene).1);
}

#[test]
#[ignore = "hardware GPU and CPU frame timing"]
fn time_overlay_frames() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let images = images(&mut world);
    let mut view = Viewport::new(gpu.renderer(), 256, 256);
    let mut scene = scene(Lights::None);
    for (quads, runs) in [(16, 4), (256, 1), (4096, 1), (4096, 256)] {
        scene.overlay = grid(quads, runs, 64, images);
        let samples = gpu
            .calibration_frames(&mut view, &world, &scene, &[], 101)
            .unwrap();
        let mut cpu: Vec<_> = samples.iter().map(|s| s.cpu_ms).collect();
        let mut device: Vec<_> = samples
            .iter()
            .map(|s| s.gpu_ms.expect("GPU timestamps"))
            .collect();
        cpu.sort_by(f32::total_cmp);
        device.sort_by(f32::total_cmp);
        println!(
            "quads={quads} runs={runs} cpu_us={:.2} gpu_us={:.2}",
            cpu[50] * 1000.,
            device[50] * 1000.
        );
    }
}
