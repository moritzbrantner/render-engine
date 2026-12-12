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
