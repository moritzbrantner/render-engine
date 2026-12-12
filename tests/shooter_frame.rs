//! Shooter frames as scene fixtures (#105): each checked-in frame of moenarch-games/shooter,
//! built by `examples/shooter_frame`, renders on any adapter (lavapipe in CI) to a frame that is
//! not just the clear colour, and its weapon lights brighten it.

#[path = "../examples/shooter_frame/fixture.rs"]
mod fixture;

use render_engine::{headless::Headless, renderer::Viewport, world::World};

const WIDTH: u32 = 192;
const HEIGHT: u32 = 108;

fn brightness(rgba: &[u8]) -> u64 {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
        .sum()
}

#[test]
fn shooter_frames_render_and_their_lights_contribute() {
    let gpu = Headless::new().expect("a wgpu adapter");
    for (name, json) in fixture::FIXTURES {
        let mut world = World::new(gpu.renderer());
        let frame = fixture::build(&mut world, json, WIDTH as f32 / HEIGHT as f32);
        assert!(frame.instances > 0, "{name}: the frame has geometry");
        assert!(
            !frame.scene.point_lights.is_empty(),
            "{name}: the frame has weapon lights"
        );
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        let lit = gpu
            .render(&mut viewport, &world, &frame.scene, &[])
            .expect("frame");
        let first = &lit.rgba[..4];
        assert!(
            lit.rgba.as_chunks::<4>().0.iter().any(|p| p[..] != *first),
            "{name}: the frame is a single colour"
        );

        let mut dark = frame.scene.clone();
        dark.point_lights.clear();
        let unlit = gpu
            .render(&mut viewport, &world, &dark, &[])
            .expect("frame without point lights");
        let (with, without) = (brightness(&lit.rgba), brightness(&unlit.rgba));
        assert!(
            with > without,
            "{name}: point lights add no light ({with} vs {without})"
        );
    }
}

/// Replay native look changes on recorded game geometry. Count the transition frames that
/// actually ran SSAO so a dropped pass cannot masquerade as an improvement in frame time.
#[test]
#[ignore = "release shooter look-transition benchmark"]
fn time_shooter_ssao_look_changes() {
    use render_engine::renderer::{
        AmbientOcclusion, AmbientOcclusionDepth, AmbientOcclusionQuality,
    };
    use std::{hint::black_box, time::Instant};

    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    for (name, json) in fixture::FIXTURES {
        let mut world = World::new(r);
        let frame = fixture::build(&mut world, json, 16.0 / 9.0);
        let mut viewport = Viewport::new(r, 960, 540);
        let high = AmbientOcclusion {
            depth: AmbientOcclusionDepth::MainPass,
            ..AmbientOcclusion::DEFAULT
        };
        let low = AmbientOcclusion {
            quality: AmbientOcclusionQuality::Low,
            radius: 1.2,
            thickness: 0.4,
            ..high
        };
        // Compile both quality pipelines and populate the first look's depth.
        for settings in [low, high, high] {
            viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
            gpu.render(&mut viewport, &world, &frame.scene, &[])
                .unwrap();
        }
        let start = Instant::now();
        let mut ao_frames = 0;
        for i in 0..64 {
            let settings = if i / 8 % 2 == 0 { low } else { high };
            viewport.set_ambient_occlusion(r, Some(settings)).unwrap();
            black_box(
                gpu.render(&mut viewport, &world, &frame.scene, &[])
                    .unwrap(),
            );
            ao_frames += usize::from(viewport.pass_labels().contains(&"ssao"));
        }
        println!(
            "{name}: {:.3} ms/frame including readback, {ao_frames}/64 frames with SSAO",
            start.elapsed().as_secs_f64() * 1000.0 / 64.0
        );
    }
}
