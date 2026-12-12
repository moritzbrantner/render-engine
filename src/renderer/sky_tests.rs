//! Atmospheric transmission through the regular camera pass on both blending paths.
use super::{Msaa, Viewport, test_readback::hdr_pixels};
use crate::{headless::Headless, scene::*, world::World};
use glam::Vec3;

const DUAL: wgpu::Features = wgpu::Features::DUAL_SOURCE_BLENDING;

fn atmosphere() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::Y * 2.0,
            target: Vec3::Y * 2.0 - Vec3::Z,
            fov_y: 60f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        sun: Some(Sun {
            direction: Vec3::NEG_Y,
            color: Vec3::ONE,
            illuminance: 10000.0,
            shadows: None,
        }),
        sky: Some(Sky {
            environment_intensity: None,
            ..Sky::default()
        }),
        clear_color: Vec3::ZERO,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        time: 0.0,
        moon: None,
        environment: None,
        fog: None,
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: Default::default(),
        overlay: vec![],
    }
}

fn view(gpu: &Headless, size: u32) -> Viewport {
    let mut view = Viewport::new(gpu.renderer(), size, size);
    view.set_msaa(gpu.renderer(), Msaa::Off);
    view
}

fn transmission(gpu: &Headless) -> Vec<Vec3> {
    let world = World::new(gpu.renderer());
    let mut scene = atmosphere();
    let mut view = view(gpu, 64);
    let mut sample = |background| {
        scene.clear_color = background;
        gpu.render(&mut view, &world, &scene, &[]).unwrap();
        let pixels = hdr_pixels(gpu, &view);
        [4, 16, 24].map(|y| pixels[y * 64 + 32])
    };
    let black = sample(Vec3::ZERO);
    let white = sample(Vec3::ONE);
    // Subtract the same in-scattered daylight, leaving only the background's gain.
    assert!(black.iter().all(|c| c.min_element() > 0.0));
    white.into_iter().zip(black).map(|(w, b)| w - b).collect()
}

#[test]
fn single_source_sky_blends_with_mean_transmittance() {
    let fallback = Headless::without(DUAL).unwrap();
    let scalar = transmission(&fallback);
    for t in &scalar {
        assert!(t.min_element() > 0.0 && t.max_element() < 1.0, "{t:?}");
        assert!(t.max_element() - t.min_element() < 0.002, "{t:?}");
    }
    assert!(
        scalar[0].x > scalar[2].x + 0.05,
        "more attenuation at the horizon: {scalar:?}"
    );
    if fallback.adapter_features.contains(DUAL) {
        let gpu = Headless::new().unwrap();
        assert!(gpu.device.features().contains(DUAL));
        let rgb = transmission(&gpu);
        for (chromatic, grey) in rgb.iter().zip(scalar) {
            assert!(chromatic.x > chromatic.z + 0.02, "{chromatic:?}");
            let mean = chromatic.element_sum() / 3.0;
            assert!(
                grey.abs_diff_eq(Vec3::splat(mean), 0.002),
                "{grey:?} vs {chromatic:?}"
            );
        }
    }
}

/// Count the real sky draw alone after the renderer has populated its depth and lookup textures.
#[test]
fn single_source_sky_work_scales_with_pixels() {
    use super::bindings::{EncodeWork, TrackedPass};
    let gpu = Headless::without(DUAL).unwrap();
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
    {
        return;
    }
    let world = World::new(gpu.renderer());
    let scene = atmosphere();
    let query = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("sky fragment invocations"),
        ty: wgpu::QueryType::PipelineStatistics(
            wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS,
        ),
        count: 1,
    });
    let buffer = |usage| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    for size in [64, 128, 256] {
        let mut view = view(&gpu, size);
        gpu.render(&mut view, &world, &scene, &[]).unwrap();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut work = EncodeWork::default();
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("count sky blend"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view.targets.hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            let mut pass = TrackedPass::new(pass, &mut work);
            pass.raw().begin_pipeline_statistics_query(&query, 0);
            view.sky
                .as_ref()
                .unwrap()
                .draw(&mut pass, gpu.renderer().sky(), 1);
            pass.raw().end_pipeline_statistics_query();
        }
        encoder.resolve_query_set(&query, 0..1, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, 8);
        gpu.queue.submit([encoder.finish()]);
        let invocations = u64::from_le_bytes(gpu.read(read.slice(..)).unwrap().try_into().unwrap());
        let pixels = size * size;
        assert_eq!(work.draws, 1);
        assert!(invocations >= u64::from(pixels));
        crate::work_evidence::record(
            "sky-alpha-blend",
            serde_json::json!({"pixels": pixels}),
            serde_json::json!({"fragments": invocations, "draws": work.draws}),
        );
    }
}

fn time_pass(gpu: Headless) {
    let mut world = World::new(gpu.renderer());
    let scene = atmosphere();
    let mode = if gpu.device.features().contains(DUAL) {
        "dual"
    } else {
        "single"
    };
    for size in [64, 128, 256] {
        let mut view = view(&gpu, size);
        let times = gpu
            .gpu_frame_times(&mut view, &mut world, &scene, &[], 101, None)
            .unwrap();
        let sky = view
            .pass_labels()
            .iter()
            .position(|label| *label == "render sky")
            .unwrap();
        let mut samples: Vec<_> = times.passes.iter().map(|frame| frame[sky]).collect();
        samples.sort_by(f64::total_cmp);
        eprintln!(
            "{mode} {size} px, median sky blend {:.4} ms on {}",
            samples[samples.len() / 2],
            gpu.adapter.name
        );
    }
}

#[test]
#[ignore = "release GPU timing under scripts/gpu-timing.sh"]
fn time_sky_blend() {
    let gpu = Headless::new().unwrap();
    let dual = gpu.device.features().contains(DUAL);
    time_pass(gpu);
    if dual {
        time_pass(Headless::without(DUAL).unwrap());
    }
}
