//! Native cost of the quality profiles' budgets (#204) on `budget_scene/scene.rs`: per profile,
//! resolved on this device and applied (`ResolvedQuality::apply` and `apply_particles`), the
//! medians over 300 frames at 1280×720 of the GPU time (all passes, the particle simulation, the
//! shadow passes and the main pass) and of the CPU's particle step, `prepare`, `encode` plus
//! `finish` and `submit`, with the alive particles and the shadow views. Evidence, not a gate;
//! the browser's `budget_bench` (WebGPU) and `web/budget/webgl2.js` (WebGL 2) time the same scene.
//!
//! `cargo run --release --example budget_frame [-- --quality low|medium|high]`: one JSON line per
//! profile (all three by default), and each profile's frame in
//! `target/budget_frame/<profile>.native.png`.

#[path = "budget_scene/scene.rs"]
mod scene;

use render_engine::{
    headless::{COLOR_FORMAT, Headless},
    quality::QualityProfile,
    renderer::Viewport,
    wgpu,
    world::World,
};
use std::time::Instant;

const FRAMES: usize = 300;
const BATCH: usize = 64;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let profiles: Vec<QualityProfile> =
        match std::env::args().skip_while(|a| a != "--quality").nth(1) {
            Some(name) => {
                vec![QualityProfile::from_name(&name).expect("--quality low, medium or high")]
            }
            None => QualityProfile::ALL.to_vec(),
        };
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("timing target"),
        size: wgpu::Extent3d {
            width: scene::WIDTH,
            height: scene::HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    for profile in profiles {
        let mut world = World::new(renderer);
        let mut built = scene::build(&mut world);
        let resolved = profile.resolve(&renderer.capabilities());
        resolved.apply(&mut built);
        resolved.apply_particles(&mut world);
        let shadowed = |lights: &mut dyn Iterator<Item = bool>| lights.filter(|&s| s).count();
        let shadowed_points = shadowed(&mut built.point_lights.iter().map(|l| l.shadows.is_some()));
        let shadowed_spots = shadowed(&mut built.spot_lights.iter().map(|l| l.shadows.is_some()));
        let mut viewport = Viewport::new(renderer, scene::WIDTH, scene::HEIGHT);
        // The particles' steady state.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..(scene::WARM_SECONDS / scene::DT) as usize {
            world.step_particles(&mut encoder, scene::DT, None);
        }
        gpu.queue.submit([encoder.finish()]);

        let gpu_times = gpu
            .gpu_frame_times(
                &mut viewport,
                &mut world,
                &built,
                &[],
                FRAMES,
                Some(scene::DT),
            )
            .ok();
        let labels = viewport.pass_labels();
        let pass_ms = |label: &str| {
            gpu_times.as_ref().map(|t| {
                median(
                    t.passes
                        .iter()
                        .map(|p| {
                            p.iter()
                                .zip(&labels)
                                .filter(|(_, l)| **l == label)
                                .map(|(ms, _)| ms)
                                .sum()
                        })
                        .collect(),
                )
            })
        };
        let (shadow_ms, lit_ms) = (pass_ms("shadow"), pass_ms("lit"));
        let (total_ms, sim_ms) = gpu_times.as_ref().map_or((None, None), |t| {
            (
                Some(median(t.total.clone())),
                Some(median(t.particles.clone())),
            )
        });

        let (mut step, mut prepare, mut encode, mut submit) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for f in 0..FRAMES + BATCH {
            let t0 = Instant::now();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.step_particles(&mut encoder, scene::DT, None);
            let t1 = Instant::now();
            renderer.prepare(&mut viewport, &world, &built, &[]);
            let t2 = Instant::now();
            renderer.encode(&mut encoder, &viewport, &world, &view, None);
            let buffer = encoder.finish();
            let t3 = Instant::now();
            gpu.queue.submit([buffer]);
            let t4 = Instant::now();
            if f >= BATCH {
                for (v, (a, b)) in [
                    (&mut step, (t0, t1)),
                    (&mut prepare, (t1, t2)),
                    (&mut encode, (t2, t3)),
                    (&mut submit, (t3, t4)),
                ] {
                    v.push((b - a).as_secs_f64() * 1e3);
                }
            }
            if f % BATCH == BATCH - 1 {
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll");
            }
        }
        // What the profile looks like, for docs/quality-budgets.md.
        if let Ok(frame) = gpu.render(&mut viewport, &world, &built, &[]) {
            let dir = std::path::Path::new("target/budget_frame");
            std::fs::create_dir_all(dir).expect("target/budget_frame");
            image::save_buffer(
                dir.join(format!("{}.native.png", profile.name())),
                &frame.rgba,
                frame.width,
                frame.height,
                image::ExtendedColorType::Rgba8,
            )
            .expect("write the frame");
        }
        let alive: u32 = pollster::block_on(world.read_alive_particles())
            .iter()
            .map(|(_, n)| n)
            .sum();
        let ms = |v: Option<f64>| v.map_or("null".into(), |v| format!("{v:.3}"));
        println!(
            "{{\"backend\":\"native\",\"adapter\":\"{}\",\"quality\":\"{}\",\"degradations\":{},\"frames\":{FRAMES},\"gpuMs\":{},\"particleSimMs\":{},\"shadowMs\":{},\"litMs\":{},\"stepMs\":{:.3},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"submitMs\":{:.3},\"alive\":{alive},\"shadowedPointLights\":{shadowed_points},\"shadowedSpotLights\":{shadowed_spots},\"views\":{}}}",
            gpu.adapter.name,
            profile.name(),
            resolved.degradations.len(),
            ms(total_ms),
            ms(sim_ms),
            ms(shadow_ms),
            ms(lit_ms),
            median(step),
            median(prepare),
            median(encode),
            median(submit),
            viewport.work().views,
        );
    }
}
