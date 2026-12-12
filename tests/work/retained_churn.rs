//! Preparing retained scenery after unloading a region. Oversized structures stay outside the grid.
use super::{Fixture, Lights, record, scene};
use glam::{Mat4, Vec3};
use render_engine::world::InstanceId;
use serde_json::json;

const REMOVED: u32 = 1536;

fn population(f: &mut Fixture, gridded: u32, loose: u32) -> Vec<InstanceId> {
    let mut ids = Vec::new();
    for i in f.instances(gridded, gridded) {
        ids.push(f.world.add_instance(i));
    }
    for i in 0..loose {
        let p = Vec3::new((i % 64) as f32 * 24.0, 0.0, -20.0 - (i / 64) as f32 * 24.0);
        let mut structure = f.at(i, p);
        structure.world_from_local *= Mat4::from_scale(Vec3::splat(20.0));
        ids.push(f.world.add_instance(structure));
    }
    ids
}

fn region(f: &mut Fixture) -> Vec<InstanceId> {
    f.instances(REMOVED, 0)
        .into_iter()
        .map(|instance| f.world.add_instance(instance))
        .collect()
}

#[test]
fn rebuilding_a_grid_only_regroups_its_surviving_members() {
    let mut f = Fixture::new();
    let scene = scene(Lights::SunShadows);
    let mut samples = Vec::new();
    for gridded in [8, 128, 512] {
        for loose in [1, 128, 1024] {
            let kept = population(&mut f, gridded, loose);
            let removed = region(&mut f);
            let mut viewport = f.viewport();
            f.prepare(&mut viewport, &scene, &[]);
            for id in removed {
                f.world.remove_instance(id);
            }
            let work = f.prepare(&mut viewport, &scene, &[]);
            assert_eq!(work.instances, gridded + loose);
            record(
                "retained-grid-rebuild",
                json!({ "gridded": gridded, "loose": loose }),
                json!({ "regrouped": work.regrouped }),
            );
            samples.push((work.regrouped, gridded));
            for id in kept {
                f.world.remove_instance(id);
            }
        }
    }
    for (regrouped, survivors) in samples {
        assert_eq!(regrouped, survivors);
    }
}

#[test]
#[ignore = "release retained preparation and rendered frame benchmark"]
fn time_retained_grid_rebuild() {
    use std::{hint::black_box, time::Instant};
    let mut f = Fixture::new();
    let scene = scene(Lights::SunShadows);
    for loose in [0, 128, 4096] {
        let kept = population(&mut f, 128, loose);
        let mut viewport = f.viewport();
        let mut arrival = Vec::new();
        let mut churn = Vec::new();
        let mut steady = Vec::new();
        let mut frames = Vec::new();
        let mut settled = Vec::new();
        for trial in 0..48 {
            let start = Instant::now();
            let removed = region(&mut f);
            f.prepare(&mut viewport, &scene, &[]);
            let added = start.elapsed();
            let start = Instant::now();
            for id in removed {
                f.world.remove_instance(id);
            }
            if trial % 2 == 0 {
                let frame = f.gpu.render(&mut viewport, &f.world, &scene, &[]).unwrap();
                if trial >= 10 {
                    frames.push(start.elapsed());
                }
                black_box(frame.rgba);
                continue;
            }
            let work = f.prepare(&mut viewport, &scene, &[]);
            let elapsed = start.elapsed();
            assert_eq!(work.instances, 128 + loose);
            let start = Instant::now();
            black_box(f.prepare(&mut viewport, &scene, &[]));
            let idle = start.elapsed();
            if trial >= 10 {
                arrival.push(added);
                churn.push(elapsed);
                steady.push(idle);
            }
            // Sample several unchanged frames after the unload. Drain outside each CPU interval.
            let mut repeated = std::time::Duration::ZERO;
            for _ in 0..8 {
                let renderer = f.gpu.renderer();
                renderer.queue().submit([]);
                renderer
                    .device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                let start = Instant::now();
                black_box(f.prepare(&mut viewport, &scene, &[]));
                repeated += start.elapsed();
            }
            if trial >= 10 {
                settled.push(repeated / 8);
            }
        }
        frames.sort_unstable();
        arrival.sort_unstable();
        churn.sort_unstable();
        steady.sort_unstable();
        settled.sort_unstable();
        println!(
            "{loose} loose: arrival {:.1} µs, removal {:.1} µs, next {:.1} µs, settled {:.1} µs, unload frame {:.2} ms",
            arrival[9].as_secs_f64() * 1e6,
            churn[9].as_secs_f64() * 1e6,
            steady[9].as_secs_f64() * 1e6,
            settled[9].as_secs_f64() * 1e6,
            frames[9].as_secs_f64() * 1e3
        );
        for id in kept {
            f.world.remove_instance(id);
        }
    }
}
