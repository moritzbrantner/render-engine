//! CPU timing of the public grass tile streaming and residency queries.
use super::*;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "release CPU benchmark"]
fn time_streaming_storage() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&SPECIES);
    world.set_grass_scatter(&[]);
    let tile = resample(&tile(Vec2::ZERO, TileSplit::MainDiagonal, 0.0), 2);
    // Rotate how the remaining tiles are removed after punching alternate holes.
    for count in [64, 512, 4096] {
        let mut close_front = Vec::new();
        let mut trim_tail = Vec::new();
        let mut scattered = Vec::new();
        let mut reports = Vec::new();
        for round in 0..21 {
            let ids: Vec<_> = (0..count).map(|_| world.add_grass_tile(&tile)).collect();
            gpu.renderer().queue().submit([]);
            gpu.renderer()
                .device()
                .poll(render_engine::wgpu::PollType::wait_indefinitely())
                .unwrap();
            let bytes = world.grass_memory();
            for id in ids.iter().step_by(2) {
                world.remove_grass_tile(*id);
            }
            let start = Instant::now();
            for _ in 0..8192 {
                black_box(black_box(&world).grass_memory());
            }
            reports.push(start.elapsed().as_secs_f64() * 1e9 / 8192.0);
            // A coprime stride permutes the odd slots of these power-of-two workloads.
            let stride_order: Vec<_> = (0..count / 2)
                .map(|i| ids[2 * ((i * 73) % (count / 2)) + 1])
                .collect();
            let remaining = ids.iter().skip(1).step_by(2);
            let start = Instant::now();
            if round % 3 == 0 {
                for &id in remaining {
                    world.remove_grass_tile(id);
                }
                close_front.push(start.elapsed().as_secs_f64() * 1e9 / (count / 2) as f64);
            } else if round % 3 == 1 {
                for &id in remaining.rev() {
                    world.remove_grass_tile(id);
                }
                trim_tail.push(start.elapsed().as_secs_f64() * 1e9 / (count / 2) as f64);
            } else {
                for &id in &stride_order {
                    world.remove_grass_tile(id);
                }
                scattered.push(start.elapsed().as_secs_f64() * 1e9 / (count / 2) as f64);
            }
            assert_eq!(world.grass_memory(), bytes);
        }
        let median = |times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        };
        println!(
            "tiles={count} front_ns={:.2} tail_ns={:.2} mixed_ns={:.2} memory_ns={:.2}",
            median(&mut close_front),
            median(&mut trim_tail),
            median(&mut scattered),
            median(&mut reports)
        );
    }
}
