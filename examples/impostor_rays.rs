//! CPU cost of projecting one ray into a baked impostor frame at increasing refinement depths.
//! Run with `cargo run --release --example impostor_rays`.
use glam::{UVec2, Vec2, Vec3};
use render_engine::impostor::{ImpostorLayout, OctahedralImpostor};
use std::{hint::black_box, time::Instant};

fn main() {
    let atlas = OctahedralImpostor::new(ImpostorLayout::Octahedral, 16, Vec3::ZERO, 2.0);
    let inputs: Vec<_> = (0..4096)
        .map(|i| {
            let frame = UVec2::new(i % 16, i / 16 % 16);
            let view = atlas.frame_direction(frame);
            let origin = view * 0.3 + Vec3::new((i % 31) as f32 / 31.0, 0.2, -0.5);
            (frame, origin, (origin - view * 20.0).normalize())
        })
        .collect();
    for steps in [0, 2, 16, 32] {
        let run = || {
            let start = Instant::now();
            let mut sum = Vec2::ZERO;
            for &(frame, origin, ray) in black_box(&inputs) {
                sum += atlas.parallax_uv(frame, origin, ray, 32.0, steps, |uv| {
                    0.1 + uv.x * 0.5 + uv.y * 0.2
                });
            }
            black_box(sum);
            start.elapsed().as_secs_f64() * 1e9 / inputs.len() as f64
        };
        run();
        let mut times: Vec<_> = (0..15).map(|_| run()).collect();
        times.sort_by(f64::total_cmp);
        println!(
            "{}",
            serde_json::json!({"steps": steps, "ns_per_ray": times[7]})
        );
    }
}
