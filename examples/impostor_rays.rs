//! CPU cost of selecting and sampling baked impostor frames and of refining a single frame.
//! Run with `cargo run --release --example impostor_rays`.
use glam::{UVec2, Vec2, Vec3};
use render_engine::impostor::{ImpostorLayout, OctahedralImpostor};
use std::{hint::black_box, time::Instant};

fn median_ns_per_ray(input_count: usize, mut project: impl FnMut() -> Vec2) -> f64 {
    let mut run = || {
        let start = Instant::now();
        black_box(project());
        start.elapsed().as_secs_f64() * 1e9 / input_count as f64
    };
    run();
    let mut times: Vec<_> = (0..15).map(|_| run()).collect();
    times.sort_by(f64::total_cmp);
    times[7]
}

fn selected_frames() {
    // Precompute camera rays independently of the atlas so every size sees the same workload.
    let center = Vec3::new(1.0, 2.0, -1.0);
    let inputs: Vec<_> = (0..4096)
        .map(|i| {
            let angle = i as f32 * 0.037;
            let view = Vec3::new(angle.cos(), 0.7 * (1.3 * angle).sin(), angle.sin()).normalize();
            let origin = center + Vec3::new((i % 31) as f32 / 31.0, 0.2, -0.5);
            let ray = (origin - (center + view * 8.0)).normalize();
            (view, origin, ray)
        })
        .collect();
    for layout in [ImpostorLayout::HemiOctahedral, ImpostorLayout::Octahedral] {
        for frames in [4, 15, 32] {
            let atlas = OctahedralImpostor::new(layout, frames, center, 2.0);
            let blended = median_ns_per_ray(inputs.len(), || {
                let mut sum = Vec2::ZERO;
                for &(view, origin, ray) in black_box(&inputs) {
                    for (frame, weight) in atlas.blend(view) {
                        sum += weight
                            * atlas.parallax_uv(frame, origin, ray, 32.0, 2, |uv| {
                                0.1 + uv.x * 0.5 + uv.y * 0.2
                            });
                    }
                }
                sum
            });
            let shadow = median_ns_per_ray(inputs.len(), || {
                let mut sum = Vec2::ZERO;
                for &(view, origin, ray) in black_box(&inputs) {
                    let frame = atlas.grid(view).round().as_uvec2();
                    let hit = atlas.ray_hit(origin, ray, atlas.frame_direction(frame), 0.0);
                    sum += atlas.frame_uv(frame, hit, 32.0);
                }
                sum
            });
            println!(
                "{}",
                serde_json::json!({
                    "layout": format!("{layout:?}"), "frames": frames,
                    "blended_ns_per_ray": blended, "shadow_ns_per_ray": shadow
                })
            );
        }
    }
}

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
        let ns_per_ray = median_ns_per_ray(inputs.len(), || {
            let mut sum = Vec2::ZERO;
            for &(frame, origin, ray) in black_box(&inputs) {
                sum += atlas.parallax_uv(frame, origin, ray, 32.0, steps, |uv| {
                    0.1 + uv.x * 0.5 + uv.y * 0.2
                });
            }
            sum
        });
        println!(
            "{}",
            serde_json::json!({"steps": steps, "ns_per_ray": ns_per_ray})
        );
    }
    selected_frames();
}
