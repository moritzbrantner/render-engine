//! CPU and shader projection of a repeating colour ramp and a constant tilted normal.
use glam::{Mat2, Vec2, Vec3};
use render_engine::material::sampling::{blend_weights, hash3, hex_weights, rotate_back, tri_grid};

fn reference(uv: Vec2, skip: f32) -> (Vec3, Vec3, u32) {
    let (bary, cells) = tri_grid(uv);
    let shares = hex_weights(bary, 0.6, 7.0, skip);
    let mut detail = Vec3::ZERO;
    let mut colors = [Vec3::ZERO; 3];
    let mut normals = [Vec3::ZERO; 3];
    let mut copies = 0;
    for (i, cell) in cells.into_iter().enumerate() {
        if shares[i] == 0.0 {
            continue;
        }
        let hash = hash3(cell, 7);
        let angle = hash.z * std::f32::consts::TAU;
        let p = Mat2::from_angle(angle) * uv + hash.truncate();
        colors[i] = (p - p.floor()).extend(0.25);
        detail[i] = colors[i].dot(Vec3::new(0.299, 0.587, 0.114));
        normals[i] = rotate_back(Vec3::new(0.4, -0.2, 1.0), angle);
        copies += 1;
    }
    let weights = blend_weights(shares, detail);
    let blend =
        |values: [Vec3; 3]| values[0] * weights.x + values[1] * weights.y + values[2] * weights.z;
    (blend(colors), blend(normals), copies)
}

#[test]
#[ignore = "release CPU timing"]
fn time_hex_projection_reference() {
    use std::{hint::black_box, time::Instant};

    let points: Vec<_> = (0..4096u32)
        .map(|i| Vec2::new((i % 64) as f32 * 0.115 - 2.1, (i / 64) as f32 * 0.115 - 2.1))
        .collect();
    for skip in [0.0, 0.001, 0.05] {
        let run = || {
            let start = Instant::now();
            let mut sum = Vec3::ZERO;
            let mut copies = 0;
            for &uv in black_box(&points) {
                let (color, normal, n) = reference(uv, black_box(skip));
                sum += color + normal;
                copies += n;
            }
            black_box(sum);
            (
                start.elapsed().as_secs_f64() * 1e9 / points.len() as f64,
                copies,
            )
        };
        let (_, copies) = run();
        let mut times = (0..15).map(|_| run().0).collect::<Vec<_>>();
        times.sort_by(f64::total_cmp);
        println!(
            "skip {skip}: {:.1} ns per projection, {:.3} retained copies",
            times[7],
            copies as f64 / points.len() as f64
        );
    }
}
