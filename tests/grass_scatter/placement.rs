//! Terrain sampler checks and CPU placement timings.
use super::*;

/// CPU placement from the public entry points, including collecting and releasing the rows.
#[test]
#[ignore = "release CPU benchmark"]
fn time_native_placement() {
    use std::{hint::black_box, time::Instant};

    fn time(label: &str, size: f32, repeats: u32, mut run: impl FnMut() -> usize) {
        let count = run();
        let mut times = [0.0; 9];
        for t in &mut times {
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(run());
            }
            *t = start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats);
        }
        times.sort_by(f64::total_cmp);
        println!("{label} side={size} rows={count} us={:.3}", times[4]);
    }

    let view = GrassView::HIGH;
    let levels = vec![
        ScatterLevel {
            parts: Vec::new(),
            distance: 18.0,
        },
        ScatterLevel {
            parts: Vec::new(),
            distance: 60.0,
        },
    ];
    let scatter_species = [
        ScatterSpecies::flowers(levels.clone(), 4.0),
        ScatterSpecies {
            channel: 1,
            ..ScatterSpecies::ferns(levels, 2.0)
        },
    ];
    for size in [8.0, 16.0, 32.0] {
        let mut ground = tile(Vec2::ZERO, true);
        ground.size = size;
        let eye = Vec3::new(size * 0.5, 1.7, size * 0.5);
        time("blades", size, 1, || {
            black_box(place(black_box(&ground), &GRASS, &view, eye)).len()
        });
        time("scatter", size, 16, || {
            black_box(scatter(
                black_box(&ground),
                &GRASS,
                &scatter_species,
                &view,
                eye,
            ))
            .len()
        });
        let plants = scatter(&ground, &GRASS, &scatter_species, &view, eye);
        time("scatter-levels", size, 256, || {
            black_box(&plants)
                .iter()
                .flat_map(Plant::draws)
                .map(black_box)
                .count()
        });
        ground.scatter.clear();
        time("no-scatter", size, 256, || {
            black_box(scatter(
                black_box(&ground),
                &GRASS,
                &scatter_species,
                &view,
                eye,
            ))
            .len()
        });
    }
}

#[test]
fn terrain_sampling_uses_the_same_cell_for_height_normal_and_ecology() {
    use glam::Vec4;
    let mut tile = GrassTile {
        origin: Vec2::new(-4.0, 3.0),
        size: 2.0,
        samples: 2,
        heights: vec![0.0, 2.0, 4.0, 8.0],
        coverage: vec![
            [255, 0, 0, 0],
            [0, 255, 0, 0],
            [0, 0, 255, 0],
            [0, 0, 0, 255],
        ],
        coverage_1: Vec::new(),
        scatter: vec![
            [0, 0, 0, 255],
            [0, 0, 255, 0],
            [0, 255, 0, 0],
            [255, 0, 0, 0],
        ],
        split: TileSplit::MainDiagonal,
    };
    let p = tile.origin + Vec2::new(0.5, 1.0);
    // Fraction (1/4, 1/2), weights in row-major corner order.
    let none = [0.0; 4];
    assert_eq!(
        tile.coverage_at(p),
        [[0.375, 0.125, 0.375, 0.125], none].concat()[..]
    );
    assert_eq!(tile.scatter_at(p), Vec4::new(0.125, 0.375, 0.125, 0.375));
    // Species 4 to 7 (#591) interpolate their own set the same way.
    tile.coverage_1 = tile.scatter.clone();
    assert_eq!(
        tile.coverage_at(p),
        [[0.375, 0.125, 0.375, 0.125], [0.125, 0.375, 0.125, 0.375]].concat()[..]
    );
    tile.coverage_1.clear();
    let normal = Vec3::new(-1.5, 1.0, -2.25).normalize();
    assert!(tile.normal_at(p).abs_diff_eq(normal, 1e-6));
    assert_eq!(tile.height_at(p), 3.0);
    tile.split = TileSplit::AntiDiagonal;
    assert_eq!(tile.height_at(p), 2.5);
    assert!(tile.normal_at(p).abs_diff_eq(normal, 1e-6));
    let beyond = tile.origin + Vec2::new(3.0, -1.0);
    assert_eq!(
        tile.coverage_at(beyond),
        [[0.0, 1.0, 0.0, 0.0], none].concat()[..]
    );
    assert_eq!(tile.scatter_at(beyond), Vec4::Z);
    tile.scatter.clear();
    assert_eq!(tile.scatter_at(p), Vec4::ZERO);
}

#[test]
fn empty_placement_still_validates_the_tile() {
    let mut ground = tile(Vec2::ZERO, false);
    ground.heights.pop();
    let view = GrassView::HIGH;
    assert!(std::panic::catch_unwind(|| place(&ground, &[], &view, Vec3::ZERO)).is_err());
    let plants = [ScatterSpecies::stones(Vec::new(), 1.0)];
    assert!(
        std::panic::catch_unwind(|| scatter(&ground, &[], &plants, &view, Vec3::ZERO)).is_err()
    );
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_ground_samples() {
    use std::{hint::black_box, time::Instant};

    let ground = tile(Vec2::ZERO, true);
    let points: Vec<_> = (0..4096)
        .map(|i| Vec2::new((i % 64) as f32 * 0.51, (i / 64) as f32 * 0.51))
        .collect();
    let mut batches = [0.0; 9];
    for batch in &mut batches {
        let start = Instant::now();
        for p in &points {
            let at = black_box(*p);
            black_box((
                ground.height_at(at),
                ground.normal_at(at),
                ground.coverage_at(at),
                ground.scatter_at(at),
            ));
        }
        *batch = start.elapsed().as_secs_f64() * 1e9 / points.len() as f64;
    }
    batches.sort_by(f64::total_cmp);
    println!(
        "height, normal, grass and scatter coverage: {:.2} ns/point",
        batches[4]
    );
}
