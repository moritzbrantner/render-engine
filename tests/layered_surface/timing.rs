use super::*;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "release CPU benchmark"]
fn time_layer_samples() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let base = LayeredSurface::new(lib.limestone);
    let mut sparse = base;
    let mut full = limestone(&lib, WEATHERING[1]);
    let cover = &mut full.overlays[2].as_mut().unwrap().cover;
    cover.slope = Some(Slope {
        facing: 0.5,
        softness: 0.4,
    });
    cover.aspect = Some(Aspect {
        direction: Vec2::new(3.0, 4.0),
        facing: 0.3,
        softness: 0.2,
    });
    sparse.overlays[2] = full.overlays[2];
    let colors = lib.colors.map(|c| Vec3::from_array(c.map(srgb_to_linear)));
    let colors = [colors[0], colors[1], colors[2], colors[1]];
    let masks: Vec<_> = masks().into_iter().map(unit).collect();
    let normal = Vec3::new(0.6, 0.8, 0.0);
    for (slots, surface) in [(0, base), (4, sparse), (7, full)] {
        let mut times = Vec::new();
        let mut checksum = Vec3::ZERO;
        for batch in 0..17 {
            let start = Instant::now();
            let mut sum = Vec3::ZERO;
            for _ in 0..128 {
                for &m in &masks {
                    sum += black_box(&surface)
                        .shares(black_box(m), normal)
                        .color(colors, CAVITY);
                }
            }
            if batch >= 2 {
                times.push(start.elapsed());
            }
            checksum = black_box(sum);
        }
        times.sort_unstable();
        println!(
            "slots={slots} sample_ns={:.2} checksum={checksum}",
            times[7].as_secs_f64() * 1e9 / (128 * masks.len()) as f64
        );
    }
}
