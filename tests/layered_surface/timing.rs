use super::*;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "release CPU benchmark"]
fn time_layer_samples() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let base = LayeredSurface::new(lib.library, lib.limestone);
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
    let c = linear(&lib.colors);
    // In the shares' order: the grass overlay is the moss.
    let colors = [c[0], c[1], c[2], c[1]];
    let masks: Vec<_> = masks().into_iter().map(first).collect();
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
                        .color(&colors, CAVITY);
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

/// A consumer changes a layered material's roughness while keeping its textures resident.
#[test]
#[ignore = "release CPU benchmark"]
fn time_layer_material_update() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let full = limestone(&lib, WEATHERING[1]);
    let base = LayeredSurface::new(lib.library, lib.limestone);
    let sparse = LayeredSurface {
        overlays: overlays([None, None, full.overlays[2]]),
        ..base
    };
    for (slots, surface) in [(0, base), (4, sparse), (7, full)] {
        let materials = [0.3, 0.8].map(|roughness| {
            let mut surface = surface;
            surface.base.perceptual_roughness = roughness;
            StandardMaterial {
                layered: Some(surface),
                ..Default::default()
            }
        });
        let mut layer_times = Vec::new();
        for batch in 0..17 {
            let start = Instant::now();
            for _ in 0..8192 {
                black_box(black_box(&surface).layers());
            }
            if batch >= 2 {
                layer_times.push(start.elapsed());
            }
        }
        layer_times.sort_unstable();
        println!(
            "slots={slots} layers_ns={:.2}",
            layer_times[7].as_secs_f64() * 1e9 / 8192.
        );
        let id = world.add_material(&materials[0]);
        let before = world.work();
        let mut times = Vec::new();
        for batch in 0..17 {
            let start = Instant::now();
            for i in 0..512 {
                world.set_material(id, &materials[i % 2]);
            }
            let elapsed = start.elapsed();
            gpu.renderer().queue().submit([]);
            gpu.renderer()
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            if batch >= 2 {
                times.push(elapsed);
            }
        }
        let after = world.work();
        assert_eq!(after.material_rewrites - before.material_rewrites, 17 * 512);
        assert_eq!(after.material_builds, before.material_builds);
        times.sort_unstable();
        println!(
            "slots={slots} update_ns={:.2}",
            times[7].as_secs_f64() * 1e9 / 512.
        );
    }
}
