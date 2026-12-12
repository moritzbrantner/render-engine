//! Texels from asset-tooling's version 2 CPU generator and kit height packing at commit
//! 2101a98d, from the 1024 and 2048 px maps checked by `web/materials/cpu-reference.ts`.
#[path = "../examples/material_bench/gpu_gen.rs"]
mod gpu_gen;

use render_engine::headless::Headless;
use serde_json::Value;

#[test]
fn the_stone_generator_matches_the_kit_texels_including_tile_edges() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let descriptor: Value =
        serde_json::from_str(include_str!("fixtures/procedural-stone/v2.json")).unwrap();
    let generator = gpu_gen::Generator::new(&gpu.device);
    for material in descriptor["materials"].as_array().unwrap() {
        let key = material["key"].as_str().unwrap();
        for (size, samples) in material["samples"].as_object().unwrap() {
            let size: u32 = size.parse().unwrap();
            let params = gpu_gen::params(&descriptor, key, size);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let maps = generator.generate(&gpu.device, &mut encoder, &params, None);
            let readbacks = [&maps.base_color, &maps.normal, &maps.orm].map(|texture| {
                gpu_gen::read_levels(&gpu.device, &mut encoder, texture, 0..1)
                    .pop()
                    .unwrap()
            });
            gpu.queue.submit([encoder.finish()]);
            let images =
                readbacks.map(|read| read.texels(&gpu_gen::read_buffer(&gpu.device, &read.buffer)));
            for sample in samples.as_array().unwrap() {
                let x = sample["xy"][0].as_u64().unwrap() as usize;
                let y = sample["xy"][1].as_u64().unwrap() as usize;
                let start = 4 * (y * size as usize + x);
                for (map, bytes) in images.iter().enumerate() {
                    for (channel, &actual) in bytes[start..start + 4].iter().enumerate() {
                        let expected = sample["rgba"][map][channel].as_u64().unwrap() as u8;
                        assert!(
                            actual.abs_diff(expected) <= 1,
                            "{key} ({x}, {y}) {} channel {channel}: {actual}, CPU {expected}",
                            gpu_gen::MAPS[map]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_map_comparison_preserves_rgb_precision_and_detects_height_alpha_errors() {
    let a = [10, 20, 30, 128, 40, 50, 60, 255];
    let b = [10, 20, 30, 132, 40, 50, 60, 255];
    let diff = gpu_gen::diff(&a, &b);
    assert_eq!(diff["max_abs"], 0);
    assert_eq!(diff["alpha_max_abs"], 4);
    assert_eq!(diff["alpha_mean_abs"], 2.0);
}
