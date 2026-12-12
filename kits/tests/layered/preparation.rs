use super::*;
use render_engine::layered::LayeredSurface;
use serde_json::{Value, json};
use std::{collections::HashMap, hint::black_box, time::Instant};

#[path = "../../../tests/work/evidence.rs"]
mod evidence;

type ResidentKit = Kit<HashMap<String, Vec<u8>>>;

// All kits share the same library bytes. Only their immutable descriptors differ.
fn resident(presets: usize) -> ResidentKit {
    let source = kit();
    let mut files = HashMap::new();
    for path in ["manifest.json", "attachments/descriptor.json"]
        .map(str::to_owned)
        .into_iter()
        .chain(
            source
                .keys()
                .flat_map(|key| source.files_of(key, "default")),
        )
    {
        files.insert(path.clone(), source.read(&path).unwrap().into_owned());
    }
    let bytes = files.get_mut("attachments/descriptor.json").unwrap();
    let mut descriptor: Value = serde_json::from_slice(bytes).unwrap();
    let weather = descriptor["surface"]["weathering"].as_object_mut().unwrap();
    for i in weather.len()..presets {
        weather.insert(i.to_string(), json!({"moss": 0.1, "cavity": 0.5}));
    }
    weather.get_mut("heavy").unwrap()["cavity"] = json!(presets as f32 / 256.0);
    *bytes = serde_json::to_vec(&descriptor).unwrap();
    Kit::open(files).unwrap()
}

fn prepare(
    loader: &mut Loader,
    world: &mut World,
    kit: &ResidentKit,
    name: &str,
) -> LayeredSurface {
    loader.layered_surface(world, kit, name).unwrap().unwrap()
}

#[test]
fn warm_weathering_work_is_independent_of_unused_presets() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut loader = Loader::default();
    let mut observations = Vec::new();
    let mut previous_base = None;
    for presets in [3, 24, 192] {
        let kit = resident(presets);
        let first = prepare(&mut loader, &mut world, &kit, "heavy");
        let mut copy = kit.surface_block().unwrap();
        copy.weathering.clear();
        assert_eq!(kit.surface_block().unwrap().weathering.len(), presets);
        // Each kit uploads its own library.
        assert_ne!(previous_base, Some(first.library.colors));
        previous_base = Some(first.library.colors);
        let textures = loader.texture_count();
        for switches in [1, 8, 64] {
            let allocation = allocation_counter::measure(|| {
                for i in 0..switches {
                    let name = ["heavy", "light"][i % 2];
                    let s = prepare(&mut loader, &mut world, &kit, name);
                    assert_eq!(s.base, first.base);
                    assert_eq!(
                        s.cavity.unwrap().strength,
                        if i % 2 == 0 {
                            presets as f32 / 256.0
                        } else {
                            0.6
                        }
                    );
                    assert_eq!(s.overlays[2].unwrap().layer, s.overlays[0].unwrap().layer);
                }
            });
            assert_eq!(loader.texture_count(), textures);
            evidence::record(
                "kit-layered-weathering",
                json!({"presets":presets,"switches":switches}),
                json!({"allocated_bytes":allocation.bytes_total}),
            );
            observations.push(allocation.bytes_total / switches as u64);
        }
    }
    assert!(
        observations.iter().all(|n| *n == observations[0]),
        "{observations:?}"
    );
}

// Median elapsed CPU time per call over eleven batches of 96 calls.
fn median_ns(mut run: impl FnMut(usize)) -> u128 {
    let mut times = [0; 11];
    for t in &mut times {
        let start = Instant::now();
        for i in 0..96 {
            run(i);
        }
        *t = start.elapsed().as_nanos() / 96;
    }
    times.sort_unstable();
    times[5]
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_owned_surface_block() {
    for presets in [3, 24, 192] {
        let kit = resident(presets);
        let ns = median_ns(|_| {
            let block = black_box(&kit).surface_block().unwrap();
            assert_eq!(block.base(), Some("limestone"));
            assert_eq!(block.channel("soil"), Some(Channel::R));
            black_box(block);
        });
        println!("{presets} presets, {ns} ns per owned surface block");
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_layered_kit_preparation() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    for presets in [3, 24, 192] {
        let kit = resident(presets);
        let mut loader = Loader::default();
        let mut model = loader
            .model(&mut world, &kit, "fixture.kit.stone", "default")
            .unwrap();
        let material = kit.surface_block().unwrap().material;
        prepare(&mut loader, &mut world, &kit, "heavy");
        let ns = median_ns(|i| {
            let name = ["light", "medium", "heavy"][i % 3];
            let surface = prepare(&mut loader, &mut world, &kit, black_box(name));
            model.set_layered(&mut world, &material, surface);
        });
        assert_eq!(
            model.parts[0]
                .standard
                .layered
                .unwrap()
                .cavity
                .unwrap()
                .strength,
            presets as f32 / 256.0
        );
        println!("{presets} presets, {ns} ns per prepare and apply");
    }
}
