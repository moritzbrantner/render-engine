use render_engine_kits::Kit;
use serde_json::{Value, json};
use std::{collections::HashMap, hint::black_box, time::Instant};

fn kit(keys: impl Iterator<Item = String>) -> Kit<HashMap<String, Vec<u8>>> {
    let assets: Vec<_> = keys
        .map(|key| json!({"key": key, "variant": "default", "path": "model.gltf"}))
        .collect();
    Kit::open(HashMap::from([(
        "manifest.json".into(),
        serde_json::to_vec(&json!({"assets": assets})).unwrap(),
    )]))
    .unwrap()
}

#[test]
fn selects_numeric_individuals_in_order() {
    let cases: Value = serde_json::from_str(include_str!("fixtures/individuals.json")).unwrap();
    let kit = kit(cases["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap().to_owned()));
    assert_eq!(json!(kit.individuals("oak")), cases["native"]);
    assert_eq!(kit.individuals("oak-2"), ["oak-2", "oak-2-4"]);
    assert_eq!(kit.individuals("pine"), ["pine-2"]);
    assert!(kit.individuals("absent").is_empty());
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_individuals() {
    for unrelated in [16, 256, 4096] {
        let keys = (0..unrelated)
            .map(|i| format!("other-{i}"))
            .chain((1..=8).rev().map(|i| format!("oak-{i}")));
        let kit = kit(keys);
        let mut times = Vec::new();
        for trial in 0..18 {
            let start = Instant::now();
            for _ in 0..256 {
                let found = black_box(&kit).individuals(black_box("oak"));
                assert_eq!(black_box(found).len(), 8);
            }
            if trial >= 7 {
                times.push(start.elapsed().as_secs_f64() * 1e9 / 256.0);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("unrelated={unrelated} ns={:.2}", times[5]);
    }
}
