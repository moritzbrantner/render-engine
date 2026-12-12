use serde_json::{Value, json};

pub fn piece(count: usize) -> Value {
    let levels: Vec<_> = (0..count)
        .map(|i| {
            json!({"level": format!("lod{i}"), "variant": format!("v{i}"),
                       "minScreenSize": 1.0 / (i + 1) as f32,
                       "tiers": if i % 2 == 0 { &["high", "mid"][..] } else { &["high"] }})
        })
        .collect();
    let baked: Vec<_> = (0..count)
        .rev()
        .map(|i| json!({"level": format!("lod{i}"), "variant": format!("b{i}")}))
        .collect();
    json!({"key": "rock", "lodChain": {"boundingSphere": {"center": [0,0,0], "radius": 1},
           "levels": levels}, "lodBake": {"levels": baked}})
}
