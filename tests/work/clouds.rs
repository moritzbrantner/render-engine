//! Count lattice hashes in the renderer's cloud shader and compare its output with the CPU reference.
use super::{probe, record};
use glam::{Vec2, Vec3};
use render_engine::cloud_shadows::{CloudShadows, visibility};
use serde_json::json;

#[test]
fn cloud_work_follows_the_receivers_below_a_partial_layer() {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let start = source.find("const CLOUD_PERIOD:").unwrap();
    let end = source[start..].find("// ----").unwrap() + start;
    let clouds = &source[start..end];
    let hash = source
        .split_once("fn lowbias32(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let kernel = format!("
        struct Frame {{
            clouds: vec4f, cloud_cover: vec4f, cloud_drift: array<vec4f, 2>, direction_to_light: vec4f
        }}
        var<private> frame: Frame;
        var<private> hashes: u32;
        fn lowbias32(x: u32) -> u32 {{ hashes++; return lattice_hash(x); }}
        fn lattice_hash({hash}
        }}
        {clouds}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let n = array(1u, 8u, 64u)[id.x];
            let coverage = select(0.5, 1.0, id.y == 1u);
            frame.clouds = vec4f(100.0, 1.0 / 600.0, 0.75, 1.0);
            frame.cloud_cover = vec4f(coverage * 1.25 - 1.0, 4.0, coverage, 0.0);
            frame.direction_to_light = vec4f(0, 1, 0, 0);
            let y = array(0.0, 50.0, 100.0, 110.0)[id.y];
            var total = 0.0;
            for (var i = 0u; i < n; i++) {{
                total += cloud_shadow(vec3f(f32(i)*211.0, y, f32(i)*89.0));
            }}
            results[id.x * 4u + id.y] = vec4u(hashes, bitcast<u32>(total), 0u, 0u);
        }}");
    let rows = probe::run("cloud noise work", kernel, 3, 4);
    for (i, n) in [1, 8, 64].into_iter().enumerate() {
        let cases = &rows[i * 4..i * 4 + 4];
        record(
            "cloud-shadow-wgsl",
            json!({"receivers":n}),
            json!({
            "partial_hashes":cases[0][0], "overcast_hashes":cases[1][0],
            "layer_hashes":cases[2][0], "above_hashes":cases[3][0]}),
        );
        for (case, &y) in [0.0, 50.0, 100.0, 110.0].iter().enumerate() {
            let c = CloudShadows {
                height: 100.0,
                coverage: if case == 1 { 1.0 } else { 0.5 },
                softness: 0.25,
                shade: 0.75,
                velocity: Vec2::ZERO,
                ..Default::default()
            };
            let sum: f32 = (0..n)
                .map(|k| {
                    visibility(
                        &c,
                        Vec3::new(k as f32 * 211.0, y, k as f32 * 89.0),
                        Vec3::Y,
                        0.0,
                    )
                })
                .sum();
            assert!((f32::from_bits(cases[case][1]) - sum).abs() < 1e-4);
            assert_eq!(cases[case][0], if case == 0 { 12 * n } else { 0 });
        }
    }
}
