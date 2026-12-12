//! Count gust lattice hashes in the renderer's foliage displacement and check the bent tips.
use super::{probe, record};
use glam::Vec3;
use render_engine::wind::{FoliageWind, Wind, WindAttributes, displace};
use serde_json::json;

#[test]
fn only_gusting_foliage_samples_the_lattice() {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let section = |start, end| {
        source
            .split_once(start)
            .unwrap()
            .1
            .split_once(end)
            .unwrap()
            .0
    };
    let hashes = section("// sampling-hash-begin", "// sampling-hash-end")
        .replace("let h = pcg3d(", "hashes++; let h = pcg3d(");
    let gust = section("// wind-gust-begin", "// wind-gust-end");
    let start = source.find("const MATERIAL_WIND:").unwrap();
    let (bend, _) = source[start..].split_once("// ----").unwrap();
    let kernel = format!(
        "
        struct Frame {{ wind: vec4f, wind_gust: vec4f, disks: vec4f }}
        struct Material {{ flags: u32, wind: vec4f }}
        var<private> frame: Frame;
        var<private> material: Material;
        var<private> hashes: u32;
        {hashes}
        {gust}
        {bend}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let vertices = array(1u, 8u, 64u)[id.x];
            frame.wind = vec4f(1, 0, select(0.5, 0.0, id.y == 0u), select(0.6, 0.0, id.y == 1u));
            frame.wind_gust = vec4f(25, 6, 0, 0);
            frame.disks.z = 3.25;
            material.flags = MATERIAL_WIND;
            material.wind = vec4f(0.4, 2, 0, 0.04);
            var total = vec3f(0);
            for (var i = 0u; i < vertices; i++) {{
                let origin = vec3f(f32(i)*0.7, 0, f32(i)*-0.5);
                let world = origin + vec3f(0.1, 2, 0);
                total += wind_displace(world, origin, vec3f(0,1,0), vec4f(1), vec4f(0)) - world;
            }}
            results[id.x * 3u + id.y] = vec4u(hashes, bitcast<vec3u>(total));
        }}"
    );
    let rows = probe::run("foliage wind work", kernel, 3, 3);
    for (index, vertices) in [1, 8, 64].into_iter().enumerate() {
        let cases = &rows[index * 3..][..3];
        for (case, row) in cases.iter().enumerate() {
            let wind = Wind {
                strength: if case == 0 { 0.0 } else { 0.5 },
                gust_strength: if case == 1 { 0.0 } else { 0.6 },
                ..Wind::default()
            };
            let mut total = Vec3::ZERO;
            for i in 0..vertices {
                let origin = Vec3::new(i as f32 * 0.7, 0.0, i as f32 * -0.5);
                let world = origin + Vec3::new(0.1, 2.0, 0.0);
                total += displace(
                    &wind,
                    &FoliageWind::grass(2.0),
                    3.25,
                    world,
                    origin,
                    Vec3::Y,
                    WindAttributes::default(),
                ) - world;
            }
            let actual = Vec3::new(
                f32::from_bits(row[1]),
                f32::from_bits(row[2]),
                f32::from_bits(row[3]),
            );
            assert!(actual.abs_diff_eq(total, 1e-4), "{actual} vs {total}");
            assert_eq!(row[0], if case == 2 { vertices * 8 } else { 0 });
        }
        assert!(f32::from_bits(cases[1][1]) > 0.0);
        record(
            "foliage-wind-wgsl",
            json!({"vertices": vertices}),
            json!({
                "calm_hashes": cases[0][0], "steady_hashes": cases[1][0], "gusting_hashes": cases[2][0]
            }),
        );
    }
}
