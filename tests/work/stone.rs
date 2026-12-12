//! Count the lattice hashes executed by the stone material's production Worley function.
use super::{probe, record};
use serde_json::json;

#[test]
fn stone_worley_hashes_each_neighbour_once_per_texel() {
    let source = include_str!("../../examples/material_bench/stone.wgsl");
    let helpers =
        &source[source.find("fn clamp01(").unwrap()..source.find("struct Texel").unwrap()];
    let helpers = helpers.replacen("fn cell(", "fn hash_cell(", 1);
    let helpers = helpers.replace("sqrt(", "counted_sqrt(");
    let kernel = format!(
        "
        var<private> hashes: u32;
        var<private> roots: u32;
        fn counted_sqrt(value: f32) -> f32 {{
            roots++;
            return sqrt(value);
        }}
        fn cell(x: i32, y: i32, stream: u32) -> vec3u {{
            hashes++;
            return hash_cell(x, y, stream);
        }}
        {helpers}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let n = array(1u, 16u, 256u)[id.x];
            var peak = 0u;
            var peak_roots = 0u;
            var checksum = 0u;
            for (var i = 0u; i < n; i++) {{
                let before = hashes;
                let before_roots = roots;
                let w = worley(f32(i % 16u) / 16.0, f32(i / 16u) / 16.0, 6, 6, 0.8, 892u);
                checksum ^= w.id ^ bitcast<u32>(w.f1 + w.f2);
                peak_roots = max(peak_roots, roots - before_roots);
                peak = max(peak, hashes - before);
            }}
            results[id.x] = vec4u(hashes, peak, checksum, peak_roots);
        }}
    "
    );
    let rows = probe::run("stone Worley lattice", kernel, 3, 1);
    for (row, n) in rows.iter().zip([1, 16, 256]) {
        record(
            "stone-worley",
            json!({"texels": n}),
            json!({"cell_hashes": row[0], "peak_hashes_per_texel": row[1], "peak_square_roots_per_texel": row[3]}),
        );
        assert_eq!((row[0], row[1], row[3]), (9 * n, 9, 2));
    }
}
