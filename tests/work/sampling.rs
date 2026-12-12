//! CPU and shader projection of a repeating colour ramp and a constant tilted normal.
use glam::{Mat2, Vec2, Vec3};
use render_engine::material::sampling::{blend_weights, hash3, hex_weights, rotate_back, tri_grid};

fn reference(uv: Vec2, skip: f32) -> (Vec3, Vec3, u32) {
    let (bary, cells) = tri_grid(uv);
    let shares = hex_weights(bary, 0.6, 7.0, skip);
    let mut detail = Vec3::ZERO;
    let mut colors = [Vec3::ZERO; 3];
    let mut normals = [Vec3::ZERO; 3];
    let mut copies = 0;
    for (i, cell) in cells.into_iter().enumerate() {
        if shares[i] == 0.0 {
            continue;
        }
        let hash = hash3(cell, 7);
        let angle = hash.z * std::f32::consts::TAU;
        let p = Mat2::from_angle(angle) * uv + hash.truncate();
        colors[i] = (p - p.floor()).extend(0.25);
        detail[i] = colors[i].dot(Vec3::new(0.299, 0.587, 0.114));
        normals[i] = rotate_back(Vec3::new(0.4, -0.2, 1.0), angle);
        copies += 1;
    }
    let weights = blend_weights(shares, detail);
    let blend =
        |values: [Vec3; 3]| values[0] * weights.x + values[1] * weights.y + values[2] * weights.z;
    (blend(colors), blend(normals), copies)
}

#[test]
#[ignore = "release CPU timing"]
fn time_hex_projection_reference() {
    use std::{hint::black_box, time::Instant};

    let points: Vec<_> = (0..4096u32)
        .map(|i| Vec2::new((i % 64) as f32 * 0.115 - 2.1, (i / 64) as f32 * 0.115 - 2.1))
        .collect();
    for skip in [0.0, 0.001, 0.05] {
        let run = || {
            let start = Instant::now();
            let mut sum = Vec3::ZERO;
            let mut copies = 0;
            for &uv in black_box(&points) {
                let (color, normal, n) = reference(uv, black_box(skip));
                sum += color + normal;
                copies += n;
            }
            black_box(sum);
            (
                start.elapsed().as_secs_f64() * 1e9 / points.len() as f64,
                copies,
            )
        };
        let (_, copies) = run();
        let mut times = (0..15).map(|_| run().0).collect::<Vec<_>>();
        times.sort_by(f64::total_cmp);
        println!(
            "skip {skip}: {:.1} ns per projection, {:.3} retained copies",
            times[7],
            copies as f64 / points.len() as f64
        );
    }
}

/// Sample both triangles in cells on either side of the origin. At the default cutoff the
/// three sets of barycentric coordinates retain one, two and three copies respectively.
fn projection_uv(index: u32, retained: usize) -> Vec2 {
    let fraction = [
        Vec2::new(0.08, 0.05),
        Vec2::new(0.48, 0.04),
        Vec2::splat(1.0 / 3.0),
    ][retained - 1];
    let cell = Vec2::new((index % 8) as f32 - 4.0, (index / 8) as f32 - 4.0);
    let skew = cell
        + if index.is_multiple_of(2) {
            fraction
        } else {
            Vec2::ONE - fraction
        };
    let y = skew.y / 1.154_700_5;
    Vec2::new(skew.x + 0.577_350_3 * y, y) / 3.464_101_6
}

#[test]
fn hex_projection_reads_only_retained_copies() {
    use super::{probe, record};
    use serde_json::json;

    let source = include_str!("../../src/shaders/lit.wgsl");
    let section = |start: &str, end: &str| {
        let s = &source[source.find(start).unwrap()..];
        &s[..s.find(end).unwrap()]
    };
    let flags = source
        .lines()
        .filter(|l| l.starts_with("const MATERIAL_") || l.starts_with("const SAMPLING_"))
        .collect::<Vec<_>>()
        .join("\n");
    let hash = section("// sampling-hash-begin", "// sampling-hash-end")
        .replace("var v = v0", "hashes++; var v = v0");
    let maps = section("struct SampledMaps", "fn sampling_project(");
    // The emissive's slot is a 2D array (#549), read at layer 0.
    let projection = section("fn sampling_gain3(", "fn sampling_weights(")
        .replace(
            "emissive_sampler, uv, 0, dx, dy)",
            "emissive_sampler, uv, dx, dy)",
        )
        .replace("textureSampleGrad(", "read_map(");
    let kernel = format!("
        {flags}
        struct Material {{ flags: u32, uv_channels: u32, sampling_mode: vec4u, sampling: array<vec4f,3> }}
        var<private> material: Material;
        var<private> reads: u32;
        var<private> hashes: u32;
        const base_color_texture = 0u; const base_color_sampler = 0u;
        const normal_map_texture = 1u; const normal_map_sampler = 0u;
        const metallic_roughness_texture = 2u; const metallic_roughness_sampler = 0u;
        const emissive_texture = 3u; const emissive_sampler = 0u;
        const occlusion_texture = 4u; const occlusion_sampler = 0u;
        fn read_map(map: u32, samp: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {{
            reads++;
            if (map == normal_map_texture) {{ return vec4f(0.7,0.4,1.0,1.0); }}
            return vec4f(fract(uv), 0.25, 1.0);
        }}
        {hash}
        {maps}
        {projection}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let f = array(vec2f(0.08,0.05), vec2f(0.48,0.04), vec2f(1.0 / 3.0))[id.y % 3u];
            let cell = vec2f(f32(id.x % 8u) - 4.0, f32(id.x / 8u) - 4.0);
            let skew = cell + select(f, 1.0 - f, id.x % 2u != 0u);
            let y = skew.y / 1.1547005;
            let uv = vec2f(skew.x + 0.5773503*y, y) / 3.4641016;
            material.flags = MATERIAL_TEXTURE_FLAGS;
            material.sampling_mode = vec4u(SAMPLING_HEX, 7u, 0u, 0u);
            material.sampling[0] = vec4f(1.0, 1.0, 7.0, 0.6);
            material.sampling[1].x = 0.001;
            let maps = sampling_projection(uv,vec2f(0.01,0),vec2f(0,0.01),0u,id.y < 3u);
            results[id.y * 64u + id.x] = vec4u(hashes, reads, pack4x8unorm(maps.base),
                pack4x8unorm(vec4f(0.5 * maps.Nt + 0.5, 1.0)));
        }}");
    let rows = probe::run("hex projection work", kernel, 64, 6);
    for retained in 1..=3 {
        for projections in [1, 8, 64] {
            let mut hashes = 0;
            let mut base_reads = 0;
            let mut full_reads = 0;
            for x in 0..projections {
                let (color, normal, copies) = reference(projection_uv(x as u32, retained), 0.001);
                assert_eq!(copies, retained as u32);
                let base = rows[(retained - 1) * 64 + x];
                let full = rows[(retained + 2) * 64 + x];
                assert_eq!(
                    [base[0], full[0], base[1], full[1]],
                    [copies, copies, copies, 5 * copies]
                );
                hashes += full[0];
                base_reads += base[1];
                full_reads += full[1];
                let close = |packed: u32, expected: Vec3| {
                    let bytes = packed.to_le_bytes();
                    let actual =
                        Vec3::new(bytes[0] as f32, bytes[1] as f32, bytes[2] as f32) / 255.0;
                    assert!(
                        actual.abs_diff_eq(expected, 1.0 / 255.0),
                        "sample {x}: {actual} vs {expected}"
                    );
                };
                close(base[2], color);
                close(full[2], color);
                close(full[3], 0.5 * normal + 0.5);
            }
            record(
                "hex-projection-wgsl",
                json!({"copies":retained,"projections":projections}),
                json!({"hashes":hashes,"base_reads":base_reads,"full_reads":full_reads}),
            );
        }
    }
}
