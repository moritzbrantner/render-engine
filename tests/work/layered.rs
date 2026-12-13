//! Count the texture sample calls reached by the production layered material sampler.
//! In this compute harness the maps are solid swatches and screen derivatives are fixed.
use super::{probe, record};
use serde_json::json;
use std::fmt::Write;

struct Case {
    name: String,
    layers: [u32; 4],
    mask: [f32; 3],
    normals: u32,
    // Colour and normal reads per retained axis, then the red and tangent-space Z bytes.
    expected: [u32; 4],
}

fn kernel(cases: &[Case]) -> String {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let definition = |start: &str| {
        let text = &source[source.find(start).unwrap()..];
        &text[..text.find("\n}").unwrap() + 2]
    };
    let mut shader = String::new();
    for start in [
        "struct Material {",
        "struct VertexOut {",
        "struct MaterialSample {",
        "struct Instance {",
        "fn instance_normal_matrix(",
        "fn linear_part(",
        "fn uv_of(",
        "fn sampling_project(",
        "fn sampling_axes(",
        "fn surface_tangent(",
        // Hex-tiled layers (#550).
        "fn pcg3d(",
        "fn sampling_hash3(",
        "fn sampling_gain3(",
        "fn hex_turn(",
        "struct HexCell {",
        "fn hex_cell(",
    ] {
        writeln!(shader, "{}", definition(start)).unwrap();
    }
    shader.push_str(
        "var<private> instances: array<Instance,1>; var<private> material: Material;
        var<private> reads: vec2u;
        // The colour array's layer `l` is grey 32 + 64 l; the normal array (the depth map's slot,
        // 3) one constant normal.
        fn read_grad(map: u32, samp: u32, uv: vec2f, layer: u32, dx: vec2f, dy: vec2f) -> vec4f {
            if (map == 3u) { reads.y++; return vec4f(0.9,0.5,0.8,1.0); }
            reads.x++; return vec4f(f32(32u + 64u * layer) / 255.0);
        }
        fn read_mask(map: u32, samp: u32, uv: vec2f) -> vec4f { return vec4f(1.0); }
    ",
    );
    shader.push_str(
        source
            .lines()
            .find(|line| line.starts_with("const MATERIAL_UV1_SURFACE_MASK:"))
            .unwrap(),
    );
    for (i, name) in [
        "base_color",
        "emissive",
        "occlusion",
        "depth_map",
        "normal_map",
        "metallic_roughness",
        "wear_mask",
        "detail_normal",
        "surface_mask",
    ]
    .iter()
    .enumerate()
    {
        let map = if *name == "wear_mask" {
            "wear_mask".to_string()
        } else {
            format!("{name}_texture")
        };
        writeln!(shader, "const {map} = {i}u; const {name}_sampler = 0u;").unwrap();
    }
    let start = source.find("const MATERIAL_LAYERED:").unwrap();
    let end = source.find("fn layered_normal(").unwrap();
    shader.push_str(
        &source[start..end]
            .replace("texture_2d_array<f32>", "u32")
            .replace(": sampler", ": u32")
            .replace("textureSampleGrad(", "read_grad(")
            .replace("textureSample(", "read_mask(")
            .replace("dpdx(f.p)", "vec3f(0.01,0,0)")
            .replace("dpdy(f.p)", "vec3f(0,0.01,0)"),
    );
    shader.push_str(
        "@group(0) @binding(0) var<storage,read_write> result: array<vec4u>;
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        var v: VertexOut;
        v.normal = array(vec3f(1,0.01,0.02),vec3f(1,1,0.01),vec3f(1,1,1))[id.y % 3u];
        v.world = vec3f(f32(id.x),0.2,0.3); v.color = vec4f(1);
        material.base_color = vec4f(1); material.layered_projection = vec4f(1,0.05,0,0);
        for (var i = 0u; i < 8u; i++) { material.layered_layers[i] = vec4f(1,0,1,0); }
        for (var i = 0u; i < 3u; i++) { material.layered_cover[i].z = 1.0; }
        switch id.y / 3u {",
    );
    for (index, c) in cases.iter().enumerate() {
        let [a, b, d, e] = c.layers;
        let [r, g, blue] = c.mask;
        // The layer each is read as, 3 bits each; layers 4 to 7 absent, as themselves.
        let alias = c.layers.iter().enumerate().fold(0, |bits, (k, value)| {
            bits | ((c.layers.iter().position(|v| v == value).unwrap() as u32) << (3 * k))
        }) | (4..8).fold(0, |bits, k| bits | k << (3 * k));
        // Three overlay bits, world projection and the R/G/B mask channel codes; each layer's
        // colour is the array layer `layers` names.
        writeln!(
            shader,
            "case {index}u: {{ material.layered_index[0]=vec4u({a},{b},{d},{e});
            material.layered_mode=vec4u({}u,801u,0u,{alias}u);
            v.surface_mask=vec4f({r:?},{g:?},{blue:?},0); }}",
            1 | 7 << 16 | c.normals << 8
        )
        .unwrap();
    }
    shader.push_str("default: {} }
        let m = sample_material_layered(v);
        result[64u*id.y+id.x] = vec4u(reads, u32(round(m.base_color.r*255.0)), u32(round(m.Nt.z*255.0))); }");
    shader
}

#[test]
fn layered_texture_reads_follow_retained_layers_and_axes() {
    let fixtures: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../fixtures/layered/read-work.json")).unwrap();
    let cases: Vec<_> = fixtures
        .into_iter()
        .map(|mut c| Case {
            name: serde_json::from_value(c["name"].take()).unwrap(),
            layers: serde_json::from_value(c["layers"].take()).unwrap(),
            normals: serde_json::from_value(c["normals"].take()).unwrap(),
            mask: serde_json::from_value(c["mask"].take()).unwrap(),
            expected: serde_json::from_value(c["expected"].take()).unwrap(),
        })
        .collect();
    let rows = probe::run(
        "layered texture reads",
        kernel(&cases),
        64,
        3 * cases.len() as u32,
    );
    for axes in 1..=3 {
        for fragments in [1, 8, 64] {
            let mut reads = [0; 2];
            for (i, c) in cases.iter().enumerate() {
                let start = 64 * (3 * i + axes - 1);
                for row in &rows[start..start + fragments] {
                    let [colors, normals, red, z] = c.expected;
                    assert_eq!(
                        &row[..2],
                        &[colors * axes as u32, normals * axes as u32],
                        "{}",
                        c.name
                    );
                    assert!(
                        row[2].abs_diff(red) <= 1 && row[3].abs_diff(z) <= 1,
                        "{}: {row:?}",
                        c.name
                    );
                    reads[0] += row[0];
                    reads[1] += row[1];
                }
            }
            record(
                "layered-reads-wgsl",
                json!({"axes": axes,"fragments": fragments}),
                json!({"color_reads": reads[0], "normal_reads": reads[1]}),
            );
        }
    }
}
