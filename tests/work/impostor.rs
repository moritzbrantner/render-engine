//! Run the lit shader's impostor projections with counted procedural atlas samples.
//! The returned coverage encodes the sampled UV so frame selection and ray hits are observable.
use super::{probe, record};
use glam::{Vec2, Vec3};
use render_engine::impostor::{ImpostorLayout, OctahedralImpostor};
use serde_json::json;

fn coverage(uv: Vec2) -> f32 {
    0.125 + 0.5 * uv.x + 0.25 * uv.y
}

fn depth(uv: Vec2) -> f32 {
    0.25 + 0.25 * uv.x + 0.125 * uv.y
}

#[test]
fn atlas_sampling_matches_the_reference_and_has_bounded_work() {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let section = |start: &str, end: &str| {
        let section = &source[source.find(start).unwrap()..];
        &section[..section.find(end).unwrap()]
    };
    let steps = section("const IMPOSTOR_STEPS:", ";");
    let grid = section("fn impostor_frame_direction(", "fn impostor_sphere(");
    let sample = section("fn impostor_uv(", "fn impostor_keeps(")
        .replace("textureSample(", "read_atlas(")
        .replace("textureDimensions(", "atlas_dimensions(");
    let kernel = format!("
        {steps};
        struct Material {{ impostor: vec4f, impostor_grid: vec4f }}
        struct Instance {{ world_from_local: mat4x4f }}
        var<private> instances: array<Instance,1>;
        var<private> material: Material;
        fn instance_normal_matrix(index: u32) -> mat3x3f {{
            return mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1));
        }}
        const base_color_texture = 0u; const normal_map_texture = 1u;
        const metallic_roughness_texture = 2u;
        const base_color_sampler = 0u; const normal_map_sampler = 0u;
        const metallic_roughness_sampler = 0u;
        var<private> reads: vec3u;
        fn atlas_dimensions(map: u32) -> vec2u {{ return vec2u(32u * u32(material.impostor_grid.x)); }}
        fn read_atlas(map: u32, samp: u32, uv: vec2f) -> vec4f {{
            reads[map]++;
            let alpha = select(0.125 + 0.5*uv.x + 0.25*uv.y, 0.25 + 0.25*uv.x + 0.125*uv.y, map == normal_map_texture);
            return vec4f(uv, 1.0, alpha);
        }}
        {grid}
        {sample}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4u>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let n = array(4.0,15.0,32.0)[id.x];
            material.impostor = vec4f(1.0, 2.0, -1.0, 2.0);
            material.impostor_grid = vec4f(n, f32(id.y / 6u), -1.0, 1.5);
            let dir = vec3f(0.7,-0.28,0.82);
            let origin = material.impostor.xyz + vec3f(0.6,0.3,-0.4);
            var viewer = vec4f(dir,0.0);
            if ((id.y / 3u) % 2u != 0u) {{ viewer = vec4f(material.impostor.xyz + dir*8.0, 1.0); }}
            var alpha: f32;
            if (id.y % 3u == 2u) {{ alpha = impostor_shadow_coverage(0u, origin, viewer); }}
            else {{ alpha = impostor_sample(0u, origin, viewer, id.y % 3u == 0u).color.a; }}
            results[3u * id.y + id.x] = vec4u(reads, bitcast<u32>(alpha));
        }}");
    let rows = probe::run("impostor atlas projection", kernel, 3, 12);
    for (x, frames) in [4, 15, 32].into_iter().enumerate() {
        let mut max_reads = [0; 3];
        for (layout_index, layout) in [ImpostorLayout::HemiOctahedral, ImpostorLayout::Octahedral]
            .into_iter()
            .enumerate()
        {
            let mut atlas = OctahedralImpostor::new(layout, frames, Vec3::new(1.0, 2.0, -1.0), 2.0);
            atlas.depth_range = Vec2::new(-1.0, 1.5);
            let dir = Vec3::new(0.7, -0.28, 0.82);
            let view = dir.normalize();
            let origin = atlas.center + Vec3::new(0.6, 0.3, -0.4);
            for (viewer, ray) in [-view, (origin - (atlas.center + dir * 8.0)).normalize()]
                .into_iter()
                .enumerate()
            {
                let lit: f32 = atlas
                    .blend(view)
                    .into_iter()
                    .map(|(frame, w)| {
                        w * coverage(atlas.parallax_uv(frame, origin, ray, 32.0, 2, depth))
                    })
                    .sum();
                let frame = atlas.grid(view).round().as_uvec2();
                let hit = atlas.ray_hit(origin, ray, atlas.frame_direction(frame), 0.0);
                let shadow = coverage(atlas.frame_uv(frame, hit, 32.0));
                for (path, expected) in [lit, lit, shadow].into_iter().enumerate() {
                    let row = rows[3 * (layout_index * 6 + viewer * 3 + path) + x];
                    assert!(
                        (f32::from_bits(row[3]) - expected).abs() < 1e-5,
                        "{layout:?}, {frames} frames, viewer {viewer}, path {path}"
                    );
                    assert_eq!(row[..3], [[3, 9, 3], [3, 6, 0], [1, 0, 0]][path]);
                    max_reads[path] = max_reads[path].max(row[..3].iter().sum::<u32>());
                }
            }
        }
        let [lit, coverage_only, shadow] = max_reads;
        record(
            "impostor-atlas-wgsl",
            json!({"frames":frames}),
            json!({"lit_reads":lit, "coverage_reads":coverage_only, "shadow_reads":shadow}),
        );
    }
}
