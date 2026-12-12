//! Count calls to the depth sampler in the production WGSL march. The sampler returns a
//! controlled field for each invocation. tests/parallax.rs renders actual depth textures.
use super::record;
use glam::{Vec2, Vec3};
use render_engine::{
    headless::Headless,
    material::{ParallaxMappingMethod, parallax_hit},
    wgpu,
};
use serde_json::json;
use std::cell::Cell;

#[test]
fn parallax_reads_follow_the_hit_and_refinement() {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let (_, tail) = source.split_once("// parallax-hit-begin").unwrap();
    let (march, _) = tail.split_once("// parallax-hit-end").unwrap();
    let kernel = format!(
        "
        struct Material {{ parallax: vec4<f32> }}
        var<private> material: Material;
        var<private> field: f32;
        var<private> reads: u32;
        fn sample_depth_map(uv: vec2<f32>) -> f32 {{ reads++; return field; }}
        {march}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4<u32>>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
            let layers = array(7.0, 31.0, 127.0)[id.x];
            let steps = array(2u, 8u, 32u)[id.y];
            var counts: vec4<u32>;
            for (var k = 0u; k < 4u; k++) {{
                field = f32(k % 2u);
                material.parallax.w = f32(k / 2u);
                reads = 0u;
                _ = parallaxed_uv(0.1, layers, steps, vec2(0.4, 0.7), vec3(0.8660254, 0.0, -0.5));
                counts[k] = reads;
            }}
            results[id.y * 3u + id.x] = counts;
        }}"
    );
    let gpu = Headless::new().unwrap();
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("parallax read probe"),
        source: wgpu::ShaderSource::Wgsl(kernel.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 9 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(3, 3, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    wgpu::util::DownloadBuffer::read_buffer(device, &gpu.queue, &output.slice(..), move |bytes| {
        tx.send(bytes.unwrap()).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = rx.recv().unwrap();
    let rows: &[[u32; 4]] = bytemuck::cast_slice(&bytes);
    for (y, steps) in [2, 8, 32].into_iter().enumerate() {
        for (x, layers) in [7u32, 31, 127].into_iter().enumerate() {
            let counts = rows[3 * y + x];
            let [
                surface_occlusion,
                deep_occlusion,
                surface_relief,
                deep_relief,
            ] = counts;
            record(
                "parallax-wgsl",
                json!({"layers": layers, "steps": steps}),
                json!({ "surface_occlusion": surface_occlusion, "deep_occlusion": deep_occlusion,
                        "surface_relief": surface_relief, "deep_relief": deep_relief }),
            );
            for (index, count) in counts.into_iter().enumerate() {
                let method = if index < 2 {
                    ParallaxMappingMethod::Occlusion
                } else {
                    ParallaxMappingMethod::Relief { max_steps: steps }
                };
                let depth = (index % 2) as f32;
                let reads = Cell::new(0);
                let uv = Vec2::new(0.4, 0.7);
                let hit = parallax_hit(
                    |_| {
                        reads.set(reads.get() + 1);
                        depth
                    },
                    0.1,
                    layers as f32,
                    method,
                    uv,
                    Vec3::new(0.8660254, 0.0, -0.5),
                );
                assert_eq!(
                    count,
                    reads.get(),
                    "WGSL and Rust, {method:?} depth {depth}"
                );
                if depth == 0.0 {
                    assert_eq!(hit, (uv, 0.0));
                }
            }
            // |Vt.z| = 1/2, so the march takes (layers + 1)/2 steps through a depth of one.
            let initial_and_march = 1 + layers.div_ceil(2);
            assert_eq!(
                counts,
                [1, initial_and_march + 1, 1, initial_and_march + steps]
            );
        }
    }
}
