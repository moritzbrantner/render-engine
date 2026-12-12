//! Exercise the mist shader on progressively longer boxes and count slab tests and integrals.
use super::record;
use render_engine::{headless::Headless, wgpu};
use serde_json::json;

#[test]
fn mist_integration_work_is_bounded_along_the_ray() {
    let source = include_str!("../../src/shaders/lit.wgsl");
    let start = source.find("fn mist_slab(").unwrap();
    let end = source[start..].find("fn height_fog_depth_along(").unwrap() + start;
    let mist = source[start..end].replacen("fn mist_slab(", "fn intersect_box(", 1);
    // Count calls at the production mist_depth's two work sites. At zero falloff the
    // exponential height integral is exactly its interval length.
    let kernel = format!(
        "
        struct Frame {{ mist: array<vec4<f32>, 3> }}
        var<private> frame: Frame;
        var<private> slabs: u32;
        var<private> integrals: u32;
        fn mist_slab(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f, len: f32) -> vec2f {{
            slabs++;
            return intersect_box(o, d, lo, hi, len);
        }}
        fn exponential_height_integral(k: f32, h0: f32, h1: f32, len: f32) -> f32 {{
            integrals++;
            return len;
        }}
        {mist}
        @group(0) @binding(0) var<storage, read_write> results: array<vec4<u32>>;
        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3u) {{
            let metres = array(32.0, 256.0, 2048.0)[id.x];
            let edge = array(2.0, 4.0, 12.0, 2.0)[id.y];
            let y = array(2.0, 2.0, 5.0, 10.0)[id.y];
            frame.mist[0] = vec4f(-20.0, 0.0, -metres, 1.0);
            frame.mist[1] = vec4f(20.0, 4.0, 0.0, 0.0);
            frame.mist[2] = vec4f(0.0, edge, 0.0, 0.0);
            let depth = mist_depth(0u, vec3f(0.0, y, 0.0), vec3f(0, 0, -1), metres);
            results[4u * id.x + id.y] = vec4u(slabs, integrals, bitcast<u32>(depth), 0u);
        }}"
    );
    let gpu = Headless::new().unwrap();
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mist work probe"),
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
        size: 3 * 4 * 16,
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
        pass.dispatch_workgroups(3, 4, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    wgpu::util::DownloadBuffer::read_buffer(device, &gpu.queue, &output.slice(..), move |bytes| {
        tx.send(bytes.unwrap()).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = rx.recv().unwrap();
    let rows: &[[u32; 4]] = bytemuck::cast_slice(&bytes);
    for (i, metres) in [32, 256, 2048].into_iter().enumerate() {
        let cases = &rows[i * 4..i * 4 + 4];
        record(
            "mist-box-wgsl",
            json!({"metres": metres}),
            json!({
                "both_slabs": cases[0][0], "both_integrals": cases[0][1],
                "one_slabs": cases[1][0], "one_integrals": cases[1][1],
                "empty_slabs": cases[2][0], "empty_integrals": cases[2][1],
                "miss_slabs": cases[3][0], "miss_integrals": cases[3][1],
            }),
        );
        let length = metres as f32;
        for (row, (slabs, integrals, depth)) in cases.iter().zip([
            (2, 2, length - 2.0),
            (1, 1, (length - 2.0) / 2.0),
            (0, 0, 0.0),
            (1, 0, 0.0),
        ]) {
            assert_eq!(
                (row[0], row[1], f32::from_bits(row[2])),
                (slabs, integrals, depth)
            );
        }
    }
}
