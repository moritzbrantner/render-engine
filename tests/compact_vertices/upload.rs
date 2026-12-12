use super::*;
use std::time::Instant;

#[path = "../work/evidence.rs"]
mod evidence;

#[test]
fn compact_index_writes_use_the_selected_width_and_padding() {
    let Some(gpu) = gpu() else { return };
    let mut world = World::new(gpu.renderer());
    let mut samples = Vec::new();
    for indices in [3usize, 9, 99] {
        let mut bytes = Vec::new();
        for vertices in [65536, 65537] {
            let mesh = MeshData {
                positions: vec![Vec3::ZERO; vertices],
                normals: vec![Vec3::Y; vertices],
                indices: (0..indices).map(|i| (vertices - 1 - i) as u32).collect(),
                ..MeshData::default()
            };
            let before = world.work().upload_bytes;
            let id = world.add_compact_mesh(&mesh, QUANTUM).unwrap();
            bytes.push(world.work().upload_bytes - before - vertices as u64 * 16);
            world.remove_mesh(id);
        }
        evidence::record(
            "compact-index-writes",
            serde_json::json!({"indices":indices}),
            serde_json::json!({"narrow_bytes":bytes[0], "wide_bytes":bytes[1]}),
        );
        samples.push((indices, bytes));
    }
    for (indices, bytes) in samples {
        assert_eq!(
            bytes,
            [indices.next_multiple_of(2) as u64 * 2, indices as u64 * 4]
        );
    }
}

#[test]
#[ignore = "release CPU benchmark of public compact mesh uploads"]
fn time_compact_uploads() {
    let gpu = Headless::new().expect("a wgpu adapter for the upload benchmark");
    let mut world = World::new(gpu.renderer());
    for levels in [1, 3, 5] {
        let mut data = heightfield::build(8, levels, 0.5);
        coloured(&mut data);
        for clustered in [false, true] {
            let mut times = Vec::new();
            for trial in 0..27 {
                let start = Instant::now();
                let id = if clustered {
                    world.add_compact_cluster_mesh(&data, 1.0 / 256.0).unwrap()
                } else {
                    world.add_compact_mesh(&data.mesh, 1.0 / 256.0).unwrap()
                };
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                gpu.renderer().queue().submit([]);
                gpu.renderer()
                    .device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                world.remove_mesh(id);
                if trial >= 6 {
                    times.push(elapsed);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "vertices={} clustered={clustered} upload_us={:.2}",
                data.mesh.positions.len(),
                times[times.len() / 2]
            );
        }
    }
}
