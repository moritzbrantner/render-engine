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

/// Independent root triangles give the two storage tables exactly one row per triangle.
fn roots(count: u32) -> ClusterMeshData {
    use render_engine::virtual_geometry::{Cluster, LodBounds};
    ClusterMeshData {
        mesh: MeshData {
            positions: vec![Vec3::ZERO, Vec3::Z, Vec3::X],
            normals: vec![Vec3::Y; 3],
            indices: (0..count).flat_map(|_| [0, 1, 2]).collect(),
            ..MeshData::default()
        },
        clusters: (0..count)
            .map(|i| Cluster {
                indices: 3 * i..3 * i + 3,
                group: i,
                lod: LodBounds {
                    center: Vec3::ZERO,
                    radius: 1.0,
                    error: 0.0,
                },
                parent: None,
            })
            .collect(),
    }
}

#[test]
fn streamed_cluster_table_writes_include_growth_and_reuse_the_tail() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut samples = Vec::new();
    for count in [4u32, 16, 64] {
        let mut world = World::new(gpu.renderer());
        world.add_compact_cluster_mesh(&roots(1), QUANTUM).unwrap();
        let upload = |world: &mut World, n| {
            let before = world.work().upload_bytes;
            let id = world.add_compact_cluster_mesh(&roots(n), QUANTUM).unwrap();
            // The new compact mesh uses three 16-byte vertices and padded 16-bit indices.
            let mesh_bytes = 3 * 16 + u64::from((3 * n).next_multiple_of(2)) * 2;
            (id, world.work().upload_bytes - before - mesh_bytes)
        };
        let (temporary, growth_bytes) = upload(&mut world, count);
        world.remove_mesh(temporary);
        let (_, replacement_bytes) = upload(&mut world, count + 1);
        // 32 bytes per group and 16 per cluster. Growing copies the still-live anchor.
        let incoming = u64::from(count + 1) * 48;
        let recopied = replacement_bytes.checked_sub(incoming).unwrap();
        evidence::record(
            "streamed-cluster-tables",
            serde_json::json!({"rows":count}),
            serde_json::json!({"growth_bytes":growth_bytes, "replacement_recopied_bytes":recopied}),
        );
        samples.push((growth_bytes, incoming, recopied));
    }
    for (growth, expected, recopied) in samples {
        assert_eq!(
            growth, expected,
            "buffer growth must count the surviving rows"
        );
        assert_eq!(
            recopied, 0,
            "a larger replacement fits in the resident capacity"
        );
    }
}

#[test]
#[ignore = "release CPU and queue benchmark of streamed cluster replacements"]
fn time_streamed_cluster_replacements() {
    let gpu = Headless::new().expect("a wgpu adapter");
    for count in [4, 16, 64] {
        let variants = [roots(count), roots(count + 1), roots(count * 2 + 1)];
        let mut world = World::new(gpu.renderer());
        let anchor = world.add_compact_cluster_mesh(&roots(1), QUANTUM).unwrap();
        let mut active = world
            .add_compact_cluster_mesh(&variants[0], QUANTUM)
            .unwrap();
        let start = Instant::now();
        for frame in 0..180 {
            // valley_route acquires the next hierarchy before releasing the old one.
            let next = world
                .add_compact_cluster_mesh(&variants[(frame + 1) % 3], QUANTUM)
                .unwrap();
            world.remove_mesh(active);
            active = next;
            gpu.queue.submit([]);
        }
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        println!(
            "rows={count} {:.2} us/swap including submission and final wait",
            start.elapsed().as_secs_f64() * 1e6 / 180.
        );
        world.remove_mesh(active);
        world.remove_mesh(anchor);
    }
}
