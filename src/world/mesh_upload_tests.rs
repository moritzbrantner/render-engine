use super::*;
use std::hint::black_box;

fn weighted_mesh(vertices: usize, active: usize) -> MeshData {
    let mut mesh = MeshData::default();
    for i in 0..vertices {
        let j = i % active;
        let joint = |k| (u16::MAX as usize - (j + k) % active * 73) as u16;
        mesh.positions.push(Vec3::new(
            i as f32 * -0.5,
            (i % 7) as f32 - 40.0,
            ((i * 11) % 97) as f32,
        ));
        mesh.joints
            .push([joint(0usize), joint(1), joint(7), joint(7)]);
        mesh.weights.push(if i % 3 == 0 {
            Vec4::new(0.0, 0.25, 0.25, 0.5)
        } else {
            Vec4::new(0.7, 0.3, 0.0, 0.0)
        });
    }
    mesh.normals.resize(vertices, Vec3::Y);
    mesh.indices.extend([0, 1, 2]);
    mesh
}

#[test]
fn joint_boxes_match_the_positions_influenced_by_each_joint() {
    use std::collections::BTreeSet;
    for (vertices, active) in [(0, 1), (3, 1), (16, 4), (257, 64)] {
        let mut mesh = weighted_mesh(vertices, active);
        // Keep a joint with no influence in the streams, alongside duplicate live lanes.
        for (j, w) in mesh.joints.iter_mut().zip(&mut mesh.weights).step_by(2) {
            j[0] = 123;
            w.x = 0.0;
        }
        let joints: BTreeSet<_> = mesh.joints.iter().flatten().copied().collect();
        let mut expected = Vec::new();
        for j in joints {
            let points: Vec<_> = (0..vertices)
                .filter(|&i| (0..4).any(|k| mesh.joints[i][k] == j && mesh.weights[i][k] != 0.0))
                .map(|i| mesh.positions[i])
                .collect();
            if !points.is_empty() {
                expected.push((j, Aabb::from_points(&points)));
            }
        }
        assert_eq!(joint_bounds(&mesh), expected);
        mesh.weights.fill(Vec4::ZERO);
        assert!(joint_bounds(&mesh).is_empty());
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_joint_bounds() {
    use std::time::Instant;
    println!("vertices joints median_us allocated_bytes");
    for vertices in [256, 4096, 65536] {
        for active in [4, 64] {
            let mesh = weighted_mesh(vertices, active);
            let mut times = Vec::new();
            for batch in 0..15 {
                let t = Instant::now();
                for _ in 0..8 {
                    black_box(joint_bounds(black_box(&mesh)));
                }
                if batch >= 2 {
                    times.push(t.elapsed());
                }
            }
            times.sort_unstable();
            let heap = allocation_counter::measure(|| {
                black_box(joint_bounds(&mesh));
            });
            println!(
                "{vertices} {active} {:.2} {}",
                times[times.len() / 2].as_secs_f64() * 125000.,
                heap.bytes_total
            );
        }
    }
}

#[test]
#[ignore = "release mesh upload benchmark"]
fn time_mesh_replacement() {
    use std::time::Instant;
    let gpu = crate::headless::Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    println!("vertices topology median_cpu_us");
    for vertices in [256, 4096, 65536] {
        let mesh = weighted_mesh(vertices, 64);
        let mut other = mesh.clone();
        other.indices.extend([2, 1, 0]);
        for replace in [false, true] {
            let id = world.add_mesh(&mesh);
            let mut times = Vec::new();
            for frame in 0..35 {
                let next = if replace && frame % 2 == 0 {
                    &other
                } else {
                    &mesh
                };
                let start = Instant::now();
                world.set_mesh(id, next);
                let elapsed = start.elapsed();
                gpu.queue.submit([]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if frame >= 4 {
                    times.push(elapsed);
                }
            }
            times.sort_unstable();
            println!(
                "{vertices} {} {:.2}",
                if replace { "changed" } else { "same" },
                times[times.len() / 2].as_secs_f64() * 1e6
            );
            world.remove_mesh(id);
        }
    }
}

#[path = "../../tests/work/evidence.rs"]
mod evidence;

thread_local! {
    pub(super) static STREAM_PACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[test]
fn upload_work_tracks_vertices_and_active_joints() {
    let gpu = crate::headless::Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    for vertices in [256, 4096, 65536] {
        for active in [4, 64] {
            let mut mesh = weighted_mesh(vertices, active);
            let mut expected = Vec::new();
            let heap = allocation_counter::measure(|| expected = joint_bounds(&mesh));
            assert_eq!(expected.len(), active);
            STREAM_PACKS.set(0);
            let id = world.add_mesh(&mesh);
            let added = STREAM_PACKS.replace(0);
            world.set_mesh(id, &mesh);
            let rewritten = STREAM_PACKS.replace(0);
            mesh.indices.extend([2, 1, 0]);
            world.set_mesh(id, &mesh);
            let replaced = STREAM_PACKS.replace(0);
            assert_eq!(world.mesh(id).joint_bounds, expected);
            world.remove_mesh(id);
            gpu.queue.submit([]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            assert_eq!((added, rewritten, replaced), (1, 1, 1));
            assert!(
                heap.bytes_total <= 1024 + active as u64 * 128,
                "{vertices} vertices, {active} joints: {heap:?}"
            );
            evidence::record(
                "mesh-upload-preparation",
                serde_json::json!({"vertices": vertices, "active_joints": active}),
                serde_json::json!({"joint_heap_bytes":heap.bytes_total, "add_packs":added, "rewrite_packs":rewritten, "replace_packs":replaced}),
            );
        }
    }
}
