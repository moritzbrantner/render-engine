//! CPU timing of the grid hierarchy alone, including its vertex compaction.

use glam::Vec3;
use render_engine::{
    mesh::MeshData,
    virtual_geometry::{ClusterMeshData, GridClusters},
};
use std::time::Instant;

pub(super) fn run() {
    for cells in [32, 128, 256] {
        let side = cells + 1;
        let positions: Vec<_> = (0..side * side)
            .map(|i| {
                let (x, z) = ((i % side) as f32, (i / side) as f32);
                Vec3::new(x, super::heightfield::height(x, z), z)
            })
            .collect();
        let source = MeshData {
            normals: vec![Vec3::Y; positions.len()],
            positions,
            ..Default::default()
        };
        for (label, drop_levels) in [("full", 0), ("drop one", 1), ("root only", u32::MAX)] {
            let options = GridClusters {
                cluster_cells: 8,
                drop_levels,
                ..Default::default()
            };
            let mut times = Vec::new();
            for run in 0..11 {
                let mesh = source.clone();
                let start = Instant::now();
                let data = ClusterMeshData::from_grid(mesh, cells, options).unwrap();
                let micros = start.elapsed().as_secs_f64() * 1e6;
                if run > 0 {
                    times.push(micros);
                }
                std::hint::black_box(&data);
                data.validate().unwrap();
            }
            println!(
                "{cells} cells/side, {label}: {:.1} µs",
                super::median(times)
            );
        }
    }
}
