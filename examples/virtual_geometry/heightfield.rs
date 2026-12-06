//! A synthetic heightfield and its cluster hierarchy (#165), for the `virtual_geometry`
//! example, `terrain_lod` and `tests/virtual_geometry.rs`: the consumer side samples heights,
//! the engine's grid builder (`ClusterMeshData::from_grid`) builds the hierarchy.

use glam::{Vec2, Vec3};
use render_engine::{
    mesh::MeshData,
    virtual_geometry::{ClusterMeshData, GridClusters},
};

/// A deterministic height in metres at source grid coordinates (`spacing` metres apart).
pub fn height(x: f32, z: f32) -> f32 {
    let p = Vec2::new(x, z);
    let mut h = 0.0;
    let mut amplitude = 6.0;
    let mut frequency = 0.004;
    for octave in 0..6 {
        let q = p * frequency + Vec2::splat(octave as f32 * 17.3);
        // Ridged sines: sharp crests, as eroded rock has, so the detail is real geometry.
        let r = 1.0 - ((q.x).sin() * (q.y * 1.3 + 0.7).cos()).abs();
        h += amplitude * r * r;
        amplitude *= 0.48;
        frequency *= 2.1;
    }
    h
}

/// The hierarchy over `tile · 2^levels` quads per side, `spacing` metres apart, centred on the
/// origin: source clusters of `tile × tile` quads.
pub fn build(tile: u32, levels: u32, spacing: f32) -> ClusterMeshData {
    build_grid(tile, levels, spacing, |x, z| {
        height(x as f32 * spacing, z as f32 * spacing)
    })
}

/// The same hierarchy over any heights: `sample(x, z)` in metres at source grid coordinates
/// (`0..=tile · 2^levels` each).
pub fn build_grid(
    tile: u32,
    levels: u32,
    spacing: f32,
    sample: impl Fn(u32, u32) -> f32,
) -> ClusterMeshData {
    let n = tile << levels;
    let side = n + 1;
    let origin = -0.5 * n as f32 * spacing;
    let heights: Vec<f32> = (0..side * side)
        .map(|i| sample(i % side, i / side))
        .collect();
    let h = |x: u32, z: u32| heights[(z * side + x) as usize];
    let positions = (0..side * side)
        .map(|i| {
            let (x, z) = (i % side, i / side);
            Vec3::new(
                origin + x as f32 * spacing,
                h(x, z),
                origin + z as f32 * spacing,
            )
        })
        .collect();
    let normals = (0..side * side)
        .map(|i| {
            let (x, z) = (i % side, i / side);
            let dx = h((x + 1).min(n), z) - h(x.saturating_sub(1), z);
            let dz = h(x, (z + 1).min(n)) - h(x, z.saturating_sub(1));
            Vec3::new(-dx, 2.0 * spacing, -dz).normalize()
        })
        .collect();
    let mesh = MeshData {
        positions,
        normals,
        ..MeshData::default()
    };
    let options = GridClusters {
        cluster_cells: tile,
        ..GridClusters::default()
    };
    ClusterMeshData::from_grid(mesh, n, options).expect("a grid")
}
