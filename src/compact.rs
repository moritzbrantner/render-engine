//! Compact vertices (#165): 16 bytes a vertex instead of 68, for meshes that need no UVs,
//! tangents, wind weights or skin, such as the cluster meshes of dense terrain.
//!
//! - **Position:** `Unorm16x4`, on a grid of a consumer-chosen `quantum` in metres. A vertex is
//!   rounded to the nearest multiple of the quantum, so meshes that share border vertices, such
//!   as neighbouring terrain chunks, still share them exactly. Each mesh stores them relative to
//!   a multiple of the quantum below its bounds, at most 65 535 quanta across.
//! - **Normal:** `Snorm8x4`.
//! - **Colour:** `Unorm8x4` (linear). Interleaved with the normal in one 8-byte stream.
//! - **UVs, tangents and wind weights:** none; they read as zero, like a full mesh without them.
//!
//! The hardware decodes all three into the shaders' usual inputs. The quantization is undone by
//! the instance's transform: [`Encoded::local_from_quantized`] goes into each instance's row, so
//! the shaders are those of every mesh, and culling and the virtual geometry cut keep the mesh's
//! own coordinates. The quantum is the same on all axes, so normals need no correction.

use crate::cull::{Aabb, point_bounds};
use crate::mesh::MeshData;
use glam::{Mat4, Vec3};

/// What [`World::add_compact_mesh`](crate::world::World::add_compact_mesh) cannot store.
#[derive(Clone, Debug, PartialEq)]
pub enum CompactError {
    /// The quantum is not positive and finite.
    Quantum,
    /// The mesh has UVs (either set), tangents, wind weights, surface masks or a skin, which
    /// compact vertices drop; or its normals or colours are not one per position.
    Attributes,
    /// The mesh spans more than 65 535 quanta along `axis` (0 x, 1 y, 2 z).
    Extent { axis: usize },
}

impl std::fmt::Display for CompactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Quantum => write!(f, "a compact mesh needs a positive, finite quantum"),
            Self::Attributes => write!(
                f,
                "compact vertices hold positions, normals and colours only: no UVs, tangents, wind \
                 weights, surface masks or skin"
            ),
            Self::Extent { axis } => write!(
                f,
                "the mesh spans more than 65 535 quanta along axis {axis}: choose a larger quantum"
            ),
        }
    }
}

impl std::error::Error for CompactError {}

/// Bytes a compact vertex takes on the GPU: 8 of position, 4 of normal and 4 of colour.
pub const COMPACT_VERTEX_BYTES: u64 = 16;

/// The most vertices a compact mesh may have for 16-bit indices, which it then gets: 2 bytes an
/// index instead of 4. Larger ones keep 32-bit indices; a consumer that splits its meshes below
/// this (grid tiles of at most 255 cells a side, `ClusterMeshData::from_grid`) halves them.
pub const MAX_INDEX16_VERTICES: u32 = 1 << 16;

/// A mesh's vertices as the compact streams hold them.
pub(crate) struct Encoded {
    /// Original, unrounded bounds used for culling.
    pub aabb: Aabb,
    /// Quanta above the mesh's origin, `w` unused (65 535).
    pub positions: Vec<[u16; 4]>,
    /// The normal (`Snorm8x4`, `w` 0) then the colour (`Unorm8x4`).
    pub normal_color: Vec<[u8; 8]>,
    /// From the decoded position (each axis in [0, 1]) back to the mesh's coordinates.
    pub local_from_quantized: Mat4,
}

/// Quantizes `mesh` to `quantum` metres (see the module).
pub(crate) fn encode(mesh: &MeshData, quantum: f32) -> Result<Encoded, CompactError> {
    if !(quantum.is_finite() && quantum > 0.0) {
        return Err(CompactError::Quantum);
    }
    let n = mesh.positions.len();
    if !mesh.uvs.is_empty()
        || !mesh.uvs_1.is_empty()
        || !mesh.tangents.is_empty()
        || !mesh.wind.is_empty()
        || !mesh.surface_mask.is_empty()
        || !mesh.surface_mask_1.is_empty()
        || !mesh.joints.is_empty()
        || !mesh.weights.is_empty()
        || mesh.normals.len() != n
        || !(mesh.colors.is_empty() || mesh.colors.len() == n)
    {
        return Err(CompactError::Attributes);
    }
    let q = f64::from(quantum);
    // In quanta, as integers kept in f64 (exact to 2^53).
    let steps = |p: Vec3| {
        #[cfg(test)]
        tests::QUANTIZATIONS.set(tests::QUANTIZATIONS.get() + 1);
        (p.as_dvec3() / q).round()
    };
    // Quantization is monotone for a positive quantum: the lowest position on each
    // axis rounds to the lowest grid coordinate on that axis.
    let (min, max) = point_bounds(&mesh.positions);
    let origin = steps(min);
    let mut positions = Vec::with_capacity(n);
    for &p in &mesh.positions {
        let k = steps(p) - origin;
        for axis in 0..3 {
            if k[axis] > 65_535.0 {
                return Err(CompactError::Extent { axis });
            }
        }
        positions.push([k.x as u16, k.y as u16, k.z as u16, u16::MAX]);
    }
    let snorm = |v: f32| (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
    let unorm = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let normal_color = (0..n)
        .map(|i| {
            let normal = mesh.normals[i].normalize_or_zero();
            let color = mesh.colors.get(i).map_or([1.0; 4], |c| c.to_array());
            [
                snorm(normal.x),
                snorm(normal.y),
                snorm(normal.z),
                0,
                unorm(color[0]),
                unorm(color[1]),
                unorm(color[2]),
                unorm(color[3]),
            ]
        })
        .collect();
    let local_from_quantized = Mat4::from_translation((origin * q).as_vec3())
        * Mat4::from_scale(Vec3::splat((65_535.0 * q) as f32));
    Ok(Encoded {
        aabb: Aabb::from_min_max(min, max),
        positions,
        normal_color,
        local_from_quantized,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    thread_local! {
        pub(super) static QUANTIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn compact_quantization_follows_vertices() {
        for vertices in [16, 256, 4096] {
            let mesh = mesh(
                (0..vertices)
                    .map(|i| Vec3::new(i as f32 * 0.125, -17.5, 1.25))
                    .collect(),
            );
            QUANTIZATIONS.set(0);
            let encoded = encode(&mesh, 0.125).unwrap();
            assert_eq!(encoded.positions.len(), vertices);
            crate::work_evidence::record(
                "compact-quantization",
                serde_json::json!({"vertices": vertices}),
                serde_json::json!({"quantizations": QUANTIZATIONS.get()}),
            );
        }
    }

    #[test]
    fn encoded_origin_and_bounds_match_unrounded_input() {
        let quantum = 0.125_f32;
        // Exact half steps, mixed signs and translated vertices. Each axis has a different minimum.
        let points = [
            Vec3::new(2048.0625, -127.0625, 14.03125),
            Vec3::new(2047.9375, -127.03125, 14.0625),
            Vec3::new(2048.0 + quantum * 0.25, -126.9375, 13.9375),
        ];
        for positions in [points.to_vec(), points.into_iter().rev().collect()] {
            let encoded = encode(&mesh(positions.clone()), quantum).unwrap();
            let rounded: Vec<_> = positions
                .iter()
                .map(|p| (p.as_dvec3() / f64::from(quantum)).round())
                .collect();
            let origin = rounded.iter().copied().reduce(glam::DVec3::min).unwrap();
            for (p, bytes) in rounded.into_iter().zip(encoded.positions.iter()) {
                let k = p - origin;
                assert_eq!(*bytes, [k.x as u16, k.y as u16, k.z as u16, u16::MAX]);
            }
            assert_eq!(
                encoded.local_from_quantized.transform_point3(Vec3::ZERO),
                (origin * f64::from(quantum)).as_vec3()
            );
            assert_eq!(
                encoded.aabb,
                Aabb::from_min_max(
                    Vec3::new(2047.9375, -127.0625, 13.9375),
                    Vec3::new(2048.0625, -126.9375, 14.0625)
                )
            );
        }
        let empty = encode(&mesh(Vec::new()), quantum).unwrap();
        assert_eq!(empty.aabb, Aabb::default());
        assert_eq!(
            empty.local_from_quantized.transform_point3(Vec3::ZERO),
            Vec3::ZERO
        );
    }

    fn decode(e: &Encoded, i: usize) -> Vec3 {
        let p = e.positions[i];
        let unorm = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 65_535.0;
        e.local_from_quantized.transform_point3(unorm)
    }

    fn mesh(positions: Vec<Vec3>) -> MeshData {
        MeshData {
            normals: vec![Vec3::Y; positions.len()],
            positions,
            ..MeshData::default()
        }
    }

    #[test]
    fn positions_round_to_the_quantum_and_neighbours_share_their_border() {
        let quantum = 1.0 / 256.0;
        // Two chunks of different bounds sharing the vertex at x = 240.
        let shared = Vec3::new(240.0012, 87.123_4, -480.0007);
        let a = encode(&mesh(vec![Vec3::new(0.3, 12.0, -720.0), shared]), quantum).unwrap();
        let b = encode(
            &mesh(vec![shared, Vec3::new(480.2, 210.5, -480.0)]),
            quantum,
        )
        .unwrap();
        let (pa, pb) = (decode(&a, 1), decode(&b, 0));
        for axis in 0..3 {
            let error = (pa[axis] - shared[axis]).abs();
            assert!(error <= quantum * 0.5 + 1e-4, "{axis}: {error}");
            assert!((pa[axis] - pb[axis]).abs() < 1e-4, "{pa} != {pb}");
        }
    }

    #[test]
    fn normals_and_colours_keep_eight_bits() {
        let mut m = mesh(vec![Vec3::ZERO, Vec3::ONE]);
        m.normals = vec![Vec3::new(0.0, 0.6, 0.8), Vec3::new(-1.0, 0.0, 0.0)];
        m.colors = vec![Vec4::new(0.25, 0.5, 1.0, 1.0), Vec4::ZERO];
        let e = encode(&m, 0.01).unwrap();
        assert_eq!(e.normal_color[0][..4], [0, 76, 102, 0]);
        assert_eq!(e.normal_color[1][..4], [(-127i8) as u8, 0, 0, 0]);
        assert_eq!(e.normal_color[0][4..], [64, 128, 255, 255]);
        // No colours read as white, as a full mesh's do.
        let e = encode(&mesh(vec![Vec3::ZERO]), 0.01).unwrap();
        assert_eq!(e.normal_color[0][4..], [255; 4]);
    }

    #[test]
    fn what_compact_vertices_cannot_hold_is_refused() {
        let far = mesh(vec![Vec3::ZERO, Vec3::new(0.0, 700.0, 0.0)]);
        assert_eq!(
            encode(&far, 0.01).err(),
            Some(CompactError::Extent { axis: 1 })
        );
        assert!(encode(&far, 0.1).is_ok());
        assert_eq!(encode(&far, 0.0).err(), Some(CompactError::Quantum));
        let mut textured = mesh(vec![Vec3::ZERO]);
        textured.uvs = vec![glam::Vec2::ZERO];
        assert_eq!(
            encode(&textured, 0.01).err(),
            Some(CompactError::Attributes)
        );
        let mut swaying = mesh(vec![Vec3::ZERO]);
        swaying.wind = vec![[255, 128, 0, 0]];
        assert_eq!(encode(&swaying, 0.01).err(), Some(CompactError::Attributes));
    }
}
