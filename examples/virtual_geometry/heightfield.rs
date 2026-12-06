//! A cluster hierarchy over a synthetic heightfield (#165), crack-free by construction: the
//! consumer-side builder the engine does not have (D7), for the `virtual_geometry` example and
//! `tests/virtual_geometry.rs`.
//!
//! The source is an `n × n` grid of quads (`n = tile · 2^levels`). The hierarchy is a quadtree:
//! a node at level `l` covers `tile · 2^l` quads per side, its interior sampled every `2^l`
//! quads (each cell a fan of four triangles from its centre) and its outer border at the
//! source's resolution. Neighbours at any two levels therefore meet along the same border
//! vertices, so no cut of the tree cracks. The four children of a node form a group: they share
//! the error and sphere of their parent's region, and their parent the next group's, so a cut
//! replaces a group whole and errors grow towards the root. Each level's nodes follow a Z-order
//! curve in the indices, so neighbouring clusters of a cut mostly follow on and draw as one
//! range (#196).

use glam::{Vec2, Vec3};
use render_engine::{
    mesh::MeshData,
    virtual_geometry::{Cluster, ClusterMeshData, LodBounds},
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
/// origin.
pub fn build(tile: u32, levels: u32, spacing: f32) -> ClusterMeshData {
    // Heights stay within 0 to 12 m: every group's sphere spans that slab over its region.
    build_grid(
        tile,
        levels,
        spacing,
        |x, z| height(x as f32 * spacing, z as f32 * spacing),
        Some((6.0, 6.5)),
    )
}

/// The same hierarchy over any heights: `sample(x, z)` in metres at source grid coordinates
/// (`0..=tile · 2^levels` each). With `slab` (a centre height and a half height), every group's
/// sphere spans that slab over its region; without, it spans the heights inside the region
/// (#216: Greyhaven's relief spans 480 m, and a slab that wide would keep its cuts far too fine).
pub fn build_grid(
    tile: u32,
    levels: u32,
    spacing: f32,
    sample: impl Fn(u32, u32) -> f32,
    slab: Option<(f32, f32)>,
) -> ClusterMeshData {
    let n = tile << levels;
    let side = n + 1;
    let origin = -0.5 * n as f32 * spacing;
    let at = |x: u32, z: u32| (z * side + x) as usize;
    let heights: Vec<f32> = (0..side * side)
        .map(|i| sample(i % side, i / side))
        .collect();
    let h = |x: u32, z: u32| heights[at(x, z)];
    // Per level, the lowest and highest height inside each node's region, row-major.
    let mut ranges: Vec<Vec<(f32, f32)>> = Vec::new();
    for level in 0..=levels {
        let width = tile << level;
        let count = n / width;
        let range = (0..count * count)
            .map(|i| {
                let (nx, nz) = (i % count, i / count);
                if level > 0 {
                    let below = &ranges[level as usize - 1];
                    let children = count * 2;
                    return [(0, 0), (0, 1), (1, 0), (1, 1)].iter().fold(
                        (f32::INFINITY, f32::NEG_INFINITY),
                        |(lo, hi), (dz, dx)| {
                            let child = below[((nz * 2 + dz) * children + nx * 2 + dx) as usize];
                            (lo.min(child.0), hi.max(child.1))
                        },
                    );
                }
                let mut out = (f32::INFINITY, f32::NEG_INFINITY);
                for z in nz * width..=(nz + 1) * width {
                    for x in nx * width..=(nx + 1) * width {
                        out = (out.0.min(h(x, z)), out.1.max(h(x, z)));
                    }
                }
                out
            })
            .collect();
        ranges.push(range);
    }
    let positions: Vec<Vec3> = (0..side * side)
        .map(|i| {
            let (x, z) = (i % side, i / side);
            Vec3::new(
                origin + x as f32 * spacing,
                h(x, z),
                origin + z as f32 * spacing,
            )
        })
        .collect();
    let normals: Vec<Vec3> = (0..side * side)
        .map(|i| {
            let (x, z) = (i % side, i / side);
            let dx = h((x + 1).min(n), z) - h(x.saturating_sub(1), z);
            let dz = h(x, (z + 1).min(n)) - h(x, z.saturating_sub(1));
            Vec3::new(-dx, 2.0 * spacing, -dz).normalize()
        })
        .collect();

    // Per level, per node (indexed row-major, emitted along a Z-order curve): its index range
    // and error.
    let mut indices: Vec<u32> = Vec::new();
    let mut nodes: Vec<Vec<(std::ops::Range<u32>, f32)>> = Vec::new();
    for level in 0..=levels {
        let step = 1u32 << level;
        let width = tile * step;
        let count = n / width;
        let mut level_nodes = vec![(0..0, 0.0); (count * count) as usize];
        for (nx, nz) in morton(count) {
            let (x0, z0) = (nx * width, nz * width);
            let start = indices.len() as u32;
            let mut error: f32 = 0.0;
            for cz in 0..tile {
                for cx in 0..tile {
                    let (ax, az) = (x0 + cx * step, z0 + cz * step);
                    if step == 1 {
                        let [a, b, c, d] = [(ax, az), (ax + 1, az), (ax + 1, az + 1), (ax, az + 1)]
                            .map(|(x, z)| at(x, z) as u32);
                        indices.extend_from_slice(&[a, c, b, a, d, c]);
                        continue;
                    }
                    let half = step / 2;
                    let centre = (ax + half, az + half);
                    // The cell's outline, counter-clockwise from above (x right, z down
                    // the screen: -z, +x, +z, -x edges), at the source resolution where it
                    // lies on the node's border.
                    let mut outline: Vec<(u32, u32)> = Vec::new();
                    let edges = [
                        ((ax, az), (1i32, 0i32), az == z0),
                        ((ax + step, az), (0, 1), ax + step == x0 + width),
                        ((ax + step, az + step), (-1, 0), az + step == z0 + width),
                        ((ax, az + step), (0, -1), ax == x0),
                    ];
                    for ((sx, sz), (dx, dz), border) in edges {
                        let stride = if border { 1 } else { step };
                        for k in (0..step).step_by(stride as usize) {
                            outline.push((
                                (sx as i32 + dx * k as i32) as u32,
                                (sz as i32 + dz * k as i32) as u32,
                            ));
                        }
                    }
                    let c = at(centre.0, centre.1) as u32;
                    for i in 0..outline.len() {
                        let (p, q) = (outline[i], outline[(i + 1) % outline.len()]);
                        indices.extend_from_slice(&[c, at(q.0, q.1) as u32, at(p.0, p.1) as u32]);
                    }
                    // The error of the cell's four corner fans (no finer than the border
                    // fans actually drawn): the largest height difference at a source
                    // vertex.
                    let corners = [
                        (ax, az),
                        (ax + step, az),
                        (ax + step, az + step),
                        (ax, az + step),
                    ];
                    let hc = h(centre.0, centre.1);
                    for vz in az..=az + step {
                        for vx in ax..=ax + step {
                            let (u, v) = (vx as f32 - centre.0 as f32, vz as f32 - centre.1 as f32);
                            // The fan triangle (centre, corner i, corner i+1) holding it.
                            let i = if v.abs() >= u.abs() {
                                if v < 0.0 { 0 } else { 2 }
                            } else if u > 0.0 {
                                1
                            } else {
                                3
                            };
                            let (p, q) = (corners[i], corners[(i + 1) % 4]);
                            let (hp, hq) = (h(p.0, p.1), h(q.0, q.1));
                            let surface = interpolate(
                                Vec2::new(u, v),
                                Vec2::ZERO,
                                Vec2::new(
                                    p.0 as f32 - centre.0 as f32,
                                    p.1 as f32 - centre.1 as f32,
                                ),
                                Vec2::new(
                                    q.0 as f32 - centre.0 as f32,
                                    q.1 as f32 - centre.1 as f32,
                                ),
                                [hc, hp, hq],
                            );
                            error = error.max((h(vx, vz) - surface).abs());
                        }
                    }
                }
            }
            // A node is never more exact than its children.
            if level > 0 {
                let below = &nodes[level as usize - 1];
                let children = count * 2;
                for (dz, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let child = (nz * 2 + dz) * children + nx * 2 + dx;
                    error = error.max(below[child as usize].1);
                }
            }
            level_nodes[(nz * count + nx) as usize] = (start..indices.len() as u32, error);
        }
        nodes.push(level_nodes);
    }

    // A node's group: its parent's four children, measured over the parent's region (a root:
    // itself).
    let region = |level: u32, nx: u32, nz: u32| {
        let width = (tile << level) as f32 * spacing;
        let (middle, half) = slab.unwrap_or_else(|| {
            let count = n / (tile << level);
            let (lo, hi) = ranges[level as usize][(nz * count + nx) as usize];
            (0.5 * (lo + hi), 0.5 * (hi - lo) + 0.5)
        });
        let centre = Vec3::new(
            origin + (nx as f32 + 0.5) * width,
            middle,
            origin + (nz as f32 + 0.5) * width,
        );
        (
            centre,
            (width * std::f32::consts::FRAC_1_SQRT_2).hypot(half),
        )
    };
    let group_bounds = |level: u32, nx: u32, nz: u32| -> LodBounds {
        if level == levels {
            let (center, radius) = region(level, nx, nz);
            return LodBounds {
                center,
                radius,
                error: nodes[level as usize][0].1,
            };
        }
        let (px, pz) = (nx / 2, nz / 2);
        let count = n / (tile << level);
        let mut error: f32 = 0.0;
        for (dz, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let sibling = (pz * 2 + dz) * count + px * 2 + dx;
            error = error.max(nodes[level as usize][sibling as usize].1);
        }
        let (center, radius) = region(level + 1, px, pz);
        LodBounds {
            center,
            radius,
            error: if level == 0 { 0.0 } else { error },
        }
    };
    let mut clusters = Vec::new();
    let mut group_ids = std::collections::HashMap::new();
    for level in 0..=levels {
        let count = n / (tile << level);
        for (nx, nz) in morton(count) {
            let node = &nodes[level as usize][(nz * count + nx) as usize];
            // Keyed by the region the group is measured over; the root's is its own.
            let parent_key = if level == levels {
                (levels + 1, 0, 0)
            } else {
                (level + 1, nx / 2, nz / 2)
            };
            let next = group_ids.len() as u32;
            let group = *group_ids.entry(parent_key).or_insert(next);
            clusters.push(Cluster {
                indices: node.0.clone(),
                group,
                lod: group_bounds(level, nx, nz),
                parent: (level < levels).then(|| group_bounds(level + 1, nx / 2, nz / 2)),
            });
        }
    }
    ClusterMeshData {
        mesh: MeshData {
            positions,
            normals,
            indices,
            ..MeshData::default()
        },
        clusters,
    }
}

/// Linear interpolation over the triangle `a b c` of the values `h` at `p`.
fn interpolate(p: Vec2, a: Vec2, b: Vec2, c: Vec2, h: [f32; 3]) -> f32 {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let d = v0.perp_dot(v1);
    if d.abs() < 1e-9 {
        return h[0];
    }
    let s = v2.perp_dot(v1) / d;
    let t = v0.perp_dot(v2) / d;
    h[0] + s * (h[1] - h[0]) + t * (h[2] - h[0])
}

/// The cells of a `count × count` grid (`count` a power of two) along a Z-order (Morton)
/// curve: each quadrant's cells before the next quadrant's, at every scale, so a region's
/// clusters follow on in the indices and a cut's neighbouring clusters draw as one range.
fn morton(count: u32) -> impl Iterator<Item = (u32, u32)> {
    debug_assert!(count.is_power_of_two());
    // Every other bit of `m`, packed.
    let compact = |mut m: u32| {
        m &= 0x5555_5555;
        m = (m | (m >> 1)) & 0x3333_3333;
        m = (m | (m >> 2)) & 0x0f0f_0f0f;
        m = (m | (m >> 4)) & 0x00ff_00ff;
        (m | (m >> 8)) & 0x0000_ffff
    };
    (0..count * count).map(move |m| (compact(m), compact(m >> 1)))
}
