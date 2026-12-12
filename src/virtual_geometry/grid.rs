//! A cluster hierarchy over a regular grid of vertices (#165): a heightfield, or a surface whose
//! vertices lean off the grid (ledges, overhangs) as long as its topology is the grid's, such
//! as worldgen's geological valley detail chunks.
//!
//! The hierarchy is a quadtree over the grid's cells. Its leaves, the source clusters, split the
//! grid into `2^depth` columns and rows of at most [`GridClusters::cluster_cells`] cells each,
//! every cell two triangles. A node above them covers its four children's region with at most
//! `cluster_cells` coarser cells a side, each a fan from a grid vertex near its centre, and keeps
//! its outer border at the source's resolution. Neighbours at any two levels therefore meet
//! along the same border vertices, so no cut of the tree cracks, and every level reuses the
//! source's vertices: the hierarchy adds indices, never vertices.
//!
//! The four children of a node form a group, measured over their parent's region: so a cut
//! replaces them whole. A node's error is the farthest any source vertex inside it lies from
//! its simplified surface at the same grid position, and never less than its children's.
//! Spheres hold the region's vertices and nest. Each level's nodes follow a Z-order curve in
//! the indices, so neighbouring clusters of a cut mostly follow on and draw as one range
//! (#196).
//!
//! The grid's size needs no relation to the cluster size: the columns of a level differ by at
//! most one cell.

use super::{Cluster, ClusterMeshData, LodBounds};
use crate::mesh::MeshData;
use glam::Vec3;

/// How a grid cell is cut into its two source triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Diagonal {
    /// From vertex `(x, z)` to `(x + 1, z + 1)`.
    #[default]
    Main,
    /// From vertex `(x + 1, z)` to `(x, z + 1)`, as worldgen's detail meshes are.
    Anti,
}

/// How [`ClusterMeshData::from_grid`] builds its hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridClusters {
    /// The most cells a source cluster has per side, and the most coarser cells a simplified
    /// one has; at least 2. At 8 a source cluster holds up to 128 triangles.
    pub cluster_cells: u32,
    /// The source triangulation.
    pub diagonal: Diagonal,
    /// Levels left out at the fine end: with `n`, the hierarchy's leaves are the nodes `n` levels
    /// above the source clusters, and the mesh keeps only the vertices its levels use. Errors
    /// and bounds stay those of the whole hierarchy, measured against the whole grid, so the
    /// leaves keep their own error and every cut above them is the whole hierarchy's. Its
    /// borders stay at the source resolution: neighbours left out to different depths still
    /// meet without cracks. For residency that follows the cut (`docs/virtual-geometry-mode.md`).
    /// Beyond the hierarchy's depth, the root alone.
    pub drop_levels: u32,
}

impl Default for GridClusters {
    fn default() -> Self {
        Self {
            cluster_cells: 8,
            diagonal: Diagonal::Main,
            drop_levels: 0,
        }
    }
}

/// What [`ClusterMeshData::from_grid`] cannot build from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GridError {
    /// No cells, or more than [`MAX_GRID_CELLS`] a side.
    Cells,
    /// `cluster_cells` is below 2.
    ClusterCells,
    /// An attribute has the wrong length, the mesh is skinned, or it provides both wind
    /// weights and surface masks.
    Attributes,
}

/// The most cells a grid may have per side.
pub const MAX_GRID_CELLS: u32 = 32_767;

impl std::fmt::Display for GridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cells => write!(f, "a grid needs 1 to {MAX_GRID_CELLS} cells a side"),
            Self::ClusterCells => write!(f, "a grid cluster needs at least 2 cells a side"),
            Self::Attributes => write!(
                f,
                "grid attributes must match its vertices, with no skin and at most one wind or surface-mask stream"
            ),
        }
    }
}

impl std::error::Error for GridError {}

impl ClusterMeshData {
    /// The hierarchy of a surface on a grid of `cells × cells` cells (see the module). `mesh`
    /// holds its `(cells + 1)²` vertices row by row (`z` rows of `x` columns) with their
    /// normals and any other attributes; its indices are replaced by the hierarchy's, whose
    /// source clusters cut each cell along `options.diagonal`. Seen from `+y` with `x` to the
    /// right and `z` down the screen, the triangles turn counter-clockwise.
    pub fn from_grid(
        mut mesh: MeshData,
        cells: u32,
        options: GridClusters,
    ) -> Result<Self, GridError> {
        if cells == 0 || cells > MAX_GRID_CELLS {
            return Err(GridError::Cells);
        }
        if options.cluster_cells < 2 {
            return Err(GridError::ClusterCells);
        }
        let count = ((cells + 1) * (cells + 1)) as usize;
        let per_vertex = |len: usize| len == 0 || len == count;
        if mesh.positions.len() != count
            || mesh.normals.len() != count
            || !per_vertex(mesh.uvs.len())
            || !per_vertex(mesh.uvs_1.len())
            || !per_vertex(mesh.wind.len())
            || !per_vertex(mesh.surface_mask.len())
            || !per_vertex(mesh.surface_mask_1.len())
            || (!mesh.wind.is_empty() && !mesh.surface_mask.is_empty())
            || !per_vertex(mesh.tangents.len())
            || !per_vertex(mesh.colors.len())
            || !mesh.joints.is_empty()
            || !mesh.weights.is_empty()
        {
            return Err(GridError::Attributes);
        }
        let grid = Grid {
            cells,
            positions: &mesh.positions,
        };
        let (indices, clusters) = grid.build(options);
        mesh.indices = indices;
        if options.drop_levels > 0 {
            compact(&mut mesh);
        }
        Ok(Self { mesh, clusters })
    }
}

struct Grid<'a> {
    cells: u32,
    positions: &'a [Vec3],
}

/// A node of the quadtree, as the build keeps it.
#[derive(Clone, Copy)]
struct Node {
    indices: (u32, u32),
    error: f32,
    min: Vec3,
    max: Vec3,
    center: Vec3,
    radius: f32,
}

impl Grid<'_> {
    fn at(&self, x: u32, z: u32) -> u32 {
        z * (self.cells + 1) + x
    }

    fn position(&self, x: u32, z: u32) -> Vec3 {
        self.positions[self.at(x, z) as usize]
    }

    /// The `k`-th of the `2^depth + 1` column (or row) lines at `depth`: they nest across
    /// depths, and neighbouring columns differ by at most one cell.
    fn line(&self, depth: u32, k: u32) -> u32 {
        ((u64::from(k) * u64::from(self.cells)) >> depth) as u32
    }

    fn build(&self, options: GridClusters) -> (Vec<u32>, Vec<Cluster>) {
        let cc = options.cluster_cells;
        let mut depth = 0u32;
        while self.cells.div_ceil(1 << depth) > cc {
            depth += 1;
        }
        // Nodes per depth, row-major; built from the leaves up so the source clusters come
        // first in the indices and every node knows its children.
        let mut nodes: Vec<Vec<Node>> = vec![Vec::new(); depth as usize + 1];
        let finest = depth.saturating_sub(options.drop_levels);
        let mut indices = Vec::new();
        for d in (0..=depth).rev() {
            let count = 1u32 << d;
            let mut level = vec![
                Node {
                    indices: (0, 0),
                    error: 0.0,
                    min: Vec3::ZERO,
                    max: Vec3::ZERO,
                    center: Vec3::ZERO,
                    radius: 0.0,
                };
                (count * count) as usize
            ];
            for (i, j) in morton(count) {
                let (x0, x1) = (self.line(d, i), self.line(d, i + 1));
                let (z0, z1) = (self.line(d, j), self.line(d, j + 1));
                let start = indices.len() as u32;
                let children: &[Node] = if d == depth {
                    &[]
                } else {
                    let below = &nodes[d as usize + 1];
                    let side = count * 2;
                    &[(0, 0), (1, 0), (0, 1), (1, 1)]
                        .map(|(di, dj)| below[((2 * j + dj) * side + 2 * i + di) as usize])
                };
                // Omitted levels still supply error and bounds to their parents.
                let output = (d <= finest).then_some(&mut indices);
                let mut node = if d == depth {
                    self.leaf(x0..x1, z0..z1, options.diagonal, output)
                } else {
                    let error = self.coarse(x0..x1, z0..z1, cc, output);
                    let finest = children.iter().fold(0.0, |e: f32, c| e.max(c.error));
                    // Strictly coarser than its children, so a group's bounds always differ
                    // from those of the group simplified into it, even on a flat grid.
                    let error = if error > finest { error } else { above(finest) };
                    let (min, max) = children
                        .iter()
                        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), c| {
                            (lo.min(c.min), hi.max(c.max))
                        });
                    Node {
                        indices: (0, 0),
                        error,
                        min,
                        max,
                        center: Vec3::ZERO,
                        radius: 0.0,
                    }
                };
                node.indices = (start, indices.len() as u32);
                node.center = 0.5 * (node.min + node.max);
                node.radius = children
                    .iter()
                    .map(|c| node.center.distance(c.center) + c.radius)
                    .fold(0.5 * (node.max - node.min).length(), f32::max);
                level[(j * count + i) as usize] = node;
            }
            nodes[d as usize] = level;
        }

        // A node's group is its parent's four children, measured over the parent's region; the
        // root's is itself. Group ids follow the node measured over.
        let first = |d: u32| ((1u32 << (2 * d)) - 1) / 3;
        let group_of = |d: u32, i: u32, j: u32| -> (u32, LodBounds) {
            if d == 0 {
                let root = &nodes[0][0];
                let bounds = LodBounds {
                    center: root.center,
                    radius: root.radius,
                    error: root.error,
                };
                return (u32::MAX, bounds);
            }
            let (pi, pj, side) = (i / 2, j / 2, 1u32 << (d - 1));
            let parent = &nodes[d as usize - 1][(pj * side + pi) as usize];
            let below = &nodes[d as usize];
            let error = if d == depth {
                0.0
            } else {
                [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|(di, dj)| below[((2 * pj + dj) * 2 * side + 2 * pi + di) as usize].error)
                    .fold(0.0, f32::max)
            };
            let bounds = LodBounds {
                center: parent.center,
                radius: parent.radius,
                error,
            };
            (first(d - 1) + pj * side + pi, bounds)
        };
        let total = first(depth + 1);
        let mut clusters = Vec::with_capacity(first(finest + 1) as usize);
        for d in (0..=finest).rev() {
            let count = 1u32 << d;
            for (i, j) in morton(count) {
                let node = &nodes[d as usize][(j * count + i) as usize];
                let (group, lod) = group_of(d, i, j);
                clusters.push(Cluster {
                    indices: node.indices.0..node.indices.1,
                    group: if group == u32::MAX { total } else { group },
                    lod,
                    parent: (d > 0).then(|| group_of(d - 1, i / 2, j / 2).1),
                });
            }
        }
        if finest < depth {
            // Streamed hierarchies stay resident. Release the index builder's spare capacity.
            indices.shrink_to_fit();
        }
        (indices, clusters)
    }

    /// A source cluster: every cell of the region, two triangles each.
    fn leaf(
        &self,
        xs: std::ops::Range<u32>,
        zs: std::ops::Range<u32>,
        diagonal: Diagonal,
        indices: Option<&mut Vec<u32>>,
    ) -> Node {
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for z in zs.start..=zs.end {
            for x in xs.start..=xs.end {
                let p = self.position(x, z);
                (min, max) = (min.min(p), max.max(p));
            }
        }
        if let Some(indices) = indices {
            for z in zs.clone() {
                for x in xs.clone() {
                    let [a, b, c, d] = [(x, z), (x + 1, z), (x + 1, z + 1), (x, z + 1)]
                        .map(|(x, z)| self.at(x, z));
                    match diagonal {
                        Diagonal::Main => indices.extend_from_slice(&[a, c, b, a, d, c]),
                        Diagonal::Anti => indices.extend_from_slice(&[a, d, b, b, d, c]),
                    }
                }
            }
        }
        Node {
            indices: (0, 0),
            error: 0.0,
            min,
            max,
            center: Vec3::ZERO,
            radius: 0.0,
        }
    }

    /// A simplified cluster over the region: at most `cc` cells a side, each at least two
    /// source cells wide, a fan from a vertex near its centre to its outline, which follows
    /// every source vertex where it lies on the region's border. Returns the farthest a source
    /// vertex lies from the fans at its grid position.
    fn coarse(
        &self,
        xs: std::ops::Range<u32>,
        zs: std::ops::Range<u32>,
        cc: u32,
        mut indices: Option<&mut Vec<u32>>,
    ) -> f32 {
        let split = |r: &std::ops::Range<u32>| {
            let width = r.end - r.start;
            let parts = (width / 2).clamp(1, cc);
            (0..=parts)
                .map(|t| r.start + t * width / parts)
                .collect::<Vec<u32>>()
        };
        let (cols, rows) = (split(&xs), split(&zs));
        let mut error: f32 = 0.0;
        let mut outline: Vec<(u32, u32)> = Vec::new();
        for zw in rows.windows(2) {
            for xw in cols.windows(2) {
                let (ax, bx, az, bz) = (xw[0], xw[1], zw[0], zw[1]);
                let centre = ((ax + bx) / 2, (az + bz) / 2);
                // Counter-clockwise seen from above: along -z's edge to +x, down +x's edge to
                // +z, back along +z's edge, up -x's edge.
                outline.clear();
                let edges = [
                    ((ax, az), (1i64, 0i64), bx - ax, az == zs.start),
                    ((bx, az), (0, 1), bz - az, bx == xs.end),
                    ((bx, bz), (-1, 0), bx - ax, bz == zs.end),
                    ((ax, bz), (0, -1), bz - az, ax == xs.start),
                ];
                for ((sx, sz), (dx, dz), length, border) in edges {
                    let stride = if border { 1 } else { length };
                    for k in (0..length).step_by(stride as usize) {
                        outline.push((
                            (i64::from(sx) + dx * i64::from(k)) as u32,
                            (i64::from(sz) + dz * i64::from(k)) as u32,
                        ));
                    }
                }
                let c = self.at(centre.0, centre.1);
                for t in 0..outline.len() {
                    let (p, q) = (outline[t], outline[(t + 1) % outline.len()]);
                    if let Some(out) = indices.as_deref_mut() {
                        out.extend_from_slice(&[c, self.at(q.0, q.1), self.at(p.0, p.1)]);
                    }
                    error = error.max(self.fan_error(centre, q, p));
                }
            }
        }
        error
    }

    /// The farthest a source vertex inside the triangle `a b c` (grid coordinates) lies from
    /// the triangle's surface at the same grid position.
    fn fan_error(&self, a: (u32, u32), b: (u32, u32), c: (u32, u32)) -> f32 {
        let g = |p: (u32, u32)| (i64::from(p.0), i64::from(p.1));
        let (a, b, c) = (g(a), g(b), g(c));
        let cross = |o: (i64, i64), p: (i64, i64), q: (i64, i64)| {
            (p.0 - o.0) * (q.1 - o.1) - (p.1 - o.1) * (q.0 - o.0)
        };
        let area = cross(a, b, c);
        if area == 0 {
            return 0.0;
        }
        let point = |p: (i64, i64)| self.position(p.0 as u32, p.1 as u32);
        let (pa, pb, pc) = (point(a), point(b), point(c));
        let mut error: f32 = 0.0;
        for z in a.1.min(b.1).min(c.1)..=a.1.max(b.1).max(c.1) {
            for x in a.0.min(b.0).min(c.0)..=a.0.max(b.0).max(c.0) {
                let p = (x, z);
                let (wa, wb, wc) = (cross(b, c, p), cross(c, a, p), cross(a, b, p));
                // Inside or on an edge, whichever way the triangle turns.
                let inside = if area > 0 {
                    wa >= 0 && wb >= 0 && wc >= 0
                } else {
                    wa <= 0 && wb <= 0 && wc <= 0
                };
                if !inside {
                    continue;
                }
                let w = Vec3::new(wa as f32, wb as f32, wc as f32) / area as f32;
                let surface = pa * w.x + pb * w.y + pc * w.z;
                error = error.max(point(p).distance(surface));
            }
        }
        error
    }
}

/// Keeps only the vertices the indices use, in their order, and renumbers the indices.
fn compact(mesh: &mut MeshData) {
    let mut used = vec![u32::MAX; mesh.positions.len()];
    let mut order = Vec::new();
    for &i in &mesh.indices {
        if used[i as usize] == u32::MAX {
            used[i as usize] = 0;
            order.push(i);
        }
    }
    order.sort_unstable();
    for (new, &old) in order.iter().enumerate() {
        used[old as usize] = new as u32;
    }
    for i in &mut mesh.indices {
        *i = used[*i as usize];
    }
    fn pick<T: Copy>(v: &mut Vec<T>, order: &[u32]) {
        if !v.is_empty() {
            *v = order.iter().map(|&i| v[i as usize]).collect();
        }
    }
    pick(&mut mesh.positions, &order);
    pick(&mut mesh.normals, &order);
    pick(&mut mesh.uvs, &order);
    pick(&mut mesh.uvs_1, &order);
    pick(&mut mesh.wind, &order);
    pick(&mut mesh.surface_mask, &order);
    pick(&mut mesh.surface_mask_1, &order);
    pick(&mut mesh.tangents, &order);
    pick(&mut mesh.colors, &order);
}
/// The next `f32` above `x` (at least the smallest positive normal).
fn above(x: f32) -> f32 {
    if x < f32::MIN_POSITIVE {
        f32::MIN_POSITIVE
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}

/// The cells of a `count × count` grid (`count` a power of two) along a Z-order (Morton)
/// curve: each quadrant's cells before the next quadrant's, at every scale.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A grid whose vertices lean off it: rolling heights and a horizontal shove that makes
    /// overhangs, as worldgen's ledges do.
    fn surface(cells: u32, spacing: f32) -> MeshData {
        let side = cells + 1;
        let mut positions = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let (fx, fz) = (x as f32 * spacing, z as f32 * spacing);
                let h = 3.0 * (fx * 0.31).sin() * (fz * 0.17).cos() + 0.7 * (fx * 1.7 + fz).sin();
                let shove = 1.5 * (h * 2.0).sin().max(0.0);
                positions.push(Vec3::new(fx + shove, h, fz));
            }
        }
        MeshData {
            normals: vec![Vec3::Y; positions.len()],
            positions,
            ..MeshData::default()
        }
    }

    /// The clusters a cut from `eye` draws at `budget` (error over distance), as the engine's
    /// rule picks them: their own error within it (or nothing simplified into their group),
    /// their parent's not.
    fn cut(data: &ClusterMeshData, eye: Vec3, budget: f32) -> Vec<usize> {
        let projected = |b: &LodBounds| b.error / (b.center.distance(eye) - b.radius).max(1e-3);
        (0..data.clusters.len())
            .filter(|&i| {
                let c = &data.clusters[i];
                (is_leaf(data, i) || projected(&c.lod) <= budget)
                    && c.parent.is_none_or(|p| projected(&p) > budget)
            })
            .collect()
    }

    /// Whether nothing was simplified into the cluster's group: no cluster names its bounds as
    /// a parent's.
    fn is_leaf(data: &ClusterMeshData, i: usize) -> bool {
        let lod = data.clusters[i].lod;
        !data.clusters.iter().any(|c| c.parent == Some(lod))
    }

    /// Whether the cut's triangles tile the grid exactly: in grid coordinates their areas add
    /// up to the grid's, and every edge is either shared by two of them turning opposite ways
    /// or lies on the grid's border. Returns the levels the cut mixes.
    fn assert_watertight(data: &ClusterMeshData, cells: u32, cut: &[usize]) -> usize {
        let side = cells + 1;
        let grid = |v: u32| (i64::from(v % side), i64::from(v / side));
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        let mut area = 0i64;
        let mut levels = std::collections::BTreeSet::new();
        for &c in cut {
            let cluster = &data.clusters[c];
            levels.insert(cluster.lod.error.to_bits());
            for t in data.mesh.indices[cluster.indices.start as usize..cluster.indices.end as usize]
                .chunks(3)
            {
                let [a, b, c] = [grid(t[0]), grid(t[1]), grid(t[2])];
                let doubled = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                // Counter-clockwise seen from +y means a negative turn in (x, z).
                assert!(
                    doubled < 0,
                    "a triangle turns the wrong way or is degenerate"
                );
                area -= doubled;
                for (p, q) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((p.min(q), p.max(q))).or_default() += if p < q { 1 } else { -1 };
                }
            }
        }
        assert_eq!(
            area,
            2 * i64::from(cells) * i64::from(cells),
            "the cut's area"
        );
        for ((p, q), turn) in edges {
            let ((px, pz), (qx, qz)) = (grid(p), grid(q));
            let on_border = |a: i64, b: i64| a == b && (a == 0 || a == i64::from(cells));
            if turn != 0 {
                assert!(
                    on_border(px, qx) || on_border(pz, qz),
                    "an open edge inside the grid: a crack"
                );
            }
        }
        levels.len()
    }

    #[test]
    fn grids_of_any_size_validate_and_nest() {
        for cells in [1, 2, 3, 5, 7, 8, 9, 16, 17, 31, 40, 88] {
            for cc in [2, 3, 4, 8] {
                let data = ClusterMeshData::from_grid(
                    surface(cells, 0.5),
                    cells,
                    GridClusters {
                        cluster_cells: cc,
                        diagonal: Diagonal::Main,
                        ..GridClusters::default()
                    },
                )
                .unwrap_or_else(|e| panic!("{cells} cells, {cc}: {e}"));
                let table = data
                    .table()
                    .unwrap_or_else(|e| panic!("{cells} cells, {cc}: {e}"));
                assert!(table.nested, "{cells} cells, {cc}: spheres do not nest");
                assert_eq!(table.roots.len(), 1);
                assert_eq!(
                    table.source_triangles,
                    2 * u64::from(cells) * u64::from(cells),
                    "{cells} cells, {cc}"
                );
                for c in &data.clusters {
                    if let Some(p) = c.parent {
                        assert!(p.error > c.lod.error, "{cells} cells, {cc}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_cut_is_watertight() {
        for (cells, cc) in [(88, 8), (37, 4), (64, 8), (13, 2)] {
            let data = ClusterMeshData::from_grid(
                surface(cells, 0.5),
                cells,
                GridClusters {
                    cluster_cells: cc,
                    diagonal: Diagonal::Anti,
                    ..GridClusters::default()
                },
            )
            .unwrap();
            let size = cells as f32 * 0.5;
            let mut mixed = 0;
            for eye in [
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(size * 0.5, 4.0, size * 0.3),
                Vec3::new(-size, size, -size),
                Vec3::new(size * 3.0, 1.0, size * 0.5),
            ] {
                for budget in [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 1e9] {
                    let picked = cut(&data, eye, budget);
                    if assert_watertight(&data, cells, &picked) > 1 {
                        mixed += 1;
                    }
                }
            }
            assert!(mixed >= 4, "{cells} cells: only {mixed} cuts mixed levels");
        }
    }

    #[test]
    fn the_source_is_the_grid_cut_along_its_diagonal() {
        let cells = 3;
        let data = ClusterMeshData::from_grid(
            surface(cells, 1.0),
            cells,
            GridClusters {
                cluster_cells: 4,
                diagonal: Diagonal::Anti,
                ..GridClusters::default()
            },
        )
        .unwrap();
        // One leaf, the root: worldgen's detail mesh indices.
        let mut expected = Vec::new();
        for row in 0..cells {
            for column in 0..cells {
                let a = row * (cells + 1) + column;
                let (b, c) = (a + 1, a + cells + 1);
                expected.extend_from_slice(&[a, c, b, b, c, c + 1]);
            }
        }
        assert_eq!(data.mesh.indices, expected);
        assert_eq!(data.clusters.len(), 1);
    }

    #[test]
    fn a_flat_grid_still_has_growing_errors() {
        let cells = 32;
        let mut mesh = surface(cells, 1.0);
        let side = cells + 1;
        mesh.positions = (0..side * side)
            .map(|v| Vec3::new((v % side) as f32, 0.0, (v / side) as f32))
            .collect();
        let data = ClusterMeshData::from_grid(mesh, cells, GridClusters::default()).unwrap();
        data.validate().unwrap();
        let picked = cut(&data, Vec3::new(0.0, 5.0, 0.0), 1e-3);
        assert_watertight(&data, cells, &picked);
    }

    #[test]
    fn bad_grids_are_refused() {
        let mesh = surface(4, 1.0);
        let refuse = |mesh: MeshData, cells, cc| {
            ClusterMeshData::from_grid(
                mesh,
                cells,
                GridClusters {
                    cluster_cells: cc,
                    diagonal: Diagonal::Main,
                    ..GridClusters::default()
                },
            )
            .err()
        };
        assert_eq!(refuse(mesh.clone(), 0, 8), Some(GridError::Cells));
        assert_eq!(refuse(mesh.clone(), 4, 1), Some(GridError::ClusterCells));
        assert_eq!(refuse(mesh.clone(), 5, 8), Some(GridError::Attributes));
        let mut colored = mesh.clone();
        colored.colors = vec![glam::Vec4::ONE; 3];
        assert_eq!(refuse(colored, 4, 8), Some(GridError::Attributes));
        assert_eq!(refuse(mesh, 4, 8), None);
    }

    #[test]
    fn grid_attribute_streams_follow_their_source_vertices() {
        let cells = 24;
        let mut mesh = surface(cells, 1.0);
        let count = mesh.positions.len();
        // Distinct values per source row make a correctly sized but misordered stream visible.
        mesh.uvs = (0..count).map(|i| glam::Vec2::new(i as f32, 0.0)).collect();
        mesh.uvs_1 = (0..count).map(|i| glam::Vec2::new(0.0, i as f32)).collect();
        mesh.normals = (0..count)
            .map(|i| Vec3::new(i as f32, 1.0, 0.0).normalize())
            .collect();
        mesh.tangents = (0..count)
            .map(|i| glam::Vec4::new(0.0, 1.0, i as f32, -1.0))
            .collect();
        mesh.colors = (0..count)
            .map(|i| glam::Vec4::splat(i as f32 / count as f32))
            .collect();
        let bytes: Vec<_> = (0..count as u32).map(u32::to_le_bytes).collect();
        let source: HashMap<_, _> = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| (p.to_array().map(f32::to_bits), i))
            .collect();
        for wind in [true, false] {
            mesh.wind = if wind { bytes.clone() } else { Vec::new() };
            mesh.surface_mask = if wind { Vec::new() } else { bytes.clone() };
            mesh.surface_mask_1 = if wind { Vec::new() } else { bytes.clone() };
            for drop_levels in [0, 1, u32::MAX] {
                let built = ClusterMeshData::from_grid(
                    mesh.clone(),
                    cells,
                    GridClusters {
                        cluster_cells: 4,
                        drop_levels,
                        ..Default::default()
                    },
                )
                .unwrap()
                .mesh;
                assert_eq!(built.uvs_1.len(), built.positions.len());
                let (stream, absent) = if wind {
                    (&built.wind, &built.surface_mask)
                } else {
                    (&built.surface_mask, &built.wind)
                };
                assert_eq!(stream.len(), built.positions.len());
                assert!(absent.is_empty());
                for (i, p) in built.positions.iter().enumerate() {
                    let old = source[&p.to_array().map(f32::to_bits)];
                    assert_eq!(built.normals[i], mesh.normals[old]);
                    assert_eq!(built.uvs[i], mesh.uvs[old]);
                    assert_eq!(built.uvs_1[i], mesh.uvs_1[old]);
                    assert_eq!(built.tangents[i], mesh.tangents[old]);
                    assert_eq!(built.colors[i], mesh.colors[old]);
                    assert_eq!(stream[i], bytes[old]);
                    if !wind {
                        assert_eq!(built.surface_mask_1[i], bytes[old]);
                    }
                }
            }
        }
    }

    #[test]
    fn grid_rejects_mismatched_and_overlapping_surface_streams() {
        let mesh = surface(4, 1.0);
        for invalid in [
            MeshData {
                uvs_1: vec![glam::Vec2::ZERO; 1],
                ..mesh.clone()
            },
            MeshData {
                wind: vec![[0; 4]; 1],
                ..mesh.clone()
            },
            MeshData {
                surface_mask: vec![[0; 4]; 1],
                ..mesh.clone()
            },
            MeshData {
                surface_mask_1: vec![[0; 4]; 1],
                ..mesh.clone()
            },
            MeshData {
                wind: vec![[0; 4]; 25],
                surface_mask: vec![[0; 4]; 25],
                ..mesh
            },
        ] {
            assert_eq!(
                ClusterMeshData::from_grid(invalid, 4, GridClusters::default()).err(),
                Some(GridError::Attributes)
            );
        }
    }

    /// The check finds a crack: a column of two source cells beside one coarse 1 × 2 cell
    /// meets it in a T-junction.
    #[test]
    #[should_panic(expected = "a crack")]
    fn the_watertight_check_finds_a_t_junction() {
        let cells = 2;
        let (side, at) = (3, |x: u32, z: u32| z * 3 + x);
        let mut indices = Vec::new();
        for z in 0..2 {
            let [a, b, c, d] = [(0, z), (1, z), (1, z + 1), (0, z + 1)].map(|(x, z)| at(x, z));
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        }
        let [a, b, c, d] = [(1, 0), (2, 0), (2, 2), (1, 2)].map(|(x, z)| at(x, z));
        indices.extend_from_slice(&[a, c, b, a, d, c]);
        let bounds = LodBounds {
            center: Vec3::ZERO,
            radius: 1.0,
            error: 0.0,
        };
        let data = ClusterMeshData {
            mesh: MeshData {
                positions: vec![Vec3::ZERO; side * side],
                indices,
                ..MeshData::default()
            },
            clusters: vec![Cluster {
                indices: 0..18,
                group: 0,
                lod: bounds,
                parent: None,
            }],
        };
        assert_watertight(&data, cells, &[0]);
    }

    /// The hierarchy without its finest levels: valid, smaller, with the leaves' own errors,
    /// every cut watertight, and every cluster of a cut either one the whole hierarchy's cut
    /// draws too or a leaf standing in for finer ones.
    #[test]
    fn dropped_levels_keep_the_cuts_above_them() {
        let (cells, spacing) = (88, 0.5);
        let mesh = surface(cells, spacing);
        let options = |drop_levels| GridClusters {
            cluster_cells: 11,
            diagonal: Diagonal::Anti,
            drop_levels,
        };
        let full = ClusterMeshData::from_grid(mesh.clone(), cells, options(0)).unwrap();
        // Grid vertex by position, to map a compacted mesh's indices back to the grid's.
        let mut grid_index: HashMap<[u32; 3], u32> = HashMap::new();
        for (i, p) in mesh.positions.iter().enumerate() {
            let previous = grid_index.insert(p.to_array().map(f32::to_bits), i as u32);
            assert!(previous.is_none(), "positions must be unique for this test");
        }
        let key = |b: &LodBounds| {
            [b.center.x, b.center.y, b.center.z, b.radius, b.error].map(f32::to_bits)
        };
        let size = cells as f32 * spacing;
        for drop in 1..=4 {
            let part = ClusterMeshData::from_grid(mesh.clone(), cells, options(drop)).unwrap();
            let table = part.table().unwrap();
            assert!(table.nested);
            assert!(
                part.mesh.positions.len() < mesh.positions.len(),
                "drop {drop}"
            );
            assert!(
                part.mesh.indices.len() < full.mesh.indices.len(),
                "drop {drop}"
            );
            let leaves = part.clusters.iter().filter(|c| c.lod.error > 0.0).count();
            assert_eq!(
                leaves,
                part.clusters.len(),
                "drop {drop}: leaves keep their error"
            );
            if drop >= 3 {
                assert_eq!(part.clusters.len(), 1, "beyond the depth: the root alone");
            }
            let mut regridded = part.clone();
            for i in &mut regridded.mesh.indices {
                *i = grid_index[&part.mesh.positions[*i as usize]
                    .to_array()
                    .map(f32::to_bits)];
            }
            let full_tail = &full.clusters[full.clusters.len() - part.clusters.len()..];
            for (kept, original) in part.clusters.iter().zip(full_tail) {
                assert_eq!(
                    (kept.group, kept.lod, kept.parent),
                    (original.group, original.lod, original.parent)
                );
                assert_eq!(
                    &regridded.mesh.indices[kept.indices.start as usize..kept.indices.end as usize],
                    &full.mesh.indices
                        [original.indices.start as usize..original.indices.end as usize]
                );
            }
            for eye in [
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(size * 0.5, 4.0, size * 0.3),
                Vec3::new(size * 3.0, 1.0, size * 0.5),
            ] {
                for budget in [0.001, 0.01, 0.1] {
                    let picked = cut(&part, eye, budget);
                    assert_watertight(&regridded, cells, &picked);
                    let whole: std::collections::HashSet<_> = cut(&full, eye, budget)
                        .iter()
                        .map(|&c| key(&full.clusters[c].lod))
                        .collect();
                    for &c in &picked {
                        let lod = key(&part.clusters[c].lod);
                        assert!(
                            whole.contains(&lod) || is_leaf(&part, c),
                            "drop {drop}: a cut cluster neither the whole hierarchy's nor a leaf"
                        );
                    }
                }
            }
        }
    }
}
