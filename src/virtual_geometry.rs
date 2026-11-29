//! Opt-in virtual geometry (#165, an experiment): a mesh with a cluster hierarchy, drawn at a
//! cut chosen per instance and frame from the camera's view of its error, beside the
//! conventional path, which stays the default.
//!
//! The consumer (or its asset pipeline) builds the hierarchy; the engine only checks and draws
//! it (D7). A hierarchy is a DAG of clusters in Nanite's and meshoptimizer's `clusterlod` form:
//! clusters of the source mesh, then clusters of simplified groups of them, up to the roots.
//! Every cluster carries the error and bounds of its own group's simplification (`lod`) and of
//! the group made from it (`parent`, none at a root). A cluster is drawn when its own error,
//! projected from the camera, is within the pixel budget and its parent's is not. Siblings
//! share both, so a group is drawn or replaced whole; and when the hierarchy keeps each group's
//! outer border unchanged through its simplification (as `clusterlod` does) and errors grow
//! towards the roots, the cut has no cracks. The engine checks that siblings agree and that
//! errors grow; it cannot check the borders.
//!
//! Every view draws the camera's cut, so the shadows of the drawn geometry are consistent with
//! it and casters off the camera still cast. With virtual geometry off (the default) a cluster
//! mesh draws its source clusters as an ordinary mesh.

use crate::mesh::MeshData;
use glam::{Mat4, Vec3};
use std::ops::Range;

/// The error a group of clusters was simplified with and the sphere it is measured from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodBounds {
    /// Mesh-local centre.
    pub center: Vec3,
    pub radius: f32,
    /// Mesh-local geometric error (metres at the mesh's scale); 0 for source clusters.
    pub error: f32,
}

/// One cluster of a [`ClusterMeshData`].
#[derive(Clone, Debug, PartialEq)]
pub struct Cluster {
    /// Its triangles: a range of the mesh's indices, a multiple of three long.
    pub indices: Range<u32>,
    /// Its simplification group; clusters of one group share `lod` and `parent`.
    pub group: u32,
    /// Its group's error and bounds.
    pub lod: LodBounds,
    /// The error and bounds of the group simplified from it; `None` at a root.
    pub parent: Option<LodBounds>,
}

/// A mesh and its cluster hierarchy (see the module). The source clusters (`lod.error` 0) take
/// the start of the index buffer, `0..n`, so that without virtual geometry the mesh draws them
/// alone, as an ordinary mesh.
#[derive(Clone, Debug, Default)]
pub struct ClusterMeshData {
    /// Every level's vertices and indices.
    pub mesh: MeshData,
    pub clusters: Vec<Cluster>,
}

/// Whether a viewport draws cluster meshes at a cut ([`Viewport::set_virtual_geometry`]).
///
/// [`Viewport::set_virtual_geometry`]: crate::renderer::Viewport::set_virtual_geometry
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum VirtualGeometry {
    /// Cluster meshes draw their source clusters, as ordinary meshes (the default).
    #[default]
    Off,
    /// Cluster meshes draw the cut whose projected error is at most `pixels` (in output
    /// pixels, from the camera).
    Cut { pixels: f32 },
}

/// What is wrong with a [`ClusterMeshData`].
#[derive(Clone, Debug, PartialEq)]
pub enum ClusterError {
    NoClusters,
    /// A cluster's index range is outside the indices or not whole triangles.
    Range {
        cluster: usize,
    },
    /// The source clusters do not cover `0..n` of the indices without gaps.
    Source,
    /// A cluster's parent error is below its own.
    Order {
        cluster: usize,
    },
    /// Clusters of one group disagree on `lod` or `parent`.
    Group {
        group: u32,
    },
    /// No group has the bounds a group's clusters name as their parent.
    Parent {
        group: u32,
    },
}

impl std::fmt::Display for ClusterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoClusters => write!(f, "a cluster mesh needs clusters"),
            Self::Range { cluster } => write!(
                f,
                "cluster {cluster}'s index range is outside the indices or not whole triangles"
            ),
            Self::Source => write!(
                f,
                "the source clusters (error 0) must cover the start of the indices without gaps"
            ),
            Self::Order { cluster } => {
                write!(f, "cluster {cluster}'s parent error is below its own")
            }
            Self::Group { group } => {
                write!(f, "the clusters of group {group} disagree on their bounds")
            }
            Self::Parent { group } => {
                write!(f, "no group has the parent bounds of group {group}")
            }
        }
    }
}

impl std::error::Error for ClusterError {}

/// A checked hierarchy as the renderer keeps it.
#[derive(Clone, Debug)]
pub(crate) struct ClusterTable {
    pub(crate) clusters: Vec<Cluster>,
    /// The groups as a tree: each with its clusters and the groups simplified into it.
    groups: Vec<GroupNode>,
    /// The groups without a parent.
    roots: Vec<u32>,
    /// Whether every group's sphere holds those of the groups simplified into it, so a view
    /// that misses a group misses all below it.
    nested: bool,
    /// The source clusters' indices: `0..source_indices`.
    pub(crate) source_indices: u32,
    pub(crate) source_triangles: u64,
}

impl ClusterMeshData {
    /// Checks the hierarchy (see [`ClusterError`]).
    pub fn validate(&self) -> Result<(), ClusterError> {
        self.table().map(|_| ())
    }

    pub(crate) fn table(&self) -> Result<ClusterTable, ClusterError> {
        if self.clusters.is_empty() {
            return Err(ClusterError::NoClusters);
        }
        let count = self.mesh.indices.len() as u32;
        let mut groups: std::collections::HashMap<u32, (LodBounds, Option<LodBounds>)> =
            Default::default();
        let mut source: Vec<Range<u32>> = Vec::new();
        for (i, c) in self.clusters.iter().enumerate() {
            let r = &c.indices;
            if r.start > r.end || r.end > count || !(r.end - r.start).is_multiple_of(3) {
                return Err(ClusterError::Range { cluster: i });
            }
            if c.parent.is_some_and(|p| p.error < c.lod.error) {
                return Err(ClusterError::Order { cluster: i });
            }
            let bounds = (c.lod, c.parent);
            if *groups.entry(c.group).or_insert(bounds) != bounds {
                return Err(ClusterError::Group { group: c.group });
            }
            if c.lod.error == 0.0 {
                source.push(r.clone());
            }
        }
        source.sort_by_key(|r| r.start);
        let mut end = 0;
        for r in &source {
            if r.start != end {
                return Err(ClusterError::Source);
            }
            end = r.end;
        }
        if end == 0 {
            return Err(ClusterError::Source);
        }
        // The tree of groups: a group's parent is the group whose own bounds its clusters name.
        let mut index: std::collections::HashMap<u32, u32> = Default::default();
        let mut nodes: Vec<(u32, GroupNode, Option<LodBounds>)> = Vec::new();
        for (i, c) in self.clusters.iter().enumerate() {
            let at = *index.entry(c.group).or_insert_with(|| {
                nodes.push((
                    c.group,
                    GroupNode {
                        lod: c.lod,
                        clusters: Vec::new(),
                        children: Vec::new(),
                    },
                    c.parent,
                ));
                nodes.len() as u32 - 1
            });
            nodes[at as usize].1.clusters.push(i as u32);
        }
        let by_bounds: std::collections::HashMap<[u32; 5], u32> = nodes
            .iter()
            .enumerate()
            .map(|(i, (_, node, _))| (bits(&node.lod), i as u32))
            .collect();
        let mut roots = Vec::new();
        for i in 0..nodes.len() {
            match nodes[i].2 {
                None => roots.push(i as u32),
                Some(parent) => {
                    let Some(&up) = by_bounds.get(&bits(&parent)) else {
                        return Err(ClusterError::Parent { group: nodes[i].0 });
                    };
                    nodes[up as usize].1.children.push(i as u32);
                }
            }
        }
        let groups: Vec<GroupNode> = nodes.into_iter().map(|(_, node, _)| node).collect();
        let nested = groups.iter().all(|g| {
            g.children.iter().all(|&c| {
                let c = &groups[c as usize].lod;
                g.lod.center.distance(c.center) + c.radius <= g.lod.radius * (1.0 + 1e-5) + 1e-5
            })
        });
        Ok(ClusterTable {
            clusters: self.clusters.clone(),
            groups,
            roots,
            nested,
            source_indices: end,
            source_triangles: u64::from(end / 3),
        })
    }
}

impl ClusterTable {
    /// The clusters of a cut (`selected`, per group, from [`CutView::select`]) that a view sees,
    /// into `emit`. `test` places a group's bounds against the view: `(out, inside)`, both
    /// conservative. Where the spheres nest, it walks the tree from the roots: a group out of
    /// the view drops everything below it, one inside takes it untested. Otherwise it tests
    /// each selected group. Returns the groups tested.
    pub(crate) fn visible(
        &self,
        selected: &[bool],
        mut test: impl FnMut(&LodBounds) -> (bool, bool),
        mut emit: impl FnMut(u32),
    ) -> u32 {
        let mut tested = 0;
        if !self.nested {
            for (g, group) in self.groups.iter().enumerate() {
                if selected[g] {
                    tested += 1;
                    if !test(&group.lod).0 {
                        group.clusters.iter().for_each(|&c| emit(c));
                    }
                }
            }
            return tested;
        }
        let mut stack: Vec<(u32, bool)> = self.roots.iter().map(|&g| (g, false)).collect();
        while let Some((g, inside)) = stack.pop() {
            let group = &self.groups[g as usize];
            let (out, inside) = if inside {
                (false, true)
            } else {
                tested += 1;
                test(&group.lod)
            };
            if out {
                continue;
            }
            if selected[g as usize] {
                group.clusters.iter().for_each(|&c| emit(c));
            } else {
                stack.extend(group.children.iter().map(|&c| (c, inside)));
            }
        }
        tested
    }
}

/// A group of clusters simplified together, in the tree of groups.
#[derive(Clone, Debug)]
struct GroupNode {
    lod: LodBounds,
    clusters: Vec<u32>,
    /// The groups whose clusters this group's were simplified from.
    children: Vec<u32>,
}

/// Bounds as a hash key, bit for bit: a group's clusters name their parent by its exact bounds.
fn bits(b: &LodBounds) -> [u32; 5] {
    [
        b.center.x.to_bits(),
        b.center.y.to_bits(),
        b.center.z.to_bits(),
        b.radius.to_bits(),
        b.error.to_bits(),
    ]
}

/// How far a cut is taken: from where, and how many output pixels a radian covers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CutView {
    pub(crate) eye: Vec3,
    /// Output pixels per unit of error at unit distance: `height / (2 tan(fov_y / 2))`.
    pub(crate) pixels_per_unit: f32,
    pub(crate) near: f32,
    pub(crate) budget: f32,
}

impl CutView {
    /// `bounds`' error as output pixels, for an instance at `world_from_local` (of largest
    /// axis scale `scale`): its error over the distance from the eye to the bounds' sphere.
    fn projected(&self, bounds: &LodBounds, world_from_local: &Mat4, scale: f32) -> f32 {
        let centre = world_from_local.transform_point3(bounds.center);
        let distance = (centre.distance(self.eye) - bounds.radius * scale).max(self.near);
        bounds.error * scale * self.pixels_per_unit / distance
    }

    /// The clusters drawn for an instance at `world_from_local`, in index order, into `out`:
    /// those whose own error is within the budget and whose parent's is not. Walks the tree of
    /// groups from the roots and stops at the first group fine enough, so it tests the groups
    /// above the cut and on it, not every cluster. Returns the groups tested.
    pub(crate) fn select(
        &self,
        table: &ClusterTable,
        world_from_local: Mat4,
        out: &mut Vec<u32>,
        selected: &mut Vec<bool>,
    ) -> u32 {
        selected.clear();
        selected.resize(table.groups.len(), false);
        let scale = [
            world_from_local.x_axis,
            world_from_local.y_axis,
            world_from_local.z_axis,
        ]
        .map(|a| a.truncate().length())
        .into_iter()
        .fold(0.0, f32::max);
        let mut tested = 0;
        let mut stack: Vec<u32> = table.roots.clone();
        while let Some(g) = stack.pop() {
            let group = &table.groups[g as usize];
            tested += 1;
            if group.children.is_empty()
                || self.projected(&group.lod, &world_from_local, scale) <= self.budget
            {
                out.extend_from_slice(&group.clusters);
                selected[g as usize] = true;
            } else {
                stack.extend_from_slice(&group.children);
            }
        }
        out.sort_unstable();
        tested
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(error: f32) -> LodBounds {
        LodBounds {
            center: Vec3::ZERO,
            radius: 1.0,
            error,
        }
    }

    /// Two source clusters (one group) under one root.
    fn two_level() -> ClusterMeshData {
        let mesh = MeshData {
            positions: vec![Vec3::ZERO; 4],
            normals: vec![Vec3::Y; 4],
            indices: vec![0, 1, 2, 0, 2, 3, 0, 1, 3],
            ..MeshData::default()
        };
        let source = |indices| Cluster {
            indices,
            group: 0,
            lod: bounds(0.0),
            parent: Some(bounds(0.1)),
        };
        ClusterMeshData {
            mesh,
            clusters: vec![
                source(0..3),
                source(3..6),
                Cluster {
                    indices: 6..9,
                    group: 1,
                    lod: bounds(0.1),
                    parent: None,
                },
            ],
        }
    }

    fn chosen(view: CutView, table: &ClusterTable, world_from_local: Mat4) -> Vec<u32> {
        let mut out = Vec::new();
        view.select(table, world_from_local, &mut out, &mut Vec::new());
        out
    }

    fn view(eye: Vec3, budget: f32) -> CutView {
        CutView {
            eye,
            pixels_per_unit: 1000.0,
            near: 0.1,
            budget,
        }
    }

    #[test]
    fn near_draws_the_source_far_the_root_and_never_both() {
        let table = two_level().table().unwrap();
        assert_eq!((table.source_indices, table.source_triangles), (6, 2));
        let cut = |eye| chosen(view(eye, 1.0), &table, Mat4::IDENTITY);
        assert_eq!(cut(Vec3::new(0.0, 0.0, 5.0)), [0, 1]);
        assert_eq!(cut(Vec3::new(0.0, 0.0, 500.0)), [2]);
        // The switch: 0.1 m at 1000 px per radian is a pixel at 100 m from the eye, measured
        // from the bounds' surface.
        assert_eq!(cut(Vec3::new(0.0, 0.0, 100.5)), [0, 1]);
        assert_eq!(cut(Vec3::new(0.0, 0.0, 101.5)), [2]);
        // A larger instance has larger errors: it switches farther away.
        let big = chosen(
            view(Vec3::new(0.0, 0.0, 150.0), 1.0),
            &table,
            Mat4::from_scale(Vec3::splat(2.0)),
        );
        assert_eq!(big, [0, 1]);
        // A zero budget always draws the source.
        let zero = chosen(view(Vec3::new(0.0, 0.0, 1e6), 0.0), &table, Mat4::IDENTITY);
        assert_eq!(zero, [0, 1]);
    }

    #[test]
    fn a_view_reaches_the_cut_it_sees_and_skips_what_it_misses() {
        let table = two_level().table().unwrap();
        assert!(table.nested);
        let cut = |selected: &[bool], side: (bool, bool)| {
            let mut seen = Vec::new();
            let tested = table.visible(selected, |_| side, |c| seen.push(c));
            seen.sort();
            (seen, tested)
        };
        // The cut is the source group (0): seen whole, tested only at the root when inside.
        let source = [true, false];
        assert_eq!(cut(&source, (false, false)), (vec![0, 1], 2));
        assert_eq!(cut(&source, (false, true)), (vec![0, 1], 1));
        assert_eq!(cut(&source, (true, false)), (vec![], 1));
        // The cut is the root.
        assert_eq!(cut(&[false, true], (false, false)), (vec![2], 1));
    }

    #[test]
    fn a_broken_hierarchy_is_refused() {
        assert!(two_level().validate().is_ok());
        let mut data = two_level();
        data.clusters[0].indices = 0..4;
        assert_eq!(data.validate(), Err(ClusterError::Range { cluster: 0 }));
        let mut data = two_level();
        data.clusters[1].parent = Some(bounds(0.2));
        assert_eq!(data.validate(), Err(ClusterError::Group { group: 0 }));
        let mut data = two_level();
        data.clusters[2].lod.error = 0.2;
        data.clusters[2].parent = Some(bounds(0.1));
        assert_eq!(data.validate(), Err(ClusterError::Order { cluster: 2 }));
        let mut data = two_level();
        data.clusters[1].indices = 6..9;
        data.clusters[2].indices = 3..6;
        assert_eq!(data.validate(), Err(ClusterError::Source));
        assert_eq!(
            ClusterMeshData::default().validate(),
            Err(ClusterError::NoClusters)
        );
        // A group naming a parent no group has.
        let mut data = two_level();
        for c in &mut data.clusters[..2] {
            c.parent = Some(bounds(0.3));
        }
        assert_eq!(data.validate(), Err(ClusterError::Parent { group: 0 }));
    }
}
