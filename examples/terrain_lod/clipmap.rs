//! The specialised experiment (#216): a geometry clipmap, nested regular grids around the
//! camera, built on the consumer side from the samples and drawn through the public `World`
//! API, as the game's tiles are. No engine change: the engine sees ordinary meshes.
//!
//! - Level `L` is a square of `n × n` cells every `2^L` samples, its corner snapped to
//!   multiples of `2^(L+1)` samples nearest the camera, so it sits within one of its cells of
//!   centred. Each level leaves out the cells the finer level covers; the finer square's
//!   borders always lie on the coarser level's cell lines, so no trim strips are needed.
//! - The finest level drawn is the first whose half-width is at least the camera's height
//!   above the ground below it; finer levels are dropped as the camera rises.
//! - Each level is cut into 4 × 4 blocks, one mesh each, so the engine culls them per view.
//!   A block keeps a full grid of vertices (those of cells outside the terrain or under the
//!   finer level stay unreferenced), so when its level moves and its cells are the same it
//!   uploads new positions and normals alone (`set_mesh_positions_normals`), else it is
//!   rebuilt (`set_mesh`).
//! - **Seams:** a level's outer border takes the coarser level's heights at its odd samples
//!   (the midpoint of the coarse edge or diagonal they lie on), so both levels meet on the same
//!   line, crack-free without skirts. The two triangles of every cell split along the same
//!   diagonal on every level, so a fully morphed fine cell lies in its coarse triangle.
//!   `stitch: false` leaves the border at its own heights: a control that must crack.
//! - **Morph** (`morph: true`): towards its outer border each level blends its odd samples to
//!   the coarser heights over the outer eighth of its width (Losasso and Hoppe's transition
//!   band), by the camera's distance, so a sample has fully become coarse before the coarser
//!   level takes it over. The blend moves with the camera: every frame the blocks whose blend
//!   changed upload new positions. A GPU clipmap would move its levels and blend in its vertex
//!   shader from a height texture, uploading only the rows a move uncovers; the engine has no
//!   such vertex path, so this experiment pays both in uploads, which the benchmark counts.
//!   Without morph a level's samples snap to the coarse ones as the level moves (popping).

use super::terrain::Terrain;
use super::tiles::mesh_bytes;
use glam::Vec3;
use render_engine::{
    mesh::MeshData,
    world::{MeshId, World},
};

const BLOCKS: u32 = 4;

struct Block {
    mesh: MeshId,
    /// Sample coordinates of each vertex.
    vertices: Vec<(u32, u32)>,
    /// Per vertex: its own height, and the one it blends to (the coarser level's; its own at
    /// even samples, on the coarsest level and on an unstitched border).
    heights: Vec<(f32, f32)>,
    /// Per vertex: whether it lies on the level's outer border.
    border: Vec<bool>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    alphas: Vec<f32>,
    bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Placement {
    /// Sample coordinates of the level's corner.
    origin: (i64, i64),
    /// The finer level's square (corner and side in samples) left out, if one is drawn.
    hole: Option<(i64, i64, i64)>,
}

/// Where a sample lies in the world: the terrain's origin and spacing.
#[derive(Clone, Copy)]
struct Frame {
    origin: f32,
    spacing: f32,
}

pub struct Clipmap {
    /// Cells along a level's side.
    n: u32,
    levels: u32,
    morph: bool,
    stitch: bool,
    placements: Vec<Option<Placement>>,
    blocks: Vec<Vec<Option<Block>>>,
    camera: (f32, f32),
    frame: Frame,
    pub resident_bytes: u64,
}

impl Clipmap {
    /// `n` cells a level side; enough levels that the coarsest spans twice the terrain.
    pub fn new(terrain: &Terrain, n: u32, morph: bool, stitch: bool) -> Self {
        assert!(
            n.is_multiple_of(2 * BLOCKS),
            "blocks of whole, even cell counts"
        );
        let mut levels = 1;
        while n << (levels - 1) < 2 * terrain.cells {
            levels += 1;
        }
        assert!(
            terrain.cells.is_multiple_of(2 << (levels - 1)),
            "the coarsest level's corners must fall on samples"
        );
        Self {
            n,
            levels,
            morph,
            stitch,
            placements: vec![None; levels as usize],
            blocks: (0..levels)
                .map(|_| (0..BLOCKS * BLOCKS).map(|_| None).collect())
                .collect(),
            camera: (f32::NAN, f32::NAN),
            frame: Frame {
                origin: terrain.origin(),
                spacing: terrain.spacing,
            },
            resident_bytes: 0,
        }
    }

    pub fn levels(&self) -> u32 {
        self.levels
    }

    pub fn update(&mut self, terrain: &Terrain, world: &mut World, eye: Vec3) {
        let camera = terrain.to_samples(eye.x, eye.z);
        let above = (eye.y - terrain.ground_below(eye.x, eye.z, 0.0)).max(0.0);
        let finest = (0..self.levels)
            .find(|&l| ((self.n / 2) << l) as f32 * terrain.spacing >= above)
            .unwrap_or(self.levels - 1);
        let mut finer: Option<(i64, i64, i64)> = None;
        for level in 0..self.levels {
            let placement = (level >= finest).then(|| {
                let stride = 1i64 << level;
                let snap = |c: f32| {
                    let corner = f64::from(c) - f64::from(self.n / 2) * stride as f64;
                    (corner / (2 * stride) as f64).round() as i64 * 2 * stride
                };
                Placement {
                    origin: (snap(camera.0), snap(camera.1)),
                    hole: finer,
                }
            });
            if let Some(p) = placement {
                finer = Some((p.origin.0, p.origin.1, i64::from(self.n) << level));
            }
            if placement != self.placements[level as usize] {
                self.placements[level as usize] = placement;
                self.rebuild(terrain, world, level, camera);
            } else if self.morph && camera != self.camera && placement.is_some() {
                self.blend(world, level, camera);
            }
        }
        self.camera = camera;
    }

    /// The blend of a vertex towards the coarser level: 1 on the border, and with morph from 0
    /// to 1 across the outer eighth of the level by the camera's distance in samples.
    fn alpha(&self, level: u32, camera: (f32, f32), at: (u32, u32), border: bool) -> f32 {
        if border {
            return 1.0;
        }
        if !self.morph {
            return 0.0;
        }
        let stride = (1u32 << level) as f32;
        let d = (at.0 as f32 - camera.0)
            .abs()
            .max((at.1 as f32 - camera.1).abs());
        let end = (self.n as f32 / 2.0 - 1.0) * stride;
        let start = end - self.n as f32 / 8.0 * stride;
        ((d - start) / (end - start)).clamp(0.0, 1.0)
    }

    fn rebuild(&mut self, terrain: &Terrain, world: &mut World, level: u32, camera: (f32, f32)) {
        let placement = self.placements[level as usize];
        let blends = level + 1 < self.levels;
        let stride = 1i64 << level;
        let per_block = self.n / BLOCKS;
        let row = per_block + 1;
        let cells = i64::from(terrain.cells);
        for block in 0..BLOCKS * BLOCKS {
            let built = placement.and_then(|p| {
                let (bx, bz) = (block % BLOCKS, block / BLOCKS);
                let side = i64::from(self.n) * stride;
                let sample = |c: u32, o: i64, b: u32| o + i64::from(b * per_block + c) * stride;
                let mut indices = Vec::new();
                for cz in 0..per_block {
                    for cx in 0..per_block {
                        let (x, z) = (sample(cx, p.origin.0, bx), sample(cz, p.origin.1, bz));
                        if x < 0 || z < 0 || x + stride > cells || z + stride > cells {
                            continue;
                        }
                        if let Some((hx, hz, hs)) = p.hole
                            && x >= hx
                            && x + stride <= hx + hs
                            && z >= hz
                            && z + stride <= hz + hs
                        {
                            continue;
                        }
                        let a = cz * row + cx;
                        let (b, c, d) = (a + 1, a + row + 1, a + row);
                        indices.extend_from_slice(&[a, c, b, a, d, c]);
                    }
                }
                if indices.is_empty() {
                    return None;
                }
                let count = (row * row) as usize;
                let (mut vertices, mut heights, mut border, mut normals) = (
                    Vec::with_capacity(count),
                    Vec::with_capacity(count),
                    Vec::with_capacity(count),
                    Vec::with_capacity(count),
                );
                for vz in 0..row {
                    for vx in 0..row {
                        let (x, z) = (sample(vx, p.origin.0, bx), sample(vz, p.origin.1, bz));
                        // Unreferenced vertices outside the terrain take its edge's samples.
                        let at = (x.clamp(0, cells) as u32, z.clamp(0, cells) as u32);
                        let edge = x == p.origin.0
                            || x == p.origin.0 + side
                            || z == p.origin.1
                            || z == p.origin.1 + side;
                        let own = terrain.h(at.0, at.1);
                        let coarse = if blends {
                            coarse_height(terrain, at, stride as u32)
                        } else {
                            own
                        };
                        vertices.push(at);
                        heights.push((own, coarse));
                        border.push(edge && blends && self.stitch);
                        normals.push(terrain.normal(at.0, at.1));
                    }
                }
                let alphas: Vec<f32> = vertices
                    .iter()
                    .zip(&border)
                    .map(|(&at, &edge)| self.alpha(level, camera, at, edge))
                    .collect();
                Some((vertices, heights, border, normals, indices, alphas))
            });
            let slot = &mut self.blocks[level as usize][block as usize];
            match (slot.take(), built) {
                (Some(old), None) => {
                    world.remove_mesh(old.mesh);
                    self.resident_bytes -= old.bytes;
                }
                (old, Some((vertices, heights, border, normals, indices, alphas))) => {
                    let positions = positions(&vertices, &heights, &alphas, self.frame);
                    let (mesh, bytes) = match old {
                        Some(old) if old.indices == indices => {
                            world.set_mesh_positions_normals(old.mesh, &positions, &normals);
                            (old.mesh, old.bytes)
                        }
                        old => {
                            let data = MeshData {
                                positions,
                                normals: normals.clone(),
                                indices: indices.clone(),
                                ..Default::default()
                            };
                            let bytes = mesh_bytes(&data);
                            self.resident_bytes += bytes;
                            let id = match old {
                                Some(old) => {
                                    self.resident_bytes -= old.bytes;
                                    world.set_mesh(old.mesh, &data);
                                    old.mesh
                                }
                                None => world.add_mesh(&data),
                            };
                            (id, bytes)
                        }
                    };
                    *slot = Some(Block {
                        mesh,
                        vertices,
                        heights,
                        border,
                        normals,
                        indices,
                        alphas,
                        bytes,
                    });
                }
                (None, None) => {}
            }
        }
    }

    /// Re-uploads the positions of a level's blocks whose blend changed with the camera.
    fn blend(&mut self, world: &mut World, level: u32, camera: (f32, f32)) {
        for b in 0..self.blocks[level as usize].len() {
            let Some(block) = &self.blocks[level as usize][b] else {
                continue;
            };
            let alphas: Vec<f32> = block
                .vertices
                .iter()
                .zip(&block.border)
                .map(|(&at, &edge)| self.alpha(level, camera, at, edge))
                .collect();
            let changed = alphas
                .iter()
                .zip(&block.alphas)
                .zip(&block.heights)
                .any(|((a, b), h)| (a - b).abs() > 1e-4 && h.0 != h.1);
            if !changed {
                continue;
            }
            let frame = self.frame;
            let block = self.blocks[level as usize][b]
                .as_mut()
                .expect("checked above");
            let positions = positions(&block.vertices, &block.heights, &alphas, frame);
            world.set_mesh_positions_normals(block.mesh, &positions, &block.normals);
            block.alphas = alphas;
        }
    }

    /// Removes every block from the world.
    pub fn release(self, world: &mut World) {
        for block in self.blocks.into_iter().flatten().flatten() {
            world.remove_mesh(block.mesh);
        }
    }

    /// The meshes of the levels drawn now.
    pub fn meshes(&self) -> Vec<MeshId> {
        self.blocks
            .iter()
            .flatten()
            .flatten()
            .map(|block| block.mesh)
            .collect()
    }
}

/// The coarser level's height at a sample of a level `stride` samples apart: its own at even
/// samples, else the midpoint of the coarse edge or diagonal it lies on.
fn coarse_height(t: &Terrain, (x, z): (u32, u32), stride: u32) -> f32 {
    let (odd_x, odd_z) = ((x / stride) % 2 == 1, (z / stride) % 2 == 1);
    match (odd_x, odd_z) {
        (false, false) => t.h(x, z),
        (true, false) => 0.5 * (t.h(x - stride, z) + t.h(x + stride, z)),
        (false, true) => 0.5 * (t.h(x, z - stride) + t.h(x, z + stride)),
        // Every cell splits along its (x, z)–(x + 1, z + 1) diagonal.
        (true, true) => 0.5 * (t.h(x - stride, z - stride) + t.h(x + stride, z + stride)),
    }
}

fn positions(
    vertices: &[(u32, u32)],
    heights: &[(f32, f32)],
    alphas: &[f32],
    frame: Frame,
) -> Vec<Vec3> {
    vertices
        .iter()
        .zip(heights)
        .zip(alphas)
        .map(|((&(x, z), &(own, coarse)), &a)| {
            Vec3::new(
                frame.origin + x as f32 * frame.spacing,
                own + (coarse - own) * a,
                frame.origin + z as f32 * frame.spacing,
            )
        })
        .collect()
}
