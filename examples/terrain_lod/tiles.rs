//! The matched baseline: mmorpg's terrain tiles (`crates/mmorpg-presentation/src/tiles.rs`,
//! mmorpg#526), ported onto these samples through the public `World` API. The policy is the
//! game's, in metres:
//!
//! - square tiles of 128 m; a **near** level at every sample within 160 m of the camera (to the
//!   tile's bounds), kept until 176 m (16 m hysteresis);
//! - a **far** level for every tile at every second sample, always resident, merged into
//!   chunks of 2 × 2 and 4 × 4 tiles, the fewest chunks that hold no near tile drawn
//!   (`Tiles::far_cover`);
//! - near levels streamed: built ahead within 208 m, nearest and wanted first, two a frame once
//!   the first frame's are resident; evicted beyond 256 m; a tile draws near only once its near
//!   level is resident;
//! - a skirt below each tile edge, as deep as the coarse edge strays from the fine one plus
//!   0.5 m, on both levels, so a near tile beside a far one shows no crack.
//!
//! Mismatches with the game, kept on purpose so all paths draw the same surface: one material
//! and the source normals on every level (the game's near level is textured with overlays, its
//! far level baked vertex colours, a separate rock draw and stride-2 normals); no terrain holes;
//! every far tile and chunk uploaded up front (the game uploads a draw when first drawn).

use super::terrain::Terrain;
use glam::Vec3;
use render_engine::{
    mesh::MeshData,
    world::{MeshId, World},
};
use std::collections::BTreeMap;

const TILE_METRES: f32 = 128.0;
const NEAR_METRES: f32 = 160.0;
const NEAR_HYSTERESIS_METRES: f32 = 16.0;
const PREFETCH_METRES: f32 = 208.0;
const EVICT_METRES: f32 = 256.0;
const BUILDS_PER_FRAME: usize = 2;
const FAR_STRIDE: u32 = 2;
const CHUNK_SIDES: [usize; 2] = [2, 4];

struct Tile {
    /// Cells `[first column, first row, end column, end row]`.
    cells: [u32; 4],
    min: Vec3,
    max: Vec3,
    skirt: f32,
    far: MeshId,
}

struct Chunk {
    tiles: Vec<usize>,
    mesh: MeshId,
}

pub struct Tiles {
    columns: usize,
    rows: usize,
    tiles: Vec<Tile>,
    chunks: Vec<Vec<Chunk>>,
    near: BTreeMap<usize, MeshId>,
    wanted: Vec<bool>,
    /// Bytes of the meshes resident now (vertex streams and indices, as the engine stores them).
    pub resident_bytes: u64,
    near_bytes: BTreeMap<usize, u64>,
    /// Near levels built and evicted by the last update.
    pub built: usize,
    pub evicted: usize,
}

/// Bytes the engine keeps for a mesh: 12 + 12 bytes of position and normal and a 44-byte
/// surface vertex (uv, tangent, colour, wind weights) per vertex, 4 per index.
pub fn mesh_bytes(mesh: &MeshData) -> u64 {
    mesh.positions.len() as u64 * 68 + mesh.indices.len() as u64 * 4
}

impl Tiles {
    pub fn new(terrain: &Terrain, world: &mut World) -> Self {
        let tile_cells = (TILE_METRES / terrain.spacing).round() as u32;
        let columns = terrain.cells.div_ceil(tile_cells) as usize;
        let rows = columns;
        let mut resident_bytes = 0;
        let mut tiles = Vec::with_capacity(columns * rows);
        let mut far_meshes = Vec::with_capacity(columns * rows);
        for row in 0..rows as u32 {
            for column in 0..columns as u32 {
                let cells = [
                    column * tile_cells,
                    row * tile_cells,
                    ((column + 1) * tile_cells).min(terrain.cells),
                    ((row + 1) * tile_cells).min(terrain.cells),
                ];
                let skirt = skirt_depth(terrain, cells);
                let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
                for z in cells[1]..=cells[3] {
                    for x in cells[0]..=cells[2] {
                        low = low.min(terrain.h(x, z));
                        high = high.max(terrain.h(x, z));
                    }
                }
                let (a, b) = (
                    terrain.position(cells[0], cells[1]),
                    terrain.position(cells[2], cells[3]),
                );
                let far = level(terrain, cells, FAR_STRIDE, skirt);
                resident_bytes += mesh_bytes(&far);
                far_meshes.push(far);
                tiles.push(Tile {
                    cells,
                    min: Vec3::new(a.x, low - skirt, a.z),
                    max: Vec3::new(b.x, high + 0.1, b.z),
                    skirt,
                    far: world.add_mesh(far_meshes.last().expect("pushed")),
                });
            }
        }
        let mut chunks = Vec::new();
        for side in CHUNK_SIDES {
            let (across, down) = (columns.div_ceil(side), rows.div_ceil(side));
            let mut level_chunks = Vec::with_capacity(across * down);
            for row in 0..down {
                for column in 0..across {
                    let members: Vec<usize> = (row * side..((row + 1) * side).min(rows))
                        .flat_map(|r| {
                            (column * side..((column + 1) * side).min(columns))
                                .map(move |c| r * columns + c)
                        })
                        .collect();
                    let mut merged = MeshData::default();
                    for &tile in &members {
                        append(&mut merged, &far_meshes[tile]);
                    }
                    resident_bytes += mesh_bytes(&merged);
                    level_chunks.push(Chunk {
                        tiles: members,
                        mesh: world.add_mesh(&merged),
                    });
                }
            }
            chunks.push(level_chunks);
        }
        Self {
            columns,
            rows,
            wanted: vec![false; tiles.len()],
            tiles,
            chunks,
            near: BTreeMap::new(),
            resident_bytes,
            near_bytes: BTreeMap::new(),
            built: 0,
            evicted: 0,
        }
    }

    fn distance(&self, index: usize, eye: Vec3) -> f32 {
        let tile = &self.tiles[index];
        (tile.min - eye)
            .max(eye - tile.max)
            .max(Vec3::ZERO)
            .length()
    }

    /// The game's `Streamer::update` (eager: every wanted tile is essential) for this camera.
    pub fn update(&mut self, terrain: &Terrain, world: &mut World, eye: Vec3) {
        let first = self.near.is_empty();
        let mut missing = Vec::new();
        self.built = 0;
        self.evicted = 0;
        for index in 0..self.tiles.len() {
            let distance = self.distance(index, eye);
            let reach = NEAR_METRES
                + if self.wanted[index] {
                    NEAR_HYSTERESIS_METRES
                } else {
                    0.0
                };
            self.wanted[index] = distance <= reach;
            if distance > EVICT_METRES {
                if let Some(mesh) = self.near.remove(&index) {
                    world.remove_mesh(mesh);
                    self.resident_bytes -= self.near_bytes.remove(&index).unwrap_or(0);
                    self.evicted += 1;
                }
            } else if !self.near.contains_key(&index) && distance <= PREFETCH_METRES {
                missing.push((!self.wanted[index], distance, index));
            }
        }
        missing.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let limit = if first {
            missing
                .iter()
                .filter(|m| !m.0)
                .count()
                .max(BUILDS_PER_FRAME)
        } else {
            BUILDS_PER_FRAME
        };
        for &(_, _, index) in missing.iter().take(limit) {
            let tile = &self.tiles[index];
            let mesh = level(terrain, tile.cells, 1, tile.skirt);
            let bytes = mesh_bytes(&mesh);
            self.resident_bytes += bytes;
            self.near_bytes.insert(index, bytes);
            self.near.insert(index, world.add_mesh(&mesh));
            self.built += 1;
        }
    }

    /// Removes every level and chunk from the world.
    pub fn release(self, world: &mut World) {
        let far = self.tiles.iter().map(|t| t.far);
        let chunks = self.chunks.iter().flatten().map(|c| c.mesh);
        for mesh in far.chain(chunks).chain(self.near.into_values()) {
            world.remove_mesh(mesh);
        }
    }

    /// The meshes to draw: resident near levels of wanted tiles, and the far chunks and tiles
    /// that cover the rest.
    pub fn meshes(&self) -> Vec<MeshId> {
        let near = |tile: usize| self.wanted[tile] && self.near.contains_key(&tile);
        let mut out: Vec<MeshId> = (0..self.tiles.len())
            .filter(|&t| near(t))
            .map(|t| self.near[&t])
            .collect();
        let top = CHUNK_SIDES.len() - 1;
        for index in 0..self.chunks[top].len() {
            self.cover(top, index, &near, &mut out);
        }
        out
    }

    fn cover(
        &self,
        level: usize,
        index: usize,
        near: &dyn Fn(usize) -> bool,
        out: &mut Vec<MeshId>,
    ) {
        let chunk = &self.chunks[level][index];
        if !chunk.tiles.iter().any(|&tile| near(tile)) {
            out.push(chunk.mesh);
        } else if level == 0 {
            out.extend(
                chunk
                    .tiles
                    .iter()
                    .filter(|&&tile| !near(tile))
                    .map(|&tile| self.tiles[tile].far),
            );
        } else {
            let (side, child) = (CHUNK_SIDES[level], CHUNK_SIDES[level - 1]);
            let per_row = self.columns.div_ceil(side);
            let child_row = self.columns.div_ceil(child);
            let (column, row) = (index % per_row, index / per_row);
            let ratio = side / child;
            for r in row * ratio..((row + 1) * ratio).min(self.rows.div_ceil(child)) {
                for c in column * ratio..((column + 1) * ratio).min(child_row) {
                    self.cover(level - 1, r * child_row + c, near, out);
                }
            }
        }
    }
}

/// The game's `skirt_depth`: how far a far edge strays from the fine one, plus 0.5 m.
fn skirt_depth(t: &Terrain, [c0, r0, c1, r1]: [u32; 4]) -> f32 {
    let mut stray: f32 = 0.0;
    let mut edge = |at: &dyn Fn(u32) -> f32, lo: u32, hi: u32| {
        let mut i = lo;
        while i + FAR_STRIDE <= hi {
            let line = (at(i) + at(i + FAR_STRIDE)) / 2.0;
            for j in i + 1..i + FAR_STRIDE {
                stray = stray.max((at(j) - line).abs());
            }
            i += FAR_STRIDE;
        }
    };
    edge(&|c| t.h(c, r0), c0, c1);
    edge(&|c| t.h(c, r1), c0, c1);
    edge(&|r| t.h(c0, r), r0, r1);
    edge(&|r| t.h(c1, r), r0, r1);
    stray + 0.5
}

/// Samples from `lo` to `hi` every `stride`, always ending at `hi`.
fn along(lo: u32, hi: u32, stride: u32) -> Vec<u32> {
    let mut out: Vec<u32> = (lo..=hi).step_by(stride as usize).collect();
    if out.last() != Some(&hi) {
        out.push(hi);
    }
    out
}

/// A tile's level: its cells every `stride` samples, with skirts `depth` deep.
fn level(t: &Terrain, cells: [u32; 4], stride: u32, depth: f32) -> MeshData {
    let [c0, r0, c1, r1] = cells;
    let (columns, rows) = (along(c0, c1, stride), along(r0, r1, stride));
    let mut out = MeshData::default();
    for &z in &rows {
        for &x in &columns {
            out.positions.push(t.position(x, z));
            out.normals.push(t.normal(x, z));
        }
    }
    let across = columns.len() as u32;
    for r in 0..rows.len() as u32 - 1 {
        for c in 0..across - 1 {
            let a = r * across + c;
            let (b, cc, d) = (a + 1, a + across + 1, a + across);
            out.indices.extend_from_slice(&[a, cc, b, a, d, cc]);
        }
    }
    // The game's skirts: each edge's samples at the surface and `depth` below, both faces.
    let sides: [Vec<(u32, u32)>; 4] = [
        columns.iter().map(|&c| (c, r0)).collect(),
        columns.iter().map(|&c| (c, r1)).collect(),
        rows.iter().map(|&r| (c0, r)).collect(),
        rows.iter().map(|&r| (c1, r)).collect(),
    ];
    for side in sides {
        let base = out.positions.len() as u32;
        for &(x, z) in &side {
            let p = t.position(x, z);
            for y in [p.y, p.y - depth] {
                out.positions.push(Vec3::new(p.x, y, p.z));
                out.normals.push(t.normal(x, z));
            }
        }
        for k in 0..side.len() as u32 - 1 {
            let (top, bottom) = (base + 2 * k, base + 2 * k + 1);
            let (next_top, next_bottom) = (top + 2, bottom + 2);
            out.indices.extend_from_slice(&[
                top,
                bottom,
                next_top,
                next_top,
                bottom,
                next_bottom,
                top,
                next_top,
                bottom,
                next_top,
                next_bottom,
                bottom,
            ]);
        }
    }
    out
}

fn append(out: &mut MeshData, part: &MeshData) {
    let base = out.positions.len() as u32;
    out.positions.extend_from_slice(&part.positions);
    out.normals.extend_from_slice(&part.normals);
    out.indices.extend(part.indices.iter().map(|i| base + i));
}
