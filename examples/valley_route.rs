//! Evidence for #165, not a gate: the opt-in virtual geometry cut on its designated workload,
//! worldgen's geological valley (worldgen#76), against worldgen's own conventional LOD and
//! full source, along worldgen's own fly-through.
//!
//! The scene is worldgen's benchmark scene: the 64 chunks of 240 m of `valley_scene_coords`,
//! each the visual detail mesh `generate_valley_detail` makes at a density tier (`1m`: 88
//! cells a chunk side, `10m`: 280), with its ledges and overhangs: no heightfield. The route
//! is the native viewer's (`apps/wgpu-viewer/src/route.rs`, ported): 30 s at 60 frames from
//! close-up cliff rocks over a fast flight down the floor across chunk borders to a rise
//! looking down the valley at the mountains, a pure function of the seed.
//!
//! Paths, every one drawing the same chunks with one vertex-coloured material under one
//! shadowed sun at 1280 × 720:
//!
//! - `source`: each chunk's cluster mesh with virtual geometry off: exactly the chunk's grid
//!   as worldgen triangulates it (worldgen's reference mode), the image reference.
//! - `lod`: worldgen's conventional LOD (`valley_lod_profile`): per chunk, by its Chebyshev
//!   distance in chunks from the camera's chunk, the tier's resolution within 1, half within
//!   3 and a quarter beyond, each with a 6 m skirt. Settled: every band's mesh is generated
//!   and uploaded up front (worldgen's capture runs settle too; its timed runs stream).
//! - `cut-1px`, `cut-1px-gpu`: each chunk's hierarchy from `ClusterMeshData::from_grid`
//!   (`Diagonal::Anti`, about 8 cells a cluster side) at a 1 px cut, selected in `prepare` or
//!   by the compute pass (`CutSelection::Gpu`, where the device can).
//! - `lod-fine` and `cut-4px-gpu`, to bracket equal quality: worldgen's bands each a step
//!   finer (full resolution within 3 chunks, half beyond) and the GPU cut at 4 px.
//! - `cut-1px-gpu-streamed`: the GPU cut at 1 px with residency that follows it, per chunk.
//!   - The CPU keeps each chunk's hierarchy without 0, 1, … of its finest levels
//!     (`GridClusters::drop_levels`), as a cached build would.
//!   - The GPU holds, for each chunk, the coarsest of them whose leaves the cut would not want
//!     finer. It refines the worst chunks first and coarsens with a margin, at most two swaps a
//!     frame each way.
//!   - Every path starts settled at the first pose.
//! - `--split N|auto`: the cluster paths draw each chunk as `N × N` tiles, each its own
//!   hierarchy; `auto` picks the fewest tiles whose meshes take 16-bit indices when compact
//!   (at most 65 536 vertices: 280 cells → 2, 884 → 4).
//! - `--compact [QUANTUM]`: every mesh in compact vertices (`World::add_compact_mesh`, 16 bytes
//!   a vertex, positions on a grid of QUANTUM metres, default 1/128). The `source` path keeps a
//!   full-vertex copy as the image reference, so the error includes the quantization
//!   (`--no-full-reference` drops it where it would not fit).
//!
//! It reports, per tier: generation (worldgen, per chunk and resolution), the hierarchy's
//! build and upload cost, and per path the measures of `terrain_lod` (`terrain_lod/measure.rs`):
//! holes against the source frame, image error, pops, triangles and draws in the camera's view
//! and the shadow views (whose casters include chunks off the camera), CPU and GPU time per
//! frame, and the mesh bytes resident.
//!
//! `cargo run --release --example valley_route -- [--tier 1m|10m] [--repeats N] [--quick]
//! [--threads N] [--paths a,b] [--compact [QUANTUM]] [--no-full-reference] [--out DIR]` (default both tiers, 3 repeats, out `target/valley_route`;
//! `--quick` takes every fourth frame and one repeat). Writes `summary.json`, `frames.csv`,
//! stills at the viewer's still frames and a 2 × 2 video per tier (source, lod / cut-1px,
//! cut-1px-gpu; with `ffmpeg` on the path).

#[path = "terrain_lod/measure.rs"]
mod measure;

use glam::{Mat4, Vec3, Vec4};
use measure::*;
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::MeshData,
    renderer::{Renderer, Viewport},
    scene::*,
    virtual_geometry::{
        ClusterMeshData, CutSelection, Diagonal, GridClusters, LodBounds, VirtualGeometry,
    },
    world::{Instance, MaterialId, MeshId, ShadowCasting, World},
};
use std::{
    io::Write as _,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use worldgen_core::{
    ChunkConfig, ChunkCoord, TerrainSurface, ValleyDensityTier, ValleyDetailMesh, WorldConfig,
    generate_valley_detail, valley_scene_coords,
};

const SEED: &str = "geological valley";
const FPS: f32 = 60.0;
const ROUTE_SECONDS: f32 = 30.0;
/// Depth of worldgen's LOD skirts, metres.
const SKIRT: f32 = 6.0;
/// The viewer's stills.
const STILLS: [(&str, usize); 4] = [
    ("closeup", 150),
    ("transition", 660),
    ("rise", 1380),
    ("mountains", 1740),
];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Source,
    /// worldgen's bands, or (`fine`) each band a step finer: full resolution within 3 chunks,
    /// half beyond.
    Lod {
        fine: bool,
    },
    Cut {
        gpu: bool,
        pixels: f32,
    },
    /// The GPU-selected 1 px cut over hierarchies streamed per chunk: each chunk resident without
    /// as many of its finest levels as the cut can do without (`GridClusters::drop_levels`).
    Streamed,
}

const PATHS: [(&str, Kind); 7] = [
    ("source", Kind::Source),
    ("lod", Kind::Lod { fine: false }),
    (
        "cut-1px",
        Kind::Cut {
            gpu: false,
            pixels: 1.0,
        },
    ),
    (
        "cut-1px-gpu",
        Kind::Cut {
            gpu: true,
            pixels: 1.0,
        },
    ),
    ("lod-fine", Kind::Lod { fine: true }),
    (
        "cut-4px-gpu",
        Kind::Cut {
            gpu: true,
            pixels: 4.0,
        },
    ),
    ("cut-1px-gpu-streamed", Kind::Streamed),
];

/// Chunk hierarchies the streamed path swaps a frame, at most, to refine and to coarsen each.
const SWAPS_PER_FRAME: usize = 2;
/// A chunk coarsens when its coarser hierarchy would stay within this share of the budget.
const COARSEN_BELOW: f32 = 0.5;

/// A chunk's hierarchy without its finest `drop` levels, kept on the CPU (a cached build).
struct Variant {
    data: ClusterMeshData,
    bytes: u64,
    /// Its leaf groups' bounds: whether the cut would want finer.
    leaves: Vec<LodBounds>,
}

impl Variant {
    fn new(data: ClusterMeshData, storage: Storage) -> Self {
        let parents: std::collections::HashSet<[u32; 5]> = data
            .clusters
            .iter()
            .filter_map(|c| c.parent.map(|p| key(&p)))
            .collect();
        let mut seen = std::collections::HashSet::new();
        let leaves = data
            .clusters
            .iter()
            .filter(|c| !parents.contains(&key(&c.lod)) && seen.insert(key(&c.lod)))
            .map(|c| c.lod)
            .collect();
        Self {
            bytes: storage.bytes(&data.mesh),
            data,
            leaves,
        }
    }

    /// Its leaves' largest error from `eye`, in output pixels (the engine's projection).
    fn worst(&self, eye: Vec3) -> f32 {
        self.leaves
            .iter()
            .map(|b| projected(b, eye))
            .fold(0.0, f32::max)
    }
}

fn key(b: &LodBounds) -> [u32; 5] {
    [b.center.x, b.center.y, b.center.z, b.radius, b.error].map(f32::to_bits)
}

/// `b`'s error from `eye` in output pixels, as the engine projects it (`CutView::projected`).
fn projected(b: &LodBounds, eye: Vec3) -> f32 {
    let pixels_per_unit = HEIGHT as f32 / (2.0 * (30f32.to_radians()).tan());
    b.error * pixels_per_unit / (b.center.distance(eye) - b.radius).max(0.3)
}

/// A chunk in the world: its cluster mesh and its three conventional LOD meshes (when an LOD
/// path runs), with bytes.
struct Chunk {
    coord: ChunkCoord,
    /// The cluster meshes `source` and the cuts draw: the chunk's hierarchy, or with `--split`
    /// one per tile of it.
    parts: Vec<(MeshId, u64)>,
    /// With `--compact`: the same hierarchy in full vertices, which `source` draws as the
    /// image reference (unless `--no-full-reference`).
    reference: Option<(MeshId, u64)>,
    lod: Option<[(MeshId, u64); 3]>,
    /// Per cluster: its bounds, its parent's and the bytes it would hold on its own (its
    /// indices and the vertices they use), for what a paged cut would need resident.
    pages: Vec<(LodBounds, Option<LodBounds>, u64)>,
}

struct Valley {
    chunks: Vec<Chunk>,
    /// The streamed path's units, tiles of the chunks in chunk order: each its hierarchy
    /// without 0, 1, … of its finest levels, down to the root alone.
    units: Vec<Vec<Variant>>,
    material: MaterialId,
    size: f32,
    storage: Storage,
}

impl Valley {
    /// worldgen-runtime's band of a chunk for a camera at `eye`: 0 within one chunk of the
    /// camera's (Chebyshev), 1 within three, 2 beyond; with `fine`, 0 within three, 1 beyond.
    fn band(&self, coord: ChunkCoord, eye: Vec3, fine: bool) -> usize {
        let centre = |v: f32| ((v + self.size / 2.0) / self.size).floor() as i32;
        let d = coord
            .x
            .abs_diff(centre(eye.x))
            .max(coord.z.abs_diff(centre(eye.z)));
        match (d, fine) {
            (0..=1, _) | (2..=3, true) => 0,
            (2..=3, false) | (_, true) => 1,
            _ => 2,
        }
    }
}

struct ValleyPath<'a> {
    name: &'static str,
    kind: Kind,
    viewport: Viewport,
    valley: &'a Valley,
    eye: Vec3,
    /// The streamed path's chunks: levels dropped, the resident mesh and its bytes.
    stream: Vec<(usize, Option<MeshId>, u64)>,
    /// Per update of the streamed path: the chunks left coarser than the cut wants.
    behind: Vec<f64>,
}

impl<'a> ValleyPath<'a> {
    fn new(
        renderer: &Renderer,
        valley: &'a Valley,
        name: &'static str,
        kind: Kind,
    ) -> Option<Self> {
        let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
        let cut = match kind {
            Kind::Cut { gpu, pixels } => Some((gpu, pixels)),
            Kind::Streamed => Some((true, 1.0)),
            _ => None,
        };
        if let Some((gpu, pixels)) = cut {
            viewport.set_virtual_geometry(VirtualGeometry::Cut { pixels });
            let selection = if gpu {
                CutSelection::Gpu
            } else {
                CutSelection::Cpu
            };
            viewport.set_cut_selection(renderer, selection).ok()?;
        }
        Some(Self {
            name,
            kind,
            viewport,
            valley,
            eye: Vec3::ZERO,
            stream: Vec::new(),
            behind: Vec::new(),
        })
    }

    fn gpu_cut(&self) -> bool {
        matches!(self.kind, Kind::Cut { gpu: true, .. } | Kind::Streamed)
    }

    /// Puts unit `i` at its hierarchy without `drop` levels.
    fn swap(&mut self, world: &mut World, i: usize, drop: usize) {
        let variant = &self.valley.units[i][drop];
        let mesh = self.valley.storage.add_cluster(world, &variant.data);
        if let Some(old) = self.stream[i].1 {
            world.remove_mesh(old);
        }
        self.stream[i] = (drop, Some(mesh), variant.bytes);
    }

    /// Brings each unit's hierarchy to what the 1 px cut from `eye` needs: a unit whose
    /// leaves project above the budget refines to the coarsest hierarchy whose leaves do not,
    /// the worst first; one whose next coarser hierarchy stays within `COARSEN_BELOW` of it
    /// coarsens a level. At most `SWAPS_PER_FRAME` of each a frame.
    fn stream(&mut self, world: &mut World, eye: Vec3) {
        let (mut refine, mut coarsen) = (Vec::new(), Vec::new());
        for (i, variants) in self.valley.units.iter().enumerate() {
            let k = self.stream[i].0;
            let now = variants[k].worst(eye);
            if now > 1.0 {
                let mut target = k - 1;
                while target > 0 && variants[target].worst(eye) > 1.0 {
                    target -= 1;
                }
                refine.push((now, i, target));
            } else if k + 1 < variants.len() && variants[k + 1].worst(eye) <= COARSEN_BELOW {
                coarsen.push((i, k + 1));
            }
        }
        refine.sort_by(|a, b| b.0.total_cmp(&a.0));
        let applied = refine.len().min(SWAPS_PER_FRAME);
        self.behind.push((refine.len() - applied) as f64);
        for &(_, i, target) in &refine[..applied] {
            self.swap(world, i, target);
        }
        for &(i, target) in coarsen.iter().take(SWAPS_PER_FRAME) {
            self.swap(world, i, target);
        }
    }

    fn mesh(&self, chunk: &Chunk) -> (MeshId, u64) {
        match self.kind {
            Kind::Lod { fine } => chunk.lod.expect("LOD meshes for an LOD path")
                [self.valley.band(chunk.coord, self.eye, fine)],
            _ => unreachable!("cluster paths draw `parts`"),
        }
    }

    /// The meshes this path draws of `chunk`.
    fn meshes(&self, chunk: &Chunk) -> Vec<(MeshId, u64)> {
        match self.kind {
            Kind::Lod { .. } => vec![self.mesh(chunk)],
            Kind::Source => chunk
                .reference
                .map_or_else(|| chunk.parts.clone(), |r| vec![r]),
            _ => chunk.parts.clone(),
        }
    }
}

impl TimedPath for ValleyPath<'_> {
    /// The streamed path starts from every unit's root alone.
    fn reset(&mut self, world: &mut World) {
        if self.kind != Kind::Streamed {
            return;
        }
        for (_, mesh, _) in self.stream.drain(..) {
            if let Some(mesh) = mesh {
                world.remove_mesh(mesh);
            }
        }
        self.stream = vec![(0, None, 0); self.valley.units.len()];
        for i in 0..self.valley.units.len() {
            self.swap(world, i, self.valley.units[i].len() - 1);
        }
    }

    fn update(&mut self, world: &mut World, eye: Vec3) -> Vec<Instance> {
        self.eye = eye;
        let meshes: Vec<MeshId> = if self.kind == Kind::Streamed {
            self.stream(world, eye);
            self.stream
                .iter()
                .map(|s| s.1.expect("a resident hierarchy"))
                .collect()
        } else {
            self.valley
                .chunks
                .iter()
                .flat_map(|c| self.meshes(c))
                .map(|(mesh, _)| mesh)
                .collect()
        };
        meshes
            .into_iter()
            .map(|mesh| Instance {
                mesh,
                material: self.valley.material,
                world_from_local: Mat4::IDENTITY,
                skin: None,
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
                previous_world_from_local: None,
            })
            .collect()
    }

    fn viewport(&mut self) -> &mut Viewport {
        &mut self.viewport
    }

    /// The meshes drawn now: for `lod` the bands it draws (what a settled streamer holds at
    /// least), for the cluster paths every chunk's whole hierarchy.
    fn resident(&self) -> u64 {
        if self.kind == Kind::Streamed {
            return self.stream.iter().map(|s| s.2).sum();
        }
        self.valley
            .chunks
            .iter()
            .flat_map(|c| self.meshes(c))
            .map(|(_, bytes)| bytes)
            .sum()
    }
}

/// A detail mesh as engine mesh data, with worldgen's indices.
fn mesh(d: &ValleyDetailMesh) -> MeshData {
    let v3 = |s: &[f32]| {
        s.as_chunks::<3>()
            .0
            .iter()
            .map(|c| Vec3::from_array(*c))
            .collect::<Vec<_>>()
    };
    MeshData {
        positions: v3(&d.positions),
        normals: v3(&d.normals),
        colors: d
            .colors
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Vec4::new(c[0], c[1], c[2], 1.0))
            .collect(),
        indices: d.indices.clone(),
        ..MeshData::default()
    }
}

/// worldgen's LOD skirts (`apps/wgpu-viewer/src/mesh.rs`): each border edge's vertices again,
/// `SKIRT` metres lower, joined to it. Both windings, since the material culls back faces and
/// the viewer's skirts face either way.
fn add_skirts(mesh: &mut MeshData, resolution: u32) {
    let side = resolution + 1;
    let edges: [Vec<u32>; 4] = [
        (0..side).collect(),
        (0..side).map(|c| resolution * side + c).collect(),
        (0..side).map(|r| r * side).collect(),
        (0..side).map(|r| r * side + resolution).collect(),
    ];
    for edge in edges {
        let first = mesh.positions.len() as u32;
        for &i in &edge {
            let i = i as usize;
            mesh.positions.push(mesh.positions[i] - Vec3::Y * SKIRT);
            mesh.normals.push(mesh.normals[i]);
            mesh.colors.push(mesh.colors[i]);
        }
        for (k, pair) in edge.windows(2).enumerate() {
            let low = first + k as u32;
            let quad = [pair[0], low, pair[1], pair[1], low, low + 1];
            mesh.indices.extend_from_slice(&quad);
            mesh.indices
                .extend(quad.chunks(3).flat_map(|t| [t[0], t[2], t[1]]));
        }
    }
}

/// How the harness stores every mesh: full vertices, or compact ones on a grid of `quantum`
/// metres (`--compact`, `World::add_compact_mesh`).
#[derive(Clone, Copy)]
struct Storage {
    quantum: Option<f32>,
}

impl Storage {
    /// The engine's bytes for `mesh`: 68 a vertex (16 compact) and 4 an index.
    fn bytes(self, mesh: &MeshData) -> u64 {
        mesh.positions.len() as u64 * self.vertex_bytes()
            + self.index_bytes(mesh.positions.len(), mesh.indices.len())
    }

    /// The engine's bytes for `indices` of a mesh of `vertices`: 4 each, or 2 (an even count)
    /// for a compact mesh of at most 65 536 vertices.
    fn index_bytes(self, vertices: usize, indices: usize) -> u64 {
        let narrow = self.quantum.is_some()
            && vertices as u32 <= render_engine::compact::MAX_INDEX16_VERTICES;
        if narrow {
            indices.next_multiple_of(2) as u64 * 2
        } else {
            indices as u64 * 4
        }
    }

    fn vertex_bytes(self) -> u64 {
        if self.quantum.is_some() { 16 } else { 68 }
    }

    fn add(self, world: &mut World, mesh: &MeshData) -> MeshId {
        match self.quantum {
            Some(q) => world.add_compact_mesh(mesh, q).expect("a compact mesh"),
            None => world.add_mesh(mesh),
        }
    }

    fn add_cluster(self, world: &mut World, data: &ClusterMeshData) -> MeshId {
        match self.quantum {
            Some(q) => world.add_compact_cluster_mesh(data, q),
            None => world.add_cluster_mesh(data),
        }
        .expect("a valid hierarchy")
    }
}

/// About 8 cells a cluster side: the cluster size whose quadtree splits `cells` evenly
/// nearest to 8 (88 → 11, 280 → 9).
fn cluster_cells(cells: u32) -> u32 {
    let depth = (cells as f32 / 8.0).log2().round().max(0.0) as u32;
    cells.div_ceil(1 << depth).max(2)
}

/// A chunk as generated and built on a worker, before upload.
struct Built {
    index: usize,
    cluster: ClusterMeshData,
    /// With `--split n`: the chunk as `n × n` tiles, each its own hierarchy (borders shared at
    /// the source resolution); empty without.
    split: Vec<ClusterMeshData>,
    /// Only when an LOD path runs.
    lod: Option<[MeshData; 3]>,
    /// Generation per resolution (full, half, quarter) and the hierarchy's build, ms.
    generate_ms: [f64; 3],
    build_ms: f64,
    /// The hierarchy without 1, 2, … of its finest levels, down to the root alone, and their
    /// build, ms.
    tiles: Vec<Vec<ClusterMeshData>>,
    dropped_ms: f64,
}

fn build_chunk(
    world: WorldConfig,
    coord: ChunkCoord,
    resolution: u32,
    tiles: Option<u32>,
    split: u32,
    need_lod: bool,
    index: usize,
) -> Built {
    let size = ChunkConfig::DEMO.size;
    let mut generate_ms = [0.0; 3];
    let bands = if need_lod { 3 } else { 1 };
    let mut details = [resolution, resolution / 2, resolution / 4][..bands]
        .iter()
        .enumerate()
        .map(|(band, &r)| {
            let t = Instant::now();
            let config = ChunkConfig::new(size, r).expect("a detail config");
            let detail = generate_valley_detail(world, coord, config).expect("a detail mesh");
            generate_ms[band] = t.elapsed().as_secs_f64() * 1e3;
            (detail.resolution, mesh(&detail))
        })
        .collect::<Vec<_>>();
    let t = Instant::now();
    let grid = MeshData {
        indices: Vec::new(),
        ..details[0].1.clone()
    };
    let options = |cells, drop_levels| GridClusters {
        cluster_cells: cluster_cells(cells),
        diagonal: Diagonal::Anti,
        drop_levels,
    };
    let cluster = ClusterMeshData::from_grid(grid.clone(), resolution, options(resolution, 0))
        .expect("a grid");
    let (side, split_cells) = (resolution + 1, resolution / split);
    let split = if split > 1 {
        (0..split * split)
            .map(|t| {
                let (tx, tz) = (t % split, t / split);
                let tile = MeshData {
                    positions: tile_of(&grid.positions, side, split_cells, tx, tz),
                    normals: tile_of(&grid.normals, side, split_cells, tx, tz),
                    colors: tile_of(&grid.colors, side, split_cells, tx, tz),
                    ..MeshData::default()
                };
                ClusterMeshData::from_grid(tile, split_cells, options(split_cells, 0))
                    .expect("a grid")
            })
            .collect()
    } else {
        Vec::new()
    };
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    // The streamed path's units: `tiles × tiles` tiles of the chunk, each its own grid (their
    // borders shared at the source resolution), with every depth of its hierarchy.
    let tiles = tiles.unwrap_or(0);
    assert!(
        tiles == 0 || resolution.is_multiple_of(tiles),
        "tiles must split the chunk evenly"
    );
    let cells = resolution / tiles.max(1);
    let mut units = Vec::new();
    for tz in 0..tiles {
        for tx in 0..tiles {
            let tile = MeshData {
                positions: tile_of(&grid.positions, side, cells, tx, tz),
                normals: tile_of(&grid.normals, side, cells, tx, tz),
                colors: tile_of(&grid.colors, side, cells, tx, tz),
                ..MeshData::default()
            };
            let mut variants = Vec::new();
            for drop in 0.. {
                let part = ClusterMeshData::from_grid(tile.clone(), cells, options(cells, drop))
                    .expect("a grid");
                let root = part.clusters.len() == 1;
                variants.push(part);
                if root {
                    break;
                }
            }
            units.push(variants);
        }
    }
    let dropped_ms = t.elapsed().as_secs_f64() * 1e3;
    for (r, m) in &mut details {
        add_skirts(m, *r);
    }
    let mut lod = details.into_iter().map(|(_, m)| m);
    Built {
        index,
        cluster,
        split,
        lod: need_lod.then(|| [(); 3].map(|_| lod.next().expect("three bands"))),
        generate_ms,
        build_ms,
        tiles: units,
        dropped_ms,
    }
}

/// worldgen's viewer route (`valley_route`): a camera pose per frame, as (eye, target).
fn route(world: WorldConfig) -> Vec<(Vec3, Vec3)> {
    // Time, distance along the valley (world z), offset across it from the axis, height above
    // the ground, yaw and pitch.
    use std::f32::consts::FRAC_PI_2;
    const KEYS: [[f32; 6]; 6] = [
        [0.0, -1720.0, 22.0, 3.0, 0.35, 0.12],
        [6.0, -1660.0, 22.0, 3.0, 0.35, 0.12],
        [7.5, -1630.0, 0.0, 12.0, FRAC_PI_2, -0.05],
        [18.0, -220.0, 0.0, 14.0, FRAC_PI_2, -0.05],
        [26.0, 80.0, -30.0, 320.0, FRAC_PI_2 + 0.15, -0.22],
        [30.0, 140.0, -40.0, 360.0, FRAC_PI_2 - 0.25, -0.25],
    ];
    let surface = TerrainSurface::new(world).geological_valley();
    let frames = (ROUTE_SECONDS * FPS) as usize;
    // The valley axis: the lowest point across the valley every 20 m, smoothed.
    let axis_z: Vec<f32> = (0..=120).map(|i| -1900.0 + i as f32 * 20.0).collect();
    let raw: Vec<f32> = axis_z
        .iter()
        .map(|&z| {
            (0..=80)
                .map(|i| -200.0 + i as f32 * 2.0)
                .min_by(|a, b| surface.height(*a, z).total_cmp(&surface.height(*b, z)))
                .expect("samples")
        })
        .collect();
    let axis: Vec<f32> = (0..raw.len())
        .map(|i| {
            let window = &raw[i.saturating_sub(4)..(i + 5).min(raw.len())];
            window.iter().sum::<f32>() / window.len() as f32
        })
        .collect();
    let axis_at = |z: f32| {
        let position = ((z - axis_z[0]) / 20.0).clamp(0.0, (axis.len() - 1) as f32);
        let index = (position.floor() as usize).min(axis.len() - 2);
        let fraction = position - index as f32;
        axis[index] + (axis[index + 1] - axis[index]) * fraction
    };
    // Highest ground around a point: the detail rises up to 2.2 m above the surface.
    let ground_max = |x: f32, z: f32| {
        [(0.0, 0.0), (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (0.0, -6.0)]
            .iter()
            .map(|(dx, dz)| surface.height(x + dx, z + dz))
            .fold(f32::MIN, f32::max)
            + 2.2
    };
    let mut poses: Vec<(Vec3, f32, f32)> = (0..frames)
        .map(|frame| {
            let t = frame as f32 / FPS;
            let segment = KEYS
                .windows(2)
                .find(|pair| t <= pair[1][0])
                .unwrap_or(&KEYS[KEYS.len() - 2..]);
            let (a, b) = (segment[0], segment[1]);
            let s = ((t - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
            let lerp = |k: usize| a[k] + (b[k] - a[k]) * s;
            let z = lerp(1);
            let x = axis_at(z) + lerp(2);
            (
                Vec3::new(x, ground_max(x, z) + lerp(3), z),
                lerp(4),
                lerp(5),
            )
        })
        .collect();
    // Smooth the height so the camera does not bob over rubble, then keep it clear.
    let heights: Vec<f32> = poses.iter().map(|p| p.0.y).collect();
    for (i, pose) in poses.iter_mut().enumerate() {
        let window = &heights[i.saturating_sub(15)..(i + 16).min(heights.len())];
        let smoothed = window.iter().sum::<f32>() / window.len() as f32;
        pose.0.y = smoothed.max(ground_max(pose.0.x, pose.0.z) + 1.0);
    }
    poses
        .into_iter()
        .map(|(eye, yaw, pitch)| {
            let forward = Vec3::new(
                yaw.cos() * pitch.cos(),
                pitch.sin(),
                yaw.sin() * pitch.cos(),
            );
            (eye, eye + forward)
        })
        .collect()
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 60f32.to_radians(),
            near: 0.3,
            ev100: 14.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.6, 0.8),
        sun: Some(Sun {
            // Low and raking, so relief and its LOD error show.
            direction: Vec3::new(0.6, -0.35, -0.4),
            color: Vec3::ONE,
            illuminance: 80_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::new(0.6, 0.7, 1.0),
            brightness: 3_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn stats(v: &[f64]) -> serde_json::Value {
    serde_json::json!({
        "p50": percentile(v, 0.5),
        "p95": percentile(v, 0.95),
        "max": percentile(v, 1.0),
        "total": v.iter().sum::<f64>(),
    })
}

/// Peak resident set of this process, bytes (Linux; 0 elsewhere).
fn peak_rss() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|v| v.trim().trim_end_matches(" kB").trim().parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let quick = args.iter().any(|a| a == "--quick");
    let repeats: usize = flag("--repeats")
        .and_then(|r| r.parse().ok())
        .unwrap_or(if quick { 1 } else { 3 });
    let stream_tiles: u32 = flag("--stream-tiles")
        .and_then(|r| r.parse().ok())
        .unwrap_or(4);
    let threads: usize = flag("--threads").and_then(|r| r.parse().ok()).unwrap_or(4);
    let tiers: Vec<ValleyDensityTier> = match flag("--tier") {
        Some(name) => vec![ValleyDensityTier::from_name(name).expect("a tier: 1m, 10m or 100m")],
        None => vec![ValleyDensityTier::OneMillion, ValleyDensityTier::TenMillion],
    };
    let out = PathBuf::from(flag("--out").map_or("target/valley_route", |s| s.as_str()));
    // `--paths a,b`: only these (and `source`, the reference).
    let only: Option<Vec<String>> =
        flag("--paths").map(|p| p.split(',').map(str::to_owned).collect());
    let selected =
        |name: &str| name == "source" || only.as_ref().is_none_or(|o| o.iter().any(|p| p == name));
    // Only what the selected paths draw is generated and uploaded.
    let need_lod = PATHS
        .iter()
        .any(|(name, kind)| matches!(kind, Kind::Lod { .. }) && selected(name));
    let tiles = PATHS
        .iter()
        .any(|(name, kind)| *kind == Kind::Streamed && selected(name))
        .then_some(stream_tiles);
    // `--compact [QUANTUM]`: every mesh in compact vertices (default 1/128 m: a chunk's
    // height spans up to about 450 m, within 65 535 quanta).
    let storage = Storage {
        quantum: args.iter().position(|a| a == "--compact").map(|i| {
            args.get(i + 1)
                .and_then(|q| q.parse().ok())
                .unwrap_or(1.0 / 128.0)
        }),
    };
    let full_reference = !args.iter().any(|a| a == "--no-full-reference");
    // `--split N|auto`: the cluster paths draw each chunk as `N × N` tile hierarchies; `auto`,
    // the fewest tiles whose meshes fit 16-bit indices when compact (#165).
    let split_arg = flag("--split").cloned();
    std::fs::create_dir_all(&out).expect("output directory");

    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    eprintln!(
        "adapter: {} ({:?}, {}); GPU cut: {}",
        gpu.adapter.name,
        gpu.adapter.backend,
        gpu.adapter.driver_info,
        renderer.supports_gpu_cut()
    );
    let world_config = WorldConfig::from_seed_text(SEED);
    let mut poses = route(world_config);
    if quick {
        poses = poses.into_iter().step_by(4).collect();
    }
    let stride = if quick { 4 } else { 1 };
    let mut csv =
        std::io::BufWriter::new(std::fs::File::create(out.join("frames.csv")).expect("frames.csv"));
    writeln!(
        csv,
        "tier,path,repeat,frame,lodMs,prepareMs,encodeMs,gpuMs,uploadBytes,residentBytes"
    )
    .expect("csv");
    let mut report_tiers = Vec::new();

    for tier in tiers {
        let resolution = tier.detail_resolution();
        let split: u32 = match split_arg.as_deref() {
            None => 1,
            Some("auto") => (1..=resolution)
                .find(|n| {
                    resolution.is_multiple_of(*n)
                        && (resolution / n + 1).pow(2)
                            <= render_engine::compact::MAX_INDEX16_VERTICES
                })
                .expect("a split"),
            Some(n) => n.parse().expect("--split N or auto"),
        };
        assert!(
            resolution.is_multiple_of(split),
            "the split must divide the chunk"
        );
        let coords = valley_scene_coords();
        eprintln!(
            "{}: {} chunks of {resolution} cells, {} source triangles; generating on {threads} threads",
            tier.name(),
            coords.len(),
            coords.len() as u64 * 2 * u64::from(resolution) * u64::from(resolution)
        );
        let mut world = World::new(renderer);
        let material = world.add_material(&StandardMaterial {
            base_color: Vec4::ONE,
            perceptual_roughness: 0.9,
            ..StandardMaterial::default()
        });

        // Generate and build on workers; upload here as chunks arrive.
        let started = Instant::now();
        let next = AtomicUsize::new(0);
        let (send, receive) = std::sync::mpsc::sync_channel::<Built>(threads);
        let mut chunks: Vec<Option<Chunk>> = (0..coords.len()).map(|_| None).collect();
        let mut units: Vec<Vec<Vec<Variant>>> = (0..coords.len()).map(|_| Vec::new()).collect();
        let (mut generate, mut build, mut upload_ms) = ([vec![], vec![], vec![]], vec![], vec![]);
        let mut dropped_ms = Vec::new();
        let (mut clusters, mut cluster_triangles) = (0usize, 0u64);
        let mut lod_bytes = [0u64; 3];
        std::thread::scope(|s| {
            for _ in 0..threads {
                let (send, next, coords) = (send.clone(), &next, &coords);
                s.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&coord) = coords.get(i) else { break };
                        let built =
                            build_chunk(world_config, coord, resolution, tiles, split, need_lod, i);
                        if send.send(built).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(send);
            for built in receive {
                let bands = if built.lod.is_some() { 3 } else { 1 };
                for (band, ms) in built.generate_ms.iter().enumerate().take(bands) {
                    generate[band].push(*ms);
                }
                build.push(built.build_ms);
                dropped_ms.push(built.dropped_ms);
                let drawn: Vec<&ClusterMeshData> = if built.split.is_empty() {
                    vec![&built.cluster]
                } else {
                    built.split.iter().collect()
                };
                clusters += drawn.iter().map(|d| d.clusters.len()).sum::<usize>();
                cluster_triangles += drawn
                    .iter()
                    .map(|d| d.mesh.indices.len() as u64 / 3)
                    .sum::<u64>();
                let t = Instant::now();
                let parts: Vec<(MeshId, u64)> = drawn
                    .iter()
                    .map(|d| (storage.add_cluster(&mut world, d), storage.bytes(&d.mesh)))
                    .collect();
                let reference = (storage.quantum.is_some() && full_reference).then(|| {
                    let full = Storage { quantum: None };
                    (
                        full.add_cluster(&mut world, &built.cluster),
                        full.bytes(&built.cluster.mesh),
                    )
                });
                let lod = built.lod.as_ref().map(|meshes| {
                    [0, 1, 2].map(|band| {
                        let m = &meshes[band];
                        lod_bytes[band] += storage.bytes(m);
                        (storage.add(&mut world, m), storage.bytes(m))
                    })
                });
                // Flush the queued writes: `write_buffer` stages every byte on the CPU until the
                // next submit, which would otherwise hold the whole scene twice (3 GB at 100m).
                renderer.queue().submit([]);
                renderer
                    .device()
                    .poll(wgpu::PollType::Poll)
                    .expect("device poll");
                upload_ms.push(t.elapsed().as_secs_f64() * 1e3);
                chunks[built.index] = Some(Chunk {
                    coord: coords[built.index],
                    parts,
                    reference,
                    lod,
                    pages: drawn.iter().flat_map(|d| pages(d, storage)).collect(),
                });
                units[built.index] = built
                    .tiles
                    .into_iter()
                    .map(|v| v.into_iter().map(|d| Variant::new(d, storage)).collect())
                    .collect();
            }
        });
        let load_s = started.elapsed().as_secs_f64();
        let valley = Valley {
            chunks: chunks
                .into_iter()
                .map(|c| c.expect("every chunk"))
                .collect(),
            units: units.into_iter().flatten().collect(),
            material,
            size: ChunkConfig::DEMO.size,
            storage,
        };
        let cluster_bytes: u64 = valley
            .chunks
            .iter()
            .flat_map(|c| &c.parts)
            .map(|p| p.1)
            .sum();
        eprintln!(
            "{}: loaded in {load_s:.1} s; {clusters} clusters, {cluster_triangles} triangles over every level, {:.0} MB of cluster meshes; LOD meshes {:?} MB",
            tier.name(),
            cluster_bytes as f64 / 1e6,
            lod_bytes.map(|b| (b as f64 / 1e6).round())
        );

        let mut paths: Vec<ValleyPath> = PATHS
            .iter()
            .filter(|(name, _)| {
                *name == "source" || only.as_ref().is_none_or(|o| o.iter().any(|p| p == name))
            })
            .filter_map(|&(name, kind)| {
                let path = ValleyPath::new(renderer, &valley, name, kind);
                if path.is_none() {
                    eprintln!("{name}: unsupported on this device, skipped");
                }
                path
            })
            .collect();
        let background = {
            let frame = gpu
                .render(
                    &mut paths[0].viewport,
                    &world,
                    &scene(Vec3::new(0.0, 5000.0, 0.0), Vec3::new(1.0, 5000.0, 0.0)),
                    &[],
                )
                .expect("a frame");
            frame.rgba.as_chunks::<4>().0[0]
        };

        // Quality, frame by frame.
        let dir = out.join(tier.name());
        std::fs::create_dir_all(&dir).expect("output directory");
        // Every path settled at the first pose, as a load would leave it.
        for path in &mut paths {
            path.reset(&mut world);
            for _ in 0..1000 {
                path.update(&mut world, poses[0].0);
                if path.behind.last().is_none_or(|&b| b == 0.0) {
                    break;
                }
            }
            path.behind.clear();
        }
        let mut quality: Vec<Quality> = paths.iter().map(|_| Quality::default()).collect();
        let mut needed = Vec::with_capacity(poses.len());
        let mut video = (only.is_none() && paths.len() >= 4)
            .then(|| measure::video(&dir.join("route.mp4")))
            .flatten();
        for (f, &(eye, look)) in poses.iter().enumerate() {
            needed.push(cut_bytes(&valley, eye) as f64);
            let scene = scene(eye, look);
            let mut frames: Vec<Frame> = Vec::with_capacity(paths.len());
            for (p, path) in paths.iter_mut().enumerate() {
                let list = path.update(&mut world, eye);
                let frame = gpu
                    .render(&mut path.viewport, &world, &scene, &list)
                    .expect("a frame");
                let work = path.viewport.work();
                let q = &mut quality[p];
                if path.gpu_cut() {
                    let drawn = pollster::block_on(renderer.read_gpu_cut(&path.viewport))
                        .unwrap_or_default();
                    q.triangles
                        .push(drawn.first().map_or(0, |v| v.triangles) as f64);
                    q.shadow_triangles
                        .push(drawn.iter().skip(1).map(|v| v.triangles).sum::<u64>() as f64);
                    q.draws.push(drawn.first().map_or(0, |v| v.draws) as f64);
                    q.shadow_draws
                        .push(drawn.iter().skip(1).map(|v| v.draws).sum::<u32>() as f64);
                } else {
                    q.triangles.push(work.cpu_triangles as f64);
                    q.shadow_triangles.push(work.cpu_shadow_triangles as f64);
                    q.draws.push(f64::from(work.draws));
                    q.shadow_draws.push(f64::from(work.shadow_draws));
                }
                frames.push(frame);
            }
            for p in 0..paths.len() {
                let d = signed_difference(&frames[p], &frames[0]);
                let q = &mut quality[p];
                q.holes
                    .push(holes(&frames[p], &frames[0], background).len() as u32);
                q.off.push(share_over(&d, OFF));
                let pop = q.previous.as_ref().map_or(0.0, |prev| {
                    let change: Vec<i16> = d.iter().zip(prev).map(|(a, b)| a - b).collect();
                    share_over(&change, POP)
                });
                q.pops.push(pop);
                q.previous = Some(d);
                if let Some((still, _)) = STILLS.iter().find(|(_, at)| *at == f * stride) {
                    save_png(
                        &dir.join(format!("{still}.{}.png", paths[p].name)),
                        &frames[p],
                    );
                }
            }
            if let Some(child) = video.as_mut() {
                let pixels = grid([&frames[0], &frames[1], &frames[2], &frames[3]]);
                if let Some(stdin) = child.stdin.as_mut() {
                    let _ = stdin.write_all(&pixels);
                }
            }
        }
        if let Some(mut child) = video {
            drop(child.stdin.take());
            let _ = child.wait();
        }

        // The streamed path's lag over the quality pass, before timing adds to it.
        let behind: Vec<Vec<f64>> = paths
            .iter_mut()
            .map(|p| std::mem::take(&mut p.behind))
            .collect();
        // Timing.
        let mut runs = Vec::new();
        for (p, path) in paths.iter_mut().enumerate() {
            let label = format!("{},{}", tier.name(), path.name);
            let timing = time_path(
                &gpu, &mut world, &poses, scene, path, &label, repeats, &mut csv,
            );
            let q = &quality[p];
            let holes_f: Vec<f64> = q.holes.iter().map(|&h| f64::from(h)).collect();
            let row = serde_json::json!({
                "tier": tier.name(),
                "path": path.name,
                "frames": poses.len(),
                "repeats": repeats,
                "cpuMs": {"p50": percentile(&timing.cpu, 0.5), "p95": percentile(&timing.cpu, 0.95), "max": percentile(&timing.cpu, 1.0)},
                "prepareMs": {"p50": percentile(&timing.prepare, 0.5), "p95": percentile(&timing.prepare, 0.95)},
                "encodeMs": {"p50": percentile(&timing.encode, 0.5), "p95": percentile(&timing.encode, 0.95)},
                "gpuMs": {"p50": percentile(&timing.gpu, 0.5), "p95": percentile(&timing.gpu, 0.95), "max": percentile(&timing.gpu, 1.0), "samples": timing.gpu.len()},
                "repeatCpuP50": timing.repeat_cpu_p50,
                "repeatGpuP50": timing.repeat_gpu_p50,
                "residentBytes": {"p50": percentile(&timing.resident, 0.5), "max": percentile(&timing.resident, 1.0)},
                "triangles": {"p50": percentile(&q.triangles, 0.5), "p95": percentile(&q.triangles, 0.95), "max": percentile(&q.triangles, 1.0)},
                "shadowTriangles": {"p50": percentile(&q.shadow_triangles, 0.5), "p95": percentile(&q.shadow_triangles, 0.95), "max": percentile(&q.shadow_triangles, 1.0)},
                "draws": {"p50": percentile(&q.draws, 0.5), "max": percentile(&q.draws, 1.0)},
                "shadowDraws": {"p50": percentile(&q.shadow_draws, 0.5), "max": percentile(&q.shadow_draws, 1.0)},
                "holes": {"total": q.holes.iter().map(|&h| u64::from(h)).sum::<u64>(), "framesWith": q.holes.iter().filter(|&&h| h > 0).count(), "max": percentile(&holes_f, 1.0)},
                "offShare": {"p50": percentile(&q.off, 0.5), "p95": percentile(&q.off, 0.95), "max": percentile(&q.off, 1.0)},
                "popShare": {"p50": percentile(&q.pops, 0.5), "p95": percentile(&q.pops, 0.95), "p99": percentile(&q.pops, 0.99), "max": percentile(&q.pops, 1.0)},
                "chunksBehind": {"p50": percentile(&behind[p], 0.5), "p95": percentile(&behind[p], 0.95), "max": percentile(&behind[p], 1.0), "framesWith": behind[p].iter().filter(|&&b| b > 0.0).count()},
            });
            println!("{row}");
            runs.push(row);
        }
        report_tiers.push(serde_json::json!({
            "tier": tier.name(),
            "resolution": resolution,
            "chunks": valley.chunks.len(),
            "sourceTriangles": valley.chunks.len() as u64 * 2 * u64::from(resolution) * u64::from(resolution),
            "clusterCells": cluster_cells(resolution),
            "clusters": clusters,
            "clusterTriangles": cluster_triangles,
            "clusterBytes": cluster_bytes,
            "lodBytes": lod_bytes,
            "loadSeconds": load_s,
            "threads": threads,
            "generateMsPerChunk": {"full": stats(&generate[0]), "half": stats(&generate[1]), "quarter": stats(&generate[2])},
            "buildMsPerChunk": stats(&build),
            "droppedBuildMsPerChunk": stats(&dropped_ms),
            "streamTiles": stream_tiles,
            "split": split,
            "variantBytes": (0..valley.units.first().map_or(0, Vec::len)).map(|k| valley.units.iter().map(|u| u.get(k).map_or(0, |v| v.bytes)).sum::<u64>()).collect::<Vec<_>>(),
            "uploadMsPerChunk": stats(&upload_ms),
            "cutNeededBytes": stats(&needed),
            "peakRssBytes": peak_rss(),
            "runs": runs,
        }));
    }
    let report = serde_json::json!({
        "adapter": {
            "name": gpu.adapter.name,
            "backend": format!("{:?}", gpu.adapter.backend),
            "driver": gpu.adapter.driver_info,
        },
        "gpuCut": renderer.supports_gpu_cut(),
        "width": WIDTH,
        "height": HEIGHT,
        "quick": quick,
        "compactQuantum": storage.quantum,
        "seed": SEED,
        "tiers": report_tiers,
    });
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&report).expect("json") + "\n",
    )
    .expect("summary.json");
}

/// Per cluster of a hierarchy: its bounds, its parent's and the bytes it would hold as a page of
/// its own (its indices and the vertices they use, at the engine's 68 bytes a vertex).
fn pages(data: &ClusterMeshData, storage: Storage) -> Vec<(LodBounds, Option<LodBounds>, u64)> {
    data.clusters
        .iter()
        .map(|c| {
            let indices = &data.mesh.indices[c.indices.start as usize..c.indices.end as usize];
            let vertices: std::collections::HashSet<u32> = indices.iter().copied().collect();
            let bytes = storage.index_bytes(data.mesh.positions.len(), indices.len())
                + vertices.len() as u64 * storage.vertex_bytes();
            (c.lod, c.parent, bytes)
        })
        .collect()
}

/// The bytes of the clusters the camera's 1 px cut draws from `eye` (every view draws that
/// cut): what a paged cut would need resident, without prefetch. The engine's rule
/// (`CutView::projected`), on the CPU.
fn cut_bytes(valley: &Valley, eye: Vec3) -> u64 {
    let pixels_per_unit = HEIGHT as f32 / (2.0 * (30f32.to_radians()).tan());
    let projected = |b: &LodBounds| {
        let distance = (b.center.distance(eye) - b.radius).max(0.3);
        b.error * pixels_per_unit / distance
    };
    valley
        .chunks
        .iter()
        .flat_map(|c| &c.pages)
        .filter(|(lod, parent, _)| {
            projected(lod) <= 1.0 && parent.is_none_or(|p| projected(&p) > 1.0)
        })
        .map(|(_, _, bytes)| bytes)
        .sum()
}

/// The `cells × cells` tile `(tx, tz)` of a row-major grid attribute `side` vertices wide.
fn tile_of<T: Copy>(v: &[T], side: u32, cells: u32, tx: u32, tz: u32) -> Vec<T> {
    if v.is_empty() {
        return Vec::new();
    }
    (0..=cells)
        .flat_map(|z| (0..=cells).map(move |x| (z, x)))
        .map(|(z, x)| v[((tz * cells + z) * side + tx * cells + x) as usize])
        .collect()
}
