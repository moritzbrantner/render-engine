//! Evidence for #216, not a gate: does a specialised heightfield LOD (a geometry clipmap,
//! `terrain_lod/clipmap.rs`) pay off against mmorpg's 128 m terrain tiles
//! (`terrain_lod/tiles.rs`, a port of the game's policy) and the opt-in virtual geometry cut
//! (#165)? Every path draws the same samples (`terrain_lod/terrain.rs`: the committed Greyhaven
//! crop of mmorpg#1393's fixture, the virtual geometry example's synthetic heightfield and
//! worldgen's geological valley, sampled through `worldgen-core`) with
//! one material, under one shadowed sun, at 1280 × 720, along the same pinned camera
//! trajectories: a long low traversal, a strafe past the steepest cliff and a rise from the
//! ground to a high overview.
//!
//! Paths: `source` (every sample, the cluster mesh drawn whole: the image reference),
//! `tiles`, `clipmap-128` and `clipmap-256` (cells a level side; morphing), `clipmap-128-snap`
//! (no morph: how much the morph saves in popping), `cut-1px` (the cut selected in `prepare`)
//! and `cut-1px-gpu` (selected by the compute pass, where the device can). No engine change:
//! the tiles and the clipmap are ordinary meshes the consumer side builds and edits, as the
//! game's tiles are; the cut is the engine's.
//!
//! Two passes per terrain and trajectory:
//!
//! - **Quality**, frame by frame, every path read back beside the source frame: the triangles
//!   and draws submitted (main and shadow views; the GPU cut's from its readback), *holes*
//!   (see-through islands: background the path's terrain encloses where the source frame has
//!   terrain: cracks and seams, a lower bound), the difference
//!   from the source frame (share of pixels off by more than 8/255) and *pops*: the share of
//!   pixels whose difference from the source changed by more than 16/255 since the last
//!   frame (LOD switches; the source's own is zero by definition). Stills at the middle
//!   frame, at each path's worst pop and at its most holes (marked red), and a 2 × 2 video
//!   per trajectory, go to the artifacts folder.
//! - **Timing**, `--repeats` runs per path, each a fresh path state warmed at the first pose:
//!   per frame the CPU time of the path's LOD update (meshes built, edited and uploaded),
//!   `prepare` and `encode` (with `finish`), the passes' GPU time (timestamps, frames
//!   submitted back to back and read every 16), the bytes the world uploaded and the mesh
//!   bytes resident.
//!
//! `cargo run --release --example terrain_lod -- [--terrain greyhaven|synthetic|valley]
//! [--trajectory traverse|cliff|rise] [--repeats N] [--quick] [--out DIR]` (default out
//! `target/terrain_lod`; `--quick` runs a quarter of the frames, one repeat). Writes
//! `summary.json`, `frames.csv`, stills and videos (with `ffmpeg` on the path) there and
//! prints a table. `--import-fixture <fixture.json> <dir>` writes the committed crop from
//! mmorpg's geography fixture.

#[path = "terrain_lod/clipmap.rs"]
mod clipmap;
#[allow(dead_code)]
#[path = "virtual_geometry/heightfield.rs"]
mod heightfield;
#[path = "terrain_lod/measure.rs"]
mod measure;
#[path = "terrain_lod/terrain.rs"]
mod terrain;
#[path = "terrain_lod/tiles.rs"]
mod tiles;

use clipmap::Clipmap;
use glam::{Mat4, Vec2, Vec3};
use measure::*;
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    renderer::{Renderer, Viewport},
    scene::*,
    virtual_geometry::{CutSelection, VirtualGeometry},
    world::{Instance, MaterialId, MeshId, ShadowCasting, World},
};
use std::{
    io::Write as _,
    path::{Path, PathBuf},
    process::Child,
    time::Instant,
};
use terrain::Terrain;
use tiles::Tiles;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Source,
    Tiles,
    Clipmap { n: u32, morph: bool, stitch: bool },
    Cut { gpu: bool },
}

const PATHS: [(&str, Kind); 8] = [
    ("source", Kind::Source),
    ("tiles", Kind::Tiles),
    ("clipmap-128", clipmap(128, true, true)),
    ("clipmap-128-snap", clipmap(128, false, true)),
    ("clipmap-256", clipmap(256, true, true)),
    ("cut-1px", Kind::Cut { gpu: false }),
    ("cut-1px-gpu", Kind::Cut { gpu: true }),
    // The seam check's control: borders left at their own heights must crack. Not timed.
    ("clipmap-128-unstitched", clipmap(128, false, false)),
];
const CONTROL: &str = "clipmap-128-unstitched";

const fn clipmap(n: u32, morph: bool, stitch: bool) -> Kind {
    Kind::Clipmap { n, morph, stitch }
}
/// The 2 × 2 videos' quadrants (left to right, top to bottom).
const VIDEOS: [(&str, [usize; 4]); 2] = [("main", [0, 1, 2, 5]), ("variants", [0, 3, 4, 6])];

enum State {
    Cluster,
    Tiles(Tiles),
    Clipmap(Clipmap),
}

struct Path_ {
    name: &'static str,
    kind: Kind,
    viewport: Viewport,
    state: State,
}

impl Path_ {
    fn new(
        renderer: &Renderer,
        terrain: &Terrain,
        world: &mut World,
        name: &'static str,
        kind: Kind,
    ) -> Option<Self> {
        let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
        if let Kind::Cut { gpu } = kind {
            viewport.set_virtual_geometry(VirtualGeometry::Cut { pixels: 1.0 });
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
            state: state(terrain, world, kind),
        })
    }

    /// Brings the path's meshes up to this camera; the meshes to draw.
    fn update(
        &mut self,
        terrain: &Terrain,
        world: &mut World,
        eye: Vec3,
        cluster: MeshId,
    ) -> Vec<MeshId> {
        match &mut self.state {
            State::Cluster => vec![cluster],
            State::Tiles(tiles) => {
                tiles.update(terrain, world, eye);
                tiles.meshes()
            }
            State::Clipmap(clipmap) => {
                clipmap.update(terrain, world, eye);
                clipmap.meshes()
            }
        }
    }

    /// Mesh bytes this path keeps resident (the cluster mesh's are counted once, outside).
    fn resident(&self, cluster_bytes: u64) -> u64 {
        match &self.state {
            State::Cluster => cluster_bytes,
            State::Tiles(tiles) => tiles.resident_bytes,
            State::Clipmap(clipmap) => clipmap.resident_bytes,
        }
    }

    fn reset(&mut self, terrain: &Terrain, world: &mut World) {
        let old = std::mem::replace(&mut self.state, State::Cluster);
        match old {
            State::Cluster => {}
            State::Tiles(tiles) => tiles.release(world),
            State::Clipmap(clipmap) => clipmap.release(world),
        }
        self.state = state(terrain, world, self.kind);
    }
}

/// A path with what its updates read, for the timing pass.
struct Bound<'a> {
    path: &'a mut Path_,
    terrain: &'a Terrain,
    cluster: (MeshId, u64),
    material: MaterialId,
}

impl TimedPath for Bound<'_> {
    fn reset(&mut self, world: &mut World) {
        self.path.reset(self.terrain, world);
    }

    fn update(&mut self, world: &mut World, eye: Vec3) -> Vec<Instance> {
        let meshes = self.path.update(self.terrain, world, eye, self.cluster.0);
        instances(&meshes, self.material)
    }

    fn viewport(&mut self) -> &mut Viewport {
        &mut self.path.viewport
    }

    fn resident(&self) -> u64 {
        self.path.resident(self.cluster.1)
    }
}
fn state(terrain: &Terrain, world: &mut World, kind: Kind) -> State {
    match kind {
        Kind::Source | Kind::Cut { .. } => State::Cluster,
        Kind::Tiles => State::Tiles(Tiles::new(terrain, world)),
        Kind::Clipmap { n, morph, stitch } => {
            let clipmap = Clipmap::new(terrain, n, morph, stitch);
            eprintln!("clipmap of {n} cells a side: {} levels", clipmap.levels());
            State::Clipmap(clipmap)
        }
    }
}

fn instances(meshes: &[MeshId], material: MaterialId) -> Vec<Instance> {
    meshes
        .iter()
        .map(|&mesh| Instance {
            mesh,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: ShadowCasting::ALL,
            appearance: Default::default(),
            previous_world_from_local: None,
        })
        .collect()
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.2,
            ev100: 14.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.6, 0.8),
        sun: Some(Sun {
            // Low (about 25°) and raking, so relief and its LOD error show in the image.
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

/// A pinned camera path: eye and target per frame.
struct Trajectory {
    name: &'static str,
    poses: Vec<(Vec3, Vec3)>,
}

/// Raises each height to the highest within `reach` frames and averages over the same window:
/// a camera that clears the ground without following its every bump.
fn smooth(raw: &[f32], reach: usize) -> Vec<f32> {
    let window = |v: &[f32], i: usize| {
        let (lo, hi) = (i.saturating_sub(reach), (i + reach).min(v.len() - 1));
        (lo, hi)
    };
    let maxed: Vec<f32> = (0..raw.len())
        .map(|i| {
            let (lo, hi) = window(raw, i);
            raw[lo..=hi].iter().copied().fold(f32::MIN, f32::max)
        })
        .collect();
    (0..raw.len())
        .map(|i| {
            let (lo, hi) = window(&maxed, i);
            maxed[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32
        })
        .collect()
}

fn trajectories(t: &Terrain, scale: f32) -> Vec<Trajectory> {
    let half = 0.5 * t.cells as f32 * t.spacing;
    let frames = |n: usize| ((n as f32 * scale) as usize).max(8);
    let mut out = Vec::new();

    // A long low traversal along an S-curve across the terrain, 3 m above the ground.
    let n = frames(1200);
    let (a, b) = (Vec2::new(-0.8, -0.7) * half, Vec2::new(0.8, 0.75) * half);
    let side = (b - a).perp().normalize();
    let along = |s: f32| a.lerp(b, s) + side * (std::f32::consts::TAU * s).sin() * 0.15 * half;
    let xz: Vec<Vec2> = (0..n).map(|i| along(i as f32 / (n - 1) as f32)).collect();
    let raw: Vec<f32> = xz
        .iter()
        .map(|p| t.ground_below(p.x, p.y, 6.0) + 3.0)
        .collect();
    let y = smooth(&raw, 20);
    let poses = (0..n)
        .map(|i| {
            let s = i as f32 / (n - 1) as f32;
            let forward = (along((s + 0.01).min(1.0)) - along((s - 0.01).max(0.0))).normalize();
            let eye = Vec3::new(xz[i].x, y[i], xz[i].y);
            (
                eye,
                eye + Vec3::new(forward.x, 0.0, forward.y) * 40.0 - Vec3::Y * 6.0,
            )
        })
        .collect();
    out.push(Trajectory {
        name: "traverse",
        poses,
    });

    // A strafe along the steepest slope's contour, at its foot, looking up at it.
    let (mut steepest, mut at) = (0.0, (0, 0));
    let (lo, hi) = (t.cells * 15 / 100, t.cells * 85 / 100);
    for z in lo..hi {
        for x in lo..hi {
            let g = Vec2::new(t.h(x + 1, z) - t.h(x - 1, z), t.h(x, z + 1) - t.h(x, z - 1));
            if g.length() > steepest {
                (steepest, at) = (g.length(), (x, z));
            }
        }
    }
    let (x, z) = at;
    let uphill =
        Vec2::new(t.h(x + 1, z) - t.h(x - 1, z), t.h(x, z + 1) - t.h(x, z - 1)).normalize();
    let cliff = t.position(x, z);
    let foot = Vec2::new(cliff.x, cliff.z) - uphill * 0.1 * half;
    let n = frames(360);
    let strafe = |i: usize| (i as f32 / (n - 1) as f32 - 0.5) * 0.5 * half;
    let xz: Vec<Vec2> = (0..n).map(|i| foot + uphill.perp() * strafe(i)).collect();
    let raw: Vec<f32> = xz
        .iter()
        .map(|p| t.ground_below(p.x, p.y, 8.0) + 6.0)
        .collect();
    let y = smooth(&raw, 20);
    let poses = (0..n)
        .map(|i| {
            let along = uphill.perp() * strafe(i) * 0.8;
            (
                Vec3::new(xz[i].x, y[i], xz[i].y),
                Vec3::new(cliff.x + along.x, cliff.y, cliff.z + along.y),
            )
        })
        .collect();
    out.push(Trajectory {
        name: "cliff",
        poses,
    });

    // A rise from 2 m above the ground to a high overview, drifting, looking across.
    let n = frames(360);
    let (start, end) = (Vec2::new(0.15, 0.35) * half, Vec2::new(0.05, 0.45) * half);
    let ground = t.ground_below(start.x, start.y, 2.0);
    let look = {
        let p = Vec2::new(-0.35, -0.55) * half;
        Vec3::new(p.x, t.ground_below(p.x, p.y, 0.0), p.y)
    };
    let poses = (0..n)
        .map(|i| {
            let s = i as f32 / (n - 1) as f32;
            let p = start.lerp(end, s);
            let floor = t.ground_below(p.x, p.y, 4.0) + 2.0;
            let eye = Vec3::new(p.x, (ground + 2.0 + s * s * 1.1 * half).max(floor), p.y);
            (eye, look)
        })
        .collect();
    out.push(Trajectory {
        name: "rise",
        poses,
    });
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/terrain_lod");
    if let Some(i) = args.iter().position(|a| a == "--import-fixture") {
        let (fixture, out) = (&args[i + 1], &args[i + 2]);
        terrain::import_fixture(Path::new(fixture), Path::new(out));
        return;
    }
    let quick = args.iter().any(|a| a == "--quick");
    let repeats: usize = flag("--repeats")
        .and_then(|r| r.parse().ok())
        .unwrap_or(if quick { 1 } else { 3 });
    let only_terrain = flag("--terrain").cloned();
    let only_trajectory = flag("--trajectory").cloned();
    let out = PathBuf::from(flag("--out").map_or("target/terrain_lod", |s| s.as_str()));
    std::fs::create_dir_all(&out).expect("output directory");

    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    eprintln!(
        "adapter: {} ({:?}, {}); timestamps: {}; GPU cut: {}",
        gpu.adapter.name,
        gpu.adapter.backend,
        gpu.adapter.driver_info,
        renderer
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY),
        renderer.supports_gpu_cut()
    );
    let mut csv =
        std::io::BufWriter::new(std::fs::File::create(out.join("frames.csv")).expect("frames.csv"));
    writeln!(
        csv,
        "terrain,trajectory,path,repeat,frame,lodMs,prepareMs,encodeMs,gpuMs,uploadBytes,residentBytes"
    )
    .expect("csv");
    let mut summary = Vec::new();
    let mut terrains_used = Vec::new();

    let terrains: Vec<Box<dyn Fn() -> Terrain>> = vec![
        Box::new(|| Terrain::greyhaven(&fixture_dir)),
        Box::new(Terrain::synthetic),
        Box::new(Terrain::valley),
    ];
    for make in terrains {
        let terrain = make();
        if only_terrain.as_ref().is_some_and(|t| t != terrain.name) {
            continue;
        }
        let mut world = World::new(renderer);
        let material = world.add_material(&StandardMaterial {
            base_color: glam::Vec4::new(0.42, 0.38, 0.33, 1.0),
            perceptual_roughness: 0.85,
            ..StandardMaterial::default()
        });
        // The cluster hierarchy over the samples: the source path draws it whole, the cut at
        // 1 px. Greyhaven's 352 cells are 11 · 2⁵, the others' 1 024 are 8 · 2⁷.
        let (tile, levels) = if terrain.cells.is_multiple_of(11) {
            (11, (terrain.cells / 11).ilog2())
        } else {
            (8, (terrain.cells / 8).ilog2())
        };
        assert_eq!(tile << levels, terrain.cells);
        let built = Instant::now();
        let data = heightfield::build_grid(tile, levels, terrain.spacing, |x, z| terrain.h(x, z));
        let build_ms = built.elapsed().as_secs_f64() * 1e3;
        let before = world.work().upload_bytes;
        let cluster = world.add_cluster_mesh(&data).expect("a valid hierarchy");
        let cluster_bytes = world.work().upload_bytes - before;
        eprintln!(
            "{}: {} × {} samples of {} m; cluster mesh {} triangles over every level, {} clusters, built in {build_ms:.0} ms, {cluster_bytes} bytes",
            terrain.name,
            terrain.side(),
            terrain.side(),
            terrain.spacing,
            data.mesh.indices.len() / 3,
            data.clusters.len()
        );
        terrains_used.push(serde_json::json!({
            "name": terrain.name,
            "source": terrain.source,
            "samples": terrain.side(),
            "spacing": terrain.spacing,
            "clusterTriangles": data.mesh.indices.len() / 3,
            "clusters": data.clusters.len(),
            "clusterBytes": cluster_bytes,
        }));
        drop(data);
        let mut paths: Vec<Path_> = PATHS
            .iter()
            .filter_map(|&(name, kind)| {
                let path = Path_::new(renderer, &terrain, &mut world, name, kind);
                if path.is_none() {
                    eprintln!("{name}: unsupported on this device, skipped");
                }
                path
            })
            .collect();
        // The background's colour, from a frame without terrain.
        let background = {
            let (eye, look) = (Vec3::new(0.0, 10.0, 0.0), Vec3::new(1.0, 10.0, 0.0));
            let frame = gpu
                .render(&mut paths[0].viewport, &world, &scene(eye, look), &[])
                .expect("a frame");
            frame.rgba.as_chunks::<4>().0[0]
        };
        let scale = if quick { 0.25 } else { 1.0 };
        for trajectory in trajectories(&terrain, scale) {
            if only_trajectory
                .as_ref()
                .is_some_and(|t| t != trajectory.name)
            {
                continue;
            }
            eprintln!(
                "{} / {}: {} frames",
                terrain.name,
                trajectory.name,
                trajectory.poses.len()
            );
            let dir = out.join(terrain.name).join(trajectory.name);
            std::fs::create_dir_all(&dir).expect("output directory");

            // Quality, frame by frame.
            for path in &mut paths {
                path.reset(&terrain, &mut world);
            }
            let mut quality: Vec<Quality> = paths.iter().map(|_| Quality::default()).collect();
            let index = |name: &str| paths.iter().position(|p| p.name == name);
            let mut videos: Vec<Option<(Child, [usize; 4])>> = VIDEOS
                .iter()
                .map(|(name, quadrants)| {
                    let quadrants = quadrants.map(|q| index(PATHS[q].0));
                    if quadrants.iter().any(Option::is_none) {
                        return None;
                    }
                    video(&dir.join(format!("{name}.mp4")))
                        .map(|c| (c, quadrants.map(|q| q.expect("checked"))))
                })
                .collect();
            let middle = trajectory.poses.len() / 2;
            // Per path: the frame with the most holes, its holes marked red.
            let mut worst_holes: Vec<(usize, usize, Vec<u8>)> =
                paths.iter().map(|_| (0, 0, Vec::new())).collect();
            let mut worst: Vec<(f64, usize, Option<Frame>)> =
                paths.iter().map(|_| (-1.0, 0, None)).collect();
            for (f, &(eye, look)) in trajectory.poses.iter().enumerate() {
                let scene = scene(eye, look);
                let mut frames = Vec::with_capacity(paths.len());
                for (p, path) in paths.iter_mut().enumerate() {
                    let meshes = path.update(&terrain, &mut world, eye, cluster);
                    let list = instances(&meshes, material);
                    let frame = gpu
                        .render(&mut path.viewport, &world, &scene, &list)
                        .expect("a frame");
                    let work = path.viewport.work();
                    let q = &mut quality[p];
                    if path.kind == (Kind::Cut { gpu: true }) {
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
                    let hole = holes(&frames[p], &frames[0], background);
                    q.holes.push(hole.len() as u32);
                    if hole.len() > worst_holes[p].0 {
                        let mut marked = frames[p].rgba.clone();
                        for &i in &hole {
                            marked[i * 4..i * 4 + 4].copy_from_slice(&[255, 0, 0, 255]);
                        }
                        worst_holes[p] = (hole.len(), f, marked);
                    }
                    q.off.push(share_over(&d, OFF));
                    let pop = q.previous.as_ref().map_or(0.0, |prev| {
                        let change: Vec<i16> = d.iter().zip(prev).map(|(a, b)| a - b).collect();
                        share_over(&change, POP)
                    });
                    q.pops.push(pop);
                    q.previous = Some(d);
                    if pop > worst[p].0 {
                        worst[p] = (
                            pop,
                            f,
                            Some(Frame {
                                width: WIDTH,
                                height: HEIGHT,
                                rgba: frames[p].rgba.clone(),
                            }),
                        );
                    }
                    if f == middle {
                        save_png(
                            &dir.join(format!("middle.{}.png", paths[p].name)),
                            &frames[p],
                        );
                    }
                }
                for (child, quadrants) in videos.iter_mut().flatten() {
                    let pixels = grid(quadrants.map(|q| &frames[q]));
                    if let Some(stdin) = child.stdin.as_mut() {
                        let _ = stdin.write_all(&pixels);
                    }
                }
            }
            for (child, _) in videos.iter_mut().flatten() {
                drop(child.stdin.take());
                let _ = child.wait();
            }
            for (p, (count, f, rgba)) in worst_holes.into_iter().enumerate() {
                if count > 0 {
                    let frame = Frame {
                        width: WIDTH,
                        height: HEIGHT,
                        rgba,
                    };
                    let name = format!("worst-holes.{}.f{f}.png", paths[p].name);
                    save_png(&dir.join(name), &frame);
                }
            }
            for (p, (pop, f, frame)) in worst.into_iter().enumerate() {
                if let (Some(frame), true) = (frame, pop > 0.0) {
                    save_png(
                        &dir.join(format!("worst-pop.{}.f{f}.png", paths[p].name)),
                        &frame,
                    );
                }
            }

            // Timing.
            for (p, path) in paths.iter_mut().enumerate() {
                let timing = if path.name == CONTROL {
                    Timing::default()
                } else {
                    let label = format!("{},{},{}", terrain.name, trajectory.name, path.name);
                    let mut bound = Bound {
                        path,
                        terrain: &terrain,
                        cluster: (cluster, cluster_bytes),
                        material,
                    };
                    time_path(
                        &gpu,
                        &mut world,
                        &trajectory.poses,
                        scene,
                        &mut bound,
                        &label,
                        repeats,
                        &mut csv,
                    )
                };
                let q = &quality[p];
                let holes_f: Vec<f64> = q.holes.iter().map(|&h| f64::from(h)).collect();
                let row = serde_json::json!({
                    "terrain": terrain.name,
                    "trajectory": trajectory.name,
                    "path": path.name,
                    "frames": trajectory.poses.len(),
                    "repeats": repeats,
                    "cpuMs": {"p50": percentile(&timing.cpu, 0.5), "p95": percentile(&timing.cpu, 0.95), "max": percentile(&timing.cpu, 1.0)},
                    "lodMs": {"p50": percentile(&timing.lod, 0.5), "p95": percentile(&timing.lod, 0.95), "max": percentile(&timing.lod, 1.0)},
                    "prepareMs": {"p50": percentile(&timing.prepare, 0.5), "p95": percentile(&timing.prepare, 0.95)},
                    "encodeMs": {"p50": percentile(&timing.encode, 0.5), "p95": percentile(&timing.encode, 0.95)},
                    "gpuMs": {"p50": percentile(&timing.gpu, 0.5), "p95": percentile(&timing.gpu, 0.95), "max": percentile(&timing.gpu, 1.0), "samples": timing.gpu.len()},
                    "repeatCpuP50": timing.repeat_cpu_p50,
                    "repeatGpuP50": timing.repeat_gpu_p50,
                    "uploadBytes": {"total": timing.upload.iter().sum::<f64>() / repeats as f64, "p95": percentile(&timing.upload, 0.95), "max": percentile(&timing.upload, 1.0)},
                    "residentBytes": {"p50": percentile(&timing.resident, 0.5), "max": percentile(&timing.resident, 1.0)},
                    "triangles": {"p50": percentile(&q.triangles, 0.5), "max": percentile(&q.triangles, 1.0)},
                    "shadowTriangles": {"p50": percentile(&q.shadow_triangles, 0.5), "max": percentile(&q.shadow_triangles, 1.0)},
                    "draws": {"p50": percentile(&q.draws, 0.5), "max": percentile(&q.draws, 1.0)},
                    "shadowDraws": {"p50": percentile(&q.shadow_draws, 0.5), "max": percentile(&q.shadow_draws, 1.0)},
                    "holes": {"total": q.holes.iter().map(|&h| u64::from(h)).sum::<u64>(), "framesWith": q.holes.iter().filter(|&&h| h > 0).count(), "max": percentile(&holes_f, 1.0)},
                    "offShare": {"p50": percentile(&q.off, 0.5), "p95": percentile(&q.off, 0.95), "max": percentile(&q.off, 1.0)},
                    "popShare": {"p50": percentile(&q.pops, 0.5), "p95": percentile(&q.pops, 0.95), "p99": percentile(&q.pops, 0.99), "max": percentile(&q.pops, 1.0)},
                });
                println!("{row}");
                summary.push(row);
            }
        }
        for path in paths {
            if let State::Tiles(tiles) = path.state {
                tiles.release(&mut world);
            } else if let State::Clipmap(clipmap) = path.state {
                clipmap.release(&mut world);
            }
        }
    }
    let report = serde_json::json!({
        "adapter": {
            "name": gpu.adapter.name,
            "backend": format!("{:?}", gpu.adapter.backend),
            "driver": gpu.adapter.driver_info,
        },
        "width": WIDTH,
        "height": HEIGHT,
        "quick": quick,
        "terrains": terrains_used,
        "runs": summary,
    });
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&report).expect("json") + "\n",
    )
    .expect("summary.json");
}
