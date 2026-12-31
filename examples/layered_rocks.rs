//! Layered rock (#393; evidence, not a gate): asset-tooling's limestone kit built both ways, baked
//! (`limestone-rocks`, kit-nature's release) and layered (`--surface layered`, not released; build
//! it with `bun scripts/build-limestone-rocks.ts --surface layered --out <dir>` there), on the
//! Greyhaven-like scatter of asset-tooling's surface trial page (`src/browser/surface-trial.ts`:
//! 48 clusters of an outcrop or ledge with blocks and scree round it, each instance at the level its
//! distance selects), from its cameras: the Greyhaven game camera (12 m, 0.42 rad pitch, 50° FOV)
//! and a 30 m one. The layered kit draws through `render_engine::layered` at each weathering (light,
//! medium, heavy), its library read by `render-engine-kits`' `Loader::layered_surface`.
//!
//! ```text
//! cargo run --release --example layered_rocks -- --baked <bundle> --layered <bundle> [--out <dir>]
//! cargo run --release --example layered_rocks -- --baked <bundle> --layered <bundle> --time <surface> [--frames <n>]
//! ```
//!
//! `<bundle>` is a kit's directory (its `manifest.json`). Writes `<out>/<view>-<surface>.png`
//! (default `target/layered_rocks`) and `<out>/<view>-sheet.png` (baked beside the layered
//! weatherings). `--time baked|light|medium|heavy` instead prints the median GPU time of the frame
//! and of its main pass over `--frames` frames (300) at 1920×1080 from each camera, for
//! `scripts/gpu-timing.sh ab`.

use render_engine::{
    glam::{Mat4, Quat, Vec2, Vec3},
    headless::Headless,
    layered::LayeredSurface,
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    world::{Instance, MaterialId, MeshId, World},
};
use render_engine_kits::{Dir, Kit, Loader, LodModel};
use std::{collections::BTreeMap, path::PathBuf};

const SURFACES: [&str; 4] = ["baked", "light", "medium", "heavy"];
const ROLES: [&str; 8] = [
    "outcrop-1",
    "outcrop-2",
    "ledge",
    "block-1",
    "block-2",
    "block-3",
    "scree-1",
    "scree-2",
];

/// asset-tooling's trial cameras: distance (m), pitch (rad), vertical FOV (°) and target.
struct View {
    name: &'static str,
    distance: f32,
    pitch: f32,
    fov: f32,
    target: Vec3,
}

const VIEWS: [View; 2] = [
    View {
        name: "game",
        distance: 12.0,
        pitch: 0.42,
        fov: 50.0,
        target: Vec3::new(0.0, 1.0, 3.0),
    },
    View {
        name: "mid",
        distance: 30.0,
        pitch: 0.5,
        fov: 50.0,
        target: Vec3::new(0.0, 0.0, 6.0),
    },
];

impl View {
    fn eye(&self) -> Vec3 {
        self.target
            + Vec3::new(
                0.0,
                self.distance * self.pitch.sin(),
                self.distance * self.pitch.cos(),
            )
    }
}

/// One rock of the scatter.
struct Rock {
    role: &'static str,
    x: f32,
    z: f32,
    rotation: f32,
    scale: f32,
}

/// The trial page's `scatter(567)`: the same generator (a mulberry32-like hash in 32-bit integer
/// arithmetic, as JavaScript's `Math.imul`) and the same draws in the same order.
fn scatter(seed: u32) -> Vec<Rock> {
    let mut state = seed;
    let mut random = move || {
        state = state.wrapping_add(0x6d2b_79f5);
        let mut t = state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    };
    let mut centres: Vec<(f64, f64)> = vec![(0.0, 0.0), (16.0, -14.0), (-18.0, -26.0)];
    while centres.len() < 48 {
        let x = (random() - 0.5) * 360.0;
        let z = -random() * 320.0 + 40.0;
        centres.push((x, z));
    }
    let mut rocks = Vec::new();
    for (cx, cz) in centres {
        let mut place = |role: &'static str,
                         near: f64,
                         far: f64,
                         scale: (f64, f64),
                         random: &mut dyn FnMut() -> f64| {
            let angle = random() * std::f64::consts::TAU;
            let reach = near + random() * (far - near);
            let rotation = random() * std::f64::consts::TAU;
            let s = scale.0 + random() * (scale.1 - scale.0);
            rocks.push(Rock {
                role,
                x: (cx + angle.cos() * reach) as f32,
                z: (cz + angle.sin() * reach) as f32,
                rotation: rotation as f32,
                scale: s as f32,
            });
        };
        let pick = |list: &[&'static str], random: &mut dyn FnMut() -> f64| {
            list[(random() * list.len() as f64).floor() as usize]
        };
        let big = pick(&["outcrop-1", "outcrop-2", "ledge"], &mut random);
        place(big, 0.0, 0.5, (0.8, 1.2), &mut random);
        let blocks = 2 + (random() * 3.0).floor() as usize;
        for _ in 0..blocks {
            let role = pick(&["block-1", "block-2", "block-3"], &mut random);
            place(role, 4.0, 10.0, (0.75, 1.25), &mut random);
        }
        let scree = 1 + (random() * 2.0).floor() as usize;
        for _ in 0..scree {
            let role = pick(&["scree-1", "scree-2"], &mut random);
            place(role, 3.0, 9.0, (0.8, 1.2), &mut random);
        }
    }
    rocks
}

/// A kit's pieces in the world, by role.
struct Pieces {
    lods: BTreeMap<&'static str, LodModel>,
}

impl Pieces {
    fn load(world: &mut World, loader: &mut Loader, kit: &Kit<Dir>) -> Self {
        let prefix = "limestone-rocks.kit";
        let lods = ROLES
            .iter()
            .map(|role| {
                let key = format!("{prefix}.{role}");
                let lod = loader
                    .lods(world, kit, &key, false)
                    .unwrap_or_else(|e| panic!("{key}: {e}"));
                (*role, lod)
            })
            .collect();
        Self { lods }
    }

    /// Every rock at the level its distance from `eye` selects (the page's rule: the first
    /// level whose reference distance, times the rock's scale, reaches it).
    fn instances(&self, rocks: &[Rock], eye: Vec3) -> Vec<Instance> {
        let mut out = Vec::new();
        for rock in rocks {
            let lod = &self.lods[rock.role];
            let distance = eye.distance(Vec3::new(rock.x, 0.0, rock.z));
            let level = lod.chain.as_ref().map_or(0, |chain| {
                chain
                    .levels
                    .iter()
                    .position(|l| {
                        l.reference_max_distance
                            .is_none_or(|d| distance <= d * rock.scale)
                    })
                    .unwrap_or(chain.levels.len() - 1)
            });
            let world_from_local = Mat4::from_scale_rotation_translation(
                Vec3::splat(rock.scale),
                Quat::from_rotation_y(rock.rotation),
                Vec3::new(rock.x, 0.0, rock.z),
            );
            out.extend(lod.levels[level].instances(world_from_local));
        }
        out
    }

    /// Every level's layered material drawn with `surface`.
    fn set_layered(&mut self, world: &mut World, material: &str, surface: LayeredSurface) {
        for lod in self.lods.values_mut() {
            for level in &mut lod.levels {
                level.set_layered(world, material, surface);
            }
        }
    }
}

fn scene(view: &View) -> Scene {
    Scene {
        camera: Camera {
            eye: view.eye(),
            target: view.target,
            up: Vec3::Y,
            fov_y: view.fov.to_radians(),
            near: 0.3,
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        // The page's sun, from (−0.6, 1, 0.45).
        sun: Some(Sun {
            direction: -Vec3::new(-0.6, 1.0, 0.45).normalize(),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::DEFAULT),
        }),
        moon: None,
        sky: Some(Sky::default()),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let baked_dir = arg(&args, "--baked").expect("--baked <bundle>");
    let layered_dir = arg(&args, "--layered").expect("--layered <bundle>");
    let out = PathBuf::from(arg(&args, "--out").unwrap_or_else(|| "target/layered_rocks".into()));
    let time = arg(&args, "--time");
    let frames: usize = arg(&args, "--frames").map_or(300, |f| f.parse().expect("--frames"));

    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    world.set_texture_anisotropy(8);
    let mut loader = Loader::default();
    let baked_kit = Kit::open(Dir(baked_dir.into())).expect("the baked kit");
    let layered_kit = Kit::open(Dir(layered_dir.into())).expect("the layered kit");
    let baked = Pieces::load(&mut world, &mut loader, &baked_kit);
    let mut layered = Pieces::load(&mut world, &mut loader, &layered_kit);
    let block = layered_kit
        .surface_block()
        .expect("the layered kit's surface block");
    let weathering: BTreeMap<&str, LayeredSurface> = SURFACES[1..]
        .iter()
        .map(|w| {
            let surface = loader
                .layered_surface(&mut world, &layered_kit, w)
                .expect("the surface library")
                .expect("a layered kit");
            (*w, surface)
        })
        .collect();

    // Ground: the page's green, 900 m across.
    let ground_mesh: MeshId = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(900.0))));
    let linear = |c: u32| {
        Vec3::new(
            ((c >> 16) & 255) as f32,
            ((c >> 8) & 255) as f32,
            (c & 255) as f32,
        )
        .map(|v| {
            let v = v / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
    };
    let ground_material: MaterialId = world.add_material(&StandardMaterial {
        perceptual_roughness: 1.0,
        ..StandardMaterial::color(linear(0x66_7d46))
    });
    let ground = Instance {
        mesh: ground_mesh,
        material: ground_material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let rocks = scatter(567);
    println!("{} rocks", rocks.len());

    // The instances of `surface` seen from `view`: the baked kit's, or the layered kit's with its
    // materials at that weathering.
    let mut draw = |world: &mut World, surface: &str, view: &View| -> Vec<Instance> {
        let pieces = if surface == "baked" {
            &baked
        } else {
            layered.set_layered(world, &block.material, weathering[surface]);
            &layered
        };
        let mut instances = pieces.instances(&rocks, view.eye());
        instances.push(ground);
        instances
    };

    if let Some(surface) = time {
        assert!(SURFACES.contains(&surface.as_str()), "--time {surface}");
        for view in &VIEWS {
            let instances = draw(&mut world, &surface, view);
            let scene = scene(view);
            let mut viewport = Viewport::new(renderer, 1920, 1080);
            gpu.render(&mut viewport, &world, &scene, &instances)
                .expect("frame");
            let times = gpu
                .gpu_frame_times(&mut viewport, &mut world, &scene, &instances, frames, None)
                .expect("GPU timestamps");
            let labels = viewport.pass_labels();
            let main: Vec<usize> = (0..labels.len())
                .filter(|&k| labels[k].starts_with("lit") || labels[k] == "main")
                .collect();
            let main_ms = median(
                times
                    .passes
                    .iter()
                    .map(|p| main.iter().map(|&k| p[k]).sum())
                    .collect(),
            );
            println!(
                "{surface} {}: frame {:.3} ms, main pass {main_ms:.3} ms, {} draws",
                view.name,
                median(times.total.clone()),
                instances.len()
            );
        }
        return;
    }

    std::fs::create_dir_all(&out).expect("output directory");
    let (width, height) = (1280, 720);
    let mut viewport = Viewport::new(renderer, width, height);
    for view in &VIEWS {
        let mut sheet = image::RgbaImage::new(width * 2 + 8, height * 2 + 8);
        for (i, surface) in SURFACES.iter().enumerate() {
            let instances = draw(&mut world, surface, view);
            let frame = gpu
                .render(&mut viewport, &world, &scene(view), &instances)
                .expect("frame");
            let shot =
                image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba).expect("a frame");
            shot.save(out.join(format!("{}-{surface}.png", view.name)))
                .expect("png");
            let (x, y) = ((i as u32 % 2) * (width + 8), (i as u32 / 2) * (height + 8));
            image::imageops::replace(&mut sheet, &shot, i64::from(x), i64::from(y));
        }
        sheet
            .save(out.join(format!("{}-sheet.png", view.name)))
            .expect("png");
        println!("{}: {}", view.name, out.display());
    }
}
