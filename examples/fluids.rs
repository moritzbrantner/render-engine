//! Liquid and steam from physics-engine's `fluid`, drawn by [`render_engine::fluid`]: a hose of
//! acid against a wall above a ramp, water poured down steps into a basin, and steam off a
//! hot plate. The simulation runs here as a consumer runs it, beside a physics world.
//!
//!   cargo run --release --locked --example fluids              # target/fluids/<shot>.png
//!   cargo run --release --locked --example fluids -- --film    # also 10 s at 20 frames a second
//!
//! It prints what the simulation and the surface cost on the CPU. Evidence, not a gate.

use glam::{Mat4, Quat, Vec3};
use physics_engine::approximate as physics;
use physics_engine::approximate::Vector as V;
use physics_engine::fluid as sim;
use render_engine::{
    fluid::{Blob, LiquidSurface, LiquidSurfaceConfig, Lying, Puff, Steam},
    headless::Headless,
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};
use std::{f32::consts::PI, path::Path, time::Instant};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const DT: f32 = 1.0 / 60.0;

/// Cubic metres in a droplet.
const DROPLET: f32 = 0.000_125;
/// Metres between the patches a puddle is drawn as.
const GRAIN: f32 = 0.11;

struct Slab {
    half: Vec3,
    at: Vec3,
    turn: Quat,
    color: Vec3,
    glow: Vec3,
}

fn slab(half: [f32; 3], at: [f32; 3], turn: Quat, color: [f32; 3]) -> Slab {
    Slab {
        half: half.into(),
        at: at.into(),
        turn,
        color: color.into(),
        glow: Vec3::ZERO,
    }
}

/// The yard: what the liquid runs over and what is drawn are the same boxes.
fn yard() -> Vec<Slab> {
    let level = Quat::IDENTITY;
    let grey = [0.42, 0.41, 0.39];
    let brick = [0.45, 0.24, 0.17];
    let stone = [0.52, 0.49, 0.43];
    let mut yard = vec![
        slab([9.0, 0.5, 7.0], [0.0, -0.5, 0.0], level, grey),
        // The wall the hose is held against, and the ramp at its foot.
        slab([1.6, 1.3, 0.12], [-3.0, 1.3, -1.6], level, brick),
        slab(
            [1.3, 0.1, 1.5],
            [-3.0, 0.33, -0.3],
            Quat::from_rotation_x(0.3),
            [0.36, 0.38, 0.42],
        ),
        slab(
            [0.28, 0.28, 0.28],
            [-3.5, 0.28, 1.7],
            Quat::from_rotation_y(0.5),
            [0.5, 0.36, 0.2],
        ),
    ];
    // Steps into a basin.
    for i in 0..4 {
        let top = 1.2 - 0.3 * i as f32;
        yard.push(slab(
            [0.7, 0.5 * top, 0.25],
            [0.6, 0.5 * top, -1.6 + 0.5 * i as f32],
            level,
            stone,
        ));
    }
    for (half, at) in [
        ([0.9, 0.16, 0.08], [0.6, 0.16, 1.45]),
        ([0.08, 0.16, 0.62], [-0.22, 0.16, 0.83]),
        ([0.08, 0.16, 0.62], [1.42, 0.16, 0.83]),
    ] {
        yard.push(slab(half, at, level, stone));
    }
    yard.push(Slab {
        glow: Vec3::new(14000.0, 2600.0, 300.0),
        ..slab(
            [0.55, 0.06, 0.55],
            [3.6, 0.4, -0.2],
            level,
            [0.12, 0.1, 0.1],
        )
    });
    yard.push(slab(
        [0.4, 0.17, 0.4],
        [3.6, 0.17, -0.2],
        level,
        [0.2, 0.2, 0.21],
    ));
    yard
}

fn v(p: Vec3) -> V {
    V(p.x, p.y, p.z)
}

fn g(p: V) -> Vec3 {
    Vec3::new(p.0, p.1, p.2)
}

struct Simulation {
    world: physics::World,
    /// Acid and water: apart, each drawn in its own material.
    liquids: [sim::Liquid; 2],
    steam: sim::Gas,
    /// Taken so far, for the plate's steam.
    steps: u32,
    /// Milliseconds the last step of each took.
    cost: [f64; 2],
}

impl Simulation {
    fn new(yard: &[Slab]) -> Self {
        let mut world = physics::World::new(physics::Config::default()).unwrap();
        for s in yard {
            let mut body = physics::Body::new(physics::Shape::Box(v(s.half)), v(s.at), 0.0);
            body.orientation = physics::Quaternion(s.turn.x, s.turn.y, s.turn.z, s.turn.w);
            world.add_body(body).unwrap();
        }
        let liquid = |friction| {
            let config = sim::LiquidConfig {
                friction,
                ..sim::LiquidConfig::default()
            };
            sim::Liquid::new(&world, config).unwrap()
        };
        let liquids = [liquid(6.0), liquid(4.0)];
        let steam = sim::Gas::new(&world, sim::GasConfig::default()).unwrap();
        Self {
            world,
            liquids,
            steam,
            steps: 0,
            cost: [0.0; 2],
        }
    }

    fn step(&mut self, time: f32) {
        let [acid, water] = &mut self.liquids;
        let pour = |liquid: &mut sim::Liquid, from: Vec3, velocity: Vec3, rate| {
            let nozzle = sim::Nozzle {
                position: v(from),
                velocity: v(velocity),
                radius: 0.02,
                spread: 0.02,
                rate,
                volume: DROPLET,
                tag: 0,
            };
            liquid.pour(&nozzle, f64::from(DT)).unwrap();
        };
        if time < 4.0 {
            // The hose sweeps across the wall.
            let sweep = 0.9 * (1.4 * time).sin();
            let from = Vec3::new(-1.2, 1.1, 2.6);
            let to = Vec3::new(-3.0 + sweep, 2.0, -1.5);
            pour(acid, from, (to - from).normalize() * 8.5, 170.0);
        }
        if time < 6.0 {
            pour(water, Vec3::new(0.6, 1.9, -1.9), Vec3::Z, 110.0);
        }
        // What drips on the hot plate goes up in steam.
        pour(water, Vec3::new(3.6, 1.6, -0.2), Vec3::NEG_Y, 4.0);
        let start = Instant::now();
        for liquid in [&mut *acid, &mut *water] {
            liquid.step(&self.world, f64::from(DT)).unwrap();
        }
        let liquid = start.elapsed();
        self.steps += 1;
        if self.steps.is_multiple_of(4) {
            let turn = self.steps as f32;
            let at = Vec3::new(3.6 + 0.3 * turn.cos(), 0.55, -0.2 + 0.3 * turn.sin());
            self.steam
                .add(sim::ParcelDesc {
                    position: v(at),
                    velocity: V(0.0, 0.6, 0.0),
                    radius: 0.12,
                    temperature: 373.0,
                    load: 0.005,
                    tag: 0,
                })
                .unwrap();
        }
        self.steam.step(&self.world, f64::from(DT)).unwrap();
        self.cost = [liquid, start.elapsed() - liquid].map(|t| t.as_secs_f64() * 1e3);
    }

    /// Droplets as they are, puddles as patches of film in a sunflower's spiral out to the rim,
    /// where the yard is under them.
    fn blobs(&self, liquid: usize) -> Vec<Blob> {
        let ball = |volume: f32| (volume * 0.75 / PI).cbrt();
        let liquid = &self.liquids[liquid];
        let mut blobs: Vec<_> = (liquid.droplets().iter())
            .map(|d| Blob {
                position: g(d.position),
                radius: ball(d.volume),
                velocity: g(d.velocity),
                lying: None,
                foam: ((g(d.velocity).length() - 2.0) / 6.0).clamp(0.0, 0.5),
            })
            .collect();
        for p in liquid.puddles() {
            let normal = g(p.normal);
            let (x, y) = normal.any_orthonormal_pair();
            for k in 0..64u16 {
                let turn = 2.399_963 * f32::from(k) + p.id as f32;
                let out = GRAIN * (f32::from(k) / PI).sqrt();
                if k > 0 && out > p.radius - 0.4 * GRAIN {
                    break;
                }
                let at = g(p.point) + (x * turn.cos() + y * turn.sin()) * out;
                let ray = physics::RayCast::new(v(at + normal * 0.04), v(normal * -0.08));
                let ground = (self.world)
                    .cast_ray_first(ray, physics::QueryFilter::default())
                    .unwrap();
                let Some(ground) = ground.filter(|hit| !hit.starts_overlapping) else {
                    continue;
                };
                let depth = p.depth.min(0.03);
                blobs.push(Blob {
                    position: g(ground.point),
                    radius: ball(GRAIN * GRAIN * depth),
                    velocity: Vec3::ZERO,
                    lying: Some(Lying {
                        point: g(ground.point),
                        normal: g(ground.normal),
                        depth,
                    }),
                    foam: 0.0,
                });
            }
        }
        blobs
    }

    fn puffs(&self) -> Vec<Puff> {
        let parcels = self.steam.parcels().iter();
        parcels
            .map(|p| Puff {
                id: p.id,
                position: g(p.position),
                velocity: g(p.velocity),
                radius: p.radius,
                extinction: p.extinction,
                age: p.age,
            })
            .collect()
    }
}

/// Oil lying before the basin.
fn spilled() -> Vec<Blob> {
    let depth = 0.02;
    (0..90u16)
        .map(|k| {
            let turn = 2.399_963 * f32::from(k);
            let out = GRAIN * (f32::from(k) / PI).sqrt();
            let point = Vec3::new(0.6 + 1.5 * out * turn.cos(), 0.0, 2.9 + out * turn.sin());
            Blob {
                position: point,
                radius: (GRAIN * GRAIN * depth * 0.75 / PI).cbrt(),
                velocity: Vec3::ZERO,
                lying: Some(Lying {
                    point,
                    normal: Vec3::Y,
                    depth,
                }),
                foam: 0.0,
            }
        })
        .collect()
}

struct Shot {
    name: &'static str,
    eye: [f32; 3],
    target: [f32; 3],
    time: f32,
}

const SHOTS: [Shot; 9] = [
    Shot {
        name: "oil",
        eye: [0.6, 1.3, 4.6],
        target: [0.6, 0.0, 2.9],
        time: 0.5,
    },
    Shot {
        name: "yard",
        eye: [0.6, 3.4, 7.2],
        target: [0.2, 0.5, -0.4],
        time: 3.0,
    },
    Shot {
        name: "acid_jet",
        eye: [-0.6, 1.7, 2.9],
        target: [-3.0, 0.8, -0.8],
        time: 1.2,
    },
    Shot {
        name: "acid_wall",
        eye: [-1.8, 1.6, 1.6],
        target: [-3.0, 0.9, -1.2],
        time: 3.6,
    },
    Shot {
        name: "acid_ramp",
        eye: [-4.6, 1.5, 3.4],
        target: [-3.0, 0.1, 0.8],
        time: 5.0,
    },
    Shot {
        name: "acid_puddle",
        eye: [-2.6, 0.9, 3.6],
        target: [-3.1, 0.0, 1.3],
        time: 9.5,
    },
    Shot {
        name: "steps",
        eye: [2.6, 1.8, 2.8],
        target: [0.6, 0.5, -0.2],
        time: 3.0,
    },
    Shot {
        name: "basin",
        eye: [1.6, 1.2, 2.6],
        target: [0.6, 0.2, 0.8],
        time: 9.5,
    },
    Shot {
        name: "steam",
        eye: [5.4, 1.5, 3.2],
        target: [3.6, 1.2, -0.2],
        time: 6.0,
    },
];

fn scene(eye: [f32; 3], target: [f32; 3], time: f32) -> Scene {
    Scene {
        camera: Camera {
            eye: eye.into(),
            target: target.into(),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 15.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(-0.45, -0.75, -0.5).normalize(),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: Some(Sky::default()),
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time,
    }
}

fn main() {
    let film = std::env::args().any(|a| a == "--film");
    let out = Path::new("target/fluids");
    std::fs::create_dir_all(out).unwrap();
    let gpu = Headless::new().expect("an adapter");
    println!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    let mut world = World::new(gpu.renderer());
    let yard = yard();
    let instances: Vec<Instance> = yard
        .iter()
        .map(|s| Instance {
            mesh: world.add_mesh(&MeshData::shape(Shape::Cuboid(2.0 * s.half))),
            material: world.add_material(&StandardMaterial {
                perceptual_roughness: 0.8,
                emissive: s.glow,
                ..StandardMaterial::color(s.color)
            }),
            world_from_local: Mat4::from_rotation_translation(s.turn, s.at),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        })
        .collect();
    let acid = world.add_water_material(&WaterMaterial {
        absorption: Vec3::new(75.0, 14.0, 160.0),
        scattering: Vec3::new(0.2, 0.5, 0.02),
        glow: Vec3::new(260.0, 900.0, 20.0),
        ripple_strength: 0.14,
        bubbles: 0.55,
        marbling: 0.8,
        ..WaterMaterial::liquid()
    });
    let oil = world.add_water_material(&WaterMaterial {
        absorption: Vec3::new(120.0, 190.0, 320.0),
        scattering: Vec3::new(0.02, 0.011, 0.003),
        ripple_strength: 0.0,
        sheen: 0.45,
        ..WaterMaterial::liquid()
    });
    let water = world.add_water_material(&WaterMaterial::liquid());
    let mut surfaces = [
        LiquidSurface::new(acid, LiquidSurfaceConfig::default()),
        LiquidSurface::new(water, LiquidSurfaceConfig::default()),
    ];
    LiquidSurface::new(oil, LiquidSurfaceConfig::default()).update(&mut world, &spilled());
    let mut steam = Steam::new(&mut world, 2048, Vec3::splat(0.92));
    let mut simulation = Simulation::new(&yard);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);

    let seconds = |frame: u32| frame as f32 * DT;
    let (mut total, mut worst) = ([0.0f64; 3], [0.0f64; 3]);
    let steps = (10.0 / DT) as u32;
    for frame in 1..=steps {
        simulation.step(seconds(frame));
        let step = simulation.cost;
        let blobs = [simulation.blobs(0), simulation.blobs(1)];
        let start = Instant::now();
        for (surface, blobs) in surfaces.iter_mut().zip(&blobs) {
            surface.update(&mut world, blobs);
        }
        let mesh = start.elapsed().as_secs_f64() * 1e3;
        for (k, cost) in [step[0], step[1], mesh].into_iter().enumerate() {
            total[k] += cost;
            worst[k] = worst[k].max(cost);
        }
        if frame % 60 == 0 {
            let work = surfaces.each_ref().map(LiquidSurface::work);
            let count =
                |of: fn(&sim::Liquid) -> usize| simulation.liquids.iter().map(of).sum::<usize>();
            println!(
                "{:4.1} s: {} droplets, {} puddles, {} parcels; liquid {:.2} ms, steam {:.2} ms, surface {mesh:.2} ms, {work:?}",
                seconds(frame),
                count(|liquid| liquid.droplets().len()),
                count(|liquid| liquid.puddles().len()),
                simulation.steam.parcels().len(),
                step[0],
                step[1],
            );
        }
        let shots: Vec<_> = SHOTS
            .iter()
            .filter(|s| (s.time / DT).round() as u32 == frame)
            .map(|s| (s.name.to_owned(), s.eye, s.target))
            .chain((film && frame % 3 == 0).then(|| {
                (
                    format!("film_{:03}", frame / 3),
                    SHOTS[0].eye,
                    SHOTS[0].target,
                )
            }))
            .collect();
        if shots.is_empty() {
            continue;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, DT, None);
        steam.update(&mut world, &mut encoder, &simulation.puffs());
        gpu.queue.submit([encoder.finish()]);
        for (name, eye, target) in shots {
            let picture = gpu
                .render(
                    &mut viewport,
                    &world,
                    &scene(eye, target, seconds(frame)),
                    &instances,
                )
                .unwrap();
            let path = out.join(format!("{name}.png"));
            let color = image::ExtendedColorType::Rgba8;
            image::save_buffer(&path, &picture.rgba, WIDTH, HEIGHT, color).unwrap();
        }
    }
    for (k, what) in ["liquid", "steam", "surfaces"].into_iter().enumerate() {
        let mean = total[k] / f64::from(steps);
        println!("{what}: {mean:.2} ms a frame, at most {:.2}", worst[k]);
    }
}
