//! Whole frames of the owner's games, bounded in CI: what one steady frame does when its
//! features meet, as `.performance/contract.json`'s `scene-*` operations. An operation of its own
//! can be cheap and still run once per tree and frame; these scenes show it. Each scene runs
//! through both drawers: `Renderer::prepare` on a device, and the changes a mirrored world hands
//! to WebGL 2 (`World::mirror_frame`). Counts, not times: `scripts/time-tree` splits the
//! milliseconds of the games' real pages the same way, from the whole down.
//!
//! To add a scene, implement [`Game`] and name it in a test; its operation then needs its scale
//! points and budgets in the contract.

#[path = "work/evidence.rs"]
mod evidence;
#[path = "../examples/shooter_frame/fixture.rs"]
mod fixture;

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{AlphaMode, StandardMaterial},
    mesh::{MeshData, Shape},
    renderer::{ViewSettings, Viewport},
    scene::*,
    wind::{FoliageWind, Wind},
    world::{Instance, InstanceId, MaterialId, MeshId, ShadowCasting, SkinId, World},
};
use serde_json::json;
use std::collections::VecDeque;

/// Frames before the counted ones (streams, buffers and caches settle), and those counted.
const SETTLE: usize = 4;
const COUNTED: usize = 8;

trait Game {
    /// Frame `f`'s edits.
    fn step(&mut self, world: &mut World, f: usize);
    fn scene(&self, f: usize) -> Scene;
    fn view(&self) -> ViewSettings {
        ViewSettings::default()
    }
}

/// The most any counted frame of `make`'s game does, through both drawers.
fn count<G: Game>(gpu: &Headless, make: impl Fn(&mut World) -> G) -> serde_json::Value {
    let mut most = serde_json::Map::new();
    let mut note = |name: &str, value: u64| {
        let entry = most.entry(name).or_insert(json!(0));
        *entry = json!(entry.as_u64().unwrap().max(value));
    };
    let mut world = World::new(gpu.renderer());
    let mut game = make(&mut world);
    let mut viewport = Viewport::new(gpu.renderer(), 320, 180);
    viewport.set_view_settings(&game.view());
    for f in 0..SETTLE + COUNTED {
        let before = world.work();
        game.step(&mut world, f);
        gpu.renderer()
            .prepare(&mut viewport, &world, &game.scene(f), &[]);
        gpu.queue.submit([]);
        if f < SETTLE {
            continue;
        }
        let (w, edits) = (viewport.work(), world.work());
        note("instance_writes", w.instance_writes.into());
        note("slots_examined", w.retained_slots_examined.into());
        note("regrouped", w.regrouped.into());
        note("culling_tests", w.bounds_tests + w.cell_tests);
        note("draws", u64::from(w.draws + w.shadow_draws));
        note("upload_bytes", w.upload_bytes);
        note("allocations", w.allocations.into());
        let builds = |w: &render_engine::world::WorldWork| {
            w.mesh_builds + w.material_builds + w.texture_uploads + w.mesh_buffer_growths
        };
        note("resource_builds", builds(&edits) - builds(&before));
    }
    let mut world = World::mirrored();
    let mut game = make(&mut world);
    for f in 0..SETTLE + COUNTED {
        game.step(&mut world, f);
        let changes = world.mirror_frame(&game.scene(f), &game.view(), &[]);
        if f >= SETTLE {
            note("mirror_rows", changes.work.rows);
            note(
                "mirror_bytes",
                changes.work.data_bytes + changes.work.command_bytes,
            );
        }
    }
    most.into()
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 1.0,
            near: 0.1,
            ev100: 13.0,
            tonemapping: Default::default(),
            shadow_filter: Default::default(),
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 800.0,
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

fn instance(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

/// A walk through a streamed forest, as worldgen's: trees of two parts and two levels of detail,
/// their crowns casting through hulls into the far cascades, a row of [`Self::ROW`] trees leaving
/// behind and one arriving ahead every frame, wind on the leaves. The density is fixed: a larger
/// forest reaches further.
struct Walk {
    rows: VecDeque<Vec<Tree>>,
    next: usize,
    kit: [MeshId; 4],
    bark: MaterialId,
    leaves: MaterialId,
}

struct Tree {
    at: Vec3,
    trunk: InstanceId,
    crown: InstanceId,
    far: bool,
}

impl Walk {
    const ROW: usize = 32;
    const SPACING: f32 = 6.0;
    const LOD: f32 = 40.0;

    fn new(world: &mut World, trees: usize) -> Self {
        let ball = |radius, sectors| {
            MeshData::shape(Shape::Sphere {
                radius,
                sectors,
                stacks: sectors / 2,
            })
        };
        let kit = [
            world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.4, 6.0, 0.4)))),
            world.add_mesh(&ball(2.0, 16)),
            world.add_mesh(&ball(2.0, 8)),
            world.add_mesh(&ball(2.0, 6)),
        ];
        let bark = world.add_material(&StandardMaterial::default());
        let leaves = world.add_material(&StandardMaterial {
            alpha_mode: AlphaMode::Mask(0.5),
            double_sided: true,
            wind: Some(FoliageWind::grass(6.0)),
            ..StandardMaterial::default()
        });
        let mut walk = Self {
            rows: VecDeque::new(),
            next: 0,
            kit,
            bark,
            leaves,
        };
        for _ in 0..trees / Self::ROW {
            walk.arrive(world, 0);
        }
        walk
    }

    fn eye(&self, f: usize) -> Vec3 {
        // The camera keeps pace with the rows, a quarter of the forest behind it.
        let x = (self.rows.len() / 4 + f) as f32 * Self::SPACING;
        Vec3::new(x, 1.8, Self::ROW as f32 * 0.5 * Self::SPACING)
    }

    fn crown(&self, at: Vec3, far: bool) -> Instance {
        let [_, near, coarse, hull] = self.kit;
        Instance {
            shadow: ShadowCasting {
                proxies: [None, None, Some(hull), Some(hull)],
                ..ShadowCasting::ALL
            },
            ..instance(
                if far { coarse } else { near },
                self.leaves,
                Mat4::from_translation(at + Vec3::Y * 6.0),
            )
        }
    }

    fn arrive(&mut self, world: &mut World, f: usize) {
        let eye = self.eye(f);
        let row = (0..Self::ROW)
            .map(|k| {
                let at = Vec3::new(self.next as f32, 0.0, k as f32) * Self::SPACING;
                let far = at.distance(eye) > Self::LOD;
                Tree {
                    at,
                    trunk: world.add_instance(instance(
                        self.kit[0],
                        self.bark,
                        Mat4::from_translation(at),
                    )),
                    crown: world.add_instance(self.crown(at, far)),
                    far,
                }
            })
            .collect();
        self.rows.push_back(row);
        self.next += 1;
    }
}

impl Game for Walk {
    fn step(&mut self, world: &mut World, f: usize) {
        for tree in self.rows.pop_front().expect("a row behind") {
            world.remove_instance(tree.trunk);
            world.remove_instance(tree.crown);
        }
        self.arrive(world, f);
        let eye = self.eye(f);
        let mut rows = std::mem::take(&mut self.rows);
        for tree in rows.iter_mut().flatten() {
            let far = tree.at.distance(eye) > Self::LOD;
            if far != tree.far {
                tree.far = far;
                world.set_instance(tree.crown, self.crown(tree.at, far));
            }
        }
        self.rows = rows;
    }

    fn scene(&self, f: usize) -> Scene {
        let eye = self.eye(f);
        Scene {
            time: f as f32 / 60.0,
            ..scene(eye, eye + Vec3::new(10.0, -0.5, 1.0))
        }
    }

    fn view(&self) -> ViewSettings {
        ViewSettings {
            wind: Some(Wind::default()),
            ..ViewSettings::default()
        }
    }
}

/// A battle, as Crusader's: soldiers posed every frame, each with a rigid weapon that follows,
/// [`Self::FLAGS`] cloths deforming and as many hits flashing, on a field of standing scenery.
struct Battle {
    soldiers: Vec<(SkinId, InstanceId, InstanceId)>,
    weapon: (MeshId, MaterialId),
    flags: Vec<(MeshId, MeshData)>,
    armour: Vec<MaterialId>,
}

impl Battle {
    const JOINTS: usize = 32;
    const FLAGS: usize = 8;
    const SCENERY: usize = 4096;

    fn palette(i: usize, f: usize) -> Vec<Mat4> {
        (0..Self::JOINTS)
            .map(|j| Mat4::from_rotation_y((i + j + f) as f32 * 0.01))
            .collect()
    }

    fn at(i: usize, f: usize) -> Vec3 {
        Vec3::new(
            (i % 32) as f32 * 1.5 - 24.0,
            0.0,
            -((i / 32) as f32) * 2.0 - f as f32 * 0.02,
        )
    }

    fn new(world: &mut World, soldiers: usize) -> Self {
        let mut body = MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 1.8, 0.4)));
        body.joints = vec![[0, 1, 2, 3]; body.positions.len()];
        body.weights = vec![Vec4::splat(0.25); body.positions.len()];
        let body = world.add_mesh(&body);
        let blade = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.1, 1.2, 0.1))));
        let rock = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let armour: Vec<_> = (0..Self::FLAGS)
            .map(|_| world.add_material(&StandardMaterial::default()))
            .collect();
        let stone = world.add_material(&StandardMaterial::default());
        for i in 0..Self::SCENERY {
            let at = Vec3::new((i % 64) as f32 - 32.0, -1.0, 32.0 - (i / 64) as f32) * 3.0;
            world.add_instance(instance(rock, stone, Mat4::from_translation(at)));
        }
        let cloth = MeshData::shape(Shape::Sphere {
            radius: 1.0,
            sectors: 16,
            stacks: 8,
        });
        let flags = (0..Self::FLAGS)
            .map(|i| {
                let mesh = world.add_mesh(&cloth);
                let at = Vec3::new(i as f32 * 4.0 - 16.0, 5.0, -10.0);
                world.add_instance(instance(mesh, armour[i], Mat4::from_translation(at)));
                (mesh, cloth.clone())
            })
            .collect();
        let soldiers = (0..soldiers)
            .map(|i| {
                let place = Mat4::from_translation(Self::at(i, 0));
                let skin = world.add_skin(&Self::palette(i, 0));
                let posed = world.add_instance(Instance {
                    skin: Some(skin),
                    ..instance(body, armour[i % Self::FLAGS], place)
                });
                (
                    skin,
                    posed,
                    world.add_instance(instance(blade, armour[0], place)),
                )
            })
            .collect();
        Self {
            soldiers,
            weapon: (blade, armour[0]),
            flags,
            armour,
        }
    }
}

impl Game for Battle {
    fn step(&mut self, world: &mut World, f: usize) {
        for (i, &(skin, posed, weapon)) in self.soldiers.iter().enumerate() {
            world.set_skin(skin, &Self::palette(i, f));
            let place = Mat4::from_translation(Self::at(i, f));
            let body = world.instance(posed);
            world.set_instance(
                posed,
                Instance {
                    world_from_local: place,
                    ..body
                },
            );
            world.set_instance(weapon, instance(self.weapon.0, self.weapon.1, place));
        }
        for (mesh, cloth) in &mut self.flags {
            for p in &mut cloth.positions {
                p.z += 0.01 * (p.x * 4.0 + f as f32).sin();
            }
            world.set_mesh_positions_normals(*mesh, &cloth.positions, &cloth.normals);
        }
        for &armour in &self.armour {
            let v = 0.5 + 0.5 * (f as f32 * 0.7).sin();
            world.set_material_colors(armour, Vec4::new(v, v, v, 1.0), Vec3::splat(v));
        }
    }

    fn scene(&self, f: usize) -> Scene {
        Scene {
            time: f as f32 / 60.0,
            ..scene(Vec3::new(0.0, 6.0, 18.0), Vec3::new(0.0, 0.0, -10.0))
        }
    }
}

/// A recorded Shooter frame (`tests/fixtures/shooter`), its camera and weapon lights in motion.
struct Fight(Scene);

impl Game for Fight {
    fn step(&mut self, _: &mut World, _: usize) {}

    fn scene(&self, f: usize) -> Scene {
        let mut scene = self.0.clone();
        let sway = Vec2::new((f as f32 * 0.3).sin(), (f as f32 * 0.2).cos()) * 0.2;
        scene.camera.eye += sway.extend(0.0);
        for light in &mut scene.point_lights {
            light.position += sway.extend(0.1);
        }
        scene.time = f as f32 / 60.0;
        scene
    }
}

fn check(name: &str, dimensions: serde_json::Value, counts: serde_json::Value) {
    println!("{name} {dimensions} {counts}");
    // Nothing is built or allocated in a steady frame, whatever the scene.
    assert_eq!(counts["resource_builds"], 0, "{name} {dimensions}");
    evidence::record(name, dimensions, counts);
}

#[test]
fn a_walk_through_a_forest() {
    let gpu = Headless::new().unwrap();
    for trees in [1024, 4096, 16_384] {
        let counts = count(&gpu, |world| Walk::new(world, trees));
        check("scene-forest-walk", json!({ "trees": trees }), counts);
    }
}

#[test]
fn a_battle_of_posed_soldiers() {
    let gpu = Headless::new().unwrap();
    for soldiers in [32, 128, 512] {
        let counts = count(&gpu, |world| Battle::new(world, soldiers));
        check("scene-battle", json!({ "soldiers": soldiers }), counts);
    }
}

#[test]
fn a_recorded_shooter_fight() {
    let gpu = Headless::new().unwrap();
    for (i, (name, json)) in fixture::FIXTURES.iter().enumerate() {
        let counts = count(&gpu, |world| {
            let frame = fixture::build(world, json, 16.0 / 9.0);
            assert!(frame.instances > 0, "{name}");
            Fight(frame.scene)
        });
        check("scene-shooter-fight", json!({ "recording": i + 1 }), counts);
    }
}
