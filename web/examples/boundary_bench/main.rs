//! The WebAssembly side of `web/boundary/run.mjs` (`docs/wasm-boundary.md`): `mirror_bench`'s
//! world built in wasm and edited each frame the ways games edit theirs, so what crosses to
//! JavaScript is measured where it is paid.

#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/mirror_scene/scene.rs"]
mod scene;

use glam::{Mat4, Vec3, Vec4};
use render_engine::{
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    mirror::MirrorChanges,
    world::{Instance, InstanceId, MaterialId, MeshId, SkinId},
};
use scene::Route;
use wasm_bindgen::prelude::*;

/// Moving units, skinned figures (their joints) and recoloured materials.
const UNITS: usize = 1000;
const FIGURES: usize = 32;
const JOINTS: usize = 64;
const COLORS: usize = 64;

#[wasm_bindgen]
pub struct Boundary {
    route: Route,
    units: Vec<(InstanceId, Instance)>,
    flag: (MeshId, MeshData),
    skins: Vec<SkinId>,
    colors: Vec<MaterialId>,
    changes: MirrorChanges,
}

fn at(mesh: MeshId, material: MaterialId, position: Vec3) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(position),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn palette(frame: usize) -> Vec<Mat4> {
    (0..JOINTS)
        .map(|j| Mat4::from_rotation_y((frame + j) as f32 * 0.01))
        .collect()
}

#[wasm_bindgen]
impl Boundary {
    /// The world, batched in cells of `cell` metres.
    #[wasm_bindgen(constructor)]
    pub fn new(cell: f32) -> Self {
        let mut route = Route::new(cell, false);
        let (rock, stone) = (route.kit.rocks[0], route.kit.stone);
        let world = &mut route.world;
        let units = (0..UNITS)
            .map(|i| {
                let instance = at(rock, stone, unit(i, 0));
                (world.add_instance(instance), instance)
            })
            .collect();
        let cloth = MeshData::shape(Shape::Sphere {
            radius: 1.0,
            sectors: 24,
            stacks: 12,
        });
        let flag = world.add_mesh(&cloth);
        world.add_instance(at(flag, stone, Vec3::Y * 8.0));
        let mut figure = MeshData::shape(Shape::Cuboid(Vec3::ONE));
        figure.joints = vec![[0, 1, 2, 3]; figure.positions.len()];
        figure.weights = vec![[0.25; 4].into(); figure.positions.len()];
        let figure = world.add_mesh(&figure);
        let skins = (0..FIGURES)
            .map(|i| {
                let skin = world.add_skin(&palette(0));
                world.add_instance(Instance {
                    skin: Some(skin),
                    ..at(figure, stone, Vec3::X * i as f32)
                });
                skin
            })
            .collect();
        let colors = (0..COLORS)
            .map(|_| world.add_material(&StandardMaterial::default()))
            .collect();
        Self {
            route,
            units,
            flag: (flag, cloth),
            skins,
            colors,
            changes: MirrorChanges::default(),
        }
    }

    /// Frame `f`'s edits of one kind (`run.mjs` describes each).
    pub fn edit(&mut self, kind: &str, f: usize) {
        let world = &mut self.route.world;
        match kind {
            "idle" => {}
            "route" => {
                self.route.advance(f);
            }
            "unit" | "units" => {
                let n = if kind == "unit" { 1 } else { UNITS };
                for (i, (id, instance)) in self.units[..n].iter_mut().enumerate() {
                    instance.world_from_local = Mat4::from_translation(unit(i, f));
                    world.set_instance(*id, *instance);
                }
            }
            "cloth" => {
                let (mesh, cloth) = &mut self.flag;
                for p in &mut cloth.positions {
                    p.z += 0.01 * (p.x * 4.0 + f as f32 * 0.1).sin();
                }
                world.set_mesh_positions_normals(*mesh, &cloth.positions, &cloth.normals);
            }
            "figures" | "held" => {
                for (i, &skin) in self.skins.iter().enumerate() {
                    let pose = if kind == "held" && i != 0 { 0 } else { f };
                    world.set_skin(skin, &palette(pose));
                }
            }
            "colors" => {
                let v = 0.5 + 0.5 * (f as f32 * 0.1).sin();
                for &material in &self.colors {
                    world.set_material_colors(material, Vec4::new(v, v, v, 1.0), Vec3::splat(v));
                }
            }
            other => panic!("unknown edit {other}"),
        }
    }

    /// Takes frame `f`'s changes from the world, in Rust.
    pub fn take(&mut self, f: usize) {
        self.changes = self.route.changes(f);
    }

    /// Hands them to JavaScript, as `render_engine_web::mirror::frame` does.
    pub fn hand_over(&mut self) -> js_sys::Object {
        let changes = std::mem::take(&mut self.changes);
        render_engine_web::mirror::to_js(&changes)
    }

    pub fn instances(&self) -> usize {
        self.route.instances()
    }

    pub fn batches(&self) -> usize {
        self.route.world.mirror_batches()
    }
}

/// Unit `i` at frame `f`, walking a small circle inside its cell.
fn unit(i: usize, f: usize) -> Vec3 {
    let (a, home) = (f as f32 * 0.05 + i as f32, (i % 40, i / 40));
    Vec3::new(
        4.0 + home.0 as f32 * 1.4 + a.sin(),
        0.0,
        4.0 + home.1 as f32 * 2.2 + a.cos(),
    )
}
