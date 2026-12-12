//! Microbenchmark (#551): the Rust side of a mirrored world's frame, `World::mirror_changes`, for
//! a field of retained instances: the first frame (every instance sorted into its batch and its
//! row written), an unchanged frame, and frames that move a share of them (some across cells).
//! The page's side of the same changes is `WorldMirror.apply` (the showcase's WebGL 2 `task=time`).
//! CPU only; evidence, not a gate.
//!
//!   cargo run --release --example mirror_changes [instances] [cell metres]

use glam::{Mat4, Vec3};
use render_engine::{
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    world::{Instance, World},
};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);
    let mut world = World::mirrored();
    if let Some(cell) = std::env::args().nth(2).and_then(|s| s.parse().ok()) {
        world.set_mirror_cell(cell);
    }
    let meshes: Vec<_> = (0..8)
        .map(|i| {
            world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(
                0.5 + 0.1 * i as f32,
            ))))
        })
        .collect();
    let materials: Vec<_> = (0..4)
        .map(|i| {
            world.add_material(&StandardMaterial {
                perceptual_roughness: 0.2 + 0.2 * i as f32,
                ..StandardMaterial::default()
            })
        })
        .collect();
    // A 1 km square field.
    let side = (n as f32).sqrt().ceil() as usize;
    let at = |i: usize, shift: f32| {
        Vec3::new(
            (i % side) as f32 * 1000.0 / side as f32 + shift,
            0.0,
            (i / side) as f32 * 1000.0 / side as f32,
        )
    };
    let instance = |i: usize, shift: f32| Instance {
        mesh: meshes[i % meshes.len()],
        material: materials[(i / 7) % materials.len()],
        world_from_local: Mat4::from_translation(at(i, shift)),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let ids: Vec<_> = (0..n)
        .map(|i| world.add_instance(instance(i, 0.0)))
        .collect();
    let time = |world: &mut World| {
        let t = Instant::now();
        let changes = world.mirror_changes(&[]);
        (t.elapsed().as_secs_f64() * 1e3, changes)
    };
    let (ms, first) = time(&mut world);
    println!(
        "{n} instances: first frame {ms:.2} ms, {} batches, {} rows, {} KB commands, {} KB data",
        world.mirror_batches(),
        first.work.rows,
        first.work.command_bytes / 1024,
        first.work.data_bytes / 1024
    );
    let (ms, _) = time(&mut world);
    println!("unchanged frame {ms:.3} ms");
    for share in [100, 10] {
        let mut best = f64::MAX;
        let mut last = None;
        for round in 0..5 {
            for (i, id) in ids.iter().enumerate().step_by(share) {
                // Every other round moves them 40 m: some cross into the next cell.
                world.set_instance(*id, instance(i, if round % 2 == 0 { 40.0 } else { 0.0 }));
            }
            let (ms, changes) = time(&mut world);
            best = best.min(ms);
            last = Some(changes);
        }
        let last = last.expect("five rounds");
        println!(
            "{} moved (1 in {share}): {best:.2} ms (fastest of 5), {} rows, {} KB data",
            n / share,
            last.work.rows,
            last.work.data_bytes / 1024
        );
    }
}
