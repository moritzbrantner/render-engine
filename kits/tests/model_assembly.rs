use render_engine::{
    glam::{Mat4, Quat, Vec3},
    headless::Headless,
    mesh::MeshData,
    world::{Instance, ShadowCasting, World},
};
use render_engine_kits::{
    Dir, Kit, Loader,
    scene::{KitMaterial, Part, Scene},
};
use std::{hint::black_box, time::Instant};

fn kit() -> Kit<Dir> {
    Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kit"
    )
    .into()))
    .unwrap()
}

fn scene(parts: usize, vertices: usize) -> Scene {
    Scene {
        parts: (0..parts)
            .map(|p| Part {
                node: String::new(),
                mesh: MeshData {
                    positions: (0..vertices)
                        .map(|v| Vec3::new(p as f32 - 24., (v % 7) as f32, 13. - v as f32))
                        .collect(),
                    normals: vec![Vec3::Y; vertices],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                },
                material: KitMaterial {
                    name: p.to_string(),
                    ..Default::default()
                },
                skin: None,
            })
            .collect(),
        skins: Vec::new(),
    }
}

#[test]
fn loaded_parts_keep_bounds_and_emit_ordered_instances() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let kit = kit();
    let mut loader = Loader::default();
    let mut scene = scene(3, 5);
    scene.parts[1].mesh = MeshData::default();
    let model = loader.add_scene(&mut world, &kit, &scene).unwrap();
    assert_eq!((model.min, model.max), scene.bounds().unwrap());
    assert_eq!(model.triangles, 2);
    assert_eq!(
        (model.parts[1].min, model.parts[1].max),
        (Vec3::MAX, Vec3::MIN)
    );
    for (i, part) in model.parts.iter().enumerate() {
        assert_eq!(part.name, i.to_string());
        if i != 1 {
            assert_eq!(part.min, Vec3::new(i as f32 - 24., 0., 9.));
            assert_eq!(part.max, Vec3::new(i as f32 - 24., 4., 13.));
        }
    }
    for transform in [
        Mat4::IDENTITY,
        Mat4::from_scale_rotation_translation(
            Vec3::new(-2., 1., 3.),
            Quat::from_rotation_y(0.7),
            Vec3::new(8., 1., -10.),
        ),
    ] {
        let expected: Vec<_> = model
            .parts
            .iter()
            .map(|p| Instance {
                mesh: p.mesh,
                material: p.material,
                world_from_local: transform,
                skin: None,
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
                previous_world_from_local: None,
            })
            .collect();
        assert_eq!(model.instances(transform).collect::<Vec<_>>(), expected);
        assert_eq!(
            model.instances(transform).take(1).collect::<Vec<_>>(),
            expected[..1]
        );
    }
    for empty in [
        Scene::default(),
        Scene {
            parts: vec![scene.parts[1].clone()],
            skins: Vec::new(),
        },
    ] {
        let model = loader.add_scene(&mut world, &kit, &empty).unwrap();
        assert_eq!(
            (model.min, model.max, model.triangles),
            (Vec3::ZERO, Vec3::ZERO, 0)
        );
        assert_eq!(model.instances(Mat4::IDENTITY).count(), empty.parts.len());
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_model_assembly() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let kit = kit();
    let mut loader = Loader::default();
    for (parts, vertices) in [(1, 64), (8, 1024), (32, 4096)] {
        let scene = scene(parts, vertices);
        let mut load_times = Vec::new();
        let mut emit_times = Vec::new();
        let placements: Vec<_> = (0..128)
            .map(|i| Mat4::from_translation(Vec3::X * i as f32))
            .collect();
        let mut instances = Vec::with_capacity(parts * placements.len());
        for trial in 0..27 {
            let start = Instant::now();
            let model = loader.add_scene(&mut world, &kit, &scene).unwrap();
            let load_us = start.elapsed().as_secs_f64() * 1e6;
            instances.clear();
            let start = Instant::now();
            for &transform in &placements {
                instances.extend(model.instances(transform));
            }
            black_box(instances.as_slice());
            let emit_us = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(instances.len(), parts * placements.len());
            gpu.renderer().queue().submit([]);
            gpu.renderer()
                .device()
                .poll(render_engine::wgpu::PollType::wait_indefinitely())
                .unwrap();
            for p in model.parts {
                world.remove_mesh(p.mesh);
                world.remove_material(p.material);
            }
            if trial >= 6 {
                load_times.push(load_us);
                emit_times.push(emit_us);
            }
        }
        load_times.sort_by(f64::total_cmp);
        emit_times.sort_by(f64::total_cmp);
        println!(
            "parts={parts} vertices={vertices} load_us={:.2} emit_us={:.2}",
            load_times[10], emit_times[10]
        );
    }
}
