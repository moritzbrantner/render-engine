//! The World on WebGL 2 (#551): a mirrored world's changes, as three-lighting's `WorldMirror`
//! applies them (`packages/three-lighting/world-mirror.test.js` replays the committed fixture).
//! No device: a mirrored world keeps none.
//!
//! `MIRROR_FIXTURE=write cargo test --test mirror` rewrites `tests/fixtures/mirror/` after a
//! deliberate change of the protocol or the fixture scene.

#[path = "mirror/scene.rs"]
mod scene;

use glam::{Mat4, Vec3, Vec4};
use render_engine::{
    material::{AlphaMode, StandardMaterial},
    mesh::{MeshData, Shape},
    mirror::{MIRROR_CELL, scene_json},
    world::{Appearance, Instance, MaterialId, MeshId, ShadowCasting, World},
};
use serde_json::Value;

fn take(world: &mut World, listed: &[Instance]) -> (Vec<Value>, Vec<u8>) {
    let changes = world.mirror_changes(listed);
    let commands: Value = serde_json::from_str(&changes.commands).expect("JSON commands");
    (commands.as_array().expect("an array").clone(), changes.data)
}

fn ops(commands: &[Value]) -> Vec<&str> {
    commands.iter().map(|c| c["op"].as_str().unwrap()).collect()
}

/// `[batch, row, matrix, tint, fade]` of each written row.
fn rows(commands: &[Value], data: &[u8]) -> Vec<(u32, u32, Mat4, Vec3, f32)> {
    let mut out = Vec::new();
    for c in commands.iter().filter(|c| c["op"] == "rows") {
        let (offset, count) = (
            c["rows"][0].as_u64().unwrap() as usize,
            c["rows"][1].as_u64().unwrap() as usize,
        );
        let words: Vec<u32> = data[offset..offset + count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        for row in words.as_chunks::<22>().0 {
            let f = |i: usize| f32::from_bits(row[i]);
            let m: Vec<f32> = (2..18).map(f).collect();
            out.push((
                row[0],
                row[1],
                Mat4::from_cols_slice(&m),
                Vec3::new(f(18), f(19), f(20)),
                f(21),
            ));
        }
    }
    out
}

fn instance(mesh: MeshId, material: MaterialId, at: Vec3) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::default(),
        appearance: Appearance::default(),
        previous_world_from_local: None,
    }
}

fn cube() -> MeshData {
    MeshData::shape(Shape::Cuboid(Vec3::ONE))
}

#[test]
fn resources_cross_in_order_with_their_bytes() {
    let mut world = World::mirrored();
    assert!(world.is_mirrored());
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.5, 0.25, 1.0, 1.0),
        perceptual_roughness: 0.7,
        ..StandardMaterial::default()
    });
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["mesh", "material"]);
    let m = &commands[0];
    let (offset, count) = (
        m["positions"][0].as_u64().unwrap() as usize,
        m["positions"][1].as_u64().unwrap() as usize,
    );
    assert_eq!(count, cube().positions.len());
    let first = f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
    assert_eq!(first, cube().positions[0].x);
    assert!(m["normals"].is_array() && m["uvs"].is_null() && m["joints"].is_null());
    assert_eq!(
        m["sphere"][3].as_f64().unwrap() as f32,
        Vec3::splat(0.5).length()
    );
    let lit = &commands[1]["lit"];
    let color: Vec<f64> = lit["baseColor"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(color, [0.5, 0.25, 1.0]);
    assert_eq!(lit["perceptualRoughness"].as_f64().unwrap() as f32, 0.7);
    assert_eq!(lit["alphaMode"], "opaque");
    assert!(lit["baseColorTexture"].is_null());
    // Nothing changed since: nothing to apply.
    assert!(world.mirror_changes(&[]).is_empty());
    let _ = (mesh, material);
}

#[test]
fn textures_are_referenced_by_id_and_stay_alive_with_their_materials() {
    let mut world = World::mirrored();
    let texture = world.add_texture(&render_engine::material::TextureData {
        width: 2,
        height: 2,
        format: render_engine::wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![vec![255; 16], vec![128; 4]],
        sampler: Default::default(),
    });
    world.add_material(&StandardMaterial {
        base_color_texture: Some(texture),
        ..StandardMaterial::default()
    });
    world.remove_texture(texture);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["texture", "material", "dropTexture"]);
    let t = &commands[0];
    assert_eq!(t["format"], "rgba8unorm-srgb");
    assert_eq!(t["levels"].as_array().unwrap().len(), 2);
    let level1 = &t["levels"][1];
    let at = level1[0].as_u64().unwrap() as usize;
    assert_eq!(&data[at..at + 4], &[128; 4]);
    let id = t["id"].clone();
    assert_eq!(
        commands[1]["lit"]["baseColorTexture"],
        serde_json::json!({ "$texture": id })
    );
    assert_eq!(commands[2]["id"], id);
}

#[test]
fn instances_batch_by_mesh_material_and_cell() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    let near = [
        Vec3::ZERO,
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 9.0),
    ];
    let far = Vec3::new(MIRROR_CELL * 2.5, 0.0, 0.0);
    let ids: Vec<_> = near
        .iter()
        .map(|&p| world.add_instance(instance(mesh, material, p)))
        .collect();
    let lone = world.add_instance(instance(mesh, material, far));
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(
        ops(&commands),
        [
            "mesh", "material", "batch", "batch", "rows", "count", "count"
        ]
    );
    assert_eq!(world.mirror_batches(), 2);
    assert!(
        commands[2..4]
            .iter()
            .all(|b| b["kind"] == "instanced" && b["fade"] == false)
    );
    let written = rows(&commands, &data);
    assert_eq!(written.len(), 4);
    let first = commands[2]["id"].as_u64().unwrap() as u32;
    for (i, p) in near.iter().enumerate() {
        assert_eq!(written[i].0, first);
        assert_eq!(written[i].1, i as u32);
        assert_eq!(written[i].2, Mat4::from_translation(*p));
        assert_eq!((written[i].3, written[i].4), (Vec3::ONE, 1.0));
    }
    let counts: Vec<_> = commands.iter().filter(|c| c["op"] == "count").collect();
    assert_eq!(counts[0]["count"], 3);
    // The sphere around the near cubes' boxes: x from -0.5 to 3.5, z from -0.5 to 9.5.
    let sphere: Vec<f32> = counts[0]["sphere"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(&sphere[..3], &[1.5, 0.0, 4.5]);
    assert!((sphere[3] - Vec3::new(2.0, 0.5, 5.0).length()).abs() < 1e-5);
    assert_eq!(counts[1]["count"], 1);

    // The middle one leaves: the last row moves into its place.
    world.remove_instance(ids[1]);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["rows", "count"]);
    let written = rows(&commands, &data);
    assert_eq!(written.len(), 1);
    assert_eq!((written[0].0, written[0].1), (first, 1));
    assert_eq!(written[0].2, Mat4::from_translation(near[2]));
    assert_eq!(commands[1]["count"], 2);

    // Moving into the far cell joins its batch; setting a value it has changes nothing.
    world.set_instance(ids[0], instance(mesh, material, far + Vec3::Y));
    world.set_instance(lone, instance(mesh, material, far));
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["rows", "count", "count"]);
    let written = rows(&commands, &data);
    assert_eq!(
        written.len(),
        2,
        "the moved row and the row moved into its place"
    );
    // The near batch now holds the third cube alone, the far one two.
    let counts: Vec<_> = commands
        .iter()
        .filter(|c| c["op"] == "count")
        .map(|c| c["count"].as_u64().unwrap())
        .collect();
    assert_eq!(counts, [1, 2]);

    // The last one in a batch takes the batch with it.
    world.remove_instance(ids[2]);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["dropBatch"]);
    assert_eq!(commands[0]["id"], first);
    assert_eq!(world.mirror_batches(), 1);
}

#[test]
fn fades_shadows_blends_and_skins_sort_apart() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let proxy = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.5))));
    let opaque = world.add_material(&StandardMaterial::default());
    let blend = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        ..StandardMaterial::default()
    });
    let water = world.add_water_material(&Default::default());
    let plain = instance(mesh, opaque, Vec3::ZERO);
    let faded = Instance {
        appearance: Appearance {
            tint: Vec3::new(0.5, 1.0, 2.0),
            fade: 0.25,
        },
        ..plain
    };
    let proxied = Instance {
        shadow: ShadowCasting {
            sun_cascades: 2,
            ..ShadowCasting::proxy(proxy)
        },
        ..plain
    };
    for i in [
        plain,
        faded,
        proxied,
        instance(mesh, blend, Vec3::ZERO),
        instance(mesh, blend, Vec3::X),
        instance(mesh, water, Vec3::ZERO),
    ] {
        world.add_instance(i);
    }
    let (commands, data) = take(&mut world, &[]);
    let batches: Vec<_> = commands.iter().filter(|c| c["op"] == "batch").collect();
    assert_eq!(
        batches.len(),
        6,
        "plain, faded, proxied, two blended ones and the water"
    );
    assert_eq!(batches[1]["fade"], true);
    let proxy_id = commands[1]["id"].clone();
    assert_eq!(
        batches[2]["shadow"]["proxies"],
        serde_json::json!([proxy_id, proxy_id, proxy_id, proxy_id])
    );
    assert_eq!(batches[2]["shadow"]["cascades"], 2);
    assert!(batches[3..5].iter().all(|b| b["kind"] == "single"));
    assert_eq!(
        batches[5]["shadow"]["casts"], false,
        "water casts no shadow"
    );
    let written = rows(&commands, &data);
    assert_eq!(
        (written[1].3, written[1].4),
        (Vec3::new(0.5, 1.0, 2.0), 0.25)
    );
    // Blending another material moves its instances to batches of their own.
    world.set_material(
        opaque,
        &StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            ..StandardMaterial::default()
        },
    );
    let (commands, _) = take(&mut world, &[]);
    let created = commands.iter().filter(|c| c["op"] == "batch").count();
    let dropped = commands.iter().filter(|c| c["op"] == "dropBatch").count();
    assert_eq!((created, dropped), (3, 3));

    // A skinned instance is a batch of its own, with its palette.
    let mut skinned = cube();
    skinned.joints = vec![[0, 0, 0, 0]; skinned.positions.len()];
    skinned.weights = vec![Vec4::X; skinned.positions.len()];
    let skinned = world.add_mesh(&skinned);
    let skin = world.add_skin(&[Mat4::from_translation(Vec3::Y)]);
    world.add_instance(Instance {
        skin: Some(skin),
        ..instance(skinned, blend, Vec3::ZERO)
    });
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["mesh", "skin", "batch", "rows", "count"]);
    assert_eq!(commands[2]["kind"], "skinned");
    let joints = &commands[1]["joints"];
    let at = joints[0].as_u64().unwrap() as usize;
    let palette: Vec<f32> = data[at..at + 64]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(
        Mat4::from_cols_slice(&palette),
        Mat4::from_translation(Vec3::Y)
    );
    world.set_skin(skin, &[Mat4::IDENTITY]);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["skin"]);
}

#[test]
fn removals_follow_the_batches_that_used_them() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    let id = world.add_instance(instance(mesh, material, Vec3::ZERO));
    take(&mut world, &[]);
    world.remove_instance(id);
    world.remove_material(material);
    world.remove_mesh(mesh);
    // A new mesh in the freed slot is a new id.
    world.add_mesh(&cube());
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(
        ops(&commands),
        ["mesh", "dropBatch", "dropMaterial", "dropMesh"]
    );
    assert_ne!(commands[0]["id"], commands[3]["id"]);
}

#[test]
fn listed_instances_cross_when_they_change() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    let a = instance(mesh, material, Vec3::ZERO);
    let b = instance(mesh, material, Vec3::X);
    take(&mut world, &[a, b]);
    // The same list again writes nothing.
    assert!(world.mirror_changes(&[a, b]).is_empty());
    let moved = instance(mesh, material, Vec3::Z);
    let (commands, data) = take(&mut world, &[a, moved]);
    assert_eq!(ops(&commands), ["rows", "count"]);
    assert_eq!(rows(&commands, &data)[0].2, Mat4::from_translation(Vec3::Z));
    // A shorter list drops the rest.
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["dropBatch"]);
}

#[test]
fn the_same_edits_give_the_same_changes() {
    let build = || {
        let mut world = World::mirrored();
        scene::build(&mut world);
        let changes = world.mirror_changes(&[]);
        (changes.commands, changes.data)
    };
    assert_eq!(build(), build());
}

#[test]
#[should_panic(expected = "not mirrored to WebGL 2 yet")]
fn grass_is_not_mirrored_yet() {
    World::mirrored().set_grass_species(&[]);
}

#[test]
#[should_panic(expected = "mirror_changes of a World on a device")]
fn a_world_on_a_device_has_no_changes() {
    let gpu = render_engine::headless::Headless::new().expect("a wgpu adapter");
    World::new(gpu.renderer()).mirror_changes(&[]);
}

#[test]
fn scenes_cross_as_lighting_fields() {
    let scene = scene::scene();
    let doc: Value = serde_json::from_str(&scene_json(&scene)).unwrap();
    assert_eq!(
        doc["camera"]["fovY"].as_f64().unwrap() as f32,
        scene.camera.fov_y
    );
    assert_eq!(
        doc["pointLights"].as_array().unwrap().len(),
        scene.point_lights.len()
    );
    assert_eq!(doc["sun"]["shadows"]["numCascades"], 2);
    assert_eq!(doc["tonemapping"], "tonyMcMapface");
    assert_eq!(doc["fog"]["falloff"]["type"], "exponential");
}

/// The fixture three-lighting's test replays: `scene::build`'s world and `scene::scene`.
#[test]
fn the_fixture_is_as_committed() {
    let mut world = World::mirrored();
    let built = scene::build(&mut world);
    let changes = world.mirror_changes(&[]);
    scene::edit(&mut world, &built);
    let edits = world.mirror_changes(&[]);
    // The same end state built at once.
    let mut fresh = World::mirrored();
    let built = scene::build(&mut fresh);
    scene::edit(&mut fresh, &built);
    let at_once = fresh.mirror_changes(&[]);
    assert_eq!(world.mirror_batches(), fresh.mirror_batches());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mirror");
    let files = [
        ("changes.json", changes.commands.clone().into_bytes()),
        ("changes.bin", changes.data.clone()),
        ("edits.json", edits.commands.into_bytes()),
        ("edits.bin", edits.data),
        ("edited.json", at_once.commands.into_bytes()),
        ("edited.bin", at_once.data),
        ("scene.json", scene_json(&scene::scene()).into_bytes()),
    ];
    if std::env::var("MIRROR_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in &files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }
    for (name, bytes) in &files {
        let committed = std::fs::read(dir.join(name))
            .unwrap_or_else(|e| panic!("{name}: {e} (MIRROR_FIXTURE=write)"));
        assert!(
            &committed == bytes,
            "{name} differs from the committed fixture (MIRROR_FIXTURE=write after a deliberate change)"
        );
    }
}

#[test]
fn the_cell_sets_how_finely_instances_batch() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    for i in 0..10 {
        world.add_instance(instance(mesh, material, Vec3::X * (i as f32 * MIRROR_CELL)));
    }
    take(&mut world, &[]);
    assert_eq!(world.mirror_batches(), 10);
    world.set_mirror_cell(f32::INFINITY);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(world.mirror_batches(), 1);
    // The first cell's batch is the one batch now.
    assert_eq!(
        commands.iter().filter(|c| c["op"] == "dropBatch").count(),
        9
    );
    assert_eq!(rows(&commands, &data).len(), 10);
    world.set_mirror_cell(MIRROR_CELL * 5.0);
    take(&mut world, &[]);
    assert_eq!(world.mirror_batches(), 2);
}
