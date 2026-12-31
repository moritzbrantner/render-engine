//! The World on WebGL 2 (#551): a mirrored world's changes, as three-lighting's `WorldMirror`
//! applies them (`packages/three-lighting/world-mirror.test.js` replays the committed fixture).
//! No device: a mirrored world keeps none.
//!
//! `MIRROR_FIXTURE=write cargo test --test mirror` rewrites `tests/fixtures/mirror/` after a
//! deliberate change of the protocol or the fixture scene.

#[path = "work/evidence.rs"]
mod evidence;
#[path = "mirror/particles.rs"]
mod particles;
#[path = "mirror/scene.rs"]
mod scene;

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    grass::{GrassSpecies, GrassTile, MAX_GRASS_SPECIES, ScatterLevel, ScatterSpecies, TileSplit},
    height_fog::LightShafts,
    material::{AlphaMode, Sampler, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    mirror::{MIRROR_CELL, scene_json},
    quality::QualityProfile,
    renderer::ViewSettings,
    scene::Scene,
    world::{Appearance, Instance, MaterialId, MeshId, ShadowCasting, World},
};
use serde_json::Value;

fn take(world: &mut World, listed: &[Instance]) -> (Vec<Value>, Vec<u8>) {
    let changes = world.mirror_changes(listed);
    let commands: Value = serde_json::from_str(&changes.commands).expect("JSON commands");
    (
        commands.as_array().expect("an array").clone(),
        changes.data.contiguous().into_owned(),
    )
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
fn a_page_texture_has_an_ordinary_handle_without_staging_pixels() {
    let mut world = World::mirrored();
    let (texture, id) = world.reserve_mirror_texture();
    assert_eq!(world.mirror_texture_id(texture), Some(id));
    let changes = world.mirror_changes(&[]);
    assert!(changes.is_empty());
    assert!(changes.data.is_empty());
    assert_eq!(changes.work.texture_bytes, 0);
    world.add_material(&StandardMaterial {
        base_color_texture: Some(texture),
        ..StandardMaterial::default()
    });
    world.write_texture(texture, (1, 0), (1, 1), &[5, 6, 7, 8]);
    world.remove_texture(texture);
    let (_, next) = world.reserve_mirror_texture();
    assert_ne!(id, next);
    assert_eq!(world.mirror_texture_id(texture), None);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["material", "writeTexture", "dropTexture"]);
    assert_eq!(commands[0]["lit"]["baseColorTexture"]["$texture"], id);
    assert_eq!(commands[1]["id"], id);
    assert_eq!(commands[2]["id"], id);
    assert_eq!(data, [5, 6, 7, 8]);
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
fn material_colors_cross_in_order_without_replacing_the_material_or_its_rows() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let id = world.add_material(&StandardMaterial::default());
    world.add_instance(instance(mesh, id, Vec3::ZERO));
    let (initial, _) = take(&mut world, &[]);
    let serial = &initial[1]["id"];
    let tint = Vec4::new(0.25, 0.5, 1.0, 0.75);
    world.set_material_colors(id, tint, Vec3::new(1.0, 2.0, 3.0));
    let (changes, data) = take(&mut world, &[]);
    assert!(data.is_empty());
    assert_eq!(ops(&changes), ["materialColors"]);
    assert_eq!(&changes[0]["id"], serial);
    assert_eq!(changes[0]["baseColor"], serde_json::json!([0.25, 0.5, 1]));
    assert_eq!(changes[0]["alpha"], 0.75);
    assert_eq!(changes[0]["emissive"], serde_json::json!([1, 2, 3]));
    world.set_material(id, &StandardMaterial::default());
    world.set_material_colors(id, Vec4::ONE, Vec3::ZERO);
    let (changes, _) = take(&mut world, &[]);
    assert_eq!(ops(&changes), ["material", "materialColors"]);
}

#[test]
#[should_panic(expected = "water material")]
fn water_has_no_standard_colors() {
    let mut world = World::mirrored();
    let id = world.add_water_material(&Default::default());
    world.set_material_colors(id, Vec4::ONE, Vec3::ZERO);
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

    // A blended skinned instance is a batch of its own too; its row names its palette.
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
    assert_eq!(commands[2]["kind"], "single");
    assert_eq!(commands[2]["skinned"], true);
    assert_eq!(
        commands[4]["posed"], commands[4]["sphere"],
        "a batch of one is in its mesh's space"
    );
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
    assert_eq!(ops(&commands), ["skin", "count"]);
}

/// A crowd of one mesh and material is one draw, whatever each figure's pose: every row names
/// the first of its own joints, and the batch's bounds are around the poses it holds.
#[test]
fn skinned_instances_batch_and_their_rows_name_their_palettes() {
    let mut world = World::mirrored();
    let mut figure = cube();
    let count = figure.positions.len();
    figure.joints = (0..count)
        .map(|i| [u16::from(i % 2 == 0), 0, 0, 0])
        .collect();
    figure.weights = vec![Vec4::X; count];
    let mesh = world.add_mesh(&figure);
    let material = world.add_material(&StandardMaterial::default());
    let raised = |y: f32| [Mat4::IDENTITY, Mat4::from_translation(Vec3::Y * y)];
    let skins: Vec<_> = (0..3).map(|i| world.add_skin(&raised(i as f32))).collect();
    let ids: Vec<_> = skins
        .iter()
        .enumerate()
        .map(|(i, &skin)| {
            world.add_instance(Instance {
                skin: Some(skin),
                ..instance(mesh, material, Vec3::X * 10.0 * i as f32)
            })
        })
        .collect();
    let first_joints = |commands: &[serde_json::Value], data: &[u8]| -> Vec<f32> {
        rows(commands, data)
            .iter()
            .map(|row| row.2.x_axis.w)
            .collect()
    };
    let (commands, data) = take(&mut world, &[]);
    let batches: Vec<_> = commands.iter().filter(|c| c["op"] == "batch").collect();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0]["kind"], "instanced");
    assert_eq!(first_joints(&commands, &data), [0.0, 2.0, 4.0]);
    let sphere = |commands: &[serde_json::Value], field: &str| -> [f32; 4] {
        let count = commands.iter().find(|c| c["op"] == "count").unwrap();
        serde_json::from_value(count[field].clone()).unwrap()
    };
    let posed = sphere(&commands, "posed");
    assert!(
        posed[1] + posed[3] > 2.4,
        "around the highest pose: {posed:?}"
    );
    assert!(posed[0].abs() < 1e-6, "in the mesh's space: {posed:?}");

    // A pose alone writes no row; the bounds follow it.
    world.set_skin(skins[1], &raised(30.0));
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["skin", "count"]);
    for field in ["sphere", "posed"] {
        let [_, y, _, r] = sphere(&commands, field);
        assert!(y + r > 30.0, "{field} follows the pose");
    }

    // A palette of another length moves, and only its own rows with it.
    world.set_skin(skins[0], &[Mat4::IDENTITY; 3]);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(first_joints(&commands, &data), [6.0]);

    // A row that moves into a vacated place takes its joints along.
    world.remove_instance(ids[0]);
    world.remove_skin(skins[0]);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(first_joints(&commands, &data), [4.0]);

    // A removed skin's joints are used again.
    let skin = world.add_skin(&raised(1.0));
    world.add_instance(Instance {
        skin: Some(skin),
        ..instance(mesh, material, Vec3::Z)
    });
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(first_joints(&commands, &data), [0.0]);
    assert_eq!(world.mirror_batches(), 1);
}

#[test]
fn mirrored_poses_keep_the_latest_joint_bits_and_palette_length() {
    let mut world = World::mirrored();
    let mut pose = [Mat4::IDENTITY; 2];
    let skin = world.add_skin(&pose);
    world.set_skin(skin, &pose);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["skin"]);
    assert_eq!(data, bytemuck::cast_slice::<_, u8>(&pose));

    world.set_skin(skin, &pose);
    assert!(take(&mut world, &[]).0.is_empty());

    pose[1].w_axis.z = -0.0;
    world.set_skin(skin, &pose);
    world.set_skin(skin, &pose);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["skin"]);
    assert_eq!(data, bytemuck::cast_slice::<_, u8>(&pose));

    world.set_skin(skin, &pose[..1]);
    let (commands, data) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["skin"]);
    assert_eq!(data, bytemuck::bytes_of(&pose[0]));
}

/// One animated figure among held poses. Games can set all their palettes
/// each frame, even when only a robot's legs are moving.
#[test]
fn mirrored_pose_work_follows_changed_skins() {
    for skins in [8u32, 64, 512] {
        let mut world = World::mirrored();
        let held = [Mat4::IDENTITY; 64];
        let ids: Vec<_> = (0..skins).map(|_| world.add_skin(&held)).collect();
        world.mirror_changes(&[]);
        let mut moving = held;
        moving[63] = Mat4::from_translation(Vec3::Y);
        for (i, &id) in ids.iter().enumerate() {
            world.set_skin(id, if i == 0 { &moving } else { &held });
        }
        let changes = world.mirror_changes(&[]);
        let bytes = changes.work.skin_bytes;
        evidence::record(
            "mirror-held-poses",
            serde_json::json!({ "skins": skins }),
            serde_json::json!({ "skin_bytes": bytes }),
        );
        assert_eq!(bytes, 4096);
        assert_eq!(
            changes.data.contiguous().as_ref(),
            bytemuck::cast_slice::<_, u8>(&moving)
        );
    }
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

fn f32s(data: &[u8], span: &Value) -> Vec<f32> {
    let (offset, count) = (
        span[0].as_u64().unwrap() as usize,
        span[1].as_u64().unwrap() as usize,
    );
    data[offset..offset + count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bytes<'a>(data: &'a [u8], span: &Value, width: usize) -> &'a [u8] {
    let (offset, count) = (
        span[0].as_u64().unwrap() as usize,
        span[1].as_u64().unwrap() as usize,
    );
    &data[offset..offset + count * width]
}

/// Grass interactors (#590) cross when they changed: three-lighting's `GrassField` stamps its
/// trample map with the last list every frame.
#[test]
fn grass_interactors_cross_when_they_change() {
    use render_engine::grass::GrassInteractor;
    let mut world = World::mirrored();
    let ball = GrassInteractor::sphere(Vec3::new(1.0, 0.4, -2.0), 0.5);
    let body = GrassInteractor::capsule(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 0.3, 0.0), 0.3);
    world.set_grass_interactors(&[ball, body]);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["grassInteractors"]);
    let list = commands[0]["interactors"].as_array().unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0]["start"], serde_json::json!([1, 0.4, -2]));
    assert_eq!(list[0]["end"], list[0]["start"]);
    assert_eq!(list[0]["radius"], 0.5);
    assert_eq!(list[1]["end"], serde_json::json!([0, 0.3, 0]));
    // The same list again: nothing; moved, or none: once more.
    world.set_grass_interactors(&[ball, body]);
    assert!(world.mirror_changes(&[]).is_empty());
    world.set_grass_interactors(&[body]);
    assert_eq!(ops(&take(&mut world, &[]).0), ["grassInteractors"]);
    world.set_grass_interactors(&[]);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(commands[0]["interactors"], serde_json::json!([]));
    world.set_grass_interactors(&[]);
    assert!(world.mirror_changes(&[]).is_empty());
}

#[test]
fn grass_crosses_once_in_order() {
    let mut world = World::mirrored();
    world.set_grass_species(&[GrassSpecies::MEADOW, GrassSpecies::SHORT]);
    let tile = scene::grass_tile(Vec2::new(2.0, -3.0), 6.0, TileSplit::AntiDiagonal);
    let a = world.add_grass_tile(&tile);
    let mut bare = scene::grass_tile(Vec2::ZERO, 4.0, TileSplit::MainDiagonal);
    bare.scatter.clear();
    let b = world.add_grass_tile(&bare);
    let changes = world.mirror_changes(&[]);
    assert_eq!(
        changes.work.grass_bytes,
        2 * 81 * 8 + 81 * 4,
        "heights and coverage of both tiles, scatter of one"
    );
    let commands: Vec<Value> = serde_json::from_str::<Value>(&changes.commands)
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(ops(&commands), ["grassSpecies", "grassTile", "grassTile"]);
    let species = &commands[0]["species"];
    assert_eq!(species.as_array().unwrap().len(), 2);
    assert_eq!(species[0]["density"], 800.0);
    assert_eq!(
        species[1]["clumpSize"].as_f64().unwrap() as f32,
        GrassSpecies::SHORT.clump_size
    );
    assert_eq!(species[0]["rootColor"].as_array().unwrap().len(), 3);
    let t = &commands[1];
    assert_eq!(t["origin"], serde_json::json!([2, -3]));
    assert_eq!(
        (t["size"].as_f64(), t["samples"].as_u64()),
        (Some(6.0), Some(9))
    );
    assert_eq!(t["split"], "antiDiagonal");
    assert_eq!(
        f32s(&changes.data.contiguous(), &t["heights"]),
        tile.heights
    );
    assert_eq!(
        bytes(&changes.data.contiguous(), &t["coverage"], 4),
        tile.coverage.as_flattened()
    );
    assert_eq!(
        bytes(&changes.data.contiguous(), &t["scatter"], 4),
        tile.scatter.as_flattened()
    );
    assert_eq!(commands[2]["scatter"], Value::Null);
    assert_eq!(commands[2]["split"], "mainDiagonal");
    // Nothing more until an edit; a tile goes once, its handle removes nothing after.
    assert!(world.mirror_changes(&[]).is_empty());
    world.remove_grass_tile(a);
    world.remove_grass_tile(a);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["dropGrassTile"]);
    assert_eq!(commands[0]["id"], t["id"]);
    world.remove_grass_tile(b);
    assert_eq!(ops(&take(&mut world, &[]).0), ["dropGrassTile"]);
    // A world on a device holds no grass of a mirrored one.
    assert_eq!(world.grass_memory(), 0);
}

/// More than four species (#591): eight cross, species 4 to 7's coverage with its tile (only
/// where the tile has it), nine panic as on a device.
#[test]
fn species_four_to_seven_cross_with_their_coverage() {
    let mut world = World::mirrored();
    world.set_grass_species(&[GrassSpecies::LAWN; MAX_GRASS_SPECIES]);
    let tile = GrassTile {
        origin: Vec2::ZERO,
        size: 4.0,
        samples: 3,
        heights: vec![0.0; 9],
        // The coverage spans are independent of the terrain sample count.
        coverage: vec![[0; 4]; 25],
        coverage_1: (0..25).map(|k| [k as u8 * 10, 0, 0, 255]).collect(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    };
    world.add_grass_tile(&tile);
    let changes = world.mirror_changes(&[]);
    let commands: Vec<Value> = serde_json::from_str::<Value>(&changes.commands)
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(ops(&commands), ["grassSpecies", "grassTile"]);
    assert_eq!(commands[0]["species"].as_array().unwrap().len(), 8);
    assert_eq!(
        bytes(&changes.data.contiguous(), &commands[1]["coverage1"], 4),
        tile.coverage_1.as_flattened()
    );
    assert_eq!(changes.work.grass_bytes, 9 * 4 + 2 * 25 * 4);
    let nine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        world.set_grass_species(&[GrassSpecies::LAWN; MAX_GRASS_SPECIES + 1])
    }));
    assert!(nine.is_err());
}

#[test]
fn scatter_names_its_parts_by_page_ids() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let leaf = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    let masked = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        ..StandardMaterial::default()
    });
    let (resources, _) = take(&mut world, &[]);
    let id = |i: usize| resources[i]["id"].clone();
    world.set_grass_scatter(&[ScatterSpecies {
        grass: Some(1),
        ..ScatterSpecies::flowers(
            vec![
                ScatterLevel {
                    parts: vec![(mesh, material), (leaf, masked)],
                    distance: 12.0,
                },
                ScatterLevel {
                    parts: vec![(leaf, masked)],
                    distance: 30.0,
                },
            ],
            2.0,
        )
    }]);
    let (commands, _) = take(&mut world, &[]);
    assert_eq!(ops(&commands), ["grassScatter"]);
    let s = &commands[0]["species"][0];
    assert_eq!(
        s["levels"][0]["parts"],
        serde_json::json!([[id(0), id(2)], [id(1), id(3)]])
    );
    assert_eq!(s["levels"][1]["distance"], 30.0);
    assert_eq!(s["grass"], 1);
    assert_eq!(
        s["driftSize"].as_f64().unwrap() as f32,
        ScatterSpecies::flowers(vec![], 2.0).drift_size
    );
    // None: the field draws none.
    world.set_grass_scatter(&[]);
    assert_eq!(take(&mut world, &[]).0[0]["species"], serde_json::json!([]));
}

#[test]
#[should_panic(expected = "scatter materials are opaque, masked or alpha-to-coverage")]
fn scatter_refuses_blended_materials_as_on_a_device() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let glass = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        ..StandardMaterial::default()
    });
    world.set_grass_scatter(&[ScatterSpecies::stones(
        vec![ScatterLevel {
            parts: vec![(mesh, glass)],
            distance: 20.0,
        }],
        1.0,
    )]);
}

#[test]
#[should_panic(expected = "scatter meshes are full, unskinned meshes")]
fn scatter_refuses_compact_meshes_as_on_a_device() {
    let mut world = World::mirrored();
    let mesh = world.add_compact_mesh(&cube(), 0.01).unwrap();
    let material = world.add_material(&StandardMaterial::default());
    world.set_grass_scatter(&[ScatterSpecies::stones(
        vec![ScatterLevel {
            parts: vec![(mesh, material)],
            distance: 20.0,
        }],
        1.0,
    )]);
}

#[test]
#[should_panic(expected = "one height per sample")]
fn grass_tiles_are_checked_as_on_a_device() {
    let mut tile = scene::grass_tile(Vec2::ZERO, 4.0, TileSplit::MainDiagonal);
    tile.heights.pop();
    World::mirrored().add_grass_tile(&tile);
}

fn frame(world: &mut World, scene: &Scene, view: &ViewSettings) -> (Vec<Value>, Vec<u8>) {
    let changes = world.mirror_frame(scene, view, &[]);
    let commands: Value = serde_json::from_str(&changes.commands).expect("JSON commands");
    (
        commands.as_array().expect("an array").clone(),
        changes.data.contiguous().into_owned(),
    )
}

#[test]
fn frames_carry_the_scene_and_send_the_environment_and_view_when_they_change() {
    let mut world = World::mirrored();
    let mut scene = scene::scene();
    let view = scene::view();
    let (commands, data) = frame(&mut world, &scene, &view);
    assert_eq!(ops(&commands), ["environment", "frame"]);
    let env = &commands[0];
    assert_eq!(env["specular"]["size"], 8);
    assert_eq!(env["specular"]["format"], "rgba16float");
    let levels = env["specular"]["levels"].as_array().unwrap();
    assert_eq!(levels.len(), 4);
    let maps = scene.environment.as_ref().unwrap();
    for (l, level) in levels.iter().enumerate() {
        assert_eq!(bytes(&data, level, 1), maps.specular.levels[l].as_slice());
    }
    assert_eq!(env["diffuse"]["levels"].as_array().unwrap().len(), 1);
    let f = &commands[1];
    assert_eq!(
        f["scene"],
        serde_json::from_str::<Value>(&scene_json(&scene)).unwrap()
    );
    assert_eq!(f["scene"]["environment"]["intensity"], 600.0);
    let v = &f["view"];
    assert_eq!(v["wind"]["strength"].as_f64().unwrap() as f32, 0.8);
    assert_eq!(v["wind"]["gustSpacing"], 25.0);
    assert_eq!(v["wind"]["direction"], serde_json::json!([1, 0]));
    assert_eq!(v["grass"]["lodDistance"], 16.0);
    assert_eq!(v["grass"]["maxBlades"], 250_000);
    assert_eq!(
        v["waterEffects"],
        serde_json::json!(["localFlow", "waves", "foam"])
    );
    assert_eq!(v["heightFog"]["volumes"][0]["shape"], "sphere");
    assert_eq!(v["heightFog"]["volumes"][0]["radius"], 3.0);
    assert_eq!(v["heightFog"]["baseHeight"], 0.0);
    assert_eq!(v["cloudShadows"]["velocity"], serde_json::json!([7, 4]));
    assert_eq!(
        v["colorGrading"]["global"]["postSaturation"]
            .as_f64()
            .unwrap() as f32,
        1.2
    );
    assert_eq!(
        v["colorGrading"]["global"]["midtonesRange"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        v["colorGrading"]["shadows"]["lift"].as_f64().unwrap() as f32,
        0.02
    );
    assert_eq!(v["debandDither"], true);
    assert!(v.get("lightShafts").is_none(), "no light shafts on WebGL 2");

    // The same maps (a clone of the scene shares them) and view: the scene alone.
    scene.time += 1.0;
    let (commands, data) = frame(&mut world, &scene.clone(), &view);
    assert_eq!(ops(&commands), ["frame"]);
    assert_eq!(commands[0]["view"], Value::Null);
    assert_eq!(commands[0]["scene"]["time"], 2.5);
    assert!(data.is_empty());
    // A changed view crosses; new maps cross; none crosses as none.
    let (commands, _) = frame(&mut world, &scene, &scene::edited_view());
    assert_eq!(commands[0]["view"]["heightFog"], Value::Null);
    assert_eq!(commands[0]["view"]["grass"]["maxBlades"], 400_000);
    scene.environment = Some(scene::environment());
    assert_eq!(
        ops(&frame(&mut world, &scene, &scene::edited_view()).0),
        ["environment", "frame"]
    );
    scene.environment = None;
    let (commands, _) = frame(&mut world, &scene, &scene::edited_view());
    assert_eq!(ops(&commands), ["environment", "frame"]);
    assert_eq!(commands[0]["diffuse"], Value::Null);
    assert_eq!(commands[1]["scene"]["environment"], Value::Null);
    assert_eq!(
        ops(&frame(&mut world, &scene, &scene::edited_view()).0),
        ["frame"]
    );
    // No view crosses as no grass: the field hides.
    let none = ViewSettings {
        grass: None,
        ..ViewSettings::default()
    };
    assert_eq!(
        frame(&mut world, &scene, &none).0[0]["view"]["grass"],
        Value::Null
    );
}

#[test]
fn the_world_changes_come_before_the_frame() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    let id = world.add_instance(instance(mesh, material, Vec3::ZERO));
    let mut scene = scene::scene();
    scene.environment = None;
    let (commands, _) = frame(&mut world, &scene, &ViewSettings::default());
    assert_eq!(
        ops(&commands),
        [
            "mesh",
            "material",
            "batch",
            "rows",
            "count",
            "environment",
            "frame"
        ]
    );
    world.remove_instance(id);
    world.remove_mesh(mesh);
    let (commands, _) = frame(&mut world, &scene, &ViewSettings::default());
    assert_eq!(ops(&commands), ["dropBatch", "dropMesh", "frame"]);
}

#[test]
fn the_profile_limits_the_view_as_its_setters_do() {
    let gpu = render_engine::headless::Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut viewport = render_engine::renderer::Viewport::new(renderer, 64, 64);
    // A new viewport's settings are the default ones, and set back as they read.
    assert_eq!(viewport.view_settings(), ViewSettings::default());
    viewport.set_view_settings(&scene::view());
    assert_eq!(viewport.view_settings(), scene::view());
    // The WebGL 2 lane resolves against three-lighting's capabilities, the WebGPU lane against
    // the renderer's: `apply_view` limits the settings as the three setters do.
    for profile in [
        QualityProfile::Low,
        QualityProfile::Medium,
        QualityProfile::High,
    ] {
        let resolved = profile.resolve(&renderer.capabilities());
        let mut view = scene::view();
        view.light_shafts = LightShafts::Full;
        resolved.apply_view(&mut view);
        let mut viewport = render_engine::renderer::Viewport::new(renderer, 64, 64);
        viewport.set_view_settings(&scene::view());
        resolved.apply_water(&mut viewport);
        resolved.apply_light_shafts(&mut viewport);
        resolved.apply_cloud_shadows(&mut viewport, scene::view().cloud_shadows);
        assert_eq!(view, viewport.view_settings(), "{profile:?}");
        assert_eq!(view.cloud_shadows.is_some(), profile != QualityProfile::Low);
    }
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
    // Each frame through `mirror_frame`, as a page takes it: the world, the scene's environment
    // once, the scene and the view settings.
    let scene = scene::scene();
    let mut world = World::mirrored();
    let built = scene::build(&mut world);
    let changes = world.mirror_frame(&scene, &scene::view(), &[]);
    scene::edit(&mut world, &built);
    let edits = world.mirror_frame(&scene, &scene::edited_view(), &[]);
    // The same end state built at once.
    let mut fresh = World::mirrored();
    let built = scene::build(&mut fresh);
    scene::edit(&mut fresh, &built);
    let at_once = fresh.mirror_frame(&scene, &scene::edited_view(), &[]);
    assert_eq!(world.mirror_batches(), fresh.mirror_batches());
    committed(&[
        ("changes.json", changes.commands.clone().into_bytes()),
        ("changes.bin", changes.data.contiguous().into_owned()),
        ("edits.json", edits.commands.into_bytes()),
        ("edits.bin", edits.data.contiguous().into_owned()),
        ("edited.json", at_once.commands.into_bytes()),
        ("edited.bin", at_once.data.contiguous().into_owned()),
        ("scene.json", scene_json(&scene::scene()).into_bytes()),
    ]);
}

/// Compares `files` with the committed fixture's, or rewrites those (`MIRROR_FIXTURE=write`).
fn committed(files: &[(&str, Vec<u8>)]) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mirror");
    if std::env::var("MIRROR_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }
    for (name, bytes) in files {
        let committed = std::fs::read(dir.join(name))
            .unwrap_or_else(|e| panic!("{name}: {e} (MIRROR_FIXTURE=write)"));
        assert!(
            &committed == bytes,
            "{name} differs from the committed fixture (MIRROR_FIXTURE=write after a deliberate change)"
        );
    }
}

/// A deformed mesh sorts its own instances again, whatever else the world holds, and sends no
/// row the page has: only the batch's sphere, or the rows of an instance its new bounds move.
#[test]
fn a_deformed_mesh_sends_none_of_the_worlds_rows() {
    let mut world = World::mirrored();
    let (rock, cloth) = (world.add_mesh(&cube()), world.add_mesh(&cube()));
    let material = world.add_material(&StandardMaterial::default());
    for i in 0..100 {
        world.add_instance(instance(rock, material, Vec3::X * i as f32));
    }
    let flag = world.add_instance(instance(cloth, material, Vec3::ONE));
    let listed = [instance(cloth, material, Vec3::ONE * 2.0)];
    let (commands, data) = take(&mut world, &listed);
    assert_eq!(rows(&commands, &data).len(), 102);
    let shifted =
        |by: f32| -> Vec<Vec3> { cube().positions.iter().map(|&p| p + Vec3::Y * by).collect() };
    world.set_mesh_positions_normals(cloth, &shifted(1.0), &cube().normals);
    let (commands, _) = take(&mut world, &listed);
    assert_eq!(ops(&commands), ["positionsNormals", "count"]);
    assert_eq!(commands[1]["count"], 2);
    assert!(commands[1]["sphere"][1].as_f64().unwrap() > 2.0);
    // Edited in the same frame, an instance's row crosses once.
    world.set_mesh_positions_normals(cloth, &shifted(2.0), &cube().normals);
    world.set_instance(flag, instance(cloth, material, Vec3::ONE * 3.0));
    let (commands, data) = take(&mut world, &listed);
    assert_eq!(rows(&commands, &data).len(), 1);
    // Bounds a cell away take their instances to another batch.
    world.set_mesh_positions_normals(cloth, &shifted(MIRROR_CELL), &cube().normals);
    let (commands, data) = take(&mut world, &listed);
    assert_eq!(rows(&commands, &data).len(), 2);
    assert_eq!(
        ops(&commands),
        ["positionsNormals", "batch", "rows", "dropBatch", "count"]
    );
    // A material that starts to blend sorts its instances into batches of one.
    world.set_material(
        material,
        &StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            ..StandardMaterial::default()
        },
    );
    take(&mut world, &listed);
    assert_eq!(world.mirror_batches(), 102);
}

/// A load larger than a segment crosses with every offset where the bytes are.
#[test]
fn large_loads_cross_in_segments() {
    let mut world = World::mirrored();
    let texture = |side: u32, value: u8| TextureData {
        width: side,
        height: side,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![vec![value; (side * side * 4) as usize]],
        sampler: Sampler::default(),
    };
    // 1 MiB, 16 MiB (a segment of its own) and 3 of 2 MiB or so.
    for (side, value) in [(512, 1), (2048, 2), (724, 3), (724, 4), (724, 5)] {
        world.add_texture(&texture(side, value));
    }
    let changes = world.mirror_changes(&[]);
    assert!(changes.data.segments().count() > 2);
    assert_eq!(
        changes.data.segments().map(<[u8]>::len).sum::<usize>(),
        changes.data.len()
    );
    let commands: Value = serde_json::from_str(&changes.commands).unwrap();
    for (i, command) in commands.as_array().unwrap().iter().enumerate() {
        let level = bytes(&changes.data.contiguous(), &command["levels"][0], 1).to_vec();
        assert!(level.iter().all(|&b| b == i as u8 + 1), "texture {i}");
    }
}

/// What a deformed mesh sends does not grow with the world around it (`mirror-mesh-edit`; its
/// milliseconds in wasm: `scripts/web-boundary.sh`).
#[test]
fn a_mesh_edits_work_does_not_follow_the_world() {
    for instances in [256u32, 2048, 16_384] {
        let mut world = World::mirrored();
        let (rock, cloth) = (world.add_mesh(&cube()), world.add_mesh(&cube()));
        let material = world.add_material(&StandardMaterial::default());
        for i in 0..instances {
            let at = Vec3::new((i % 128) as f32, 0.0, (i / 128) as f32);
            world.add_instance(instance(rock, material, at));
        }
        world.add_instance(instance(cloth, material, Vec3::ONE));
        world.mirror_changes(&[]);
        let raised: Vec<Vec3> = cube().positions.iter().map(|p| p * 1.5).collect();
        world.set_mesh_positions_normals(cloth, &raised, &cube().normals);
        let work = world.mirror_changes(&[]).work;
        let bytes = work.data_bytes + work.command_bytes;
        evidence::record(
            "mirror-mesh-edit",
            serde_json::json!({ "instances": instances }),
            serde_json::json!({ "rows": work.rows, "bytes": bytes }),
        );
        assert_eq!(work.rows, 0, "{instances} instances");
        assert!(bytes < 2048, "{instances} instances: {bytes} bytes");
    }
}

/// Staging a load takes its bytes and at most a segment more, however large it is
/// (`mirror-load-staging`): in wasm, the heap's peak stays.
#[test]
fn a_loads_staging_takes_little_more_than_its_bytes() {
    let map = TextureData {
        width: 512,
        height: 512,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![vec![7; 1 << 20]],
        sampler: Sampler::default(),
    };
    for maps in [4u64, 32, 128] {
        let mut world = World::mirrored();
        let heap = allocation_counter::measure(|| {
            for _ in 0..maps {
                world.add_texture(&map);
            }
            std::hint::black_box(world.mirror_changes(&[]));
        });
        let extra = heap.bytes_max.saturating_sub(maps << 20);
        evidence::record(
            "mirror-load-staging",
            serde_json::json!({ "mebibytes": maps }),
            serde_json::json!({ "extra_heap_bytes": extra }),
        );
        assert!(extra <= 8 << 20, "{maps} MiB: {extra} more at the peak");
    }
}

/// The default cell draws a streamed ring of 64 m chunks (448 m) in few batches per kind of
/// instance (#560): each is a draw in every view that sees it (`scripts/mirror-bench.mjs`).
#[test]
fn the_default_cell_batches_across_chunks() {
    let mut world = World::mirrored();
    let mesh = world.add_mesh(&cube());
    let material = world.add_material(&StandardMaterial::default());
    for chunk in 0..49 {
        let at = Vec3::new((chunk % 7) as f32 - 3.0, 0.0, (chunk / 7) as f32 - 3.0) * 64.0;
        world.add_instance(instance(mesh, material, at + Vec3::splat(32.0)));
    }
    world.mirror_changes(&[]);
    assert!(world.mirror_batches() <= 9, "{}", world.mirror_batches());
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
    // Its own row was there already.
    assert_eq!(rows(&commands, &data).len(), 9);
    world.set_mirror_cell(MIRROR_CELL * 5.0);
    take(&mut world, &[]);
    assert_eq!(world.mirror_batches(), 2);
}
