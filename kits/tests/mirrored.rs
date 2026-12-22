//! The kit reader fills a mirrored world (render-engine#551) as it fills one on a device: the
//! same calls, unchanged, and every mesh, texture and material crosses to three-lighting.

use render_engine::{glam::Mat4, world::World};
use render_engine_kits::{
    Dir, Error, Files, Kit, Loader,
    texture::{Decoded, Encoding, transcode},
};
use serde_json::Value;
use std::borrow::Cow;

#[test]
fn a_kit_loads_into_a_mirrored_world() {
    let kit = Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kit"
    )
    .into()))
    .expect("the fixture kit");
    let mut world = World::mirrored();
    let mut loader = Loader::default();
    let lod = loader
        .lods(&mut world, &kit, "fixture.kit.tree", false)
        .expect("the tree's levels");
    lod.link_levels(&mut world);
    for (i, level) in lod.levels.iter().enumerate() {
        for instance in level.instances(Mat4::from_translation([i as f32 * 4.0, 0.0, 0.0].into())) {
            world.add_instance(instance);
        }
    }
    let changes = world.mirror_changes(&[]);
    let commands: Value = serde_json::from_str(&changes.commands).unwrap();
    let commands = commands.as_array().unwrap();
    let count = |op: &str| commands.iter().filter(|c| c["op"] == op).count();
    let parts: usize = lod.levels.iter().map(|l| l.parts.len()).sum();
    assert_eq!(count("mesh"), parts);
    assert_eq!(count("material"), parts);
    assert_eq!(count("texture"), loader.texture_count());
    assert!(loader.texture_count() > 0);
    // Every material's textures are the world's.
    let textures: Vec<&Value> = commands
        .iter()
        .filter(|c| c["op"] == "texture")
        .map(|c| &c["id"])
        .collect();
    for m in commands.iter().filter(|c| c["op"] == "material") {
        let t = &m["lit"]["baseColorTexture"]["$texture"];
        assert!(t.is_null() || textures.contains(&t), "{m}");
    }
    // The wind weights cross with the meshes that carry them.
    assert_eq!(
        commands
            .iter()
            .filter(|c| c["op"] == "mesh" && !c["wind"].is_null())
            .count(),
        lod.levels
            .iter()
            .flat_map(|l| &l.parts)
            .filter(|p| p.wind_weights)
            .count()
    );
    assert_eq!(count("rows"), 1);
    assert!(world.mirror_batches() > 0);
}

/// The fixture kits with every map a KTX2 file, or that map already transcoded.
struct Maps {
    kit: Dir,
    encoding: Encoding,
    decoded: bool,
}

const MAP: &[u8] = include_bytes!("fixtures/white.ktx2");

impl Files for Maps {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        if !path.ends_with(".png") {
            return self.kit.read(path);
        }
        assert!(!self.decoded, "{path} was supplied decoded, yet read");
        Ok(Cow::Borrowed(MAP))
    }

    fn decoded(&self, path: &str, encoding: Encoding) -> Option<Decoded> {
        (self.decoded && path.ends_with(".png"))
            .then(|| {
                // As a page has it from its worker.
                let map = transcode(MAP, self.encoding).unwrap();
                assert_eq!(encoding, Encoding::Bc7);
                Decoded::from_bytes(map.width(), map.height(), map.encoding(), &map.to_bytes())
            })
            .map(Result::unwrap)
    }
}

/// Maps transcoded elsewhere (#559) fill a world with the bytes their files would, whatever
/// wraps the files, and their files are never read.
#[test]
fn decoded_maps_load_as_their_files_do() {
    let load = |decoded: bool, encoding: Encoding| {
        let open = |name: &str| {
            let files: Box<dyn Files> = Box::new(Maps {
                kit: Dir(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR")).into()),
                encoding,
                decoded,
            });
            Kit::open(files).unwrap()
        };
        let mut world = World::mirrored();
        let mut loader = Loader::new(Encoding::Bc7);
        loader.lods(&mut world, &open("kit"), "fixture.kit.tree", false)?;
        let trees = loader.texture_count();
        assert!(trees > 0);
        // A layered kit's library, into texture arrays (RGBA8 on a mirrored world's page).
        loader
            .layered_surface(&mut world, &open("layered-kit"), "medium")?
            .expect("a layered surface");
        assert!(loader.texture_count() > trees);
        let changes = world.mirror_changes(&[]);
        Ok::<_, Error>((changes.commands, changes.data))
    };
    let files = load(false, Encoding::Bc7).unwrap();
    assert!(files.0.contains("bc7-rgba-unorm"));
    assert!(files == load(true, Encoding::Bc7).unwrap());
    // A map in another encoding than the loader's is refused, not drawn wrong.
    assert!(load(true, Encoding::Rgba8).is_err());
}
