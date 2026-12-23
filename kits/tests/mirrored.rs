//! The kit reader fills a mirrored world (render-engine#551) as it fills one on a device: the
//! same calls, unchanged, and every mesh, texture and material crosses to three-lighting.

#[path = "../../tests/work/evidence.rs"]
mod evidence;

use render_engine::{glam::Mat4, world::World};
use render_engine_kits::{
    Dir, Error, Files, Kit, Loader,
    scene::TextureRef,
    texture::{Decoded, Encoding, transcode},
};
use serde_json::Value;
use std::{borrow::Cow, cell::Cell, collections::HashMap, time::Instant};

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

/// A rigged figure (#667) crosses with its joints, weights and palettes, and a pose of it is its
/// palette alone.
#[test]
fn a_skinned_figure_loads_into_a_mirrored_world() {
    let kit = Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/skinned-kit"
    )
    .into()))
    .expect("the skinned fixture kit");
    let mut world = World::mirrored();
    let model = Loader::default()
        .model(&mut world, &kit, "fixture.kit.figure", "default")
        .unwrap();
    let own = model.add_skins(&mut world);
    for instance in model
        .instances(Mat4::IDENTITY)
        .chain(model.skinned_instances(Mat4::IDENTITY, &own))
    {
        world.add_instance(instance);
    }
    // The commands, and each palette they carry.
    let take = |world: &mut World| {
        let changes = world.mirror_changes(&[]);
        let commands: Vec<Value> = serde_json::from_str(&changes.commands).unwrap();
        let data = changes.data.contiguous();
        let palettes: Vec<Vec<f32>> = commands
            .iter()
            .filter(|c| c["op"] == "skin")
            .map(|c| {
                let [offset, count]: [usize; 2] =
                    serde_json::from_value(c["joints"].clone()).unwrap();
                let (floats, _) = data[offset..offset + count * 4].as_chunks::<4>();
                floats.iter().map(|b| f32::from_le_bytes(*b)).collect()
            })
            .collect();
        (commands, palettes)
    };
    let floats = |p: &[Mat4]| p.iter().flat_map(Mat4::to_cols_array).collect::<Vec<f32>>();
    let (commands, palettes) = take(&mut world);
    let skeleton = &model.skins[0].skeleton;
    let rest = floats(&skeleton.rest_palette());
    assert_eq!(palettes, [rest.clone(), rest]);
    let skinned: Vec<_> = commands
        .iter()
        .filter(|c| c["op"] == "mesh" && !c["joints"].is_null() && !c["weights"].is_null())
        .collect();
    let batches: Vec<_> = commands
        .iter()
        .filter(|c| c["op"] == "batch" && c["skinned"] == true)
        .collect();
    assert_eq!((skinned.len(), batches.len()), (1, 1));
    assert_eq!(batches[0]["mesh"], skinned[0]["id"]);

    let mut pose = skeleton.rest_pose();
    pose[skeleton.joint("hips").unwrap()].translation.y += 100.0;
    let palette = skeleton.palette(&pose);
    world.set_skin(own[0], &palette);
    let (commands, palettes) = take(&mut world);
    let ops: Vec<_> = commands.iter().map(|c| c["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["skin", "count"]);
    assert_eq!(palettes, [floats(&palette)]);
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

/// Any number of KTX2 maps, all supplied decoded; counts the files read all the same.
#[derive(Default)]
struct Supplied(Cell<usize>);

impl Files for Supplied {
    fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        if path == "manifest.json" {
            return Ok(Cow::Borrowed(br#"{"assets":[]}"#));
        }
        self.0.set(self.0.get() + 1);
        Ok(Cow::Borrowed(MAP))
    }

    fn decoded(&self, _: &str, encoding: Encoding) -> Option<Decoded> {
        transcode(MAP, encoding).ok()
    }
}

/// The loader's thread reads, and so transcodes, none of the maps it is supplied
/// (`kit-supplied-maps`), through the loader or `Kit::texture_data`.
#[test]
fn supplied_maps_cost_the_loader_no_transcoding() {
    for maps in [1, 16, 128] {
        let kit = Kit::open(Supplied::default()).unwrap();
        let mut world = World::mirrored();
        let mut loader = Loader::new(Encoding::Bc7);
        for i in 0..maps {
            let map = TextureRef {
                path: format!("resources/{i}.ktx2"),
                srgb: i % 2 == 0,
                sampler: Default::default(),
            };
            loader.texture(&mut world, &kit, &map).unwrap();
            let data = kit.texture_data(&map, Encoding::Rgba8).unwrap();
            assert_eq!(data.format, Encoding::Rgba8.format(map.srgb));
        }
        assert_eq!(loader.texture_count(), maps);
        let reads = kit.files().0.get();
        evidence::record(
            "kit-supplied-maps",
            serde_json::json!({ "maps": maps }),
            serde_json::json!({ "files_read": reads }),
        );
        assert_eq!(reads, 0);
    }
}

/// Loading every entry of the kit in `KIT` (a directory; the fixture without it) from its files
/// and from maps transcoded before (#559), and what the transcoding took:
/// `KIT=<dir> cargo test --release -p render-engine-kits --test mirrored -- --ignored --nocapture`.
#[test]
#[ignore = "release CPU benchmark"]
fn time_supplied_maps() {
    struct Kept {
        dir: Dir,
        maps: HashMap<String, Decoded>,
    }
    impl Files for Kept {
        fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
            self.dir.read(path)
        }
        fn decoded(&self, path: &str, _: Encoding) -> Option<Decoded> {
            self.maps.get(path).cloned()
        }
    }
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/kit");
    let dir = Dir(std::env::var("KIT")
        .unwrap_or_else(|_| fixture.into())
        .into());
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.0.join("resources")).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name.ends_with(".ktx2") {
            let path = format!("resources/{name}");
            files.push((path.clone(), dir.read(&path).unwrap().into_owned()));
        }
    }
    let start = Instant::now();
    let maps: HashMap<_, _> = files
        .iter()
        .map(|(path, bytes)| (path.clone(), transcode(bytes, Encoding::Bc7).unwrap()))
        .collect();
    println!("{} maps transcoded in {:.1?}", maps.len(), start.elapsed());
    for (label, maps) in [("files", HashMap::new()), ("supplied", maps)] {
        let kit = Kit::open(Kept {
            dir: dir.clone(),
            maps,
        })
        .unwrap();
        let keys: Vec<String> = kit.keys().map(str::to_owned).collect();
        let best = (0..5)
            .map(|_| {
                let (mut world, mut loader) = (World::mirrored(), Loader::new(Encoding::Bc7));
                let start = Instant::now();
                for key in &keys {
                    // An entry without geometry (a texture set) has no levels to load.
                    let _ = loader.lods(&mut world, &kit, key, false);
                }
                start.elapsed()
            })
            .min()
            .unwrap();
        println!("{label}: {best:.1?}");
    }
}
