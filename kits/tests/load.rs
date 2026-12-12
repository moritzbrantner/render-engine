//! The fixture kit in a world: textures once, levels linked, hull shadow proxies, the presets.

use render_engine::{
    headless::Headless,
    material::{AlphaMode, BackFaceNormals, NormalMapSpace},
    scene::MAX_CASCADES,
    wind::WindWeights,
    world::World,
};
use render_engine_kits::{
    Dir, Kit, Loader,
    presets::{self, Plant},
};

fn kit() -> Kit<Dir> {
    Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kit"
    )
    .into()))
    .expect("the fixture kit")
}

#[test]
fn levels_share_textures_and_cast_through_the_hull() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let kit = kit();
    let mut loader = Loader::default();
    let tree = loader
        .lods(&mut world, &kit, "fixture.kit.tree", false)
        .unwrap();
    assert_eq!(tree.variants, ["default", "lod1", "lod2", "impostor"]);
    assert!(tree.chain.is_some());
    // Bark and leaves name the same image as colour: one texture for every level; the impostor's
    // normal and data maps (#388) the same image as data.
    assert_eq!(loader.texture_count(), 2);
    // The impostor is its card, after the mesh levels: the hull stays the far cascades' proxy.
    assert!(tree.levels[3].impostor() && !tree.levels[2].impostor());
    assert_eq!(tree.mesh_levels(), 3);
    assert_eq!(tree.levels[3].triangles, 2);
    assert_eq!(tree.shadow(3, 0, 2), Default::default());
    let names = |level: usize| -> Vec<&str> {
        tree.levels[level]
            .parts
            .iter()
            .map(|p| p.name.as_str())
            .collect()
    };
    assert_eq!(names(0), ["fixture-leaves", "fixture-bark"]);
    assert_eq!(names(2), ["fixture-bark"]);
    let far = 2;
    // The leaves: near cascades only, the hull has no cards.
    let leaves = tree.shadow(0, 0, far);
    assert_eq!(leaves.sun_cascades, far as u8);
    assert_eq!(leaves.proxies, [None; MAX_CASCADES]);
    // The bark casts through the hull's bark beyond.
    let bark = tree.shadow(0, 1, far);
    let hull = Some(tree.levels[2].parts[0].mesh);
    assert_eq!(bark.proxies, [None, None, hull, hull]);
    assert_eq!(tree.shadow(2, 0, far), Default::default());
    tree.link_levels(&mut world);

    // The rock's chain with its baked variants: lod2 as listed, lod3 by the manifest.
    let rock = loader
        .lods(&mut world, &kit, "fixture.kit.rock", true)
        .unwrap();
    assert_eq!(
        rock.variants,
        ["default", "lod1", "lod2.baked", "lod3.baked", "impostor"]
    );
    let baked = rock.levels[2].parts[0].standard;
    assert_eq!(baked.normal_map_space, NormalMapSpace::Object);
    assert!(baked.normal_map_texture.is_some());
    // The same image as data (normal, metallic-roughness, occlusion) is a texture of its own.
    assert_eq!(loader.texture_count(), 2);

    // The foliage presets on the kit's materials.
    let plant = Plant::of(&tree.levels[0], &tree.levels[0]);
    assert_eq!(plant.weights, WindWeights::Attribute);
    assert_eq!(plant.height, 1.0);
    let cards = presets::foliage(&tree.levels[0].parts[0].standard, &plant, None);
    assert_eq!(cards.alpha_mode, AlphaMode::AlphaToCoverage);
    assert_eq!(cards.back_face_normals, BackFaceNormals::Keep);
    assert!(cards.translucency.is_some() && cards.card_fade.is_some());
    let image = kit.scene("fixture.kit.tree", "default").unwrap().parts[1]
        .material
        .base_color_texture
        .clone()
        .unwrap();
    let detail = loader.texture(&mut world, &kit, &image).unwrap();
    let bark = presets::foliage(&tree.levels[0].parts[1].standard, &plant, Some(detail));
    assert!(bark.detail_normal.is_some() && bark.moss.is_some());
    assert_eq!(
        bark.wind.unwrap().flutter,
        0.03,
        "_WIND: the leaf weight flutters"
    );
    let hull = presets::foliage(&tree.levels[2].parts[0].standard, &plant, None);
    assert!(hull.detail_normal.is_none() && hull.moss.is_none());
    // The impostor: alpha to coverage, swaying whole.
    let impostor = presets::foliage(&tree.levels[3].parts[0].standard, &plant, None);
    assert!(impostor.impostor.is_some());
    assert_eq!(impostor.alpha_mode, AlphaMode::AlphaToCoverage);
    let wind = impostor.wind.unwrap();
    assert_eq!((wind.branch, wind.flutter), (0.0, 0.0));

    // The crown the descriptor declares (#342): all of it on the cards, its shade alone on the
    // bark inside.
    let crowned = plant.with_crown(&kit, "fixture.kit.tree", &tree.levels[0]);
    let crown = crowned.crown.expect("a declared crown");
    assert_eq!(crown.centre.to_array(), [0.0, 6.5, 0.2]);
    let cards = presets::foliage(&tree.levels[0].parts[0].standard, &crowned, None);
    assert_eq!(cards.foliage_volume, Some(crown));
    let inside = presets::foliage(&tree.levels[0].parts[1].standard, &crowned, Some(detail))
        .foliage_volume
        .unwrap();
    assert_eq!((inside.near_share, inside.far_share), (0.0, 0.0));
    assert_eq!(inside.interior_shade, crown.interior_shade);
    // Without a declared one: the box of the cards.
    let fitted = plant.with_crown(&kit, "fixture.kit.tree-2", &tree.levels[0]);
    assert!(fitted.crown.is_some());
}

#[test]
fn a_surface_detail_set_resolves_its_swatch_and_applies_the_kit_fields() {
    use render_engine::material::StandardMaterial;
    use render_engine_kits::{Files, FromFn, surface::SurfaceDetailSet};
    let kit = kit();
    let swatch = kit.scene_path("fixture.kit.rock", "lod2.baked").unwrap();
    // Read the fixture's baked normal as a surface-detail swatch.
    let set = Kit::open(FromFn(|path: &str| match path {
        "manifest.json" => Some(serde_json::to_vec(&serde_json::json!({ "assets": [{
            "key": "swatch", "variant": "default", "path": swatch,
            "attachments": [{"name": "surface-detail-descriptor", "mediaType": "application/json",
                             "path": "descriptor.json"}]
        }]})).unwrap()),
        "descriptor.json" => Some(br#"{"maps":[{"map":"stone","key":"swatch","tileMetres":2,"strength":1.5}],"fade":{"start":4,"end":16}}"#.to_vec()),
        other => kit.files().read(other).ok().map(|bytes| bytes.into_owned()),
    })).unwrap();
    let set = SurfaceDetailSet::read(&set).unwrap();
    assert_eq!(set.fade, (4.0, 16.0));
    let map = &set.maps["stone"];
    assert_eq!((map.tile_metres, map.strength), (2.0, 1.5));
    assert!(!map.texture.srgb);
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let texture = Loader::default()
        .texture(&mut world, &kit, &map.texture)
        .unwrap();
    let fields = kit
        .surface_detail("fixture-rock", Some("fixture.kit.rock"))
        .unwrap();
    let material = fields.apply(StandardMaterial::default(), texture);
    let detail = material.detail_normal.unwrap();
    assert_eq!(
        (detail.texture, detail.uv_scale, detail.strength),
        (texture, fields.uv_scale, fields.strength)
    );
    assert_eq!(
        (detail.fade_start, detail.fade_end),
        (fields.fade_start, fields.fade_end)
    );
    assert_eq!(
        (material.wetness, material.moss),
        (fields.wetness, fields.moss)
    );
}

#[test]
fn texture_lookup_retries_and_keeps_kit_image_and_colour_space_distinct() {
    use render_engine::wgpu::AddressMode;
    use render_engine_kits::{FromFn, scene::TextureRef};
    use std::{cell::Cell, collections::HashSet};

    let available = Cell::new(false);
    let files = FromFn(|path: &str| match path {
        "manifest.json" => Some(br#"{"assets":[]}"#.to_vec()),
        "first.png" | "second.png" if available.get() => {
            Some(include_bytes!("fixtures/kit/resources/white.png").to_vec())
        }
        _ => None,
    });
    let kit = Kit::open(&files).unwrap();
    let other_kit = Kit::open(&files).unwrap();
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut loader = Loader::default();
    let mut texture = TextureRef {
        path: "first.png".into(),
        srgb: true,
        sampler: Default::default(),
    };

    assert!(loader.texture(&mut world, &kit, &texture).is_err());
    assert_eq!(loader.texture_count(), 0);
    available.set(true);
    let first = loader.texture(&mut world, &kit, &texture).unwrap();
    texture.sampler.address_mode_u = AddressMode::ClampToEdge;
    assert_eq!(loader.texture(&mut world, &kit, &texture).unwrap(), first);
    let other = loader.texture(&mut world, &other_kit, &texture).unwrap();
    texture.srgb = false;
    let data = loader.texture(&mut world, &kit, &texture).unwrap();
    texture.srgb = true;
    texture.path = "second.png".into();
    let second = loader.texture(&mut world, &kit, &texture).unwrap();
    assert_eq!(HashSet::from([first, other, data, second]).len(), 4);
    assert_eq!(loader.texture_count(), 4);
}

/// Time warm lookups through the public loader. Cold PNG decoding and GPU uploads are outside
/// the timed loop. The input paths have the same shape as content-addressed kit resources.
#[test]
#[ignore = "CPU benchmark"]
fn time_cached_kit_textures() {
    use render_engine_kits::scene::TextureRef;
    use std::{collections::HashMap, hint::black_box, time::Instant};

    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    for images in [1, 64, 1024] {
        let mut files = HashMap::from([("manifest.json".to_owned(), br#"{"assets":[]}"#.to_vec())]);
        let mut textures = Vec::new();
        for i in 0..images {
            let path = format!("resources/{i:064x}.png");
            files.insert(
                path.clone(),
                include_bytes!("fixtures/kit/resources/white.png").to_vec(),
            );
            for srgb in [false, true] {
                textures.push(TextureRef {
                    path: path.clone(),
                    srgb,
                    sampler: Default::default(),
                });
            }
        }
        let kit = Kit::open(files).unwrap();
        let mut loader = Loader::default();
        for texture in &textures {
            loader.texture(&mut world, &kit, texture).unwrap();
        }
        let mut times = Vec::new();
        const LOOKUPS: usize = 131_072;
        for batch in 0..12 {
            let start = Instant::now();
            for n in 0..LOOKUPS {
                let texture = &textures[(n * 97) % textures.len()];
                black_box(
                    loader
                        .texture(&mut world, &kit, black_box(texture))
                        .unwrap(),
                );
            }
            if batch > 0 {
                times.push(start.elapsed().as_nanos() as f64 / LOOKUPS as f64);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("{images} images, {:.2} ns/cached lookup", times[5]);
        assert_eq!(loader.texture_count(), images * 2);
    }
}

/// Time links between two mesh levels. Loading, cloning the material and uploading the
/// distinct mesh handles happen before the timer, as they do before linking a loaded kit.
#[test]
#[ignore = "release CPU benchmark"]
fn time_lod_links() {
    use render_engine_kits::LodModel;
    use std::{hint::black_box, time::Instant};

    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let kit = kit();
    let scene = kit.scene("fixture.kit.tree", "default").unwrap();
    let template = Loader::default()
        .add_scene(&mut world, &kit, &scene)
        .unwrap();
    for parts in [2, 8, 16, 32, 128, 512] {
        let mut level = |coarse| {
            let mut model = template.clone();
            model.parts = (0..parts)
                .map(|i| {
                    let key = if coarse { parts - 1 - i } else { i };
                    let missing = !coarse && key % 4 == 0;
                    let mut part = template.parts[0].clone();
                    part.name =
                        format!("fixture-{}-{key:04}", if missing { "leaf" } else { "bark" });
                    part.mesh = world.add_mesh(&scene.parts[0].mesh);
                    part
                })
                .collect();
            model
        };
        let lod = LodModel {
            chain: None,
            levels: vec![level(false), level(true)],
            variants: Vec::new(),
        };
        lod.link_levels(&mut world);
        let calls = 4096 / parts;
        let mut samples = Vec::new();
        for _ in 0..11 {
            let start = Instant::now();
            for _ in 0..calls {
                black_box(&lod).link_levels(black_box(&mut world));
            }
            samples.push(start.elapsed().as_nanos() as f64 / calls as f64);
        }
        samples.sort_by(f64::total_cmp);
        println!("{parts} parts/level, {:.1} ns/link_levels", samples[5]);
    }
}
