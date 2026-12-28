//! A figure's clips from an entry of their own, and a body dressed from a garment library: the
//! skinned fixture (`make-skinned-kit.py`) taken apart as the humanoid kits are.

use render_engine::{
    glam::{Mat4, Vec4},
    world::World,
};
use render_engine_kits::{
    Dir, Files, Kit, Loader,
    dress::{Garment, ZoneLook, reads, scenes},
};
use serde_json::{Value as Json, json};
use std::collections::HashMap;

const FIGURE: &str = "fixture.kit.figure";
const SCENE: &str = "scenes/fixture.kit.figure/default.gltf";
const BUFFER: &str = "resources/figure.bin";
const LOOKS: &[ZoneLook] = &[
    ZoneLook {
        zone: "cloth",
        texture: "wool",
        colour: "madder",
    },
    ZoneLook {
        zone: "sole",
        texture: "wool",
        colour: "madder",
    },
];
const COAT: Garment = Garment {
    key: "library.coat",
    variant: "male",
    looks: LOOKS,
};

type Memory = Kit<HashMap<String, Vec<u8>>>;

fn files() -> Dir {
    Dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/skinned-kit").into())
}

fn body() -> Kit<Dir> {
    Kit::open(files()).expect("the skinned fixture kit")
}

fn document() -> Json {
    serde_json::from_slice(&files().read(SCENE).unwrap()).unwrap()
}

/// A kit of `scenes` (key, variant, document) over the fixture's buffer, with `descriptor`.
fn kit(scenes: &[(&str, &str, Json)], descriptor: Option<Json>) -> Memory {
    let buffer = files().read(BUFFER).unwrap().into_owned();
    let mut files = HashMap::from([(BUFFER.to_owned(), buffer)]);
    let mut assets = Vec::new();
    for (key, variant, document) in scenes {
        let path = format!("scenes/{key}/{variant}.gltf");
        files.insert(path.clone(), document.to_string().into());
        assets.push(json!({"key": key, "variant": variant, "path": path}));
    }
    if let Some(descriptor) = descriptor {
        files.insert("library.json".to_owned(), descriptor.to_string().into());
        assets[0]["attachments"] = json!([
            {"name": "library-descriptor", "mediaType": "application/json", "path": "library.json"}
        ]);
    }
    let manifest = json!({ "assets": assets }).to_string();
    files.insert("manifest.json".to_owned(), manifest.into());
    Kit::open(files).unwrap()
}

/// A library with one coat, the fixture's own figure under the material name `cloth`, that hides
/// `hides`.
fn library(hides: &[&str]) -> Memory {
    let mut coat = document();
    coat["materials"][0]["name"] = json!("cloth");
    coat["materials"][0]["doubleSided"] = json!(true);
    // The plate stays behind, and the figure gets UVs: its positions' x and y, in metres.
    coat["scenes"][0]["nodes"] = json!([0, 6]);
    coat.as_object_mut().unwrap().remove("animations");
    let uv_accessor = coat["accessors"].as_array().unwrap().len();
    let attributes = &mut coat["meshes"][0]["primitives"][0]["attributes"];
    let positions = attributes["POSITION"].as_u64().unwrap() as usize;
    attributes["TEXCOORD_0"] = json!(uv_accessor);
    let count = coat["accessors"][positions]["count"].clone();
    let view = coat["accessors"][positions]["bufferView"].as_u64().unwrap() as usize;
    let mut uvs = coat["bufferViews"][view].clone();
    uvs["byteStride"] = json!(12);
    let views = coat["bufferViews"].as_array_mut().unwrap();
    views.push(uvs);
    let view = views.len() - 1;
    coat["accessors"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bufferView": view, "componentType": 5126, "count": count, "type": "VEC2"}));
    let textures = json!({
        "asset": {"version": "2.0"},
        "materials": [
            {"name": "linen", "pbrMetallicRoughness": {"roughnessFactor": 0.5}},
            {"name": "wool", "pbrMetallicRoughness": {"roughnessFactor": 0.9, "metallicFactor": 0}},
        ],
    });
    let descriptor = json!({
        "meshes": [{
            "entry": "library.coat",
            "zones": [{"id": "cloth", "family": "cloth", "material": "cloth"}],
            "variants": [{"variant": "male", "hides": hides}],
        }],
        "families": [
            {"id": "cloth", "entry": "library.textures.cloth", "variant": "default"},
            {"id": "metal", "entry": "library.textures.metal", "variant": "default"},
        ],
        "textures": [
            {"id": "wool", "family": "cloth", "metresPerTile": 0.5},
            {"id": "iron", "family": "metal", "metresPerTile": 0.5},
        ],
        "palette": [{"id": "madder", "rgb": [0.4, 0.1, 0.05]}],
    });
    kit(
        &[
            ("library.coat", "male", coat),
            ("library.textures.cloth", "default", textures),
        ],
        Some(descriptor),
    )
}

#[test]
fn clips_of_their_own_are_the_skins() {
    let mut clips = document();
    for gone in ["meshes", "skins", "materials"] {
        clips.as_object_mut().unwrap().remove(gone);
    }
    // A reader that goes by index, not by name, would move the wrong joints.
    for node in clips["nodes"].as_array_mut().unwrap() {
        node.as_object_mut().unwrap().remove("mesh");
        node.as_object_mut().unwrap().remove("skin");
    }
    let nameless = {
        let mut clips = clips.clone();
        clips["nodes"][2]["name"] = json!("back");
        clips
    };
    let carried = {
        let mut clips = clips.clone();
        // The first channel now moves `shoulder`, between two joints.
        clips["animations"][0]["channels"][0]["target"]["node"] = json!(3);
        clips
    };
    let scenes = [
        ("clips", "base", clips),
        ("clips", "nameless", nameless),
        ("clips", "carried", carried),
    ];
    let kit = kit(&scenes, None);
    let figure = body().scene(FIGURE, "default").unwrap();
    let skin = &figure.skins[0];
    let read = kit.clips("clips", "base", &skin.skeleton).unwrap();
    assert_eq!(read, skin.clips);
    assert_eq!(read.len(), 2);

    let error = |variant| kit.clips("clips", variant, &skin.skeleton).unwrap_err();
    assert!(error("nameless").to_string().contains("\"spine\""));
    assert!(error("carried").to_string().contains("\"shoulder\""));
    assert!(error("absent").to_string().contains("manifest"));
}

#[test]
fn a_garment_hides_what_it_covers_and_wears_its_look() {
    let (body, library) = (body(), library(&["plate"]));
    let bare = body.scene(FIGURE, "default").unwrap();
    let nodes: Vec<_> = bare.parts.iter().map(|p| p.node.as_str()).collect();
    assert_eq!(nodes, ["plate", "figure"]);

    let (figure, garments) = scenes((&body, FIGURE, "default"), &library, &[COAT]).unwrap();
    let nodes: Vec<_> = figure.parts.iter().map(|p| p.node.as_str()).collect();
    assert_eq!(nodes, ["figure"]);
    let [coat] = &garments[..] else {
        panic!("{} garments", garments.len())
    };
    let [part] = &coat.parts[..] else {
        panic!("{} parts", coat.parts.len())
    };
    let material = &part.material.material;
    assert_eq!(material.base_color, Vec4::new(0.4, 0.1, 0.05, 1.));
    assert_eq!(material.perceptual_roughness, 0.9);
    assert!(material.double_sided);
    assert_eq!(part.material.name, "cloth");
    // Half a metre a tile: twice the coordinate in metres.
    for (uv, p) in part.mesh.uvs.iter().zip(&part.mesh.positions) {
        assert_eq!(*uv, p.truncate() * 2.);
    }

    // What a page fetches for it; the sole's look names no zone of the coat.
    let entry = |key: &str, variant: &str| (key.to_owned(), variant.to_owned());
    assert_eq!(
        reads(&library, &[COAT, COAT]),
        [
            entry("library.coat", "male"),
            entry("library.textures.cloth", "default")
        ]
    );
}

#[test]
fn a_dressed_model_is_posed_as_one() {
    let (body, library) = (body(), library(&[]));
    let mut world = World::mirrored();
    let model = Loader::default()
        .dressed(&mut world, (&body, FIGURE, "default"), &library, &[COAT])
        .unwrap();
    assert_eq!((model.parts.len(), model.skins.len()), (3, 2));
    let skins: Vec<_> = model.parts.iter().map(|p| p.skin).collect();
    assert_eq!(skins, [None, Some(0), Some(1)]);
    let figure = body.scene(FIGURE, "default").unwrap();
    assert_eq!(model.triangles, figure.triangles() * 2 - 2);
    // One pose for both.
    let own = model.add_skins(&mut world);
    let pose = model.skins[0].skeleton.rest_pose();
    for (skin, own) in model.skins.iter().zip(&own) {
        world.set_skin(*own, &skin.skeleton.palette(&pose));
    }
    assert_eq!(model.skinned_instances(Mat4::IDENTITY, &own).count(), 3);
}

#[test]
fn what_cannot_be_worn_is_an_error() {
    let (body, library) = (body(), library(&[]));
    let refused = |garment: Garment| {
        scenes((&body, FIGURE, "default"), &library, &[garment])
            .err()
            .expect("an error")
            .to_string()
    };
    let look = |texture, colour| ZoneLook {
        zone: "cloth",
        texture,
        colour,
    };
    assert!(refused(Garment { key: "hat", ..COAT }).contains("meshes"));
    let female = Garment {
        variant: "female",
        ..COAT
    };
    assert!(refused(female).contains("not cut for"));
    assert!(refused(Garment { looks: &[], ..COAT }).contains("no look"));
    for (texture, colour, why) in [
        ("silk", "madder", "textures"),
        ("iron", "madder", "no texture for"),
        ("wool", "mauve", "palette"),
    ] {
        let looks = &[look(texture, colour)];
        assert!(refused(Garment { looks, ..COAT }).contains(why), "{why}");
    }
}
