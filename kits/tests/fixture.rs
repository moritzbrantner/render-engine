//! The kit reader on the shared fixture kit (`tests/fixtures/kit/`, written by
//! `tests/fixtures/make-kit.py`): what it reads is summarised as `tests/fixtures/expected.json`,
//! which three-lighting's `kits` module checks its own reading against
//! (`packages/three-lighting/kits.test.js`). `KITS_FIXTURE=write cargo test -p
//! render-engine-kits --test fixture` rewrites it after a deliberate change.

use render_engine::{
    impostor::{ImpostorLayout, OctahedralImpostor},
    material::{AlphaMode, Channel, NormalMapSpace, SurfaceMask, UvChannel},
    wind::{FoliageWind, WindWeights},
};
use render_engine_kits::{
    Dir, Kit,
    lod::{LodChain, LodView, Tier},
    scene::{self, KitMaterial},
};
use serde_json::{Value as Json, json};
use std::path::Path;

fn fixtures() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"))
}

fn kit() -> Kit<Dir> {
    Kit::open(Dir(fixtures().join("kit"))).expect("the fixture kit")
}

/// A distance as JSON: `null` for infinity.
fn metres(d: f32) -> Json {
    if d.is_finite() { json!(d) } else { Json::Null }
}

fn channel(c: UvChannel) -> &'static str {
    match c {
        UvChannel::Uv0 => "uv0",
        UvChannel::Uv1 => "uv1",
    }
}

/// A view the chains are evaluated at besides the reference: the Greyhaven camera's 50° and
/// an instance scaled 1.5.
fn wide(tier: Tier) -> LodView {
    LodView {
        tier,
        fov_y: 50f32.to_radians(),
        scale: 1.5,
    }
}

const DISTANCES: [f32; 7] = [1.0, 30.0, 59.0, 61.0, 100.0, 250.0, 500.0];

fn chain_json(chain: &LodChain) -> Json {
    let per_tier = |view: &dyn Fn(Tier) -> LodView| -> Json {
        Tier::ALL
            .into_iter()
            .map(|t| {
                let v = view(t);
                (
                    t.name().to_owned(),
                    json!({
                        "switches": chain.switches(v).into_iter()
                            .map(|(i, end)| json!([i, metres(end)])).collect::<Vec<_>>(),
                        "select": DISTANCES.iter().map(|&d| chain.select(d, v)).collect::<Vec<_>>(),
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    json!({
        "center": chain.center.to_array(),
        "radius": chain.radius,
        "maxDistance": chain.max_distance,
        "levels": chain.levels.iter().map(|l| json!({
            "level": l.level,
            "variant": l.variant,
            "baked": l.baked,
            "triangles": l.triangles,
            "minScreenSize": l.min_screen_size,
            "tiers": Tier::ALL.into_iter().filter(|t| l.tiers[*t as usize]).map(Tier::name).collect::<Vec<_>>(),
            "silhouetteIoU": l.silhouette_iou,
        })).collect::<Vec<_>>(),
        "reference": per_tier(&|t| LodView::reference(&chain.policy, t)),
        "wide": per_tier(&|t| wide(t)),
    })
}

fn material_json(m: &KitMaterial) -> Json {
    let s = &m.material;
    json!({
        "name": m.name,
        "normalMapSpace": match s.normal_map_space {
            NormalMapSpace::Tangent => "tangent",
            NormalMapSpace::Object => "object",
        },
        "channels": {
            "baseColor": channel(s.base_color_channel),
            "metallicRoughness": channel(s.metallic_roughness_channel),
            "normal": channel(s.normal_map_channel),
            "occlusion": channel(s.occlusion_channel),
            "emissive": channel(s.emissive_channel),
        },
        "alphaMode": match s.alpha_mode {
            AlphaMode::Opaque => "opaque",
            AlphaMode::Mask(_) => "mask",
            AlphaMode::Blend => "blend",
            AlphaMode::AlphaToCoverage => "alphaToCoverage",
        },
        "alphaCutoff": match s.alpha_mode { AlphaMode::Mask(c) => Some(c), _ => None },
        "impostor": s.impostor.map(|i| impostor_json(&i)),
        "doubleSided": s.double_sided,
        "emissive": s.emissive.to_array(),
        "textures": m.textures().map(|t| &t.path).collect::<Vec<_>>(),
    })
}

fn impostor_json(i: &OctahedralImpostor) -> Json {
    json!({
        "layout": match i.layout {
            ImpostorLayout::HemiOctahedral => "hemi-octahedral",
            ImpostorLayout::Octahedral => "octahedral",
        },
        "frames": i.frames,
        "center": i.center.to_array(),
        "radius": i.radius,
        "depthRange": i.depth_range.to_array(),
    })
}

fn wind_json(w: FoliageWind) -> Json {
    json!({
        "sway": w.sway, "height": w.height, "branch": w.branch, "flutter": w.flutter,
        "weights": match w.weights {
            WindWeights::Height => "height",
            WindWeights::VertexColor => "vertexColor",
            WindWeights::Attribute => "attribute",
        },
    })
}

fn mask_json(m: SurfaceMask) -> Json {
    let c = |c: Channel| match c {
        Channel::R => "r",
        Channel::G => "g",
        Channel::B => "b",
        Channel::A => "a",
    };
    match m {
        SurfaceMask::None => Json::Null,
        SurfaceMask::Texture(ch) => json!(format!("texture.{}", c(ch))),
        SurfaceMask::VertexColor(ch) => json!(format!("vertexColor.{}", c(ch))),
    }
}

/// Everything the reader makes of the fixture kit, as both ports state it.
fn reading() -> Json {
    let kit = kit();
    let keys: Vec<&str> = kit.keys().collect();
    let chains: serde_json::Map<String, Json> = keys
        .iter()
        .filter_map(|k| Some((k.to_string(), chain_json(&kit.lod_chain(k)?))))
        .collect();
    let surface = |material: &str, key: Option<&str>| {
        let f = kit.surface_detail(material, key).expect("surface detail");
        json!({
            "map": f.map, "key": f.key, "uvScale": f.uv_scale, "strength": f.strength,
            "fadeStart": f.fade_start, "fadeEnd": f.fade_end,
            "moss": f.moss.map(|m| json!({
                "color": m.color.to_array(), "perceptualRoughness": m.perceptual_roughness,
                "amount": m.amount, "facing": m.facing, "softness": m.softness,
                "flatten": m.flatten, "mask": mask_json(m.mask),
            })),
            "wetness": f.wetness.map(|w| json!({
                "amount": w.amount, "darkening": w.darkening,
                "perceptualRoughness": w.perceptual_roughness, "mask": mask_json(w.mask),
            })),
        })
    };
    let materials = |path: &str| -> Json {
        scene::read_materials(kit.files(), path)
            .expect("materials")
            .iter()
            .map(material_json)
            .collect::<Vec<_>>()
            .into()
    };
    let plant = FoliageWind::plant(10.0, WindWeights::Attribute);
    json!({
        "keys": keys,
        "descriptorPaths": Kit::<Dir>::descriptor_paths(&kit.read("manifest.json").unwrap()).unwrap(),
        "filesOf": kit.files_of("fixture.kit.rock", "lod2.baked"),
        "lodVariants": keys.iter().map(|k| (k.to_string(), json!(kit.lod_variants(k)))).collect::<serde_json::Map<_, _>>(),
        "individuals": json!({
            "fixture.kit.tree": kit.individuals("fixture.kit.tree"),
            "fixture.kit.rock": kit.individuals("fixture.kit.rock"),
        }),
        "species": kit.species(),
        "crowns": keys.iter().filter_map(|k| {
            let c = kit.piece(k)?.crown()?;
            Some((k.to_string(), json!({ "center": c.center.to_array(), "radii": c.radii.to_array() })))
        }).collect::<serde_json::Map<_, _>>(),
        "impostors": keys.iter().filter_map(|k| {
            Some((k.to_string(), impostor_json(&kit.piece(k)?.impostor()?)))
        }).collect::<serde_json::Map<_, _>>(),
        "pieces": {
            "outcrop": kit.piece("fixture.kit.outcrop").map(|p| p.kind()),
            "grassMaxDistance": kit.piece("fixture.kit.grass").and_then(|p| p.max_distance()),
        },
        "chains": chains,
        "surfaceDetail": {
            "kit": surface("fixture-rock", None),
            "rock": surface("fixture-rock", Some("fixture.kit.rock")),
        },
        "materials": {
            "tree": materials("scenes/fixture.kit.tree/default.gltf"),
            "baked": materials("scenes/fixture.kit.rock/lod2.baked.gltf"),
            "impostor": materials("scenes/fixture.kit.tree/impostor.gltf"),
        },
        "presets": {
            "plantAttribute": wind_json(plant),
            "plantHeight": wind_json(FoliageWind::plant(10.0, WindWeights::Height)),
            "leaves": wind_json(FoliageWind::plant(10.0, WindWeights::Height).leaves()),
            "barkDetailRepeats": render_engine_kits::presets::BARK_DETAIL_REPEATS,
        },
    })
}

/// Numbers compared to 5 significant digits, as JSON round trips them on both sides.
fn same(a: &Json, b: &Json, at: &str) {
    match (a, b) {
        (Json::Number(x), Json::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-5 * x.abs().max(1.0), "{at}: {x} != {y}");
        }
        (Json::Array(x), Json::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{at}: length");
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                same(x, y, &format!("{at}[{i}]"));
            }
        }
        (Json::Object(x), Json::Object(y)) => {
            let (kx, ky): (Vec<_>, Vec<_>) = (x.keys().collect(), y.keys().collect());
            assert_eq!(kx, ky, "{at}: keys");
            for (k, v) in x {
                same(v, &y[k], &format!("{at}.{k}"));
            }
        }
        _ => assert_eq!(a, b, "{at}"),
    }
}

#[test]
fn the_fixture_reads_as_committed() {
    let reading = reading();
    let path = fixtures().join("expected.json");
    if std::env::var("KITS_FIXTURE").as_deref() == Ok("write") {
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&reading).unwrap() + "\n",
        )
        .unwrap();
    }
    let committed: Json = serde_json::from_slice(
        &std::fs::read(&path).expect("tests/fixtures/expected.json (KITS_FIXTURE=write)"),
    )
    .unwrap();
    same(&committed, &reading, "expected");
}

#[test]
fn direct_selection_includes_each_switch_endpoint() {
    let mut chain = kit().lod_chain("fixture.kit.rock").unwrap();
    let view = LodView::reference(&chain.policy, Tier::Mid);
    assert_eq!(Tier::from_name("mid"), Some(view.tier));
    assert_eq!(chain.policy.resolution(Tier::Low), [1280, 720]);
    assert_eq!(chain.tier_levels(view.tier), [0, 1, 2]);
    assert_eq!(
        chain.screen_size(40.0, view),
        chain.screen_size(20.0, view) * 0.5
    );
    chain.max_distance = Some(1000.0);
    for scale in [1.0, 1e-9] {
        let view = LodView { scale, ..view };
        let switches = chain.switches(view);
        assert_eq!(switches.last(), Some(&(2, 1000.0)));
        for (at, &(i, end)) in switches.iter().enumerate() {
            assert_eq!(chain.select(end, view), Some(i));
            let next = switches.get(at + 1).map(|&(i, _)| i);
            assert_eq!(chain.select(end.next_up(), view), next);
        }
    }
    assert_eq!(chain.select(1001.0, view), None);
    assert_eq!(chain.start(2, view), Some(chain.end(1, view)));
    assert_eq!(chain.start(3, view), None);

    for level in &mut chain.levels {
        level.tiers[Tier::Mid as usize] = false;
    }
    assert_eq!(chain.select(0.0, view), None);
    assert!(chain.switches(view).is_empty());
}

#[test]
fn switch_list_handles_empty_single_and_sparse_tiers() {
    let mut chain = kit().lod_chain("fixture.kit.rock").unwrap();
    let view = wide(Tier::Low);
    let tier = view.tier as usize;
    for level in &mut chain.levels {
        level.tiers[tier] = false;
    }
    assert!(chain.switches(view).is_empty());
    assert_eq!(chain.select(0.0, view), None);
    chain.levels[2].tiers[tier] = true;
    chain.levels[2].min_screen_size = 1.0;
    for cap in [None, Some(12.0)] {
        chain.max_distance = cap;
        let limit = cap.unwrap_or(f32::INFINITY);
        assert_eq!(chain.switches(view), [(2, limit)]);
        chain.levels[0].tiers[tier] = true;
        assert_eq!(chain.switches(view), [(0, chain.end(0, view)), (2, limit)]);
        chain.levels[0].tiers[tier] = false;
    }
}

#[test]
fn a_scene_reads_with_its_conventions() {
    let kit = kit();
    let tree = kit.scene("fixture.kit.tree", "default").unwrap();
    assert_eq!(tree.parts.len(), 2);
    // Depth first from the last root node: the leaves' node first.
    assert_eq!(tree.parts[0].material.name, "fixture-leaves");
    let leaves = &tree.parts[0];
    assert_eq!(leaves.mesh.wind[2], [255, 255, 128, 0], "_WIND as written");
    // The node's translation is baked in.
    assert_eq!(leaves.mesh.positions[0].x, 2.0 - 0.5);
    assert!(leaves.mesh.uvs_1.is_empty(), "no TEXCOORD_1 on the tree");
    assert_eq!(leaves.material.material.alpha_mode, AlphaMode::Mask(0.4));
    assert_eq!(tree.triangles(), 4);
    assert!(tree.wind_weights());
    let sampler = leaves.material.base_color_texture.as_ref().unwrap().sampler;
    assert_eq!(
        sampler.address_mode_u,
        render_engine::wgpu::AddressMode::ClampToEdge
    );

    let baked = kit.scene("fixture.kit.rock", "lod2.baked").unwrap();
    let part = &baked.parts[0];
    assert_eq!(part.mesh.uvs_1.len(), 4, "TEXCOORD_1");
    let m = &part.material.material;
    assert_eq!(m.normal_map_space, NormalMapSpace::Object);
    assert_eq!(m.normal_map_channel, UvChannel::Uv1);
    assert_eq!(m.occlusion_channel, UvChannel::Uv1);
    assert_eq!(m.base_color_channel, UvChannel::Uv0);
    assert!(
        part.mesh.tangents.is_empty(),
        "an object-space map needs no tangents"
    );
    assert_eq!(m.emissive.to_array(), [4.0, 2.0, 0.0], "emissive strength");
    assert!(part.material.normal_map_texture.is_some());
}

#[test]
fn the_kit_reads_from_fetched_bytes() {
    let dir = fixtures().join("kit");
    let manifest = std::fs::read(dir.join("manifest.json")).unwrap();
    let mut fetched = std::collections::HashMap::new();
    let wanted: Vec<String> = std::iter::once("manifest.json".to_owned())
        .chain(Kit::<Dir>::descriptor_paths(&manifest).unwrap())
        .collect();
    for path in &wanted {
        fetched.insert(path.clone(), std::fs::read(dir.join(path)).unwrap());
    }
    let kit = Kit::open(fetched.clone()).unwrap();
    assert!(
        kit.scene("fixture.kit.tree", "lod2").is_err(),
        "not fetched yet"
    );
    for path in kit.files_of("fixture.kit.tree", "lod2") {
        fetched.insert(path.clone(), std::fs::read(dir.join(&path)).unwrap());
    }
    let ordered: std::collections::BTreeMap<_, _> = fetched.into_iter().collect();
    let kit = Kit::open(&ordered).unwrap();
    assert_eq!(
        kit.scene("fixture.kit.tree", "lod2").unwrap().parts.len(),
        1
    );
}

/// Compare a real glTF TANGENT accessor with the missing-tangent fallback on the same quad.
#[test]
fn generated_tangents_match_imported_gltf_tangents() {
    use render_engine::glam::{Vec3, Vec4};
    use std::collections::HashMap;

    let root = fixtures().join("kit");
    let path = "scenes/fixture.kit.tree/lod2.gltf";
    let buffer_path = "resources/quad.bin";
    let mut document: Json =
        serde_json::from_slice(&std::fs::read(root.join(path)).unwrap()).unwrap();
    // The existing fixture faces +Z, with u along +X and v along −Y.
    // A tangent-space map's +Y thus points along +Y in world space.
    document["materials"][0]["normalTexture"] = json!({"index": 0});
    let mut files = HashMap::from([
        (
            buffer_path.to_owned(),
            std::fs::read(root.join(buffer_path)).unwrap(),
        ),
        (path.to_owned(), serde_json::to_vec(&document).unwrap()),
    ]);
    let generated = scene::read(&files, path).unwrap();
    let generated = &generated.parts[0];
    assert!(generated.material.normal_map_texture.is_some());

    // Store the independent expected glTF tangent in a VEC4/FLOAT accessor.
    let tangent = Vec4::new(1.0, 0.0, 0.0, 1.0);
    let count = generated.mesh.positions.len();
    let buffer = files.get_mut(buffer_path).unwrap();
    let offset = buffer.len();
    for _ in 0..count {
        for component in tangent.to_array() {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    document["buffers"][0]["byteLength"] = json!(buffer.len());
    let views = document["bufferViews"].as_array_mut().unwrap();
    let view = views.len();
    views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": count * 16}));
    let accessors = document["accessors"].as_array_mut().unwrap();
    let accessor = accessors.len();
    accessors.push(json!({
        "bufferView": view, "componentType": 5126, "count": count, "type": "VEC4"
    }));
    document["meshes"][0]["primitives"][0]["attributes"]["TANGENT"] = json!(accessor);
    files.insert(path.to_owned(), serde_json::to_vec(&document).unwrap());

    let imported = scene::read(&files, path).unwrap();
    let imported = &imported.parts[0];
    assert!(imported.material.normal_map_texture.is_some());
    assert_eq!(imported.mesh.tangents, vec![tangent; count]);
    assert_eq!(generated.mesh.tangents.len(), count);
    for ((actual, expected), normal) in generated
        .mesh
        .tangents
        .iter()
        .zip(&imported.mesh.tangents)
        .zip(&generated.mesh.normals)
    {
        assert!(
            (*actual - *expected).length() < 1e-5,
            "{actual} != {expected}"
        );
        assert!((actual.w * normal.cross(actual.truncate()) - Vec3::Y).length() < 1e-5);
    }
}

/// An octahedral impostor's level (asset-tooling#1060) reads as its card with the layout on its
/// material (render-engine #388), the fallback quads left out.
#[test]
fn an_impostor_reads_as_its_card() {
    let kit = kit();
    let scene = kit.scene("fixture.kit.tree", "impostor").unwrap();
    assert_eq!(scene.parts.len(), 1);
    let part = &scene.parts[0];
    let impostor = part.material.material.impostor.expect("the layout");
    assert_eq!(
        Some(impostor),
        kit.piece("fixture.kit.tree").unwrap().impostor()
    );
    assert_eq!(impostor.layout, ImpostorLayout::HemiOctahedral);
    assert_eq!((impostor.frames, impostor.radius), (4, 6.5));
    assert_eq!(part.mesh.positions, impostor.card().positions);
    assert_eq!(part.mesh.indices, impostor.card().indices);
    assert_eq!(
        part.material.material.normal_map_space,
        NormalMapSpace::Object
    );
    assert_eq!(
        kit.lod_variants("fixture.kit.tree").last(),
        Some(&"impostor")
    );
}
