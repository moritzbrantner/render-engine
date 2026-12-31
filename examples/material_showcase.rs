//! Procedural material showcase (#210): asset-tooling's pinned `procedural-materials` kit
//! (`material_bench/scene.rs` reads it) drawn as a material board under fixed lighting, for
//! looking at the materials rather than timing them (`material_bench`). Each of the six
//! materials covers a slab with a ball resting on it, in its own family's column (stone, wood,
//! cloth), at the kit's physical scale (one texture repeat over `metresPerTile` metres).
//!
//! ```text
//! bash scripts/fetch-kits.sh procedural-materials
//! cargo run --release --example material_showcase                       # → target/material-showcase
//! cargo run --release --example material_showcase -- --export-oracle assets/materials
//! ```
//!
//! The default run renders every shot at full kit resolution into `<out>/<shot>.png` (`--out`,
//! default `target/material-showcase`) with `showcase.json` describing them:
//!
//! - `studio`, `noon` and `low_sun`: the board in the `default` variant under three lights: a
//!   raking 10 000 lx sun with the Tiergarten environment map (the oracle's
//!   `procedural_materials`), and a sun at 60° and at 10° under Bevy's atmosphere (the latter
//!   the oracle's `procedural_materials_low_sun`).
//! - `closeup.<variant>`: the wool from 1 m under the studio light in each variant, where the
//!   texture resolution shows.
//!
//! `scripts/material-showcase.sh` runs it and keeps the shots as JPEG in `docs/material-showcase/`
//! for the report site. Visual quality, not a gate: the oracle's `procedural_materials` scenarios
//! judge render-engine against Bevy on the same board.
//!
//! `--export-oracle <dir>` writes those scenarios' committed subset instead: the board as one glTF
//! (`showcase.gltf`, `.bin`) whose six materials use PNG maps taken from the kit's own mip chain of
//! the `1024` variant at [`EXPORT_SIZE`] px, so CI and Bevy need neither the kit nor a KTX2
//! transcoder. Consumer code, like `kit_showcase`: the engine reads no files (D7).

#[path = "material_bench/scene.rs"]
mod kit;

use render_engine::{
    glam::{Mat4, Vec2, Vec3},
    headless::Headless,
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    world::{Instance, ShadowCasting, World},
};
use serde_json::{Value as Json, json};
use std::{
    f32::consts::PI,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Each material's slab: 1.4 × 1.0 m, 5 cm thick.
const SLAB: Vec3 = Vec3::new(1.4, 0.05, 1.0);
/// The ball on it, towards the slab's right rear corner.
const BALL_RADIUS: f32 = 0.32;
const BALL_AT: Vec3 = Vec3::new(0.3, SLAB.y + BALL_RADIUS, -0.08);
/// Texel size of the oracle's maps: level 2 of the `1024` variant's mip chain.
const EXPORT_SIZE: u32 = 256;
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// Where material `m` ([`kit::MATERIALS`] order) stands: its family's column (stone, wood,
/// cloth from the left) and the family's first material behind the second.
fn cell(m: usize) -> Vec3 {
    Vec3::new((m / 2) as f32 * 1.7 - 1.7, 0.0, (m % 2) as f32 * 1.3 - 0.65)
}

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

/// A box with half extents `h` centred on `centre`, its faces' UVs in metres over `tile` (one
/// texture repeat a tile), oriented as glTF reads images (v down).
fn slab(centre: Vec3, h: Vec3, tile: f32) -> MeshData {
    let mut m = MeshData::default();
    for (n, u) in [
        (Vec3::Y, Vec3::X),
        (Vec3::NEG_Y, Vec3::X),
        (Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_X, Vec3::Z),
        (Vec3::Z, Vec3::X),
        (Vec3::NEG_Z, Vec3::NEG_X),
    ] {
        let v = n.cross(u);
        let base = m.positions.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = centre
                + n * (n * h).abs().max_element()
                + u * su * (u * h).abs().max_element()
                + v * sv * (v * h).abs().max_element();
            m.positions.push(p);
            m.normals.push(n);
            m.uvs.push(Vec2::new(p.dot(u), -p.dot(v)) / tile);
        }
        // u × v = n, so (0, 1, 2) runs counter-clockwise seen from outside.
        m.indices
            .extend([0, 1, 2, 0, 2, 3].into_iter().map(|i| base + i));
    }
    m
}

/// A UV sphere with its poles on ±Y: `u` wraps a whole number of repeats around it (about one
/// a `tile` of circumference), `v` runs pole to pole in metres over `tile`.
fn ball(centre: Vec3, radius: f32, tile: f32) -> MeshData {
    let (sectors, stacks) = (48u32, 24u32);
    let repeats = (2.0 * PI * radius / tile).round().max(1.0);
    let mut m = MeshData::default();
    for i in 0..=stacks {
        let phi = PI * i as f32 / stacks as f32;
        for j in 0..=sectors {
            let theta = 2.0 * PI * j as f32 / sectors as f32;
            let n = Vec3::new(phi.sin() * theta.cos(), phi.cos(), -phi.sin() * theta.sin());
            m.positions.push(centre + n * radius);
            m.normals.push(n);
            m.uvs.push(Vec2::new(
                repeats * j as f32 / sectors as f32,
                PI * radius * i as f32 / stacks as f32 / tile,
            ));
        }
    }
    for i in 0..stacks {
        for j in 0..sectors {
            let k1 = i * (sectors + 1) + j;
            let k2 = k1 + sectors + 1;
            // Counter-clockwise from outside; none at the poles, where they would be degenerate.
            if i != 0 {
                m.indices.extend([k1, k2, k1 + 1]);
            }
            if i != stacks - 1 {
                m.indices.extend([k1 + 1, k2, k2 + 1]);
            }
        }
    }
    m
}

/// The board's two meshes for a material repeating every `tile` metres, in its cell's frame.
fn meshes(tile: f32) -> [MeshData; 2] {
    [
        slab(Vec3::new(0.0, SLAB.y / 2.0, 0.0), SLAB / 2.0, tile),
        ball(BALL_AT, BALL_RADIUS, tile),
    ]
}

/// The kit the shots were made with, as its pin names it (`scripts/fetch-kits.sh` puts that build
/// into `target/kits`): the release, its numbered build and the tar's SHA-256.
fn pinned_kit() -> Json {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/kits/procedural-materials.pin.json");
    let pin: Json = serde_json::from_slice(&std::fs::read(&path).expect("the kit's pin"))
        .expect("the kit's pin is JSON");
    let build = pin["tarUrl"]
        .as_str()
        .and_then(|url| url.rsplit('/').nth(1))
        .expect("the pin's tarUrl");
    json!({"release": pin["release"], "build": build, "tar_sha256": pin["tarSha256"]})
}

/// The kit's `metresPerTile` per material, in [`kit::MATERIALS`] order.
fn tiles(read: &dyn Fn(&str) -> Vec<u8>) -> Vec<f32> {
    let d = kit::descriptor(read);
    kit::MATERIALS
        .iter()
        .map(|key| {
            d["materials"]
                .as_array()
                .expect("materials")
                .iter()
                .find(|m| m["key"] == *key)
                .and_then(|m| m["metresPerTile"].as_f64())
                .unwrap_or_else(|| panic!("{key}: no metresPerTile")) as f32
        })
        .collect()
}

fn tiergarten() -> EnvironmentMap {
    let cube = |bytes: &[u8]| Arc::new(Cubemap::from_ktx2(bytes).expect("committed cube map"));
    EnvironmentMap {
        diffuse: cube(include_bytes!("../assets/ibl/tiergarten_diffuse.ktx2")),
        specular: cube(include_bytes!("../assets/ibl/tiergarten_specular.ktx2")),
        intensity: 2000.0,
    }
}

/// The lights of a shot.
#[derive(Clone, Copy)]
enum Light {
    /// The oracle's `procedural_materials`: a 10 000 lx sun from the left at 25° and the
    /// Tiergarten environment map at 2000 cd/m², EV100 12.
    Studio,
    /// Bevy's atmosphere with its environment light, the sun at `elevation` degrees from the
    /// left front.
    Sky { elevation: f32, ev100: f32 },
}

fn scene(light: Light, eye: Vec3, target: Vec3) -> Scene {
    let camera = |ev100| Camera {
        eye,
        target,
        up: Vec3::Y,
        fov_y: 45f32.to_radians(),
        near: 0.1,
        ev100,
        shadow_filter: ShadowFilter::Gaussian,
        tonemapping: Tonemapping::TonyMcMapface,
    };
    let base = Scene {
        camera: camera(12.0),
        clear_color: Vec3::new(0.45, 0.50, 0.55),
        sun: Some(Sun {
            direction: Vec3::new(1.0, -0.5, -0.35).normalize(),
            color: Vec3::new(1.0, 0.95, 0.88),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten()),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    };
    match light {
        Light::Studio => base,
        Light::Sky { elevation, ev100 } => {
            let e = elevation.to_radians();
            let to_sun = Vec3::new(-0.8 * e.cos(), e.sin(), 0.6 * e.cos());
            Scene {
                camera: camera(ev100),
                clear_color: Vec3::ZERO,
                sun: Some(Sun {
                    direction: -to_sun.normalize(),
                    color: Vec3::ONE,
                    illuminance: RAW_SUNLIGHT,
                    shadows: Some(SunShadows::default()),
                }),
                sky: Some(Sky::default()),
                environment: None,
                ..base
            }
        }
    }
}

struct Shot {
    id: String,
    title: String,
    variant: &'static str,
    light: Light,
    eye: Vec3,
    target: Vec3,
}

fn shots() -> Vec<Shot> {
    let (eye, target) = (Vec3::new(0.0, 2.45, 3.75), Vec3::new(0.0, 0.1, -0.05));
    let board = |id: &str, title: &str, light| Shot {
        id: id.into(),
        title: title.into(),
        variant: "default",
        light,
        eye,
        target,
    };
    let mut out = vec![
        board(
            "studio",
            "Studio: a raking 10 000 lx sun at 25° and the Tiergarten environment map (the oracle's procedural_materials)",
            Light::Studio,
        ),
        board(
            "noon",
            "Noon: the sun at 60° under Bevy's atmosphere and its environment light",
            Light::Sky {
                elevation: 60.0,
                ev100: 14.5,
            },
        ),
        board(
            "low_sun",
            "Low sun: 10° under Bevy's atmosphere, the relief of the normal maps (the oracle's procedural_materials_low_sun)",
            Light::Sky {
                elevation: 10.0,
                ev100: 13.0,
            },
        ),
    ];
    // The wool (front right), whose weave is the finest detail of the kit, from 1 m.
    for variant in kit::VARIANTS {
        out.push(Shot {
            id: format!("closeup.{variant}"),
            title: format!("Close-up, variant {variant}: the wool from 1 m, studio light"),
            variant,
            light: Light::Studio,
            eye: Vec3::new(1.3, 0.75, 1.35),
            target: Vec3::new(1.65, 0.12, 0.6),
        });
    }
    out
}

/// `--export-oracle`: the board as `showcase.gltf` with PNG maps under `textures/`.
fn export(read: &dyn Fn(&str) -> Vec<u8>, dir: &Path, tile: &[f32]) {
    std::fs::create_dir_all(dir.join("textures")).expect("export directory");
    let swatches = kit::swatches(read, "1024");
    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut accessors, mut meshes_json, mut nodes) = (vec![], vec![], vec![], vec![]);
    let (mut images, mut materials) = (vec![], vec![]);
    let mut push = |bytes: &[u8], target: u32, bin: &mut Vec<u8>| {
        let at = bin.len();
        bin.extend_from_slice(bytes);
        views.push(
            json!({"buffer": 0, "byteOffset": at, "byteLength": bytes.len(), "target": target}),
        );
        views.len() - 1
    };
    for (m, swatch) in swatches.iter().enumerate() {
        let name = swatch.key.trim_start_matches("procedural.");
        for map in &swatch.maps {
            let t = kit::transcode(&read(&map.path), map.srgb, kit::Encoding::Rgba8);
            let level = (t.width / EXPORT_SIZE).ilog2() as usize;
            assert_eq!(
                t.width >> level,
                EXPORT_SIZE,
                "{}: square power-of-two maps",
                map.path
            );
            let rgb: Vec<u8> = t.levels[level]
                .chunks(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let file = format!("textures/{name}.{}.png", map.role);
            image::save_buffer(
                dir.join(&file),
                &rgb,
                EXPORT_SIZE,
                EXPORT_SIZE,
                image::ExtendedColorType::Rgb8,
            )
            .expect("PNG");
            images.push(json!({"uri": file}));
        }
        let texture = |role: usize| json!({"index": 3 * m + role});
        materials.push(json!({
            "name": name,
            "pbrMetallicRoughness": {"baseColorTexture": texture(0), "metallicRoughnessTexture": texture(2)},
            "normalTexture": texture(1),
        }));
        for (part, mesh) in ["slab", "ball"].iter().zip(meshes(tile[m])) {
            let (lo, hi) = mesh
                .positions
                .iter()
                .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
                    (lo.min(*p), hi.max(*p))
                });
            let floats = |v: Vec<f32>| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
            let count = mesh.positions.len();
            let mut attr = |bytes: Vec<u8>, ty: &str, extra: Json, bin: &mut Vec<u8>| {
                let view = push(&bytes, 34962, bin);
                let mut a =
                    json!({"bufferView": view, "componentType": 5126, "count": count, "type": ty});
                a.as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                accessors.push(a);
                accessors.len() - 1
            };
            let position = attr(
                floats(mesh.positions.iter().flat_map(|p| p.to_array()).collect()),
                "VEC3",
                json!({"min": lo.to_array(), "max": hi.to_array()}),
                &mut bin,
            );
            let normal = attr(
                floats(mesh.normals.iter().flat_map(|n| n.to_array()).collect()),
                "VEC3",
                json!({}),
                &mut bin,
            );
            let uv = attr(
                floats(mesh.uvs.iter().flat_map(|t| t.to_array()).collect()),
                "VEC2",
                json!({}),
                &mut bin,
            );
            let indices: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            let view = push(&indices, 34963, &mut bin);
            accessors.push(json!({"bufferView": view, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR"}));
            meshes_json.push(json!({
                "name": format!("{name}.{part}"),
                "primitives": [{
                    "attributes": {"POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv},
                    "indices": accessors.len() - 1,
                    "material": m,
                }],
            }));
            nodes.push(json!({
                "name": format!("{name}.{part}"),
                "mesh": meshes_json.len() - 1,
                "translation": cell(m).to_array(),
            }));
        }
    }
    let doc = json!({
        "asset": {"version": "2.0", "generator": "render-engine examples/material_showcase.rs --export-oracle"},
        "scene": 0,
        "scenes": [{"name": "procedural material board", "nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": meshes_json,
        "materials": materials,
        "textures": (0..images.len()).map(|i| json!({"source": i, "sampler": 0})).collect::<Vec<_>>(),
        "images": images,
        // The kit's sampler: linear, trilinear mips, repeat.
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "buffers": [{"uri": "showcase.bin", "byteLength": bin.len()}],
        "bufferViews": views,
        "accessors": accessors,
    });
    std::fs::write(dir.join("showcase.bin"), &bin).expect("showcase.bin");
    std::fs::write(
        dir.join("showcase.gltf"),
        serde_json::to_string_pretty(&doc).expect("JSON") + "\n",
    )
    .expect("showcase.gltf");
    println!("wrote {}", dir.join("showcase.gltf").display());
}

fn main() {
    let kit_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/kits/procedural-materials");
    let read = |path: &str| -> Vec<u8> {
        std::fs::read(kit_dir.join(path)).unwrap_or_else(|e| {
            panic!(
                "{}: {e} (run bash scripts/fetch-kits.sh procedural-materials)",
                kit_dir.join(path).display()
            )
        })
    };
    let tile = tiles(&read);
    if let Some(dir) = arg("--export-oracle") {
        export(&read, Path::new(&dir), &tile);
        return;
    }
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "target/material-showcase".into()));
    std::fs::create_dir_all(&out).expect("output directory");
    let gpu = Headless::new().expect("an adapter");
    println!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    let shots = shots();
    let mut described = Vec::new();
    for variant in kit::VARIANTS {
        let wanted: Vec<&Shot> = shots.iter().filter(|s| s.variant == variant).collect();
        if wanted.is_empty() {
            continue;
        }
        let swatches = kit::swatches(&read, variant);
        let (maps, _) = kit::transcode_all(&read, &swatches, kit::Encoding::Rgba8, &|| 0.0);
        let mut world = World::new(gpu.renderer());
        let ground_mesh = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(60.0))));
        let ground = world.add_material(&StandardMaterial {
            perceptual_roughness: 0.9,
            ..StandardMaterial::color(Vec3::new(0.32, 0.30, 0.26))
        });
        let mut instances = vec![Instance {
            mesh: ground_mesh,
            material: ground,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: ShadowCasting::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        }];
        for (m, maps) in maps.iter().enumerate() {
            let [base, normal, orm] = [0, 1, 2].map(|i| Some(world.add_texture(&maps[i].data)));
            let material = world.add_material(&StandardMaterial {
                base_color_texture: base,
                normal_map_texture: normal,
                metallic_roughness_texture: orm,
                // glTF's factors: the maps carry the values.
                metallic: 1.0,
                perceptual_roughness: 1.0,
                ..StandardMaterial::default()
            });
            for mut mesh in meshes(tile[m]) {
                mesh.generate_tangents().expect("tangents");
                instances.push(Instance {
                    mesh: world.add_mesh(&mesh),
                    material,
                    world_from_local: Mat4::from_translation(cell(m)),
                    skin: None,
                    shadow: ShadowCasting::default(),
                    appearance: Default::default(),
                    previous_world_from_local: None,
                });
            }
        }
        for shot in wanted {
            let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
            let frame = gpu
                .render(
                    &mut viewport,
                    &world,
                    &scene(shot.light, shot.eye, shot.target),
                    &instances,
                )
                .expect("frame");
            let path = out.join(format!("{}.png", shot.id));
            image::save_buffer(
                &path,
                &frame.rgba,
                frame.width,
                frame.height,
                image::ExtendedColorType::Rgba8,
            )
            .expect("PNG");
            println!("wrote {}", path.display());
            described.push(json!({
                "id": shot.id,
                "image": format!("{}.jpg", shot.id),
                "title": shot.title,
                "variant": variant,
                "encoding": "rgba8",
                "width": WIDTH,
                "height": HEIGHT,
            }));
        }
    }
    let report = json!({
        "schema": "render-engine-material-showcase-v1",
        "kit": pinned_kit(),
        "materials": kit::MATERIALS,
        "adapter": format!("{} ({:?})", gpu.adapter.name, gpu.adapter.backend),
        "oracle_scenarios": ["procedural_materials", "procedural_materials_low_sun"],
        "shots": described,
    });
    std::fs::write(
        out.join("showcase.json"),
        serde_json::to_string_pretty(&report).expect("JSON") + "\n",
    )
    .expect("showcase.json");
}
