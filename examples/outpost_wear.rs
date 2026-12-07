//! Outpost kit wear (#215) on the kit's own roof modules and wear masks: a long shingle roof and a
//! slate one, eight 2 m modules each, at wear 0, 0.5 and 1, from a Greyhaven-like game camera
//! and close up; and, with `--time`, what the wear costs the main pass.
//!
//! ```text
//! bash scripts/fetch-kits.sh outpost-kit                     # the pinned kit into target/kits/
//! cargo run --release --example outpost_wear                 # target/outpost-wear/*.png
//! cargo run --release --example outpost_wear -- --time       # main-pass GPU time, wear off and on
//! ```
//!
//! Each shot writes `<roof>-<view>.png`: wear 0 | 0.5 | 1 side by side. The kit loading follows
//! `kit_showcase.rs` (glTF by the `gltf` crate, KTX2 transcoded to RGBA8 by `basisu`); it is
//! consumer code, the engine reads no files (technical decisions D7). Materials age by their
//! name, as mmorpg's browser client maps them (`web/src/world/outpost-wear.ts`).

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{Sampler, StandardMaterial, TextureData, Wear, WearKind},
    mesh::MeshData,
    renderer::Viewport,
    scene::*,
    world::{Instance, MaterialId, MeshId, TextureId, World},
};
use serde_json::Value as Json;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 640;
const WEARS: [f32; 3] = [0.0, 0.5, 1.0];
/// Modules per roof: the kit's roof modules are 2 m long (x), their ridge along x.
const MODULES: usize = 8;

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (run `bash scripts/fetch-kits.sh outpost-kit` first)",
            path.display()
        )
    })
}

/// `base`'s directory joined with a relative `uri`.
fn resolve(base: &Path, uri: &str) -> PathBuf {
    let mut out = base.parent().unwrap().to_path_buf();
    for part in uri.split('/') {
        match part {
            ".." => {
                out.pop();
            }
            "." | "" => {}
            p => out.push(p),
        }
    }
    out
}

/// A Basis Universal KTX2 texture with its own mip chain, transcoded to RGBA8.
fn ktx2(bytes: &[u8], format: wgpu::TextureFormat) -> TextureData {
    let t = basisu::Transcoder::new(bytes).expect("a Basis Universal KTX2");
    let (width, height) = t.base_dimensions();
    TextureData {
        width,
        height,
        format,
        levels: (0..t.level_count())
            .map(|l| {
                t.transcode(l, basisu::TargetFormat::Rgba32, basisu::DecodeFlags::NONE)
                    .expect("transcodes")
            })
            .collect(),
        sampler: Sampler::default(),
    }
}

/// A glTF scene's primitives: mesh, material and the material's name.
struct Module {
    parts: Vec<(MeshId, StandardMaterial, String)>,
}

/// Loads a kit scene's primitives (positions in the scene's space) and their textures.
fn load(world: &mut World, cache: &mut HashMap<PathBuf, TextureId>, path: &Path) -> Module {
    let bytes = read(path);
    // `KHR_texture_basisu` puts a texture's source in an extension the gltf crate does not
    // resolve: images are looked up in the JSON.
    let json: Json = serde_json::from_slice(&bytes).unwrap();
    let gltf = gltf::Gltf::from_slice_without_validation(&bytes).expect("glTF");
    let buffers: Vec<Vec<u8>> = gltf
        .buffers()
        .map(|b| match b.source() {
            gltf::buffer::Source::Uri(uri) => read(&resolve(path, uri)),
            gltf::buffer::Source::Bin => panic!("kit entries use external buffers"),
        })
        .collect();
    let mut texture = |index: Option<usize>, srgb: bool, world: &mut World| {
        let t = &json["textures"][index?];
        let source = t["extensions"]["KHR_texture_basisu"]["source"].as_u64()?;
        let file = resolve(path, json["images"][source as usize]["uri"].as_str()?);
        let format = if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        Some(
            *cache
                .entry(file.clone())
                .or_insert_with(|| world.add_texture(&ktx2(&read(&file), format))),
        )
    };
    let scene = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .unwrap();
    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut parts = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        let local = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        stack.extend(node.children().map(|c| (c, local)));
        let Some(mesh) = node.mesh() else { continue };
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| buffers.get(b.index()).map(Vec::as_slice));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let mut data = MeshData {
                positions: positions
                    .map(|p| local.transform_point3(Vec3::from(p)))
                    .collect(),
                ..MeshData::default()
            };
            let normals = local.inverse().transpose();
            data.normals = reader
                .read_normals()
                .map(|n| {
                    n.map(|n| {
                        normals
                            .transform_vector3(Vec3::from(n))
                            .normalize_or(Vec3::Y)
                    })
                    .collect()
                })
                .unwrap_or_else(|| vec![Vec3::Y; data.positions.len()]);
            if let Some(uvs) = reader.read_tex_coords(0) {
                data.uvs = uvs.into_f32().map(Vec2::from).collect();
            }
            data.indices = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..data.positions.len() as u32).collect());
            let m = primitive.material();
            let pbr = m.pbr_metallic_roughness();
            let normal_map = texture(
                m.normal_texture().map(|t| t.texture().index()),
                false,
                world,
            );
            if normal_map.is_some() && data.generate_tangents().is_err() {
                data.tangents.clear();
            }
            let material = StandardMaterial {
                base_color: Vec4::from(pbr.base_color_factor()),
                base_color_texture: texture(
                    pbr.base_color_texture().map(|t| t.texture().index()),
                    true,
                    world,
                ),
                metallic: pbr.metallic_factor(),
                perceptual_roughness: pbr.roughness_factor(),
                metallic_roughness_texture: texture(
                    pbr.metallic_roughness_texture()
                        .map(|t| t.texture().index()),
                    false,
                    world,
                ),
                normal_map_texture: normal_map.filter(|_| !data.tangents.is_empty()),
                occlusion_texture: texture(
                    m.occlusion_texture().map(|t| t.texture().index()),
                    false,
                    world,
                ),
                double_sided: m.double_sided(),
                ..StandardMaterial::default()
            };
            let name = m.name().unwrap_or_default().to_owned();
            parts.push((world.add_mesh(&data), material, name));
        }
    }
    Module { parts }
}

/// The kit's wear masks by texture (`outpost-wear-<texture>`'s base colour), as data.
fn wear_masks(
    world: &mut World,
    cache: &mut HashMap<PathBuf, TextureId>,
    kit: &Path,
) -> HashMap<String, TextureId> {
    let path = kit.join("scenes/outpost.kit.wear-masks/default.gltf");
    let json: Json = serde_json::from_slice(&read(&path)).unwrap();
    let mut masks = HashMap::new();
    for m in json["materials"].as_array().unwrap() {
        let Some(name) = m["name"]
            .as_str()
            .and_then(|n| n.strip_prefix("outpost-wear-"))
        else {
            continue;
        };
        let t = m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64()
            .unwrap();
        let source = json["textures"][t as usize]["extensions"]["KHR_texture_basisu"]["source"]
            .as_u64()
            .unwrap();
        let file = resolve(
            &path,
            json["images"][source as usize]["uri"].as_str().unwrap(),
        );
        let id = *cache.entry(file.clone()).or_insert_with(|| {
            world.add_texture(&ktx2(&read(&file), wgpu::TextureFormat::Rgba8Unorm))
        });
        masks.insert(name.to_owned(), id);
    }
    masks
}

/// How a kit material ages, and which texture's mask it reads (mmorpg's `KINDS`).
fn wear_of(name: &str) -> Option<(WearKind, &'static str)> {
    Some(match name {
        "outpost-plaster" => (WearKind::Plaster, "plaster"),
        "outpost-timber" | "outpost-wood" => (WearKind::Wood, "wood"),
        "outpost-stone" => (WearKind::Stone, "stone"),
        "outpost-shingle" => (WearKind::Roof, "shingle"),
        "outpost-slate" => (WearKind::Roof, "slate"),
        _ => return None,
    })
}

/// A roof of [`MODULES`] modules along x, at `origin`, each part's material at `wear`.
fn roof(
    world: &mut World,
    module: &Module,
    masks: &HashMap<String, TextureId>,
    origin: Vec3,
    wear: f32,
) -> Vec<Instance> {
    let materials: Vec<MaterialId> = module
        .parts
        .iter()
        .map(|(_, material, name)| {
            let wear = wear_of(name).map(|(kind, mask)| Wear {
                mask: masks[mask],
                kind,
                amount: wear,
            });
            world.add_material(&StandardMaterial { wear, ..*material })
        })
        .collect();
    (0..MODULES)
        .flat_map(|i| {
            let at = origin + Vec3::X * (2.0 * i as f32 - MODULES as f32 + 1.0);
            module
                .parts
                .iter()
                .zip(&materials)
                .map(move |((mesh, _, _), &material)| Instance {
                    mesh: *mesh,
                    material,
                    world_from_local: Mat4::from_translation(at),
                    skin: None,
                    shadow: Default::default(),
                    appearance: Default::default(),
                })
        })
        .collect()
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -DayCycle::default().to_sun(10.0),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: Some(Sky::default()),
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// A game-like camera (about 15 m off, 25° down, along the roof) and a close-up of two modules.
fn views() -> [(&'static str, Vec3, Vec3); 2] {
    [
        (
            "game",
            Vec3::new(-7.0, 10.5, 11.0),
            Vec3::new(-0.5, 4.2, 0.5),
        ),
        ("close", Vec3::new(3.2, 6.9, 5.2), Vec3::new(0.6, 4.4, 1.2)),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kit = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/kits/outpost-kit");
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/outpost-wear");
    std::fs::create_dir_all(&out).unwrap();
    let gpu = Headless::new().expect("an adapter");
    eprintln!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    let mut world = World::new(gpu.renderer());
    let mut cache = HashMap::new();
    let masks = wear_masks(&mut world, &mut cache, &kit);
    let roofs = [
        (
            "shingle",
            load(
                &mut world,
                &mut cache,
                &kit.join("scenes/outpost.kit.roof/default.gltf"),
            ),
        ),
        (
            "slate",
            load(
                &mut world,
                &mut cache,
                &kit.join("scenes/outpost.kit.roof/slate.gltf"),
            ),
        ),
    ];
    // Placed off the metre grid, as a town places its buildings.
    let origin = Vec3::new(0.37, 0.0, -0.21);

    if args.iter().any(|a| a == "--time") {
        let frames = if gpu.adapter.device_type == wgpu::DeviceType::Cpu {
            20
        } else {
            240
        };
        let mut rows = Vec::new();
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        for ((name, eye, target), (roof_name, module)) in views()
            .into_iter()
            .flat_map(|v| roofs.iter().map(move |r| (v, r)))
        {
            let scene = scene(eye, target);
            for wear in [None, Some(0.0), Some(1.0)] {
                let instances = match wear {
                    None => {
                        let no_masks = HashMap::new();
                        let plain = Module {
                            parts: module
                                .parts
                                .iter()
                                .map(|(m, mat, _)| (*m, *mat, String::new()))
                                .collect(),
                        };
                        roof(&mut world, &plain, &no_masks, origin, 0.0)
                    }
                    Some(w) => roof(&mut world, module, &masks, origin, w),
                };
                let times = gpu
                    .gpu_frame_times(&mut viewport, &mut world, &scene, &instances, frames, None)
                    .expect("timestamp queries");
                let labels = viewport.pass_labels();
                let main = labels.iter().position(|l| *l == "lit opaque").unwrap_or(0);
                let median = |mut v: Vec<f64>| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let total = median(times.total.clone());
                let main_ms = median(times.passes.iter().map(|p| p[main]).collect());
                let label = wear.map_or("no wear".to_owned(), |w| format!("wear {w}"));
                println!(
                    "{roof_name} {name} {label:>8}: frame {total:.3} ms, {} {main_ms:.3} ms",
                    labels[main]
                );
                rows.push(serde_json::json!({
                    "roof": roof_name, "view": name, "wear": wear, "frame_ms": total,
                    "main_pass": labels[main], "main_pass_ms": main_ms,
                }));
            }
        }
        std::fs::write(
            out.join("timing.json"),
            serde_json::to_string_pretty(&rows).unwrap(),
        )
        .unwrap();
        return;
    }

    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    for (roof_name, module) in &roofs {
        let levels: Vec<Vec<Instance>> = WEARS
            .iter()
            .map(|&w| roof(&mut world, module, &masks, origin, w))
            .collect();
        for (view, eye, target) in views() {
            let scene = scene(eye, target);
            let mut strip = image::RgbaImage::new(WIDTH * WEARS.len() as u32, HEIGHT);
            for (k, instances) in levels.iter().enumerate() {
                let frame = gpu
                    .render(&mut viewport, &world, &scene, instances)
                    .unwrap();
                let shot = image::RgbaImage::from_raw(WIDTH, HEIGHT, frame.rgba).unwrap();
                image::imageops::replace(&mut strip, &shot, i64::from(WIDTH) * k as i64, 0);
            }
            let path = out.join(format!("{roof_name}-{view}.png"));
            strip.save(&path).unwrap();
            println!("{}", path.display());
        }
    }
}
