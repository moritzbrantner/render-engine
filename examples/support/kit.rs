//! Kit loading shared by the examples that draw asset-tooling bundles (`kit_showcase`,
//! `vegetation`). It follows the mmorpg native client (`crates/mmorpg-client/src/nature.rs` and
//! `ground.rs`): glTF read with the `gltf` crate, KTX2 (Basis Universal) textures transcoded to
//! RGBA8 by `basisu`, PNGs box-filtered into a mip chain. It is consumer code: the engine reads no
//! files (technical decisions D7).

#![allow(dead_code, reason = "each example uses a part")]

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    material::{AlphaMode, Sampler, StandardMaterial, TextureData},
    mesh::MeshData,
    world::{MaterialId, MeshId, TextureId, World},
};
use serde_json::Value as Json;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

pub(crate) fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (run `bash scripts/fetch-kits.sh` first)",
            path.display()
        )
    })
}

pub(crate) fn box_mips(rgba: Vec<u8>, width: u32, height: u32) -> Vec<Vec<u8>> {
    let mut levels = vec![rgba];
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().unwrap();
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(w - 1);
                        let sy = (y * 2 + dy).min(h - 1);
                        sum += u32::from(prev[(sy * w + sx) * 4 + c]);
                    }
                    next[(y * nw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    levels
}

pub(crate) fn format(srgb: bool) -> wgpu::TextureFormat {
    if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    }
}

/// A KTX2 (Basis Universal) texture with its own mip chain, or a PNG mipmapped here.
pub(crate) fn decode_texture(bytes: &[u8], srgb: bool, sampler: Sampler) -> TextureData {
    if bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
        let t = basisu::Transcoder::new(bytes).expect("a Basis Universal KTX2");
        let (width, height) = t.base_dimensions();
        let levels = (0..t.level_count())
            .map(|l| {
                t.transcode(l, basisu::TargetFormat::Rgba32, basisu::DecodeFlags::NONE)
                    .expect("transcodes")
            })
            .collect();
        return TextureData {
            width,
            height,
            format: format(srgb),
            levels,
            sampler,
        };
    }
    let image = image::load_from_memory(bytes).expect("PNG").to_rgba8();
    let (width, height) = image.dimensions();
    TextureData {
        width,
        height,
        format: format(srgb),
        levels: box_mips(image.into_raw(), width, height),
        sampler,
    }
}

/// `base`'s directory joined with a relative `uri`.
pub(crate) fn resolve(base: &Path, uri: &str) -> PathBuf {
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

pub(crate) struct Kit {
    pub(crate) root: PathBuf,
    /// Entry key → its default (full-detail) scene.
    pub(crate) entries: HashMap<String, PathBuf>,
    /// Entry key → its coarser levels (`lod1.gltf`, `lod2.gltf`, …), finest first.
    pub(crate) lods: HashMap<String, Vec<PathBuf>>,
    /// Entry key → the crown its descriptor declares (asset-tooling#1023: `crown`, the ellipsoid
    /// round its full-detail leaf or needle cards, `center` and `radii` in metres in the piece's
    /// frame), for the pieces with foliage in kits that declare one.
    pub(crate) crowns: HashMap<String, (Vec3, Vec3)>,
}

impl Kit {
    pub(crate) fn open(root: PathBuf) -> Self {
        let manifest: Json = serde_json::from_slice(&read(&root.join("manifest.json"))).unwrap();
        let mut entries = HashMap::new();
        let mut lods: HashMap<String, Vec<PathBuf>> = HashMap::new();
        let mut crowns = HashMap::new();
        for a in manifest["assets"].as_array().unwrap() {
            let path = a["path"].as_str().unwrap();
            let key = a["key"].as_str().unwrap().to_owned();
            if path.ends_with("default.gltf") {
                entries.insert(key, root.join(path));
            } else if path.contains("/lod") && path.ends_with(".gltf") {
                lods.entry(key).or_default().push(root.join(path));
            }
            // The kit's descriptor rides on one of its pieces as `<kit>-descriptor`.
            for attachment in a["attachments"].as_array().into_iter().flatten() {
                let descriptor = attachment["name"]
                    .as_str()
                    .is_some_and(|name| name.ends_with("-descriptor"));
                let Some(path) = attachment["path"].as_str().filter(|_| descriptor) else {
                    continue;
                };
                let descriptor: Json = serde_json::from_slice(&read(&root.join(path))).unwrap();
                for piece in descriptor["assets"].as_array().into_iter().flatten() {
                    let vec3 = |v: &Json| {
                        let c: Vec<f32> = v
                            .as_array()?
                            .iter()
                            .filter_map(|x| x.as_f64().map(|x| x as f32))
                            .collect();
                        (c.len() == 3).then(|| Vec3::new(c[0], c[1], c[2]))
                    };
                    let crown = &piece["crown"];
                    if let (Some(key), Some(centre), Some(radii)) = (
                        piece["key"].as_str(),
                        vec3(&crown["center"]),
                        vec3(&crown["radii"]),
                    ) {
                        crowns.insert(key.to_owned(), (centre, radii));
                    }
                }
            }
        }
        for levels in lods.values_mut() {
            levels.sort();
        }
        Self {
            root,
            entries,
            lods,
            crowns,
        }
    }

    /// Every entry key, sorted.
    pub(crate) fn keys(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }
}

/// An entry and its coarser levels: level 0 the default scene.
pub(crate) fn load_levels(
    world: &mut World,
    textures: &mut Textures,
    kit: &Kit,
    key: &str,
) -> Vec<Prop> {
    let mut levels = vec![load_prop(world, textures, kit, key)];
    for path in kit.lods.get(key).into_iter().flatten() {
        levels.push(load_path(world, textures, path));
    }
    levels
}

/// A kit entry in the world: its primitives and their bounds (entry space).
#[derive(Clone)]
pub(crate) struct Prop {
    pub(crate) parts: Vec<(MeshId, MaterialId)>,
    /// The materials of `parts`, as added.
    pub(crate) materials: Vec<StandardMaterial>,
    pub(crate) max: Vec3,
    /// Each part's bounds (entry space): its smallest and largest corner.
    pub(crate) bounds: Vec<(Vec3, Vec3)>,
    /// Whether any part carries the foliage wind's weights, `_WIND` (#312).
    pub(crate) wind_weights: bool,
}

/// glTF `_WIND` (#312): the branch weight, the leaf flutter weight, a phase and a spare value per
/// vertex, as asset-tooling's tree kits write them (VEC4 of normalized UNSIGNED_BYTE); floats and
/// normalized shorts are converted.
fn read_wind(accessor: gltf::Accessor, buffers: &[Vec<u8>]) -> Vec<[u8; 4]> {
    use gltf::accessor::{DataType, Dimensions, Iter};
    assert_eq!(accessor.dimensions(), Dimensions::Vec4, "_WIND is a VEC4");
    let data = |b: gltf::Buffer| buffers.get(b.index()).map(Vec::as_slice);
    match accessor.data_type() {
        DataType::U8 => Iter::<[u8; 4]>::new(accessor, data)
            .expect("_WIND data")
            .collect(),
        DataType::U16 => Iter::<[u16; 4]>::new(accessor, data)
            .expect("_WIND data")
            .map(|w| w.map(|v| ((u32::from(v) * 255 + 32_767) / 65_535) as u8))
            .collect(),
        DataType::F32 => Iter::<[f32; 4]>::new(accessor, data)
            .expect("_WIND data")
            .map(|w| w.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect(),
        other => panic!("_WIND as {other:?}"),
    }
}

#[derive(Default)]
pub(crate) struct Textures {
    pub(crate) by_path: HashMap<(PathBuf, bool), TextureId>,
}

pub(crate) fn load_prop(world: &mut World, textures: &mut Textures, kit: &Kit, key: &str) -> Prop {
    let path = kit
        .entries
        .get(key)
        .unwrap_or_else(|| panic!("{} has no entry {key}", kit.root.display()));
    load_path(world, textures, path)
}

/// One glTF scene of a kit.
pub(crate) fn load_path(world: &mut World, textures: &mut Textures, path: &Path) -> Prop {
    let bytes = read(path);
    // `KHR_texture_basisu` puts a texture's source in an extension, which the gltf crate does not
    // resolve: images are looked up in the JSON (like mmorpg-client's ground.rs).
    let json: Json = serde_json::from_slice(&bytes).unwrap();
    let gltf = gltf::Gltf::from_slice_without_validation(&bytes).expect("glTF");
    let buffers: Vec<Vec<u8>> = gltf
        .buffers()
        .map(|b| match b.source() {
            gltf::buffer::Source::Uri(uri) => read(&resolve(path, uri)),
            gltf::buffer::Source::Bin => panic!("kit entries use external buffers"),
        })
        .collect();
    let mut texture = |index: Option<usize>, srgb: bool, world: &mut World| -> Option<TextureId> {
        let t = &json["textures"][index?];
        let source = t["extensions"]["KHR_texture_basisu"]["source"]
            .as_u64()
            .or_else(|| t["source"].as_u64())?;
        let uri = json["images"][source as usize]["uri"].as_str()?;
        let file = resolve(path, uri);
        Some(
            *textures
                .by_path
                .entry((file.clone(), srgb))
                .or_insert_with(|| {
                    world.add_texture(&decode_texture(&read(&file), srgb, Sampler::default()))
                }),
        )
    };
    let scene = gltf
        .default_scene()
        .or_else(|| gltf.scenes().next())
        .unwrap();
    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut max = Vec3::splat(f32::MIN);
    let mut parts = Vec::new();
    let mut materials = Vec::new();
    let mut wind_weights = false;
    let mut bounds = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        let local = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        stack.extend(node.children().map(|c| (c, local)));
        let Some(mesh) = node.mesh() else { continue };
        let normal_matrix = local.inverse().transpose();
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
            let mut part = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in &data.positions {
                max = max.max(*p);
                part = (part.0.min(*p), part.1.max(*p));
            }
            bounds.push(part);
            data.normals = reader.read_normals().map_or_else(
                || vec![Vec3::Y; data.positions.len()],
                |n| {
                    n.map(|n| {
                        normal_matrix
                            .transform_vector3(Vec3::from(n))
                            .normalize_or(Vec3::Y)
                    })
                    .collect()
                },
            );
            if let Some(uvs) = reader.read_tex_coords(0) {
                data.uvs = uvs.into_f32().map(Vec2::from).collect();
            }
            if let Some(colors) = reader.read_colors(0) {
                data.colors = colors.into_rgba_f32().map(Vec4::from).collect();
            }
            if let Some(wind) = primitive.get(&gltf::Semantic::Extras("WIND".into())) {
                data.wind = read_wind(wind, &buffers);
                wind_weights = true;
            }
            data.indices = reader.read_indices().map_or_else(
                || (0..data.positions.len() as u32).collect(),
                |i| i.into_u32().collect(),
            );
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
                normal_map_texture: if data.tangents.is_empty() {
                    None
                } else {
                    normal_map
                },
                occlusion_texture: texture(
                    m.occlusion_texture().map(|t| t.texture().index()),
                    false,
                    world,
                ),
                emissive: Vec3::from(m.emissive_factor()),
                emissive_texture: texture(
                    m.emissive_texture().map(|t| t.texture().index()),
                    true,
                    world,
                ),
                alpha_mode: match m.alpha_mode() {
                    gltf::material::AlphaMode::Mask => {
                        AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5))
                    }
                    gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                    gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                },
                double_sided: m.double_sided(),
                ..StandardMaterial::default()
            };
            parts.push((world.add_mesh(&data), world.add_material(&material)));
            materials.push(material);
        }
    }
    Prop {
        parts,
        materials,
        max,
        bounds,
        wind_weights,
    }
}
