//! A kit's glTF scene read into render-engine's CPU types: one [`Part`] per triangle
//! primitive, its node transforms baked into the mesh, and the textures its material names as
//! kit-relative paths ([`TextureRef`]), which a [`Loader`](crate::Loader) uploads once.
//!
//! The kits' conventions, as asset-tooling writes them:
//! - `_WIND` (VEC4, normalized `UNSIGNED_BYTE`, floats and shorts converted): the foliage wind's
//!   branch weight, leaf flutter weight and phase ([`MeshData::wind`], render-engine #312);
//! - `_SURFACE_MASK` (the same encoding): a layered piece's masks ([`MeshData::surface_mask`],
//!   render-engine #393; see [`crate::layered`]);
//! - `TEXCOORD_1` ([`MeshData::uvs_1`]) and each texture's `texCoord` (its `*_channel`, #337);
//! - a material's `extras.normalMapSpace: "object"`: a normal map baked in object space, which
//!   needs no tangents ([`StandardMaterial::baked_level`], #329, asset-tooling#1024);
//! - a material's `extras.octahedralImpostor` (`octahedral-impostor-v1`, asset-tooling#1060): an
//!   octahedral impostor's atlas, read as [`StandardMaterial::impostor`] on its card
//!   ([`OctahedralImpostor::card`], render-engine #388) in place of the fallback quads;
//! - `KHR_texture_basisu` (KTX2 sources), `KHR_materials_emissive_strength`,
//!   `KHR_materials_unlit`;
//! - tangents from `TANGENT` where the file has them, else MikkTSpace for a tangent-space normal
//!   map (a mesh MikkTSpace rejects draws without its normal map).
//!
//! Skins are read (#667), each as a [`Skeleton`]: a primitive with `JOINTS_0` and `WEIGHTS_0`
//! ([`MeshData::joints`]) on a node with a skin keeps its vertices as the file has them, for its
//! joints to place; its node's own transform does not count (glTF's rule). A second set of
//! influences (`JOINTS_1`) is refused.
//!
//! Animations are read (#668) into each skin's [`Skin::clips`]: the channels that move its
//! joints. Channels of nodes that carry no joint, and of morph targets, are left out. One of a
//! node between or above the joints is refused: a [`Joint::base`](crate::Joint::base) is fixed.
//!
//! A figure's clips can also be documents of their own, without the skin (the humanoid kits'
//! `<figure>.clips`): [`read_clips`] reads one for the skeleton it moves, joint by name.
//!
//! Morph targets are not read; points and lines are skipped.

use crate::{Clip, Error, Files, Skeleton, files::resolve, skin};
use render_engine::{
    glam::{Mat3, Mat4, Vec2, Vec3, Vec4},
    impostor::{ImpostorLayout, OctahedralImpostor},
    material::{AlphaMode, NormalMapSpace, Sampler, StandardMaterial, UvChannel},
    mesh::MeshData,
    wgpu,
};
use serde_json::Value as Json;
use std::borrow::Cow;

/// A glTF scene of a kit: its triangle primitives in the scene's frame.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub parts: Vec<Part>,
    /// The skins its parts are posed with ([`Part::skin`]), each once.
    pub skins: Vec<Skin>,
}

/// A glTF skin: its joints and what they can play.
#[derive(Clone, Debug)]
pub struct Skin {
    pub skeleton: Skeleton,
    /// The animations that move its joints, in the file's order.
    pub clips: Vec<Clip>,
}

impl Scene {
    /// The box round every part's positions, a skinned one's at rest; `None` without any.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let parts = self.parts.iter();
        let mut points = parts.flat_map(|p| self.positions(p)).peekable();
        points.peek()?;
        Some(points.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
            #[cfg(test)]
            crate::load::assembly_tests::BOUNDS_POSITIONS
                .set(crate::load::assembly_tests::BOUNDS_POSITIONS.get() + 1);
            (lo.min(p), hi.max(p))
        }))
    }

    /// A part's positions in the scene's frame, a skinned one's at rest.
    pub(crate) fn positions<'a>(&self, part: &'a Part) -> impl Iterator<Item = Vec3> + use<'a> {
        let mesh = &part.mesh;
        let palette = part
            .skin
            .map(|skin| self.skins[skin].skeleton.rest_palette());
        mesh.positions.iter().enumerate().map(move |(i, &p)| {
            let Some(palette) = &palette else { return p };
            let influences = mesh.joints[i].into_iter().zip(mesh.weights[i].to_array());
            influences
                .map(|(joint, weight)| palette[usize::from(joint)].transform_point3(p) * weight)
                .sum()
        })
    }

    /// Triangles over every part.
    pub fn triangles(&self) -> usize {
        self.parts.iter().map(|p| p.mesh.indices.len() / 3).sum()
    }

    /// Whether any part carries the foliage wind's `_WIND` weights.
    pub fn wind_weights(&self) -> bool {
        self.parts.iter().any(|p| !p.mesh.wind.is_empty())
    }
}

/// One triangle primitive: its mesh and material.
#[derive(Clone, Debug)]
pub struct Part {
    /// The name of the node that carries it (empty without one): what a figure's descriptor calls
    /// its body regions and removable parts by.
    pub node: String,
    pub mesh: MeshData,
    pub material: KitMaterial,
    /// The skin a skinned mesh's [`MeshData::joints`] index: one of [`Scene::skins`].
    pub skin: Option<usize>,
}

/// A primitive's glTF material: the [`StandardMaterial`] its factors, alpha, sides, normal map
/// space and UV channels make, without textures, and the textures it names.
#[derive(Clone, Debug, Default)]
pub struct KitMaterial {
    /// The glTF material's name (empty without one). The kit standard gives every level of a
    /// piece the same material names, so they match parts across levels.
    pub name: String,
    pub material: StandardMaterial,
    pub base_color_texture: Option<TextureRef>,
    pub metallic_roughness_texture: Option<TextureRef>,
    pub normal_map_texture: Option<TextureRef>,
    pub occlusion_texture: Option<TextureRef>,
    pub emissive_texture: Option<TextureRef>,
    /// The material's `extras`, as written (`Null` without).
    pub extras: Json,
}

impl KitMaterial {
    /// Every texture it names.
    pub fn textures(&self) -> impl Iterator<Item = &TextureRef> {
        [
            &self.base_color_texture,
            &self.metallic_roughness_texture,
            &self.normal_map_texture,
            &self.occlusion_texture,
            &self.emissive_texture,
        ]
        .into_iter()
        .flatten()
    }
}

/// A texture a material names: the kit-relative image, whether it is colour (sRGB) or data, and
/// its glTF sampler.
#[derive(Clone, Debug, PartialEq)]
pub struct TextureRef {
    pub path: String,
    pub srgb: bool,
    pub sampler: Sampler,
}

/// A glTF opened: its JSON, the document and its buffers' bytes.
type Opened<'a> = (Json, gltf::Gltf, Vec<Cow<'a, [u8]>>);

/// Opens `bytes`, the glTF (JSON with external buffers, or GLB) at kit-relative `path`.
fn open<'a>(
    files: &'a (impl Files + ?Sized),
    path: &str,
    bytes: &'a [u8],
) -> Result<Opened<'a>, Error> {
    let fail = |message: String| Error::new(path, message);
    let (json_bytes, blob) = if bytes.starts_with(b"glTF") {
        let glb = gltf::binary::Glb::from_slice(bytes).map_err(|e| fail(format!("GLB: {e}")))?;
        (glb.json, glb.bin)
    } else {
        (Cow::Borrowed(bytes), None)
    };
    // Extensions the gltf crate does not model (`KHR_texture_basisu`) and the extras are read
    // from the JSON itself.
    let json: Json = serde_json::from_slice(&json_bytes).map_err(|e| fail(format!("JSON: {e}")))?;
    // The binary chunk is already available to the accessors. Parse only the document here.
    let gltf = gltf::Gltf::from_slice_without_validation(&json_bytes)
        .map_err(|e| fail(format!("glTF: {e}")))?;
    let mut buffers = Vec::new();
    for b in gltf.buffers() {
        buffers.push(match b.source() {
            gltf::buffer::Source::Uri(uri) => files.read(&resolve(path, uri)?)?,
            // Borrowed from `bytes`: the clone copies nothing.
            gltf::buffer::Source::Bin => blob
                .clone()
                .ok_or_else(|| fail("a buffer without a URI outside a GLB".into()))?,
        });
    }
    Ok((json, gltf, buffers))
}

/// The animations of the glTF at kit-relative `path` as they move `skeleton`, its nodes being the
/// joints of the same names: for a kit that keeps its figures' clips in documents of their own.
pub fn read_clips(
    files: &(impl Files + ?Sized),
    path: &str,
    skeleton: &Skeleton,
) -> Result<Vec<Clip>, Error> {
    let bytes = files.read(path)?;
    let (_, gltf, buffers) = open(files, path, &bytes)?;
    skin::read_clips(skeleton, &gltf, &buffers).map_err(|e| Error::new(path, e))
}

/// Reads the glTF scene (JSON with external buffers, or GLB) at kit-relative `path`.
pub fn read(files: &(impl Files + ?Sized), path: &str) -> Result<Scene, Error> {
    let bytes = files.read(path)?;
    let fail = |message: String| Error::new(path, message);
    let (json, gltf, buffers) = open(files, path, &bytes)?;
    let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) else {
        return Ok(Scene::default());
    };
    // Depth first from the last root node, as the examples' loaders always went (their part
    // order is kept).
    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut parts = Vec::new();
    // The skins its meshes name, by the file's index.
    let mut skins: Vec<(usize, Skin)> = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        let local = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        stack.extend(node.children().map(|c| (c, local)));
        let Some(mesh) = node.mesh() else { continue };
        let skin = match node.skin() {
            None => None,
            Some(skin) => {
                let file_index = skin.index();
                let index = match skins.iter().position(|(i, _)| *i == file_index) {
                    Some(index) => index,
                    None => {
                        let skin = skin::read(&skin, &gltf, &buffers)
                            .map_err(|e| fail(format!("skin {file_index}: {e}")))?;
                        skins.push((file_index, skin));
                        skins.len() - 1
                    }
                };
                Some((index, skins[index].1.skeleton.joints().len()))
            }
        };
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let part = read_primitive(&json, path, &buffers, &primitive, local, skin)?;
            if let Some(mut part) = part {
                part.node = node.name().unwrap_or_default().to_owned();
                parts.push(part);
            }
        }
    }
    let skins = skins.into_iter().map(|(_, skin)| skin).collect();
    Ok(Scene { parts, skins })
}

/// Every material of the glTF at kit-relative `path`, in its order, without reading its
/// meshes: for kits that ship textures as materials (the `surface-detail` set's swatches, the
/// Outpost's wear masks).
pub fn read_materials(
    files: &(impl Files + ?Sized),
    path: &str,
) -> Result<Vec<KitMaterial>, Error> {
    let bytes = files.read(path)?;
    let json_bytes = if bytes.starts_with(b"glTF") {
        gltf::binary::Glb::from_slice(&bytes)
            .map_err(|e| Error::new(path, format!("GLB: {e}")))?
            .json
    } else {
        bytes
    };
    let json: Json =
        serde_json::from_slice(&json_bytes).map_err(|e| Error::new(path, format!("JSON: {e}")))?;
    let count = json["materials"].as_array().map_or(0, Vec::len);
    (0..count)
        .map(|i| read_material(&json, path, Some(i)))
        .collect()
}

/// `placed` is its node's transform in the scene, `skin` the node's skin (one of [`Scene::skins`])
/// and how many joints that has.
fn read_primitive(
    json: &Json,
    path: &str,
    buffers: &[Cow<'_, [u8]>],
    primitive: &gltf::Primitive,
    placed: Mat4,
    skin: Option<(usize, usize)>,
) -> Result<Option<Part>, Error> {
    let reader = primitive.reader(|b| buffers.get(b.index()).map(AsRef::as_ref));
    let Some(positions) = reader.read_positions() else {
        return Ok(None);
    };
    // A primitive without joints is placed by its node, whatever skin the node names.
    let skin = skin.filter(|_| primitive.get(&gltf::Semantic::Joints(0)).is_some());
    let local = if skin.is_some() {
        Mat4::IDENTITY
    } else {
        placed
    };
    let mut mesh = MeshData {
        positions: positions
            .map(|p| local.transform_point3(Vec3::from(p)))
            .collect(),
        ..MeshData::default()
    };
    let normal_matrix = Mat3::from_mat4(local).inverse().transpose();
    mesh.normals = reader.read_normals().map_or_else(
        || vec![Vec3::Y; mesh.positions.len()],
        |n| {
            n.map(|n| (normal_matrix * Vec3::from(n)).normalize_or(Vec3::Y))
                .collect()
        },
    );
    if let Some(uvs) = reader.read_tex_coords(0) {
        mesh.uvs = uvs.into_f32().map(Vec2::from).collect();
    }
    if let Some(uvs) = reader.read_tex_coords(1) {
        mesh.uvs_1 = uvs.into_f32().map(Vec2::from).collect();
    }
    if let Some(colors) = reader.read_colors(0) {
        mesh.colors = colors.into_rgba_f32().map(Vec4::from).collect();
    }
    if let Some(tangents) = reader.read_tangents() {
        let linear = Mat3::from_mat4(local);
        // A mirroring transform turns the bitangent round.
        let sign = linear.determinant().signum();
        mesh.tangents = tangents
            .map(|t| {
                let xyz = (linear * Vec3::new(t[0], t[1], t[2])).normalize_or(Vec3::X);
                xyz.extend(t[3] * sign)
            })
            .collect();
    }
    if let Some((_, joints)) = skin {
        read_influences(&mut mesh, primitive, buffers, joints).map_err(|e| Error::new(path, e))?;
    }
    if let Some(wind) = primitive.get(&gltf::Semantic::Extras("WIND".into())) {
        mesh.wind = read_unorm4("_WIND", wind, buffers).map_err(|e| Error::new(path, e))?;
    }
    if let Some(mask) = primitive.get(&gltf::Semantic::Extras("SURFACE_MASK".into())) {
        mesh.surface_mask =
            read_unorm4("_SURFACE_MASK", mask, buffers).map_err(|e| Error::new(path, e))?;
    }
    if let Some(mask) = primitive.get(&gltf::Semantic::Extras("SURFACE_MASK_1".into())) {
        mesh.surface_mask_1 =
            read_unorm4("_SURFACE_MASK_1", mask, buffers).map_err(|e| Error::new(path, e))?;
    }
    mesh.indices = reader.read_indices().map_or_else(
        || (0..mesh.positions.len() as u32).collect(),
        |i| i.into_u32().collect(),
    );
    let mut material = read_material(json, path, primitive.material().index())?;
    // An octahedral impostor (asset-tooling#1060): its card instead of the fallback quads.
    if let Some(impostor) = impostor(&material.extras["octahedralImpostor"], placed) {
        material.material.impostor = Some(impostor);
        return Ok(Some(Part {
            node: String::new(),
            mesh: impostor.card(),
            material,
            skin: None,
        }));
    }
    if material.normal_map_texture.is_some()
        && material.material.normal_map_space == NormalMapSpace::Tangent
        && mesh.tangents.len() != mesh.positions.len()
        && mesh.generate_tangents().is_err()
    {
        // No tangent frame to read it in: the vertex normal alone, as Bevy draws such a mesh.
        mesh.tangents.clear();
        material.normal_map_texture = None;
    }
    Ok(Some(Part {
        node: String::new(),
        mesh,
        material,
        skin: skin.map(|(index, _)| index),
    }))
}

/// `JOINTS_0` and `WEIGHTS_0` of a mesh skinned to `joints` joints.
fn read_influences(
    mesh: &mut MeshData,
    primitive: &gltf::Primitive,
    buffers: &[Cow<'_, [u8]>],
    joints: usize,
) -> Result<(), String> {
    if primitive.get(&gltf::Semantic::Joints(1)).is_some() {
        return Err("JOINTS_1: only four influences a vertex are read".into());
    }
    let reader = primitive.reader(|b| buffers.get(b.index()).map(AsRef::as_ref));
    let vertices = mesh.positions.len();
    if let Some(read) = reader.read_joints(0) {
        mesh.joints = read.into_u16().collect();
    }
    if let Some(read) = reader.read_weights(0) {
        mesh.weights = read.into_f32().map(Vec4::from).collect();
    }
    if mesh.joints.len() != vertices || mesh.weights.len() != vertices {
        return Err(format!(
            "{} JOINTS_0 and {} WEIGHTS_0 for {vertices} vertices",
            mesh.joints.len(),
            mesh.weights.len()
        ));
    }
    match mesh.joints.iter().flatten().max() {
        Some(&j) if usize::from(j) >= joints => {
            Err(format!("JOINTS_0 names joint {j} of a skin of {joints}"))
        }
        _ => Ok(()),
    }
}

/// An `octahedral-impostor-v1` layout (a material's `extras.octahedralImpostor`, a descriptor
/// piece's `impostor`) in the frame of a node placed by `local`: `None` for anything else.
pub fn impostor(layout: &Json, local: Mat4) -> Option<OctahedralImpostor> {
    if layout["schema"] != "octahedral-impostor-v1" {
        return None;
    }
    let kind = match layout["layout"].as_str()? {
        "hemi-octahedral" => ImpostorLayout::HemiOctahedral,
        "octahedral" => ImpostorLayout::Octahedral,
        _ => return None,
    };
    let center = Vec3::new(
        layout["center"][0].as_f64()? as f32,
        layout["center"][1].as_f64()? as f32,
        layout["center"][2].as_f64()? as f32,
    );
    let radius = layout["radius"].as_f64()? as f32;
    let frames = layout["frames"].as_u64().filter(|f| (1..=64).contains(f))? as u32;
    let mut out = OctahedralImpostor::new(kind, frames, center, radius);
    if let (Some(lo), Some(hi)) = (
        layout["depthRange"][0].as_f64(),
        layout["depthRange"][1].as_f64(),
    ) {
        out.depth_range = Vec2::new(lo as f32, hi as f32);
    }
    // A node's own placement (the kits leave it at the identity): its scale scales the sphere.
    if local != Mat4::IDENTITY {
        let scale = Mat3::from_mat4(local)
            .to_cols_array_2d()
            .map(|c| Vec3::from(c).length());
        let scale = scale.into_iter().fold(0.0f32, f32::max);
        out.center = local.transform_point3(out.center);
        out.radius *= scale;
        out.depth_range *= scale;
    }
    Some(out)
}

/// A VEC4 of normalized `UNSIGNED_BYTE` per vertex, as asset-tooling writes `_WIND` (the branch
/// weight, the leaf flutter weight, a phase and a spare value) and `_SURFACE_MASK` (a layered
/// piece's masks); floats and normalized shorts are converted.
fn read_unorm4(
    name: &str,
    accessor: gltf::Accessor,
    buffers: &[Cow<'_, [u8]>],
) -> Result<Vec<[u8; 4]>, String> {
    use gltf::accessor::{DataType, Dimensions, Iter};
    if accessor.dimensions() != Dimensions::Vec4 {
        return Err(format!("{name} is not a VEC4"));
    }
    let data = |b: gltf::Buffer| buffers.get(b.index()).map(AsRef::as_ref);
    let missing = || format!("{name} has no data");
    Ok(match accessor.data_type() {
        DataType::U8 => Iter::<[u8; 4]>::new(accessor, data)
            .ok_or_else(missing)?
            .collect(),
        DataType::U16 => Iter::<[u16; 4]>::new(accessor, data)
            .ok_or_else(missing)?
            .map(|w| w.map(|v| ((u32::from(v) * 255 + 32_767) / 65_535) as u8))
            .collect(),
        DataType::F32 => Iter::<[f32; 4]>::new(accessor, data)
            .ok_or_else(missing)?
            .map(|w| w.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect(),
        other => return Err(format!("{name} as {other:?}")),
    })
}

fn f32_of(v: &Json, default: f32) -> f32 {
    v.as_f64().map_or(default, |v| v as f32)
}

/// Material `index` of the glTF `json` at `path` (glTF's default material for `None`).
pub(crate) fn read_material(
    json: &Json,
    path: &str,
    index: Option<usize>,
) -> Result<KitMaterial, Error> {
    let null = Json::Null;
    let m = index.map_or(&null, |i| &json["materials"][i]);
    let pbr = &m["pbrMetallicRoughness"];
    let texture = |info: &Json, srgb: bool| -> Result<(Option<TextureRef>, UvChannel), Error> {
        let Some(index) = info["index"].as_u64() else {
            return Ok((None, UvChannel::Uv0));
        };
        let channel = match info["texCoord"].as_u64().unwrap_or(0) {
            0 => UvChannel::Uv0,
            1 => UvChannel::Uv1,
            n => {
                return Err(Error::new(
                    path,
                    format!("texture {index} reads TEXCOORD_{n}: only two UV sets are read"),
                ));
            }
        };
        let t = &json["textures"][index as usize];
        let Some(source) = t["extensions"]["KHR_texture_basisu"]["source"]
            .as_u64()
            .or_else(|| t["source"].as_u64())
        else {
            return Ok((None, channel));
        };
        let Some(uri) = json["images"][source as usize]["uri"].as_str() else {
            return Err(Error::new(
                path,
                format!("image {source} has no URI: kits keep their images in files"),
            ));
        };
        let sampler = t["sampler"]
            .as_u64()
            .map_or_else(Sampler::default, |s| sampler(&json["samplers"][s as usize]));
        Ok((
            Some(TextureRef {
                path: resolve(path, uri)?,
                srgb,
                sampler,
            }),
            channel,
        ))
    };
    let (base_color_texture, base_color_channel) = texture(&pbr["baseColorTexture"], true)?;
    let (metallic_roughness_texture, metallic_roughness_channel) =
        texture(&pbr["metallicRoughnessTexture"], false)?;
    let (normal_map_texture, normal_map_channel) = texture(&m["normalTexture"], false)?;
    let (occlusion_texture, occlusion_channel) = texture(&m["occlusionTexture"], false)?;
    let (emissive_texture, emissive_channel) = texture(&m["emissiveTexture"], true)?;
    let factor = |v: &Json, n: usize, default: f32| -> Vec<f32> {
        (0..n).map(|i| f32_of(&v[i], default)).collect()
    };
    let base = factor(&pbr["baseColorFactor"], 4, 1.0);
    let emissive = factor(&m["emissiveFactor"], 3, 0.0);
    let strength = f32_of(
        &m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"],
        1.0,
    );
    let mut material = StandardMaterial {
        base_color: Vec4::from_slice(&base),
        base_color_channel,
        metallic: f32_of(&pbr["metallicFactor"], 1.0),
        perceptual_roughness: f32_of(&pbr["roughnessFactor"], 1.0),
        metallic_roughness_channel,
        normal_map_channel,
        occlusion_channel,
        emissive: Vec3::from_slice(&emissive) * strength,
        emissive_channel,
        alpha_mode: match m["alphaMode"].as_str() {
            Some("MASK") => AlphaMode::Mask(f32_of(&m["alphaCutoff"], 0.5)),
            Some("BLEND") => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        },
        double_sided: m["doubleSided"].as_bool().unwrap_or(false),
        unlit: m["extensions"].get("KHR_materials_unlit").is_some(),
        ..StandardMaterial::default()
    };
    let extras = m["extras"].clone();
    // An octahedral impostor (asset-tooling#1060) in the node's frame; `read_primitive` places it.
    material.impostor = impostor(&extras["octahedralImpostor"], Mat4::IDENTITY);
    if extras["normalMapSpace"] == "object" {
        material = material.baked_level(normal_map_channel);
        // The preset reads occlusion where the normal map is; the file says where it is.
        material.occlusion_channel = occlusion_channel;
    }
    Ok(KitMaterial {
        name: m["name"].as_str().unwrap_or_default().to_owned(),
        material,
        base_color_texture,
        metallic_roughness_texture,
        normal_map_texture,
        occlusion_texture,
        emissive_texture,
        extras,
    })
}

/// A glTF sampler: its wrap modes and filters (glTF's defaults, repeat and trilinear, where it
/// says nothing).
fn sampler(s: &Json) -> Sampler {
    let wrap = |v: &Json| match v.as_u64() {
        Some(33071) => wgpu::AddressMode::ClampToEdge,
        Some(33648) => wgpu::AddressMode::MirrorRepeat,
        _ => wgpu::AddressMode::Repeat,
    };
    let filter = |v: u64| {
        if v == 9728 {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        }
    };
    let min = s["minFilter"].as_u64();
    Sampler {
        address_mode_u: wrap(&s["wrapS"]),
        address_mode_v: wrap(&s["wrapT"]),
        mag_filter: s["magFilter"]
            .as_u64()
            .map_or(wgpu::FilterMode::Linear, filter),
        // NEAREST (9728), NEAREST_MIPMAP_* (9984, 9986) sample the nearest texel.
        min_filter: match min {
            Some(9728 | 9984 | 9986) => wgpu::FilterMode::Nearest,
            _ => wgpu::FilterMode::Linear,
        },
        // *_MIPMAP_NEAREST (9984, 9985) take the nearest level.
        mipmap_filter: match min {
            Some(9984 | 9985) => wgpu::MipmapFilterMode::Nearest,
            _ => wgpu::MipmapFilterMode::Linear,
        },
        ..Sampler::default()
    }
}
