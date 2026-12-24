//! A scenario's geometry: objects (a built-in shape or a mesh, a transform and a material) over
//! shared mesh and texture data, some of it read from glTF files. Both sides upload the same
//! data: `upload` into a render-engine `World`, `bevy_side` into Bevy assets.

use render_engine::{
    glam::{Mat4, Quat, Vec2, Vec3, Vec4},
    irradiance_volume::IrradianceVolume,
    material::{
        AlphaMode, BackFaceNormals, DepthBias, ParallaxMappingMethod, Sampler, StandardMaterial,
        TextureData, Translucency, UvChannel,
    },
    mesh::{MeshData, Shape},
    renderer::Renderer,
    scene::{OverlayImage, Scene},
    wgpu,
    world::{Instance, TextureId, World},
};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub enum Geometry {
    Shape(Shape),
    /// Index into [`Assets::meshes`].
    Mesh(usize),
}

/// A `StandardMaterial` whose textures index [`Assets::textures`]. The defaults are Bevy's.
#[derive(Clone, Copy, Debug)]
pub struct Material {
    /// Linear RGB.
    pub base_color: Vec3,
    pub alpha: f32,
    pub metallic: f32,
    pub perceptual_roughness: f32,
    /// Dielectric specular reflectance, 0.5 = 4% F0.
    pub reflectance: f32,
    pub emissive: Vec3,
    pub base_color_texture: Option<usize>,
    pub emissive_texture: Option<usize>,
    pub metallic_roughness_texture: Option<usize>,
    pub normal_map_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    /// The UV set each texture reads (#337; Bevy's `*_channel`, glTF's `texCoord`).
    pub base_color_channel: UvChannel,
    pub emissive_channel: UvChannel,
    pub metallic_roughness_channel: UvChannel,
    pub normal_map_channel: UvChannel,
    pub occlusion_channel: UvChannel,
    /// Parallax mapping (#362): Bevy's `depth_map` and its parameters.
    pub depth_map: Option<usize>,
    pub parallax_depth_scale: f32,
    pub parallax_mapping_method: ParallaxMappingMethod,
    pub max_parallax_layer_count: f32,
    pub alpha_mode: AlphaMode,
    /// Bevy's `depth_bias` is the constant alone.
    pub depth_bias: DepthBias,
    pub double_sided: bool,
    /// Bevy draws `Keep` as `double_sided: false` with `cull_mode: None`; it has no `Mirror`.
    pub back_face_normals: BackFaceNormals,
    pub unlit: bool,
    /// Bevy's `diffuse_transmission` and `thickness`, its entity a `TransmittedShadowReceiver`;
    /// Bevy has no forward scatter.
    pub translucency: Option<Translucency>,
}

impl Default for Material {
    fn default() -> Self {
        let m = StandardMaterial::default();
        Self {
            base_color: m.base_color.truncate(),
            alpha: m.base_color.w,
            metallic: m.metallic,
            perceptual_roughness: m.perceptual_roughness,
            reflectance: m.reflectance,
            emissive: m.emissive,
            base_color_texture: None,
            emissive_texture: None,
            metallic_roughness_texture: None,
            normal_map_texture: None,
            occlusion_texture: None,
            base_color_channel: m.base_color_channel,
            emissive_channel: m.emissive_channel,
            metallic_roughness_channel: m.metallic_roughness_channel,
            normal_map_channel: m.normal_map_channel,
            occlusion_channel: m.occlusion_channel,
            depth_map: None,
            parallax_depth_scale: m.parallax_depth_scale,
            parallax_mapping_method: m.parallax_mapping_method,
            max_parallax_layer_count: m.max_parallax_layer_count,
            alpha_mode: m.alpha_mode,
            depth_bias: m.depth_bias,
            double_sided: m.double_sided,
            back_face_normals: m.back_face_normals,
            unlit: m.unlit,
            translucency: m.translucency,
        }
    }
}

impl Material {
    /// The engine material, with texture indices mapped to the uploaded handles.
    fn engine(&self, textures: &[TextureId]) -> StandardMaterial {
        let t = |i: Option<usize>| i.map(|i| textures[i]);
        StandardMaterial {
            base_color: self.base_color.extend(self.alpha),
            base_color_texture: t(self.base_color_texture),
            emissive: self.emissive,
            emissive_texture: t(self.emissive_texture),
            metallic: self.metallic,
            perceptual_roughness: self.perceptual_roughness,
            metallic_roughness_texture: t(self.metallic_roughness_texture),
            reflectance: self.reflectance,
            normal_map_texture: t(self.normal_map_texture),
            occlusion_texture: t(self.occlusion_texture),
            base_color_channel: self.base_color_channel,
            emissive_channel: self.emissive_channel,
            metallic_roughness_channel: self.metallic_roughness_channel,
            normal_map_channel: self.normal_map_channel,
            occlusion_channel: self.occlusion_channel,
            depth_map: t(self.depth_map),
            parallax_depth_scale: self.parallax_depth_scale,
            parallax_mapping_method: self.parallax_mapping_method,
            max_parallax_layer_count: self.max_parallax_layer_count,
            alpha_mode: self.alpha_mode,
            depth_bias: self.depth_bias,
            double_sided: self.double_sided,
            back_face_normals: self.back_face_normals,
            unlit: self.unlit,
            translucency: self.translucency,
            ..StandardMaterial::default()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeshInstance {
    pub geometry: Geometry,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub material: Material,
    /// Index into [`Assets::skins`] for a skinned mesh.
    pub skin: Option<usize>,
}

impl MeshInstance {
    pub fn new(shape: Shape, translation: Vec3, material: Material) -> Self {
        Self {
            geometry: Geometry::Shape(shape),
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material,
            skin: None,
        }
    }

    pub fn rotated(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Bevy `Transform::to_matrix`.
    pub fn transform(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// A glTF skin in one pose: per joint, its transform relative to the skinned mesh and its
/// inverse bind matrix.
pub struct Skin {
    pub model_from_joint: Vec<Mat4>,
    pub inverse_bindposes: Vec<Mat4>,
}

impl Skin {
    /// render-engine's joint palette (`World::add_skin`).
    pub fn palette(&self) -> Vec<Mat4> {
        self.model_from_joint
            .iter()
            .zip(&self.inverse_bindposes)
            .map(|(j, ib)| *j * *ib)
            .collect()
    }
}

/// Mesh and texture data shared by a scenario's objects.
#[derive(Default)]
pub struct Assets {
    pub meshes: Vec<MeshData>,
    /// Indices whose tangents were generated, not authored: Bevy regenerates these independently.
    pub generated_tangents: Vec<usize>,
    pub textures: Vec<TextureData>,
    pub skins: Vec<Skin>,
    /// Images on the scene's overlay quads, by quad and texture index ([`engine_scene`]).
    pub overlay_images: Vec<OverlayImageRef>,
    /// The world's irradiance volumes (#669).
    pub irradiance_volumes: Vec<IrradianceVolume>,
    /// Texture index per (image file, sRGB), so props sharing a texture share the upload.
    loaded: HashMap<(String, bool), usize>,
}

/// A file under the repository's `assets/` by its path there (`props/Anvil.gltf`). The oracle
/// reads it from disk. The WebGPU smoke (`oracle/webgpu-smoke`, wasm32) has no file system: its
/// page fetches the files and hands them over with [`provide_asset`] before building a scenario
/// that needs them (#129).
pub fn asset(path: &str) -> Vec<u8> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        // The repository's `assets/`, from the oracle or from a crate below it (the smoke).
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .map(|d| d.join("assets"))
            .find(|d| d.is_dir())
            .expect("the repository's assets/")
            .join(path);
        std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
    }
    #[cfg(target_arch = "wasm32")]
    PROVIDED.with_borrow(|files| {
        files
            .get(path)
            .unwrap_or_else(|| panic!("assets/{path} was not provided by the page"))
            .clone()
    })
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static PROVIDED: std::cell::RefCell<HashMap<String, Vec<u8>>> = Default::default();
}

/// The bytes of `assets/<path>`, fetched by the smoke's page.
#[cfg(target_arch = "wasm32")]
pub fn provide_asset(path: &str, bytes: Vec<u8>) {
    PROVIDED.with_borrow_mut(|files| files.insert(path.to_string(), bytes));
}

/// Whether the page provided `assets/<path>`.
#[cfg(target_arch = "wasm32")]
pub fn asset_provided(path: &str) -> bool {
    PROVIDED.with_borrow(|files| files.contains_key(path))
}

/// A parsed `.gltf` with its buffers, read through [`asset`]: the file's directory under
/// `assets/`, the document and each buffer's bytes.
struct GltfFile {
    dir: String,
    doc: gltf::Document,
    buffers: Vec<Vec<u8>>,
}

impl GltfFile {
    fn read(path: &str) -> Self {
        let gltf::Gltf { document, blob } =
            gltf::Gltf::from_slice(&asset(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let dir = path.rsplit_once('/').map_or("", |(d, _)| d).to_string();
        let buffers = document
            .buffers()
            .map(|b| {
                let data = match b.source() {
                    gltf::buffer::Source::Bin => blob.clone().expect("GLB binary chunk"),
                    gltf::buffer::Source::Uri(uri) => asset(&Self::join(&dir, uri)),
                };
                assert!(data.len() >= b.length(), "{path}: buffer too short");
                data
            })
            .collect();
        Self {
            dir,
            doc: document,
            buffers,
        }
    }

    fn join(dir: &str, uri: &str) -> String {
        if dir.is_empty() {
            uri.to_string()
        } else {
            format!("{dir}/{uri}")
        }
    }
}

/// One glTF primitive: a mesh and its material.
pub struct Primitive {
    pub mesh: usize,
    pub material: Material,
    /// The node's transform in the glTF scene.
    pub node_transform: Mat4,
}

impl Assets {
    /// Adds a mesh with generated tangents, recording their provenance for the Bevy translation.
    pub fn add_generated_mesh(&mut self, mut mesh: MeshData) -> usize {
        mesh.generate_tangents()
            .expect("tangents for the normal map");
        let i = self.meshes.len();
        self.meshes.push(mesh);
        self.generated_tangents.push(i);
        i
    }

    /// Reads every mesh primitive of a glTF file's default scene, its material and textures
    /// (with a box-filtered mip chain each), the way Bevy's glTF loader maps them. Tangents are
    /// generated with MikkTSpace where a normal map needs them and the file has none (as Bevy's
    /// loader does). `path` is under `assets/` ([`asset`]).
    pub fn load_gltf(&mut self, path: &str) -> Vec<Primitive> {
        let GltfFile { dir, doc, buffers } = GltfFile::read(path);
        let mut out = Vec::new();
        let scene = doc.default_scene().expect("glTF default scene");
        let mut stack: Vec<(gltf::Node, Mat4)> =
            scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        while let Some((node, parent)) = stack.pop() {
            let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            stack.extend(node.children().map(|c| (c, transform)));
            let Some(mesh) = node.mesh() else { continue };
            for prim in mesh.primitives() {
                let r = prim.reader(|b| Some(&buffers[b.index()][..]));
                let data = MeshData {
                    positions: r
                        .read_positions()
                        .expect("POSITION")
                        .map(Vec3::from)
                        .collect(),
                    normals: r.read_normals().expect("NORMAL").map(Vec3::from).collect(),
                    uvs: r
                        .read_tex_coords(0)
                        .map(|t| t.into_f32().map(Vec2::from).collect())
                        .unwrap_or_default(),
                    uvs_1: r
                        .read_tex_coords(1)
                        .map(|t| t.into_f32().map(Vec2::from).collect())
                        .unwrap_or_default(),
                    tangents: r
                        .read_tangents()
                        .map(|t| t.map(Vec4::from).collect())
                        .unwrap_or_default(),
                    colors: r
                        .read_colors(0)
                        .map(|c| c.into_rgba_f32().map(Vec4::from).collect())
                        .unwrap_or_default(),
                    joints: r
                        .read_joints(0)
                        .map(|j| j.into_u16().collect())
                        .unwrap_or_default(),
                    weights: r
                        .read_weights(0)
                        .map(|w| w.into_f32().map(Vec4::from).collect())
                        .unwrap_or_default(),
                    // The props carry no foliage wind weights (`_WIND`, #312).
                    wind: Vec::new(),
                    surface_mask: Vec::new(),
                    surface_mask_1: Vec::new(),
                    indices: r.read_indices().expect("indexed").into_u32().collect(),
                };
                let m = prim.material();
                let pbr = m.pbr_metallic_roughness();
                let mut texture = |t: gltf::Texture, srgb: bool| {
                    let gltf::image::Source::Uri { uri, .. } = t.source().source() else {
                        panic!("{path}: embedded images are not supported");
                    };
                    let key = (GltfFile::join(&dir, uri), srgb);
                    if let Some(&i) = self.loaded.get(&key) {
                        return i;
                    }
                    let image = decode(&asset(&key.0), &key.0);
                    self.textures
                        .push(texture_data(&image, srgb, sampler(&t.sampler())));
                    let i = self.textures.len() - 1;
                    self.loaded.insert(key, i);
                    i
                };
                let [r_, g, b, a] = pbr.base_color_factor();
                let material = Material {
                    base_color: Vec3::new(r_, g, b),
                    alpha: a,
                    metallic: pbr.metallic_factor(),
                    perceptual_roughness: pbr.roughness_factor(),
                    emissive: Vec3::from(m.emissive_factor()),
                    base_color_texture: pbr
                        .base_color_texture()
                        .map(|i| texture(i.texture(), true)),
                    emissive_texture: m.emissive_texture().map(|i| texture(i.texture(), true)),
                    metallic_roughness_texture: pbr
                        .metallic_roughness_texture()
                        .map(|i| texture(i.texture(), false)),
                    normal_map_texture: m.normal_texture().map(|i| texture(i.texture(), false)),
                    occlusion_texture: m.occlusion_texture().map(|i| texture(i.texture(), false)),
                    alpha_mode: match m.alpha_mode() {
                        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                        gltf::material::AlphaMode::Mask => {
                            AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5))
                        }
                        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                    },
                    double_sided: m.double_sided(),
                    // Each texture's `texCoord`, as Bevy's loader reads it (#337).
                    base_color_channel: pbr
                        .base_color_texture()
                        .map_or(UvChannel::Uv0, |i| channel(i.tex_coord())),
                    emissive_channel: m
                        .emissive_texture()
                        .map_or(UvChannel::Uv0, |i| channel(i.tex_coord())),
                    metallic_roughness_channel: pbr
                        .metallic_roughness_texture()
                        .map_or(UvChannel::Uv0, |i| channel(i.tex_coord())),
                    normal_map_channel: m
                        .normal_texture()
                        .map_or(UvChannel::Uv0, |i| channel(i.tex_coord())),
                    occlusion_channel: m
                        .occlusion_texture()
                        .map_or(UvChannel::Uv0, |i| channel(i.tex_coord())),
                    ..Material::default()
                };
                let mesh = if material.normal_map_texture.is_some() && data.tangents.is_empty() {
                    self.add_generated_mesh(data)
                } else {
                    self.meshes.push(data);
                    self.meshes.len() - 1
                };
                out.push(Primitive {
                    mesh,
                    material,
                    node_transform: transform,
                });
            }
        }
        out
    }

    /// Poses a glTF file's first skin: each named joint turns by its rotation on top of its rest
    /// rotation, and every joint's transform follows from the node hierarchy (the skinned mesh
    /// sits at the scene root, so these are relative to it). Returns the index into
    /// [`Assets::skins`].
    pub fn load_skin(&mut self, path: &str, pose: &[(&str, Quat)]) -> usize {
        let GltfFile { doc, buffers, .. } = GltfFile::read(path);
        let skin = doc.skins().next().expect("a glTF skin");
        let mut global = vec![Mat4::IDENTITY; doc.nodes().len()];
        let scene = doc.default_scene().expect("glTF default scene");
        let mut stack: Vec<(gltf::Node, Mat4)> =
            scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        while let Some((node, parent)) = stack.pop() {
            let (t, r, s) = node.transform().decomposed();
            let mut rotation = Quat::from_array(r);
            if let Some((_, q)) = pose.iter().find(|(name, _)| Some(*name) == node.name()) {
                rotation *= *q;
            }
            let local = Mat4::from_scale_rotation_translation(s.into(), rotation, t.into());
            let transform = parent * local;
            global[node.index()] = transform;
            stack.extend(node.children().map(|c| (c, transform)));
        }
        for (name, _) in pose {
            assert!(
                skin.joints().any(|j| j.name() == Some(*name)),
                "{path}: no joint {name}"
            );
        }
        let inverse_bindposes = skin
            .reader(|b| Some(&buffers[b.index()][..]))
            .read_inverse_bind_matrices()
            .expect("inverse bind matrices")
            .map(|m| Mat4::from_cols_array_2d(&m))
            .collect();
        self.skins.push(Skin {
            model_from_joint: skin.joints().map(|j| global[j.index()]).collect(),
            inverse_bindposes,
        });
        self.skins.len() - 1
    }

    /// An image under `assets/` as a texture with a box-filtered mip chain, as `load_gltf` reads
    /// a glTF's images, sampled by `sampler`; its index into [`Assets::textures`].
    pub fn load_texture(&mut self, path: &str, srgb: bool, sampler: Sampler) -> usize {
        let image = decode(&asset(path), path);
        self.textures.push(texture_data(&image, srgb, sampler));
        self.textures.len() - 1
    }

    /// A texture from RGBA8 texels made in code, with the same mip chain as a loaded one.
    pub fn add_rgba(
        &mut self,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        srgb: bool,
        sampler: Sampler,
    ) -> usize {
        let image = image::RgbaImage::from_raw(width, height, rgba).expect("width × height × 4");
        self.textures.push(texture_data(
            &image::DynamicImage::ImageRgba8(image),
            srgb,
            sampler,
        ));
        self.textures.len() - 1
    }
}

/// Bevy's glTF loader sampler mapping (`texture_sampler`).
fn sampler(s: &gltf::texture::Sampler) -> Sampler {
    use gltf::texture::{MagFilter, MinFilter, WrappingMode};
    let address = |w: WrappingMode| match w {
        WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        WrappingMode::Repeat => wgpu::AddressMode::Repeat,
    };
    let mut out = Sampler {
        address_mode_u: address(s.wrap_s()),
        address_mode_v: address(s.wrap_t()),
        ..Sampler::default()
    };
    if let Some(f) = s.mag_filter() {
        out.mag_filter = match f {
            MagFilter::Nearest => wgpu::FilterMode::Nearest,
            MagFilter::Linear => wgpu::FilterMode::Linear,
        };
    }
    if let Some(f) = s.min_filter() {
        use MinFilter::*;
        out.min_filter = match f {
            Nearest | NearestMipmapNearest | NearestMipmapLinear => wgpu::FilterMode::Nearest,
            Linear | LinearMipmapNearest | LinearMipmapLinear => wgpu::FilterMode::Linear,
        };
        out.mipmap_filter = match f {
            Nearest | Linear | NearestMipmapNearest | LinearMipmapNearest => {
                wgpu::MipmapFilterMode::Nearest
            }
            NearestMipmapLinear | LinearMipmapLinear => wgpu::MipmapFilterMode::Linear,
        };
    }
    out
}

/// A glTF image file's pixels, decoded as the gltf crate's importer decodes them.
fn decode(bytes: &[u8], path: &str) -> image::DynamicImage {
    image::load_from_memory(bytes).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// RGBA8 texels with a mip chain down to 1×1, each level a 2×2 box filter of the one above.
fn texture_data(image: &image::DynamicImage, srgb: bool, sampler: Sampler) -> TextureData {
    use image::DynamicImage::*;
    // The 8-bit layouts the gltf crate's importer keeps (`gltf::image::Format`).
    let channels = match image {
        ImageLuma8(_) => 1,
        ImageLumaA8(_) => 2,
        ImageRgb8(_) => 3,
        ImageRgba8(_) => 4,
        f => panic!("unsupported glTF image format {:?}", f.color()),
    };
    let rgba: Vec<u8> = image
        .as_bytes()
        .chunks(channels)
        .flat_map(|p| match channels {
            1 => [p[0], p[0], p[0], 255],
            2 => [p[0], p[1], 0, 255],
            3 => [p[0], p[1], p[2], 255],
            _ => [p[0], p[1], p[2], p[3]],
        })
        .collect();
    let (mut w, mut h) = (image.width(), image.height());
    let mut levels = vec![rgba];
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().unwrap();
        let mut next = Vec::with_capacity((nw * nh * 4) as usize);
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (2 * x + dx).min(w - 1);
                        let sy = (2 * y + dy).min(h - 1);
                        sum += u32::from(prev[((sy * w + sx) * 4 + c) as usize]);
                    }
                    next.push(((sum + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    TextureData {
        width: image.width(),
        height: image.height(),
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler,
    }
}

/// Uploads a scenario's data and objects into a new `World`: each texture, mesh, shape and
/// distinct material once (the Bevy side shares its handles the same way). Also returns the
/// textures' handles, in [`Assets::textures`] order.
pub fn upload(
    renderer: &Renderer,
    assets: &Assets,
    objects: &[MeshInstance],
) -> (World, Vec<Instance>, Vec<TextureId>) {
    let mut world = World::new(renderer);
    let (instances, textures) = fill(&mut world, assets, objects);
    (world, instances, textures)
}

/// [`upload`] into `world`, which may be mirrored (the three.js side, #551): the same calls for
/// both drawers. Returns the listed instances and the textures' handles.
pub fn fill(
    world: &mut World,
    assets: &Assets,
    objects: &[MeshInstance],
) -> (Vec<Instance>, Vec<TextureId>) {
    let textures: Vec<TextureId> = assets
        .textures
        .iter()
        .map(|t| world.add_texture(t))
        .collect();
    let meshes: Vec<_> = assets.meshes.iter().map(|m| world.add_mesh(m)).collect();
    let skins: Vec<_> = assets
        .skins
        .iter()
        .map(|s| world.add_skin(&s.palette()))
        .collect();
    for volume in &assets.irradiance_volumes {
        world.add_irradiance_volume(volume);
    }
    let mut shapes = HashMap::new();
    let mut materials = HashMap::new();
    let instances = objects
        .iter()
        .map(|o| Instance {
            mesh: match o.geometry {
                Geometry::Mesh(i) => meshes[i],
                Geometry::Shape(s) => *shapes
                    .entry(format!("{s:?}"))
                    .or_insert_with(|| world.add_mesh(&MeshData::shape(s))),
            },
            material: *materials
                .entry(format!("{:?}", o.material))
                .or_insert_with(|| world.add_material(&o.material.engine(&textures))),
            world_from_local: o.transform(),
            skin: o.skin.map(|i| skins[i]),
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        })
        .collect();
    (instances, textures)
}

/// An image on one of a scenario's overlay quads (Bevy `ImageNode` with a `rect`): the quad by
/// its index in `Scene::overlay`, the texture by its index in [`Assets::textures`], and the part
/// shown in normalised texture coordinates.
#[derive(Clone, Copy, Debug)]
pub struct OverlayImageRef {
    pub quad: usize,
    pub texture: usize,
    pub uv_min: Vec2,
    pub uv_max: Vec2,
}

/// `scene` as render-engine draws it: the overlay images resolved to the uploaded `textures`
/// ([`upload`]). Borrowed as it is when the scenario has none.
pub fn engine_scene<'a>(
    scene: &'a Scene,
    assets: &Assets,
    textures: &[TextureId],
) -> std::borrow::Cow<'a, Scene> {
    if assets.overlay_images.is_empty() {
        return std::borrow::Cow::Borrowed(scene);
    }
    let mut scene = scene.clone();
    for image in &assets.overlay_images {
        scene.overlay[image.quad].image = Some(OverlayImage {
            texture: textures[image.texture],
            uv_min: image.uv_min,
            uv_max: image.uv_max,
        });
    }
    std::borrow::Cow::Owned(scene)
}

/// A glTF `texCoord` as the UV set it names (#337; Bevy's loader: 0 and 1, others unsupported).
fn channel(tex_coord: u32) -> UvChannel {
    match tex_coord {
        0 => UvChannel::Uv0,
        1 => UvChannel::Uv1,
        n => panic!("TEXCOORD_{n}: only the first two UV sets are supported"),
    }
}
