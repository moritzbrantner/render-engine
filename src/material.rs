//! Textures and metallic-roughness materials (Bevy `Image` and `StandardMaterial`), uploaded once
//! into a [`World`](crate::world::World) and referenced by handle.

use crate::world::TextureId;
use glam::{Vec2, Vec3, Vec4};

/// Texels of a 2D texture with its mip chain and sampler (Bevy `Image`).
#[derive(Clone)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    /// `Rgba8UnormSrgb` for colour (base colour, emissive), `Rgba8Unorm` for data (normal maps,
    /// metallic-roughness, occlusion), as glTF prescribes; any filterable format works.
    pub format: wgpu::TextureFormat,
    /// Level 0 first; each level is half the size of the previous one. One level means no
    /// mipmaps: the engine never generates them.
    pub levels: Vec<Vec<u8>>,
    pub sampler: Sampler,
}

impl std::fmt::Debug for TextureData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureData")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("mip_levels", &self.levels.len())
            .field("sampler", &self.sampler)
            .finish()
    }
}

/// How a texture is sampled (glTF `sampler`, Bevy `ImageSamplerDescriptor`). The default is
/// glTF's (repeat, trilinear) at the world's anisotropy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    pub address_mode_u: wgpu::AddressMode,
    pub address_mode_v: wgpu::AddressMode,
    pub mag_filter: wgpu::FilterMode,
    pub min_filter: wgpu::FilterMode,
    pub mipmap_filter: wgpu::MipmapFilterMode,
    /// Most texels averaged along a pixel's footprint, 1 to 16 (wgpu's and Bevy's
    /// `anisotropy_clamp`; #262): textures seen at grazing angles, ground above all, stay sharp
    /// towards the horizon instead of blurring into their mean. `None`, the default, follows the
    /// world's level ([`World::set_texture_anisotropy`](crate::world::World::set_texture_anisotropy):
    /// 1 until the consumer sets one, for instance from its quality profile with
    /// [`ResolvedQuality::apply_textures`](crate::quality::ResolvedQuality::apply_textures));
    /// `Some` overrides it for this texture. Anisotropy needs linear filters: with any `Nearest`
    /// filter the texture samples at 1, as on a device without anisotropic filtering
    /// ([`Capabilities::max_anisotropy`](crate::quality::Capabilities::max_anisotropy)).
    pub anisotropy_clamp: Option<u16>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: None,
        }
    }
}

impl Sampler {
    /// The anisotropy the sampler is created with under the world's `level`: its own or the
    /// world's, within 1 to 16, and 1 unless every filter is linear (wgpu's rule).
    pub fn anisotropy(&self, level: u16) -> u16 {
        let linear = self.mag_filter == wgpu::FilterMode::Linear
            && self.min_filter == wgpu::FilterMode::Linear
            && self.mipmap_filter == wgpu::MipmapFilterMode::Linear;
        if linear {
            self.anisotropy_clamp.unwrap_or(level).clamp(1, 16)
        } else {
            1
        }
    }

    /// The wgpu descriptor at the world's anisotropy `level`.
    pub fn descriptor(&self, level: u16) -> wgpu::SamplerDescriptor<'static> {
        wgpu::SamplerDescriptor {
            label: Some("material texture"),
            address_mode_u: self.address_mode_u,
            address_mode_v: self.address_mode_v,
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
            mipmap_filter: self.mipmap_filter,
            anisotropy_clamp: self.anisotropy(level),
            ..Default::default()
        }
    }
}

/// How a material's alpha is used (Bevy `AlphaMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlphaMode {
    /// Alpha is ignored.
    #[default]
    Opaque,
    /// Fragments with alpha below the cutoff are discarded, the rest are opaque; shadows are cut
    /// out the same way (glTF `MASK` with `alphaCutoff`).
    Mask(f32),
    /// Blended over what is behind (straight alpha), drawn after the opaque geometry from back to
    /// front by instance origin, without depth writes. Casts shadows at the material's
    /// `blend_shadow_alpha_cutoff` (default 0.05, like Bevy).
    Blend,
    /// Alpha-to-coverage under the main pass's 4× MSAA (#276; Bevy `AlphaToCoverage`): the alpha,
    /// sharpened around 0.5 by its screen-space derivative (Golus 2017), sets how many of a
    /// pixel's samples the fragment covers, so leaf and grass edges are anti-aliased instead of
    /// hard and shimmering; drawn with the masked ones, depth written. Shadows and the SSAO
    /// prepass cut out below 0.05 like Bevy's; single-sampled passes (the water reflections)
    /// cut out at 0.5, as Bevy does without MSAA.
    AlphaToCoverage,
}

/// Moves the depth a material's fragments are tested (and written) with, without moving the
/// surface (#598): WebGPU's `DepthBiasState`, three's `polygonOffset`. Positive values are
/// nearer to the camera, as Bevy's `depth_bias`, whichever way the depth buffer runs.
///
/// The depth moves by `constant` × the depth format's smallest step plus `slope_scale` × the
/// triangle's steepest change of depth per pixel. The step of the engine's reverse-Z float depth
/// is relative, about a ten-millionth of the view distance; the slope term is about `slope_scale`
/// pixels on screen at every distance, so a decal never shows through what stands on it by more.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    pub constant: i32,
    /// Finite.
    pub slope_scale: f32,
}

impl DepthBias {
    /// The surface's own depth.
    pub const NONE: Self = Self {
        constant: 0,
        slope_scale: 0.0,
    };

    /// A surface lying on the one it is drawn over: roads, tracks, puddles, leaf drifts.
    pub const DECAL: Self = Self {
        constant: 32,
        slope_scale: 1.0,
    };
}

/// A metallic-roughness PBR material (Bevy `StandardMaterial`, the subset glTF core uses). Every
/// texture factor multiplies its texture; textures sample `TEXCOORD_0` unless their [`UvChannel`]
/// says `TEXCOORD_1` (#337). The defaults are Bevy's.
#[derive(Clone, Copy, Debug)]
pub struct StandardMaterial {
    /// Linear RGBA (glTF `baseColorFactor`).
    pub base_color: Vec4,
    /// sRGB colour texture; alpha feeds the [`AlphaMode`].
    pub base_color_texture: Option<TextureId>,
    /// The UV set `base_color_texture` is read at (#337, Bevy `base_color_channel`).
    pub base_color_channel: UvChannel,
    /// Linear RGB radiance in cd/m², exposed with the frame (glTF `emissiveFactor` ×
    /// `KHR_materials_emissive_strength`).
    pub emissive: Vec3,
    pub emissive_texture: Option<TextureId>,
    /// The UV set `emissive_texture` is read at (#337).
    pub emissive_channel: UvChannel,
    pub metallic: f32,
    pub perceptual_roughness: f32,
    /// Green channel scales roughness, blue scales metallic (glTF).
    pub metallic_roughness_texture: Option<TextureId>,
    /// The UV set `metallic_roughness_texture` is read at (#337).
    pub metallic_roughness_channel: UvChannel,
    /// Dielectric specular reflectance, 0.5 = 4% F0.
    pub reflectance: f32,
    /// Normal map, in `normal_map_space`: tangent space (OpenGL convention, +Y up) along the
    /// mesh's tangents, or object space (#329).
    pub normal_map_texture: Option<TextureId>,
    /// How `normal_map_texture` encodes its normals (#329).
    pub normal_map_space: NormalMapSpace,
    /// The UV set `normal_map_texture` is read at (#337). An object-space map on
    /// [`UvChannel::Uv1`] is the baked case: it needs no tangents. A tangent-space map there
    /// turns along the mesh's tangents, which follow `TEXCOORD_0` (as Bevy's do): right only
    /// where the second set runs the same way as the first.
    pub normal_map_channel: UvChannel,
    /// Red channel darkens ambient and environment diffuse light.
    pub occlusion_texture: Option<TextureId>,
    /// The UV set `occlusion_texture` is read at (#337).
    pub occlusion_channel: UvChannel,
    /// More use of `occlusion_texture` (#373; `None`, the default, shades as Bevy): direct light
    /// darkened in its cavities by the light's angle, and environment reflections occluded by it
    /// too. For opaque stone, timber and ground with a baked occlusion map.
    pub baked_occlusion: Option<BakedOcclusion>,
    /// Parallax mapping's depth map (#362, Bevy `depth_map`): a linear greyscale height field
    /// in its red channel, white deepest and black the surface, as data. The fragment's UVs move
    /// along the view ray through it (in the mesh's tangent frame, so the mesh needs tangents) so
    /// the relief occludes itself; silhouettes and depth stay the mesh's (the depth moves with
    /// [`parallax_depth_offset`](Self::parallax_depth_offset)). See [`ParallaxMappingMethod`].
    pub depth_map: Option<TextureId>,
    /// The UV set `depth_map` is read and marched at (#337). The other set's textures move by the
    /// same shift on the surface, through the two sets' screen-space gradients.
    pub depth_map_channel: UvChannel,
    /// How deep the depth map's white lies, in UV units of its set (Bevy
    /// `parallax_depth_scale`, default 0.1: a tenth of one repeat).
    pub parallax_depth_scale: f32,
    /// How the march refines its last layer (Bevy `parallax_mapping_method`).
    pub parallax_mapping_method: ParallaxMappingMethod,
    /// How many layers the march splits the depth into, seen edge-on; one seen head-on (Bevy
    /// `max_parallax_layer_count`, default 16). The depth map is read about once per layer.
    pub max_parallax_layer_count: f32,
    /// Fewer layers and less depth with distance from the camera, none past a distance (#362;
    /// `None`, the default, marches as Bevy at every distance).
    pub parallax_fade: Option<ParallaxFade>,
    /// Pixel depth offset (#382; beyond Bevy, `false` by default): the fragment's depth moves
    /// along the view ray to where it met the depth map, so where other geometry meets the
    /// surface, the intersection, the SSAO and the depth the water, light shafts and temporal
    /// anti-aliasing read follow the relief, not the mesh. Shading, shadows (cast and received)
    /// and silhouettes stay the mesh's. With a `depth_map`, on opaque and masked materials
    /// (blended ones write no depth); writing the depth costs those draws early depth testing,
    /// and masked ones the masked depth prepass (#327): they are cut out and shaded at once, in
    /// its shading part.
    pub parallax_depth_offset: bool,
    pub alpha_mode: AlphaMode,
    /// Shadow-only discard threshold for [`AlphaMode::Blend`]. Defaults to Bevy's 0.05.
    /// Set to 1.0 for translucent water that receives light/shadows without casting an
    /// opaque silhouette. Does not change main-pass blending or opaque/masked shadows.
    pub blend_shadow_alpha_cutoff: f32,
    /// Draws the surface over others it lies on without z-fighting (#598, Bevy `depth_bias`;
    /// [`DepthBias::NONE`] by default): [`DepthBias::DECAL`] for a decal coplanar with the ground.
    /// In the main pass and the water reflections, with every [`AlphaMode`]; shadows, the SSAO
    /// prepass and the order blended draws are sorted in stay the mesh's. Each distinct bias
    /// compiles pipelines of its own, so give materials a few shared values.
    pub depth_bias: DepthBias,
    /// Draws back faces too, with the normal flipped (glTF `doubleSided`; Bevy `double_sided`
    /// with `cull_mode: None`). [`Self::back_face_normals`] says how a back face's normal
    /// differs from its front's.
    pub double_sided: bool,
    /// How a [`Self::double_sided`] material's back faces shade (#278): flipped like Bevy (the
    /// default), with the authored normal kept (foliage cards whose normals point up or out of
    /// the plant), or mirrored through the face. Ignored on single-sided materials.
    pub back_face_normals: BackFaceNormals,
    /// Outputs the base colour as is, without lighting or exposure (glTF `KHR_materials_unlit`).
    pub unlit: bool,
    /// Ages the material from a wear mask (#215; `None`, the default, draws it exactly as
    /// without).
    pub wear: Option<Wear>,
    /// How its textures are mapped and tiled (#263; `None`, the default, samples every map once
    /// at `TEXCOORD_0`, exactly as without): world-space mapping, stochastic hex tiling and macro
    /// variation that break up a ground texture's visible repeat.
    pub sampling: Option<Sampling>,
    /// Widens the specular lobe where the shading normal varies within a pixel (#264; `None`, the
    /// default, shades as without): normal-mapped ground, rock and bark seen at a distance stop
    /// sparkling and shimmering as the camera moves.
    pub specular_anti_aliasing: Option<SpecularAntiAliasing>,
    /// Moves its vertices in the viewport's wind (#273; `None`, the default, draws it still,
    /// exactly as without): grass, bushes and canopies, in every pass so shadows and ambient
    /// occlusion move along. Ignored on water materials.
    pub wind: Option<crate::wind::FoliageWind>,
    /// Light through thin leaves and grass (#274; `None`, the default, shades as without):
    /// backlit foliage glows instead of reading as dark cut-outs.
    pub translucency: Option<Translucency>,
    /// Fades alpha-masked and alpha-to-coverage cards out as they turn edge-on to the camera
    /// (#299; `None`, the default, draws them whole): leaf and grass cards then never show as
    /// hard slivers and lines.
    pub card_fade: Option<CardFade>,
    /// A second, tiling normal map over the shading normal for fine relief up close (#314;
    /// `None`, the default, shades as without): bark grain, stone pitting and ground grit from
    /// the shader rather than from geometry or albedo speckle.
    pub detail_normal: Option<DetailNormal>,
    /// Moss on up-facing surfaces (#314; `None`, the default, shades as without).
    pub moss: Option<Moss>,
    /// Wet surfaces: darker albedo, smoother (#314; `None`, the default, shades as without).
    pub wetness: Option<Wetness>,
    /// The mask [`Moss`] and [`Wetness`] read with [`SurfaceMask::Texture`] (#314), as data
    /// (`Rgba8Unorm`), sampled at `surface_mask_channel`; one texture whose channels the two
    /// share.
    pub surface_mask_texture: Option<TextureId>,
    /// The UV set `surface_mask_texture` is read at (#337): a mask baked from the source mesh
    /// (cavities, crevices) on [`UvChannel::Uv1`].
    pub surface_mask_channel: UvChannel,
    /// The crown a tree's or bush's leaves fill (#342; `None`, the default, shades as without):
    /// they shade as one soft mass with a lit and a shaded side, a dark interior, a sheen in the
    /// sun and a rim that glows against a low sun, rather than as many separate sheets. Ignored
    /// on water materials.
    pub foliage_volume: Option<FoliageVolume>,
    /// An octahedral impostor (#388; `None`, the default, draws the mesh as it is): the mesh is
    /// [`OctahedralImpostor::card`](crate::impostor::OctahedralImpostor::card), drawn per instance
    /// as a card facing the camera that shows the atlas's views blended (`base_color_texture`
    /// the albedo and coverage, `normal_map_texture` the normals in the mesh's frame and the
    /// depth, `metallic_roughness_texture` the translucency and roughness), cut out like a masked
    /// material (an opaque or blended one at 0.5) and shaded at the surface the depth gives. See
    /// [`crate::impostor`]. Not on water or skinned meshes.
    pub impostor: Option<crate::impostor::OctahedralImpostor>,
    /// Blends a library of tiling layers by masks instead of reading the material's own maps (#393;
    /// `None`, the default, shades as without): scatter-scale rock and ground from asset-tooling's
    /// layered kits, without UVs or tangents. See [`crate::layered`]. The layers' textures take
    /// the material's texture slots, so a layered material reads none of its own maps (base colour,
    /// emissive, metallic-roughness, occlusion, normal map, wear, depth map) and no
    /// [`Sampling`]; `base_color` and the vertex colour still tint it, `metallic` and
    /// `reflectance` hold, its layers set the roughness. Detail normals (world-mapped by the base
    /// layer's tile), moss and wetness (#314) apply on top, the detail normal in a slot of its own
    /// beside the layers' normal maps (every layer's normal map is read, #399). Ignored on water
    /// materials and impostors (#388). How it composes with the other features:
    /// [`crate::features`].
    pub layered: Option<crate::layered::LayeredSurface>,
}

/// The UV set a texture is read at (#337; Bevy `UvChannel`, glTF `textureInfo.texCoord`): so a
/// map baked onto a mesh's unique second UVs (normal, occlusion) sits beside colour textures
/// that tile on its first.
///
/// A mesh without [`MeshData::uvs_1`](crate::mesh::MeshData::uvs_1) reads `TEXCOORD_0` for
/// both, as Bevy does. A material's [`Sampling`] maps only its textures on [`UvChannel::Uv0`]:
/// those on `Uv1` are baked to one place and read there as they are, under world mapping and
/// hex tiling alike. The wear mask and the detail normal tile with `TEXCOORD_0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UvChannel {
    /// `TEXCOORD_0` ([`MeshData::uvs`](crate::mesh::MeshData::uvs)).
    #[default]
    Uv0,
    /// `TEXCOORD_1` ([`MeshData::uvs_1`](crate::mesh::MeshData::uvs_1)).
    Uv1,
}

/// A crown's volume (#342): the ellipsoid a tree's or bush's leaves fill, in the mesh's own frame
/// (so it moves, turns and scales with each instance), and how it shades the leaves in it.
///
/// - **Crown normals.** The shading normal leans towards the ellipsoid's normal at the fragment,
///   by a share that grows with the distance from the camera (from `near_share` at the camera to
///   `far_share` at `far` metres): far crowns light as one mass, near leaves keep more of their
///   own lean. A normal map's slopes stay on top as detail; back faces take the same crown normal
///   (it is the crown's, whichever face is seen).
/// - **Interior shade.** The indirect light (sky, environment and ambient, in front and through
///   the leaves) falls off with the depth into the ellipsoid, to `1 − interior_shade` at its
///   centre, on top of any occlusion the kit bakes.
/// - **Sunlight through the crown.** The sun's path to the fragment through the ellipsoid, in
///   radii, sets an optical depth `density × path`: the leaves' transmitted light
///   ([`Translucency`]) falls off by it, so against a low sun the crown's rim glows and its core
///   stays dark, and the sunlit front by its `self_shadow` share, which softens the sun deep in
///   the crown and on its far side on top of the shadow maps.
/// - **Leaf sheen.** A broad specular lobe of the sun (`sheen`, a linear RGB reflectance, with its
///   own `sheen_roughness`) on the crown's normal, tinted by the leaf's hue (its base colour over its
///   largest channel): a crown's sunlit side takes the soft highlight of many waxy leaves facing
///   roughly the same way, green-gold rather than grey.
///
/// Fit one per kit piece from its leaves' bounds ([`FoliageVolume::from_bounds`]). Only the sun
/// is shaded through the crown and only it gives a sheen; point, spot and moon light reach the
/// leaves as without. The SSAO prepass writes the crown-blended normal. Not Bevy's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageVolume {
    /// The ellipsoid's centre in the mesh's frame (m).
    pub centre: Vec3,
    /// Its half-axes along the mesh's x, y and z (m, above zero).
    pub radii: Vec3,
    /// The share of the crown's normal in the shading normal at the camera, 0 to 1.
    pub near_share: f32,
    /// Its share from `far` metres on, 0 to 1.
    pub far_share: f32,
    /// The distance (m) at which the share reaches `far_share` (smoothly from the camera).
    pub far: f32,
    /// The share of the indirect light lost at the ellipsoid's centre, 0 to 1; none at its shell.
    pub interior_shade: f32,
    /// The sunlight's optical depth per radius of crown it crosses (0 lets it through).
    pub density: f32,
    /// The share of that optical depth the sunlit front takes, 0 to 1 (the transmitted light
    /// takes all of it).
    pub self_shadow: f32,
    /// The leaf sheen's reflectance, linear RGB, times the leaf's hue (zero: none).
    pub sheen: Vec3,
    /// The leaf sheen's perceptual roughness.
    pub sheen_roughness: f32,
}

impl FoliageVolume {
    /// A broadleaf or conifer crown with its ellipsoid centred at `centre` with half-axes `radii`
    /// (mesh frame, m), as the vegetation benchmark tunes it (#342): crown normals from 0.15 at
    /// the camera (near leaves keep their own lean) to 0.9 from 40 m, interior shade to half, an
    /// optical depth of 1.6 per radius (a crown's core seen against the sun lets about 5 % of its
    /// transmitted light through, its rim most of it), 0.15 of it on the sunlit front (the shadow
    /// maps carry the rest), and a faint pale green sheen.
    pub const fn crown(centre: Vec3, radii: Vec3) -> Self {
        Self {
            centre,
            radii,
            near_share: 0.15,
            far_share: 0.9,
            far: 40.0,
            interior_shade: 0.5,
            density: 1.6,
            self_shadow: 0.15,
            sheen: Vec3::new(0.0175, 0.02, 0.0125),
            sheen_roughness: 0.55,
        }
    }

    /// [`FoliageVolume::crown`] for the ellipsoid inscribed in the box `min`..`max` (mesh frame):
    /// a kit piece's leaves' bounds.
    pub fn from_bounds(min: Vec3, max: Vec3) -> Self {
        Self::crown(
            (min + max) * 0.5,
            ((max - min) * 0.5).max(Vec3::splat(1e-3)),
        )
    }

    /// A point `local` in the mesh's frame in the ellipsoid's unit sphere.
    fn unit(&self, local: Vec3) -> Vec3 {
        (local - self.centre) / self.radii.max(Vec3::splat(1e-3))
    }

    /// The crown's outward normal at `local` in the mesh's frame (not normalised: the ellipsoid's
    /// gradient; to the world through the instance's normal matrix): the reference of `lit.wgsl`'s
    /// `foliage_volume_normal`.
    pub fn gradient(&self, local: Vec3) -> Vec3 {
        self.unit(local) / self.radii.max(Vec3::splat(1e-3))
    }

    /// How deep `local` lies in the ellipsoid, 0 at its shell (and outside) to 1 at its centre.
    pub fn depth(&self, local: Vec3) -> f32 {
        (1.0 - self.unit(local).length()).clamp(0.0, 1.0)
    }

    /// The crown's normal share at `local` (mesh frame) seen from `distance` metres: from
    /// `near_share` at the camera to `far_share` at `far`, fading out beyond the shell (from 1.2
    /// to 1.8 radii), so a trunk below the crown keeps its own normals.
    pub fn share(&self, distance: f32, local: Vec3) -> f32 {
        let s = smoothstep(0.0, self.far, distance);
        let share = self.near_share + (self.far_share - self.near_share) * s;
        share * (1.0 - smoothstep(1.2, 1.8, self.unit(local).length()))
    }

    /// The share of the indirect light the crown's interior takes at `local` (mesh frame).
    pub fn interior(&self, local: Vec3) -> f32 {
        self.interior_shade * self.depth(local)
    }

    /// How far (in radii of the ellipsoid along the way) light from `towards_light` (a direction
    /// in the mesh's frame) crosses the crown before it reaches `local`: from the ellipsoid's
    /// shell on the light's side to `local` inside it, or across it for a point outside whose way
    /// to the light passes through. The reference of `lit.wgsl`'s `foliage_volume_path`.
    pub fn light_path(&self, local: Vec3, towards_light: Vec3) -> f32 {
        let q = self.unit(local);
        let d = towards_light / self.radii.max(Vec3::splat(1e-3));
        let length = d.length();
        if length <= 0.0 {
            return 0.0;
        }
        let d = d / length;
        let b = q.dot(d);
        let c = q.dot(q) - 1.0;
        let disc = b * b - c;
        if disc <= 0.0 {
            return 0.0;
        }
        let root = disc.sqrt();
        let (t0, t1) = (-b - root, -b + root);
        (t1 - t0.max(0.0)).max(0.0)
    }
}

/// WGSL's `smoothstep` (0 below `e0`, 1 from `e1`).
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 <= e0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A tiling detail normal map (#314): a tangent-space normal map (OpenGL convention, +Y up,
/// `Rgba8Unorm`, repeating) blended over the material's shading normal (its normal map's or the
/// vertex normal) by adding its slopes (a UDN blend), fading out with distance so far surfaces
/// pay no visible cost and do not shimmer. It is read where the material's other maps are:
/// `TEXCOORD_0` × `uv_scale` along the mesh's tangents (or, on a mesh without, a frame from the
/// UVs' screen derivatives), or a world-mapped [`Sampling`]'s planar or triplanar projections ×
/// `uv_scale`, without hex tiling. The SSAO prepass keeps the normal without it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetailNormal {
    pub texture: TextureId,
    /// Repeats of the detail map per repeat of the material's own maps (per UV unit, or per
    /// world-mapped tile).
    pub uv_scale: f32,
    /// Scales the detail's slopes: 0 none, 1 as authored.
    pub strength: f32,
    /// Distance from the camera (m) at which the detail starts to fade.
    pub fade_start: f32,
    /// Distance (m) beyond which it is gone and not sampled.
    pub fade_end: f32,
}

impl DetailNormal {
    /// A detail map repeating `uv_scale` times per base repeat at full strength, fading out
    /// between 8 and 24 m.
    pub fn new(texture: TextureId, uv_scale: f32) -> Self {
        Self {
            texture,
            uv_scale,
            strength: 1.0,
            fade_start: 8.0,
            fade_end: 24.0,
        }
    }

    /// Tiling bark relief on trees (#347): stronger than the set recommends, and fading from
    /// 15 to 40 m, since trees are seen from farther than the ground the set's 8–24 m fade is
    /// for.
    pub fn bark(texture: TextureId, uv_scale: f32) -> Self {
        Self {
            strength: 2.5,
            fade_start: 15.0,
            fade_end: 40.0,
            ..Self::new(texture, uv_scale)
        }
    }
}

/// Where a moss or wetness mask comes from (#314): its value scales the effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceMask {
    /// No mask: 1 everywhere.
    #[default]
    None,
    /// A channel of the material's [`StandardMaterial::surface_mask_texture`] (1 without one).
    Texture(Channel),
    /// A channel of the vertex colour (which also tints the base colour, alpha aside).
    VertexColor(Channel),
}

/// A colour channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Channel {
    #[default]
    R,
    G,
    B,
    A,
}

impl SurfaceMask {
    /// The shader's source (`lit.wgsl`'s `surface_mask`): 0 none, 1–4 the texture's R–A, 5–8 the
    /// vertex colour's.
    pub(crate) fn index(self, texture: bool) -> u32 {
        match self {
            Self::None => 0,
            Self::Texture(_) if !texture => 0,
            Self::Texture(c) => 1 + c as u32,
            Self::VertexColor(c) => 5 + c as u32,
        }
    }
}

/// Moss (#314) where the shading normal faces up (world +Y, after the material's normal map):
/// none while its up component is below `facing − softness`, all of `amount` above
/// `facing + softness`, times the mask. Moss replaces the base colour and roughness, is not
/// metallic, and smooths the relief under it by `flatten` (the normal map towards the vertex
/// normal, the detail normal away).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moss {
    /// Linear RGB albedo.
    pub color: Vec3,
    pub perceptual_roughness: f32,
    /// How much of the up-facing surface it covers, in [0, 1].
    pub amount: f32,
    /// The up component (cosine of the slope) around which moss starts, in [0, 1].
    pub facing: f32,
    /// Half the width of the transition, in up component.
    pub softness: f32,
    /// How much it smooths the relief under it, in [0, 1].
    pub flatten: f32,
    pub mask: SurfaceMask,
}

impl Moss {
    /// Damp forest moss: a muted olive green on tops and gentle slopes.
    pub const FOREST: Self = Self {
        color: Vec3::new(0.08, 0.12, 0.03),
        perceptual_roughness: 0.9,
        amount: 1.0,
        facing: 0.65,
        softness: 0.15,
        flatten: 0.6,
        mask: SurfaceMask::None,
    };
    /// Moss on bark (#347): [`Moss::FOREST`] on the tops of limbs and on the root flare, a
    /// little thinner and down to steeper slopes.
    pub const BARK: Self = Self {
        amount: 0.7,
        facing: 0.55,
        softness: 0.2,
        ..Self::FOREST
    };
    /// Dry lichen: a pale grey-green, patchier (pair with a mask).
    pub const LICHEN: Self = Self {
        color: Vec3::new(0.25, 0.27, 0.18),
        perceptual_roughness: 0.85,
        amount: 1.0,
        facing: 0.5,
        softness: 0.2,
        flatten: 0.3,
        mask: SurfaceMask::None,
    };
}

impl Default for Moss {
    fn default() -> Self {
        Self::FOREST
    }
}

/// A wet surface (#314; Lagarde 2013, "Water drop 2b"): its albedo darkened by `darkening`
/// and its roughness lowered towards `perceptual_roughness` (never raised), by
/// `amount` × the mask × the height term: full below `height.level`, none `height.fade`
/// metres above (a shore line). A rain can raise `amount` on the materials it wets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wetness {
    /// In [0, 1].
    pub amount: f32,
    /// How much darker the albedo gets when fully wet, in [0, 1].
    pub darkening: f32,
    /// The roughness of the fully wet surface.
    pub perceptual_roughness: f32,
    pub mask: SurfaceMask,
    /// Wet below a world height only (`None`: everywhere).
    pub height: Option<WetHeight>,
}

/// Wetness by height (#314): full at and below `level` (world y, m), none `fade` metres above.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetHeight {
    pub level: f32,
    pub fade: f32,
}

impl Wetness {
    /// Rain-soaked stone, bark or ground.
    pub const SOAKED: Self = Self {
        amount: 1.0,
        darkening: 0.45,
        perceptual_roughness: 0.15,
        mask: SurfaceMask::None,
        height: None,
    };
}

impl Default for Wetness {
    fn default() -> Self {
        Self::SOAKED
    }
}

/// The edge-on card fade (#299, kodiakwhale's view-angle fade for foliage cards): a cut-out
/// card keeps all of its coverage while the cosine between its face and the view is above
/// `start`, and none of it below `end`, smoothly between. The face is the triangle's own
/// (from screen derivatives), not the authored normal, which foliage kits bend out of the
/// crown. Masked cards erode (their alpha is scaled before the cut-off); alpha-to-coverage
/// cards drop samples. The camera's passes only: shadows are seen from the light and keep the
/// whole card. Opaque, blended and water materials ignore it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardFade {
    /// |cos| of the angle between the face and the view below which the card starts to fade.
    pub start: f32,
    /// |cos| below which the card is gone (at most `start`).
    pub end: f32,
}

impl CardFade {
    /// Leaf cards: whole down to about 70° from facing the camera, gone at about 84°.
    pub const FOLIAGE: Self = Self {
        start: 0.35,
        end: 0.1,
    };
}

impl Default for CardFade {
    fn default() -> Self {
        Self::FOLIAGE
    }
}

/// Thin-surface translucency (#274): Bevy's diffuse transmission (`diffuse_transmission`,
/// `thickness`, with its `TransmittedShadowReceiver`), a second Lambertian lobe facing away from
/// the surface, `thickness` behind it, lit by every light through the shadow maps from there and
/// by the ambient and environment light; plus an optional forward-scatter lobe towards the sun.
/// For masked, double-sided foliage cards; opaque materials take it too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Translucency {
    /// The share of the diffuse light transmitted, 0 to 1 (Bevy `diffuse_transmission`): the
    /// front's diffuse colour keeps `1 −` it, the back lobe's colour is the base colour times it.
    pub diffuse_transmission: f32,
    /// How far behind the surface the back lobe lies (m; Bevy `thickness`): where its shadow is
    /// looked up. A leaf card's few millimetres keep the shadows of what lies in front of it.
    pub thickness: f32,
    /// The forward scatter towards a sun behind the leaf (not Bevy's; 0 is Bevy's lobe): the
    /// sun's transmitted light times `1 + forward_scatter · max(−V·L, 0)^exponent`.
    pub forward_scatter: f32,
    /// How tight the forward scatter is around the sun (1 or more).
    pub forward_scatter_exponent: f32,
}

impl Default for Translucency {
    /// Leaf-like: 0.4 of the diffuse light transmitted through 5 mm, no forward scatter.
    fn default() -> Self {
        Self {
            diffuse_transmission: 0.4,
            thickness: 0.005,
            forward_scatter: 0.0,
            forward_scatter_exponent: 8.0,
        }
    }
}

impl Translucency {
    /// Foliage under a low sun: the default with a forward scatter of 2 at exponent 8.
    pub const FOLIAGE: Self = Self {
        diffuse_transmission: 0.4,
        thickness: 0.005,
        forward_scatter: 2.0,
        forward_scatter_exponent: 8.0,
    };
}

/// How a normal map encodes its normals (#329).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NormalMapSpace {
    /// Tangent space (glTF, Bevy; OpenGL convention, +Y up): along the mesh's tangents.
    #[default]
    Tangent,
    /// Object space: the map's RGB is the mesh's own normal (×2 − 1), turned into the world by
    /// the instance's normal transform, so it needs no tangents and no tangent basis agreed with
    /// the bake: for levels of detail baked from a finer mesh onto unique UVs, and for terrain.
    /// Rigid meshes only (on skinned ones it turns with the instance, not the bones). With a
    /// [`Sampling`], only on [`UvChannel::Uv1`] (#337), which the sampling leaves alone: on
    /// `Uv0` its hex tiling and projections would turn it like a tangent-space map. Double-sided
    /// back faces flip or mirror it as [`BackFaceNormals`] says. Under a layered surface (#609,
    /// `StandardMaterial::layered`) it stays, read at `normal_map_channel`: it replaces the
    /// vertex normal as the base the layers' projections, slope and aspect terms and normal maps
    /// build on (a tangent-space map falls back there).
    Object,
}

/// How parallax mapping finds where the view ray meets a [`StandardMaterial::depth_map`] (#362;
/// Bevy `ParallaxMappingMethod`, `parallax_mapping.wgsl`'s `parallaxed_uv`).
///
/// Both start with steep parallax mapping: the depth is split into layers, between one seen
/// head-on and [`StandardMaterial::max_parallax_layer_count`] seen edge-on, and the ray steps
/// through them, the UVs moving by `parallax_depth_scale` per unit of depth along the view's
/// direction in the tangent frame, until it is below the depth map. Then they refine the last
/// step. Every pass that shades or cuts out the material from the camera reads the parallaxed
/// UVs: the main pass, the masked depth prepass, the SSAO prepass and the water reflections (from
/// their mirrored views). Shadows cut out at the mesh's own UVs, as Bevy's prepass does, and
/// depth, fog and ambient occlusion see the mesh's surface (the depth and ambient occlusion the
/// relief, with [`StandardMaterial::parallax_depth_offset`]). The depth map is marched as it is: a
/// [`Sampling`]'s hex tiling and world mapping do not apply to it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParallaxMappingMethod {
    /// Parallax occlusion mapping: between the last two layers by their depths (one more read;
    /// may skip small details).
    #[default]
    Occlusion,
    /// Relief mapping: a binary search of `max_steps` reads between them.
    Relief { max_steps: u32 },
}

impl ParallaxMappingMethod {
    /// Bevy's `DEFAULT_RELIEF_MAPPING`: five binary steps.
    pub const DEFAULT_RELIEF_MAPPING: Self = Self::Relief { max_steps: 5 };
}

/// Parallax mapping fading with distance (#362, beyond Bevy, as the detail normal does, #314):
/// from `start` to `end` metres from the camera the depth and the number of layers fall to none,
/// one layer kept until then; past `end` the depth map is not read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParallaxFade {
    /// Distance from the camera (m) at which the parallax starts to fade.
    pub start: f32,
    /// Distance (m) beyond which it is gone and not marched.
    pub end: f32,
}

impl ParallaxFade {
    /// The share of the depth and layers left at `distance` from the camera: 1 to `start`, 0
    /// from `end` (a smoothstep), as `lit.wgsl`'s `parallaxed` fades them.
    pub fn share(&self, distance: f32) -> f32 {
        let start = self.start.max(0.0);
        let end = self.end.max(start + 1e-3);
        let t = ((distance - start) / (end - start)).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

/// Bevy's `parallaxed_uv` on the CPU, the reference for `lit.wgsl`'s: the UV the view ray
/// `vt` (from the camera towards the surface, in the tangent frame: tangent, bitangent, normal)
/// meets the depth field `depth` at, starting from `uv`. `depth` is the depth map's red channel
/// read at a UV (its level 0, as the shader reads it).
pub fn parallaxed_uv(
    depth: impl Fn(Vec2) -> f32,
    depth_scale: f32,
    max_layer_count: f32,
    method: ParallaxMappingMethod,
    uv: Vec2,
    vt: Vec3,
) -> Vec2 {
    parallax_hit(depth, depth_scale, max_layer_count, method, uv, vt).0
}

/// [`parallaxed_uv`] with the depth the ray met the field at (0 the surface, 1
/// `depth_scale` below it), which a [`StandardMaterial::parallax_depth_offset`] writes (#382):
/// `depth × depth_scale` UV units below the surface, `/ |vt.z|` of them along the ray.
pub fn parallax_hit(
    depth: impl Fn(Vec2) -> f32,
    depth_scale: f32,
    max_layer_count: f32,
    method: ParallaxMappingMethod,
    uv: Vec2,
    vt: Vec3,
) -> (Vec2, f32) {
    if max_layer_count < 1.0 {
        return (uv, 0.0);
    }
    let mut texture_depth = depth(uv);
    if texture_depth == 0.0 {
        return (uv, 0.0);
    }
    let mut uv = uv;
    let view_steepness = vt.z.abs();
    let layer_count = max_layer_count + (1.0 - max_layer_count) * view_steepness;
    let layer_depth = 1.0 / layer_count;
    let mut delta_uv =
        depth_scale * layer_depth * Vec2::new(vt.x, vt.y) * Vec2::new(1.0, -1.0) / view_steepness;
    let mut current_layer_depth = 0.0;
    let mut i = 0;
    while texture_depth > current_layer_depth && i <= layer_count as i32 {
        current_layer_depth += layer_depth;
        uv += delta_uv;
        texture_depth = depth(uv);
        i += 1;
    }
    match method {
        ParallaxMappingMethod::Relief { max_steps } => {
            delta_uv *= 0.5;
            let mut delta_depth = 0.5 * layer_depth;
            uv -= delta_uv;
            current_layer_depth -= delta_depth;
            for _ in 0..max_steps {
                texture_depth = depth(uv);
                delta_uv *= 0.5;
                delta_depth *= 0.5;
                if texture_depth > current_layer_depth {
                    uv += delta_uv;
                    current_layer_depth += delta_depth;
                } else {
                    uv -= delta_uv;
                    current_layer_depth -= delta_depth;
                }
            }
            (uv, current_layer_depth)
        }
        ParallaxMappingMethod::Occlusion => {
            let previous_uv = uv - delta_uv;
            let next_depth = texture_depth - current_layer_depth;
            let previous_depth = depth(previous_uv) - current_layer_depth + layer_depth;
            let weight = next_depth / (next_depth - previous_depth);
            (
                uv + (previous_uv - uv) * weight,
                current_layer_depth - weight * layer_depth,
            )
        }
    }
}

/// How the back faces of a double-sided material shade (#278), as engines offer for vegetation
/// (HDRP's double-sided normal mode). Front faces are never changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BackFaceNormals {
    /// The normal points out of the back face: the vertex normal is negated, or with a normal
    /// map its tangent-space normal (Bevy `prepare_world_normal`, glTF `doubleSided`).
    #[default]
    Flip,
    /// The authored normal as is, normal map included: both faces of a grass or leaf card shade
    /// alike, by normals the asset points up or away from the plant's centre. What Bevy draws
    /// with `double_sided: false` and `cull_mode: None`.
    Keep,
    /// The vertex normal reflected through the face's plane (from the screen derivatives of the
    /// position): its part along the face's geometric normal flips, the part in the plane stays.
    /// A card's upward-bent normal keeps leaning up on both faces while each face still faces
    /// its viewer. A normal map applies unchanged around the mirrored normal.
    Mirror,
}

impl BackFaceNormals {
    /// The two bits `lit.wgsl` reads (`BACK_FACE_*`).
    pub(crate) fn index(self) -> u32 {
        match self {
            Self::Flip => 0,
            Self::Keep => 1,
            Self::Mirror => 2,
        }
    }

    /// A back face's vertex normal `n`, given the face's geometric normal `face` (either
    /// orientation), before any normal map: the reference for `lit.wgsl`'s `facing_normal`.
    pub fn back_face_normal(self, n: Vec3, face: Vec3) -> Vec3 {
        match self {
            Self::Flip => -n,
            Self::Keep => n,
            Self::Mirror => {
                let g = face.normalize_or_zero();
                n - 2.0 * n.dot(g) * g
            }
        }
    }
}

/// More use of a material's baked occlusion map (#373; Filament's micro-shadowing and specular
/// ambient occlusion): two separable terms from the `occlusion_texture` the fragment already
/// samples, with no further textures, passes or rays. Without an occlusion texture, or where it
/// reads 1, the material shades exactly as without.
///
/// Bevy darkens only the ambient and the environment's diffuse light by the occlusion map; a
/// crevice in it still catches the full grazing sun and the full sky reflection. For opaque
/// stone, timber and ground baked from detailed geometry, not foliage or translucent materials
/// (their maps are no cavity occlusion). See `docs/baked-occlusion.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedOcclusion {
    /// Direct light (the sun, the moon, point and spot lights) darkened in the map's cavities by
    /// the light's angle: a cavity is a cone open to the sky whose aperture the occlusion
    /// implies, and light from outside it is shadowed ([`Self::micro_shadowing`]; Chan 2018, as
    /// Filament's `computeMicroShadowing`). Light along the normal is never darkened.
    pub micro_shadowing: bool,
    /// The environment's specular light occluded by the map as well, by the view angle and the
    /// roughness ([`Self::specular_occlusion`]; Lagarde and de Rousiers 2014, as Filament's
    /// `computeSpecularAO`). With screen-space ambient occlusion it takes the darker of the two,
    /// as the diffuse light does: the two never multiply.
    pub specular_occlusion: bool,
}

impl Default for BakedOcclusion {
    /// Both terms.
    fn default() -> Self {
        Self {
            micro_shadowing: true,
            specular_occlusion: true,
        }
    }
}

impl BakedOcclusion {
    /// The share of a direct light that reaches a fragment whose occlusion map reads `occlusion`,
    /// lit at `n_dot_l` (the cosine between the shading normal and the light): 1 where the map
    /// reads 1 or the light falls along the normal, `n_dot_l²` in a fully occluded one. The
    /// reference for `lit.wgsl`'s `micro_shadowing`.
    pub fn micro_shadowing(n_dot_l: f32, occlusion: f32) -> f32 {
        let aperture = micro_shadowing_aperture(occlusion);
        if aperture <= 0.0 {
            return 1.0;
        }
        let m = (n_dot_l * aperture).clamp(0.0, 1.0);
        m * m
    }

    /// The share of the environment's specular light that reaches a fragment with ambient
    /// `visibility` (the occlusion map, or the darker of it and the screen-space occlusion),
    /// viewed at `n_dot_v` (against the geometric normal), at GGX `roughness` (α, perceptual
    /// roughness squared). In [0, 1]; 1 where `visibility` is 1. The reference for `lit.wgsl`'s
    /// specular occlusion, Bevy's own for screen-space ambient occlusion.
    pub fn specular_occlusion(n_dot_v: f32, visibility: f32, roughness: f32) -> f32 {
        ((n_dot_v + visibility).powf((-16.0 * roughness - 1.0).exp2()) - 1.0 + visibility)
            .clamp(0.0, 1.0)
    }

    /// The ambient visibility the specular occlusion reads: the occlusion map's, or the darker
    /// of it and the screen-space occlusion where that applies; never their product.
    pub fn visibility(occlusion: f32, screen_space: Option<f32>) -> f32 {
        screen_space.map_or(occlusion, |s| occlusion.min(s))
    }
}

/// `1 / √(1 − occlusion)`, the cavity's aperture `micro_shadowing` scales `n·l` by; 0 (no
/// micro-shadowing) where the map reads 1 or more.
fn micro_shadowing_aperture(occlusion: f32) -> f32 {
    if occlusion < 1.0 {
        (1.0 - occlusion.max(0.0)).sqrt().recip()
    } else {
        0.0
    }
}

/// Geometric specular anti-aliasing (#264; Kaplanyan et al. 2016, "Stable Specular Highlights",
/// as Filament filters normals): the variance of the shading normal across the pixel, from its
/// screen-space derivatives, is added to the GGX roughness squared,
/// `α² ← α² + min(2 · variance · (|∂N/∂x|² + |∂N/∂y|²), threshold)`, so a pixel that covers many
/// micro-facing directions shades as the rough surface it averages to. Roughness never
/// decreases, and a material whose shading normal is constant across the pixel (no normal map
/// on a flat face) is unchanged. A few ALU operations per fragment, no texture reads; opt-in per
/// material (natural ground, rock, water-adjacent materials), off by default for parity.
///
/// The variance-preserving alternative bakes the same loss into the roughness of the normal
/// map's mips (Toksvig 2005) and costs nothing at run time; that belongs to the asset side
/// (asset-tooling's KTX2 mips).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecularAntiAliasing {
    /// The screen-space variance of the filter kernel (0.03; Filament's 0.15).
    pub variance: f32,
    /// The most α² it may add (0.05; Filament's 0.2).
    pub threshold: f32,
}

impl Default for SpecularAntiAliasing {
    /// Variance 0.03, threshold 0.05: gentler than Filament's 0.15 and 0.2, which widen the lobe
    /// of normal-mapped ground beyond what a 16×-supersampled reference shows, under the
    /// renderer's 4× MSAA and mipmapped normal maps (`docs/specular-aa.md`).
    fn default() -> Self {
        Self {
            variance: 0.03,
            threshold: 0.05,
        }
    }
}

impl SpecularAntiAliasing {
    /// The perceptual roughness `lit.wgsl` shades with, from the material's and the squared
    /// lengths of the shading normal's screen derivatives summed (`|∂N/∂x|² + |∂N/∂y|²`). Never
    /// below `perceptual_roughness`; equal to it where the normal does not vary.
    pub fn roughness(&self, perceptual_roughness: f32, normal_change: f32) -> f32 {
        let kernel = (2.0 * self.variance.max(0.0) * normal_change).min(self.threshold.max(0.0));
        if kernel <= 0.0 {
            return perceptual_roughness;
        }
        let alpha = perceptual_roughness * perceptual_roughness;
        (alpha * alpha + kernel)
            .min(1.0)
            .sqrt()
            .sqrt()
            .max(perceptual_roughness)
    }
}

/// Non-repetitive material sampling (#263): where the textures are read from
/// ([`Mapping`]), whether each read blends randomly offset and rotated copies so the texture no
/// longer repeats on a lattice ([`Stochastic`]), and a slow world-space tint on top
/// ([`MacroVariation`]). Every map of the material (base colour, emissive, metallic-roughness,
/// occlusion, normal) follows the same taps and weights, and so do alpha-masked shadows and the
/// ambient occlusion prepass, except the maps on [`UvChannel::Uv1`] (#337): baked onto a mesh's
/// unique UVs, they are read at `TEXCOORD_1` as they are. The consumer passes the parameters;
/// asset-tooling's kit metadata will supply per-material defaults (asset-tooling#951).
///
/// The choice is per material and explicit: stochastic tiling suits stochastic materials (grass,
/// dirt, gravel, rock, sand) and cuts the stones, boards and yarn of structured ones (cobbles,
/// planks, weaves), which keep [`Stochastic::None`]. [`Sampling::default`] is all off, the same
/// frames as `None`.
///
/// The lattice and the macro noise are hashed with integer-only `pcg3d` ([`sampling::pcg3d`])
/// keyed by the lattice cell in the mapping's space and the material's seed, so a world-space
/// mapping is continuous across instances and terrain chunks; under [`Mapping::Uv0`] the lattice
/// follows each mesh's UVs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sampling {
    pub mapping: Mapping,
    pub stochastic: Stochastic,
    pub macro_variation: MacroVariation,
}

impl Sampling {
    /// Whether it samples as `None` does: `Uv0`, no stochastic tiling and no macro variation.
    pub fn is_plain(&self) -> bool {
        self.mapping == Mapping::Uv0
            && self.stochastic == Stochastic::None
            && self.macro_variation == MacroVariation::None
    }
}

/// A world axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    #[default]
    Y,
    Z,
}

/// Where a material's textures are read from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Mapping {
    /// The mesh's `TEXCOORD_0`, as without sampling; normal maps use the mesh's tangents.
    #[default]
    Uv0,
    /// World position projected along `up` (`Y`: u = x, v = z, as a ground plane's UVs in
    /// metres), one texture repeat every `metres_per_tile` (asset-tooling's kit metadata calls it
    /// `metresPerTile`). Needs no UVs or tangents: normal maps are applied in the tangent frame
    /// of the projection's u and v on the surface (their surface gradients). Steep faces smear
    /// along `up`.
    WorldPlanar { up: Axis, metres_per_tile: f32 },
    /// World position projected along all three axes (u, v: z and −y along x, x and z along y, x
    /// and −y along z), blended by the surface normal's components raised to `sharpness` (4 is
    /// usual), every `metres_per_tile`. A projection whose blend weight is below `skip_below` is
    /// not sampled (the others renormalise): flat ground costs one projection. Needs no UVs or
    /// tangents, like [`Mapping::WorldPlanar`].
    Triplanar {
        metres_per_tile: f32,
        sharpness: f32,
        skip_below: f32,
    },
}

/// Whether reads blend randomly placed copies of the texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Stochastic {
    /// One read per map (per projection), repeating strictly.
    #[default]
    None,
    /// Hex tiling (Mikkelsen 2022, "Practical Real-Time Hex-Tiling", JCGT 11).
    Hex(HexTiling),
}

/// Hex tiling's parameters (#263): each read blends the three vertices of the triangle lattice
/// cell it falls in, each a copy of the texture offset and rotated at random (hashed from the
/// vertex and [`HexTiling::seed`]), weighted by the barycentric position sharpened by
/// [`HexTiling::contrast`] and [`HexTiling::exponent`] and by each copy's luminance or height, so
/// the brighter or higher detail wins at the seams instead of a soft cross-fade. Reads use
/// `textureSampleGrad` with the copy's rotated derivatives, so mipmapping and anisotropic
/// filtering stay correct; tangent-space normals are rotated back by each copy's angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HexTiling {
    /// The lattice's size in texture repeats (hexagons ≈ 0.58 of it across). 1 keeps the
    /// texture's identity; smaller cells chop its features, larger ones bring duplicates back
    /// (shader-lab#42, experiment 1b).
    pub scale: f32,
    pub rotation: HexRotation,
    pub weight: HexWeight,
    /// How sharply each copy's weight falls off towards its cell's edge (Mikkelsen's 7).
    pub exponent: f32,
    /// Mikkelsen's fall-off contrast in (0, 1): 0.5 leaves the barycentric weights as they
    /// are, more sharpens them (0.6).
    pub contrast: f32,
    /// Copies whose share of the weight is below this are not read (1e-3): most pixels then
    /// read one or two copies instead of three, for about half of hex tiling's extra cost.
    pub skip_below: f32,
    /// Decorrelates materials and layers that would otherwise pick the same offsets.
    pub seed: u32,
}

impl Default for HexTiling {
    /// The research defaults (shader-lab#42): 1 repeat, free rotation, luminance weighted,
    /// exponent 7, contrast 0.6, copies under 1e-3 skipped, seed 0.
    fn default() -> Self {
        Self {
            scale: 1.0,
            rotation: HexRotation::Free,
            weight: HexWeight::Luminance,
            exponent: 7.0,
            contrast: 0.6,
            skip_below: 1e-3,
            seed: 0,
        }
    }
}

/// How hex tiling's copies are rotated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HexRotation {
    /// Any angle: isotropic materials (grass, gravel, rock).
    #[default]
    Free,
    /// 0° or 180°: directional materials whose grain must keep its direction (bark, rippled
    /// sand).
    Flip,
    /// Offsets only.
    None,
}

/// What weighs hex tiling's copies against each other at the seams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HexWeight {
    /// The base colour's luminance: the brighter detail wins.
    #[default]
    Luminance,
    /// The base colour texture's alpha as height, in asset-tooling's encoding (`weight: height`
    /// in its kits' `sampling`, docs/material-sampling.md): alpha = 0.5 + 0.5 h, so
    /// h = 2 alpha − 1. The higher detail wins. The texture's alpha is then height only; the
    /// material's alpha is its base colour's and the vertex colour's.
    HeightAlpha,
}

/// A slow, world-space variation of the base colour on top of the texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MacroVariation {
    #[default]
    None,
    /// ALU value noise (four octaves) over world x and z: the base colour is scaled by up to
    /// 1 ± `strength` with features about `scale_m` metres across. 9 m at 0.18 is the research
    /// default (`MacroVariation::NOISE`). Needs no texture.
    Noise { scale_m: f32, strength: f32 },
}

impl MacroVariation {
    /// 9 m at ±18 % (shader-lab#42).
    pub const NOISE: Self = Self::Noise {
        scale_m: 9.0,
        strength: 0.18,
    };
}

/// The sampling's integer hash and lattice on the CPU (#263): the numbers `lit.wgsl` and
/// three-lighting's GLSL compute, for consumers that place by them and for tests.
pub mod sampling {
    use glam::{IVec2, Vec2, Vec3};

    /// pcg3d (Jarzynski & Olano 2020, "Hash Functions for GPU Rendering", JCGT 9(3)):
    /// integer-only, so bit-exact on every backend, unlike `fract(sin(…))`.
    pub const fn pcg3d(v: [u32; 3]) -> [u32; 3] {
        let mut x = v[0].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut y = v[1].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut z = v[2].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x = x.wrapping_add(y.wrapping_mul(z));
        y = y.wrapping_add(z.wrapping_mul(x));
        z = z.wrapping_add(x.wrapping_mul(y));
        x ^= x >> 16;
        y ^= y >> 16;
        z ^= z >> 16;
        x = x.wrapping_add(y.wrapping_mul(z));
        y = y.wrapping_add(z.wrapping_mul(x));
        z = z.wrapping_add(x.wrapping_mul(y));
        [x, y, z]
    }

    /// A lattice cell's three uniform numbers in [0, 1) under `salt` (the top 24 bits of each).
    pub fn hash3(cell: IVec2, salt: u32) -> Vec3 {
        let h = pcg3d([cell.x as u32, cell.y as u32, salt]);
        Vec3::new((h[0] >> 8) as f32, (h[1] >> 8) as f32, (h[2] >> 8) as f32) / 16_777_216.0
    }

    /// The triangle lattice cell `uv` (in texture repeats, over the lattice scale) falls in:
    /// its barycentric weights and its three vertices.
    pub fn tri_grid(uv: Vec2) -> (Vec3, [IVec2; 3]) {
        let uv = uv * 3.464_101_6;
        let sk = Vec2::new(uv.x - 0.577_350_3 * uv.y, 1.154_700_5 * uv.y);
        let b = sk.floor().as_ivec2();
        let f = sk - sk.floor();
        let z = 1.0 - f.x - f.y;
        if z > 0.0 {
            (
                Vec3::new(z, f.y, f.x),
                [b, b + IVec2::new(0, 1), b + IVec2::new(1, 0)],
            )
        } else {
            (
                Vec3::new(-z, 1.0 - f.y, 1.0 - f.x),
                [b + IVec2::ONE, b + IVec2::new(1, 0), b + IVec2::new(0, 1)],
            )
        }
    }

    /// Mikkelsen's `Gain3`: barycentric weights sharpened (`contrast` > 0.5) or softened, summing
    /// to 1.
    pub fn gain3(w: Vec3, contrast: f32) -> Vec3 {
        let k = (1.0 - contrast).ln() / 0.5f32.ln();
        let g = |x: f32| {
            let s = if x >= 0.5 { 2.0 } else { 0.0 };
            let m = 2.0 * (1.0 - s);
            0.5 * s + 0.25 * m * (s + x * m).max(0.0).powf(k)
        };
        let r = Vec3::new(g(w.x), g(w.y), g(w.z));
        r / (r.x + r.y + r.z)
    }

    /// The share of each copy before the luminance or height weighting:
    /// `gain3(w, contrast)^exponent`, normalised, with copies under `skip_below` dropped and the
    /// rest renormalised. The shader reads only the copies with a weight.
    pub fn hex_weights(w: Vec3, contrast: f32, exponent: f32, skip_below: f32) -> Vec3 {
        let g = gain3(w, contrast);
        let normalized = |v: Vec3| v / v.element_sum();
        let general = || normalized(g.powf(exponent));
        let p = if exponent == 7.0 {
            let square = g * g;
            let powers = (square * square) * square * g;
            let shares = normalized(powers);
            // Rounding the four products can move a share across the inclusive cutoff.
            // Use the original power there so the same copies survive.
            let tolerance = (16.0 * f32::EPSILON * skip_below.abs()).max(f32::MIN_POSITIVE);
            if (shares - skip_below).abs().min_element() <= tolerance {
                general()
            } else {
                shares
            }
        } else {
            general()
        };
        let kept = Vec3::select(p.cmpge(Vec3::splat(skip_below)), p, Vec3::ZERO);
        kept / (kept.x + kept.y + kept.z)
    }

    /// The final blend: `shares` (from [`hex_weights`]) times each copy's detail factor,
    /// `0.4 + 0.6 × luminance` (or height, `2 alpha − 1`), normalised.
    pub fn blend_weights(shares: Vec3, detail: Vec3) -> Vec3 {
        let w = shares * (Vec3::splat(0.4) + 0.6 * detail);
        let sum = w.x + w.y + w.z;
        if sum > 0.0 { w / sum } else { shares }
    }

    /// A copy's tangent-space normal `n` read with the copy turned by `angle` (radians), turned
    /// back into the unrotated texture's frame, as the shader does.
    pub fn rotate_back(n: Vec3, angle: f32) -> Vec3 {
        let (s, c) = angle.sin_cos();
        // The copy reads at R·uv; its xy is in that frame: Rᵀ brings it back.
        Vec3::new(c * n.x + s * n.y, -s * n.x + c * n.y, n.z)
    }
}

/// How a material ages from its texture's wear mask (#215): asset-tooling's Outpost kit wear
/// masks (`docs/outpost-kit.md#wear-masks`, the kit's `outpost.kit.wear-masks` entry), drawn as
/// mmorpg's browser client draws them (`web/src/world/outpost-wear.ts`). The wear is per draw,
/// that is per material: instances at another wear take another material
/// ([`World::set_material`](crate::world::World::set_material) only rewrites its uniform).
///
/// A roof ([`WearKind::Roof`]) loses units: each occurrence of a unit (its id in the mask, its
/// 1 m texture tile and the instance's placement) goes missing at its own random wear, 7 % of
/// them at full wear, so the holes scatter instead of repeating with the texture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wear {
    /// The mask, as data (`Rgba8Unorm`, not sRGB), sampled with the material's `TEXCOORD_0` on
    /// its own sampler; a roof's unit ids are read unfiltered from its first level, and the
    /// mask repeats.
    pub mask: TextureId,
    pub kind: WearKind,
    /// How worn, in [0, 1]; 0 draws the material as without wear.
    pub amount: f32,
}

/// What a wear mask's channels mean, by the Outpost kit material that reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WearKind {
    /// `outpost-plaster`: dulled towards ochre, stained (G) and showing a subdued clay undercoat
    /// where R is below the wear (B its tone).
    Plaster,
    /// `outpost-timber`, `outpost-wood`: greyed and grimy (G).
    Wood,
    /// `outpost-stone`: grime (G), then moss from B, the wear at which it settles.
    #[default]
    Stone,
    /// `outpost-shingle`, `outpost-slate`: as stone, and units go missing. R is the unit id
    /// `(k + 0.5) / 64`, A how far a pixel turns to the dark recess when its unit is gone (below
    /// 0.3 the broken stub that stays, from 0.75 the hole, flat and rough).
    Roof,
}

impl WearKind {
    /// The shader's kind (`lit.wgsl`'s `WEAR_*`).
    pub(crate) fn index(self) -> u32 {
        match self {
            Self::Plaster => 0,
            Self::Wood => 1,
            Self::Stone => 2,
            Self::Roof => 3,
        }
    }
}

/// The roof shader's drop of one unit occurrence, on the CPU (#215): the same integer hash the
/// shader computes, for consumers that place by it and for tests. `lit.wgsl` and
/// three-lighting's `wear` chunk compute the same numbers.
pub mod roof_wear {
    use glam::{Vec2, Vec3};

    /// The share of a roof's units missing at full wear (asset-tooling's `MISSING_SHARE`).
    pub const MISSING_SHARE: f32 = 0.07;
    /// How many unit ids a mask holds: R is `(k + 0.5) / 64`.
    pub const UNIT_IDS: u32 = 64;

    /// Chris Wellons' lowbias32, an avalanching 32-bit integer hash.
    pub const fn lowbias32(mut v: u32) -> u32 {
        v ^= v >> 16;
        v = v.wrapping_mul(0x7feb_352d);
        v ^= v >> 15;
        v = v.wrapping_mul(0x846c_a68b);
        v ^= v >> 16;
        v
    }

    /// An instance's placement key: its origin (the model matrix's translation) to the
    /// centimetre, mixed as mmorpg's shader mixes it, so its units go missing independently of
    /// other instances'.
    pub fn placement(origin: Vec3) -> u32 {
        let c = |x: f32| (x * 100.0 + 0.5).floor() as i32 as u32;
        c(origin.x).wrapping_mul(73_856_093)
            ^ c(origin.y).wrapping_mul(19_349_663)
            ^ c(origin.z).wrapping_mul(83_492_791)
    }

    /// The tile a unit occurrence is keyed by: `floor(uv)`, but `floor(u + 0.5)` for the unit
    /// that straddles the row's 1 m seam (the one at the row's u = 0), so its two halves drop
    /// together; offset by 32768 into unsigned.
    pub fn tile(uv: Vec2, straddles_seam: bool) -> [u32; 2] {
        let u = if straddles_seam {
            (uv.x + 0.5).floor()
        } else {
            uv.x.floor()
        };
        [
            (u as i32 + 32768) as u32,
            (uv.y.floor() as i32 + 32768) as u32,
        ]
    }

    /// The hash of one occurrence of `unit` in `tile` of the instance with `placement`, nested
    /// so the keys avalanche into each other (a linear mix drops units in lattices).
    pub const fn hash(unit: u32, tile: [u32; 2], placement: u32) -> u32 {
        lowbias32(unit ^ lowbias32(tile[0] ^ lowbias32(tile[1] ^ lowbias32(placement))))
    }

    /// Whether the occurrence with hash `h` is missing at `wear`: the top 24 bits against
    /// [`MISSING_SHARE`] × wear, so more wear only adds holes.
    pub fn gone(h: u32, wear: f32) -> bool {
        ((h >> 8) as f32) / 16_777_216.0 < MISSING_SHARE * wear
    }

    /// How light the recess of a missing occurrence is, in [0.39, 1] of its darkest: from
    /// bits decorrelated from [`gone`]'s.
    pub fn recess_tone(h: u32) -> f32 {
        let t = (lowbias32(h) & 255) as f32 / 255.0;
        0.39 + (1.0 - 0.39) * t
    }
}

impl Default for StandardMaterial {
    fn default() -> Self {
        Self {
            base_color: Vec4::ONE,
            base_color_texture: None,
            base_color_channel: UvChannel::Uv0,
            emissive: Vec3::ZERO,
            emissive_texture: None,
            emissive_channel: UvChannel::Uv0,
            metallic: 0.0,
            perceptual_roughness: 0.5,
            metallic_roughness_texture: None,
            metallic_roughness_channel: UvChannel::Uv0,
            reflectance: 0.5,
            normal_map_texture: None,
            normal_map_space: NormalMapSpace::Tangent,
            normal_map_channel: UvChannel::Uv0,
            occlusion_texture: None,
            occlusion_channel: UvChannel::Uv0,
            baked_occlusion: None,
            depth_map: None,
            depth_map_channel: UvChannel::Uv0,
            parallax_depth_scale: 0.1,
            parallax_mapping_method: ParallaxMappingMethod::Occlusion,
            max_parallax_layer_count: 16.0,
            parallax_fade: None,
            parallax_depth_offset: false,
            alpha_mode: AlphaMode::Opaque,
            blend_shadow_alpha_cutoff: 0.05,
            depth_bias: DepthBias::NONE,
            double_sided: false,
            back_face_normals: BackFaceNormals::Flip,
            unlit: false,
            wear: None,
            sampling: None,
            specular_anti_aliasing: None,
            wind: None,
            translucency: None,
            card_fade: None,
            detail_normal: None,
            moss: None,
            wetness: None,
            surface_mask_texture: None,
            surface_mask_channel: UvChannel::Uv0,
            foliage_volume: None,
            impostor: None,
            layered: None,
        }
    }
}

impl StandardMaterial {
    /// An untextured opaque material with a linear RGB base colour.
    pub fn color(base_color: Vec3) -> Self {
        Self {
            base_color: base_color.extend(1.0),
            ..Self::default()
        }
    }

    /// The features it asks for (#399), before [`crate::features::resolve`] decides how they
    /// compose: a detail normal of positive strength, moss and wetness of positive amount,
    /// sampling that is not plain, the normal map by its space (an impostor's is in object
    /// space), and the other features when set.
    pub fn requested_features(&self) -> crate::features::FeatureSet {
        use crate::features::Feature as F;
        let positive = |amount: f32| amount > 0.0;
        let object_space =
            self.normal_map_space == NormalMapSpace::Object || self.impostor.is_some();
        crate::features::FeatureSet::EMPTY
            .with(F::Unlit, self.unlit)
            .with(
                F::CutOut,
                matches!(
                    self.alpha_mode,
                    AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage
                ),
            )
            .with(
                F::NormalMap,
                self.normal_map_texture.is_some() && !object_space,
            )
            .with(
                F::ObjectNormalMap,
                self.normal_map_texture.is_some() && object_space,
            )
            .with(F::OcclusionMap, self.occlusion_texture.is_some())
            .with(F::Layered, self.layered.is_some())
            .with(
                F::LayeredAttributeMasks,
                self.layered
                    .is_some_and(|l| l.masks == crate::layered::LayerMasks::Attribute),
            )
            .with(F::Impostor, self.impostor.is_some())
            .with(
                F::DetailNormal,
                self.detail_normal.is_some_and(|d| positive(d.strength)),
            )
            .with(F::Moss, self.moss.is_some_and(|s| positive(s.amount)))
            .with(F::Wetness, self.wetness.is_some_and(|w| positive(w.amount)))
            .with(F::Wear, self.wear.is_some())
            .with(F::Sampling, self.sampling.is_some_and(|s| !s.is_plain()))
            .with(F::Parallax, self.depth_map.is_some())
            .with(F::CardFade, self.card_fade.is_some())
            .with(F::BakedOcclusion, self.baked_occlusion.is_some())
            .with(F::FoliageVolume, self.foliage_volume.is_some())
            .with(
                F::WindAttribute,
                self.wind
                    .is_some_and(|w| w.weights == crate::wind::WindWeights::Attribute),
            )
    }

    /// How its features compose as a lit material (#399, [`crate::features`]): those it is drawn
    /// with, those that fall back and why, or the conflict that rejects it.
    /// [`World::add_material`](crate::world::World::add_material) and
    /// [`World::set_material`](crate::world::World::set_material) panic on a conflict.
    pub fn features(
        &self,
    ) -> Result<crate::features::ResolvedFeatures, crate::features::FeatureConflict> {
        crate::features::resolve(self.requested_features())
    }

    /// The alpha mode its draws cut out or blend with: an impostor (#388) always cuts out, at
    /// 0.5 unless it is masked or alpha-to-coverage already. One reading for its uniforms and its
    /// pipeline variants (#400).
    pub(crate) fn drawn_alpha_mode(&self) -> AlphaMode {
        match self.alpha_mode {
            AlphaMode::Opaque | AlphaMode::Blend if self.impostor.is_some() => AlphaMode::Mask(0.5),
            mode => mode,
        }
    }

    /// Whether its draws write a pixel depth offset (#382): asked for, with parallax among its
    /// `active` features (a depth map to march), on a material that writes depth (not blended).
    pub(crate) fn writes_depth_offset(&self, active: crate::features::FeatureSet) -> bool {
        self.parallax_depth_offset
            && active.contains(crate::features::Feature::Parallax)
            && !matches!(self.alpha_mode, AlphaMode::Blend)
    }

    // Presets (#347): what the consumers do to asset-tooling's kit materials, in one place.
    // `render-engine-kits` applies them; those needing kit data live there.

    /// Leaf, needle and grass cards: alpha-to-coverage, Bevy's diffuse transmission and a
    /// forward scatter ([`Translucency::FOLIAGE`]), both faces lit alike (the authored normals
    /// point out of the plant: [`BackFaceNormals::Keep`]), faded as they turn edge-on
    /// ([`CardFade::FOLIAGE`]), in `wind` (a plant's, with its leaves' flutter:
    /// [`FoliageWind::leaves`](crate::wind::FoliageWind::leaves)).
    pub fn foliage_card(self, wind: Option<crate::wind::FoliageWind>) -> Self {
        Self {
            alpha_mode: AlphaMode::AlphaToCoverage,
            double_sided: true,
            back_face_normals: BackFaceNormals::Keep,
            translucency: Some(Translucency::FOLIAGE),
            card_fade: Some(CardFade::FOLIAGE),
            wind,
            ..self
        }
    }

    /// Bark, trunks and stems: in the plant's `wind`, and up close (`detail`, for instance
    /// [`DetailNormal::bark`] with asset-tooling's `surface-detail` bark map) the tiling bark
    /// relief with moss on the tops of limbs and on the root flare ([`Moss::BARK`]). A far level
    /// beyond the detail's fade takes `None`, and neither.
    pub fn bark(
        self,
        wind: Option<crate::wind::FoliageWind>,
        detail: Option<DetailNormal>,
    ) -> Self {
        Self {
            wind,
            moss: detail.map(|_| Moss::BARK),
            detail_normal: detail,
            ..self
        }
    }

    /// A level of detail baked from full detail (asset-tooling#1024, #1029): its normal map in
    /// object space ([`NormalMapSpace::Object`], no tangents), it and the baked occlusion read
    /// at `channel`: the level's unique UVs, [`UvChannel::Uv1`] where colour tiles on the first
    /// set.
    pub fn baked_level(self, channel: UvChannel) -> Self {
        Self {
            normal_map_space: NormalMapSpace::Object,
            normal_map_channel: channel,
            occlusion_channel: channel,
            ..self
        }
    }
}

/// Which plane a [`WaterMaterial`]'s ripples and current live in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlowSpace {
    /// World x and z, in metres: still water and broad, straight currents.
    #[default]
    World,
    /// The mesh's `TEXCOORD_0`, authored in metres along the water (for a stream, `u` downstream
    /// and `v` across): the current follows the mesh as it bends.
    Uv,
}

/// Fresh water over a bed the consumer draws: clear shallows, deeper water attenuated and tinted
/// by depth, and a dielectric surface (water's IOR 1.333, F0 ≈ 0.02) whose rippled normals reflect
/// the sun, the local lights and the environment or sky. The consumer supplies the surface mesh
/// (its normal points up out of the water) and the bed, rocks and banks as ordinary opaque
/// instances; the engine reads their depth and colour behind the surface. Added with
/// [`World::add_water_material`](crate::world::World::add_water_material).
///
/// The water's colour is physical, not an opacity: light from the bed loses
/// `exp(-absorption · path)` per channel along the view ray through the water and the light's
/// way down to the bed (Beer–Lambert), and the water body adds `scattering` lit like a diffuse
/// surface in proportion to what it absorbed. Where nothing is drawn behind the surface the water
/// is taken to be `fallback_depth` deep over a black bed.
///
/// Ripples are two scales of gradient noise moved by the current (plus a slow drift between the
/// scales), so still water shimmers and a stream flows without a visible reset. They fade into
/// roughness where they are smaller than a pixel. Water casts no shadow and writes no depth.
/// Blended instances draw over it (it draws first among them), and the particles after it.
///
/// Water v2 (#229) adds bounded, independent effects, all off by default (zero): small
/// directional [`waves`](Self::waves), shore and obstacle [`foam`](Self::foam) from the water's
/// depth, sun [`caustics`](Self::caustics) on the bed, and local currents and foam masks from
/// the vertex colour ([`vertex_inputs`](Self::vertex_inputs)). The consumer owns which of them a
/// stream or a lake uses; [`WaterEffects`] switches them per viewport for quality.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterMaterial {
    /// Absorption coefficients in 1/m, linear RGB (Beer–Lambert σₐ). Clear fresh water absorbs
    /// red most; tannin-stained woodland water also absorbs blue.
    pub absorption: Vec3,
    /// Linear albedo of the light the water body scatters back towards the viewer: the colour
    /// deep water tends to, lit by the sun, sky and ambient light. Small values (≈ 0.01) keep deep
    /// water dark and reflective.
    pub scattering: Vec3,
    /// The current in metres per second, in [`Self::flow_space`]'s plane (x, z for
    /// [`FlowSpace::World`]; u, v for [`FlowSpace::Uv`]). Zero for still water.
    pub flow: Vec2,
    pub flow_space: FlowSpace,
    /// Wavelength of the larger ripples in metres; the smaller ones are 0.31 of it.
    pub ripple_scale: f32,
    /// Slope of the ripples (surface gradient, 0 a mirror). Calm lakes ≈ 0.03, streams ≈ 0.1.
    pub ripple_strength: f32,
    /// How fast, in m/s, the two ripple scales drift apart on top of the current: wind on still
    /// water.
    pub ripple_drift: f32,
    /// Roughness of the surface between ripples (Bevy's perceptual roughness, clamped to 0.089
    /// like every material).
    pub perceptual_roughness: f32,
    /// How far the ripples bend the view of the bed, as a fraction of the frame height per unit
    /// of normal tilt and metre of water (up to one metre). 0 turns refraction off. Refracted
    /// lookups that would land on something in front of the water fall back to the straight
    /// view, so near objects do not bleed into it.
    pub refraction: f32,
    /// Vertical depth in metres assumed where nothing is drawn behind the surface (no bed mesh,
    /// or the sky), times the mesh's vertex colour alpha: coarse bathymetry for a bed that is
    /// not drawn.
    pub fallback_depth: f32,
    /// Slope of the small directional waves on top of the ripples (#229; summed surface
    /// gradient, 0 off): four capillary-gravity wavelets travelling along
    /// [`Self::wave_direction`], carried by the current, their crests broken up. A clear stream
    /// ≈ 0.04, a calm lake 0 to 0.01. Normals only: the surface is not displaced.
    pub waves: f32,
    /// The longest wavelet's wavelength in metres (0.02 to 8); the others are 0.71, 0.53 and
    /// 0.37 of it.
    pub wave_length: f32,
    /// Which way the waves travel in [`Self::flow_space`]'s plane; zero: with the current (and
    /// along +x where there is none).
    pub wave_direction: Vec2,
    /// How much of the surface foam may cover (#229; 0 off, at most 1): a band along shores and
    /// around stones where the water is shallower than [`Self::foam_depth`], broken into
    /// patches that the current carries. Restrained values (≈ 0.3 to 0.6) keep it to the
    /// shallowest margins.
    pub foam: f32,
    /// The water depth in metres under which foam forms (0.01 to 1); up to 1.6× deeper where the
    /// local current runs at 0.8 m/s or more.
    pub foam_depth: f32,
    /// How far in metres from where the water meets the bed (a shore, a stone) foam reaches across
    /// the surface (0.02 to 4); up to 1.6× where the local current runs fast. With
    /// [`Self::foam_depth`] it keeps a wide, very shallow shelf from foaming all over.
    pub foam_width: f32,
    /// Contrast of the sun's caustics on the visible bed (#229; 0 off, at most 1): a moving
    /// network that moves light around without adding any (its mean is zero), only where the
    /// sun reaches the bed, fading in over the first centimetres and out below about
    /// 4 × [`Self::caustic_scale`] of water.
    pub caustics: f32,
    /// The caustic network's cell size in metres (0.05 to 4).
    pub caustic_scale: f32,
    /// Reads the mesh's vertex colour as per-vertex inputs (#229): `r` the local current as a
    /// factor of [`Self::flow`] (0 slack water, 1 the current, above 1 a riffle), `g` the foam
    /// the vertex allows as a factor of [`Self::foam`] (0 none). The alpha is
    /// [`Self::fallback_depth`]'s factor either way. With a local current the ripples move by a
    /// flow map (two crossfaded phases) instead of a uniform translation; off, `r` and `g` are
    /// ignored.
    pub vertex_inputs: bool,
    /// Radiance in cd/m² (linear RGB, exposed like the rest) that the water body gives off by
    /// itself where it is thick enough to absorb all light, less in proportion where it is
    /// thinner: glowing acid, lava, magic. Zero for water.
    pub glow: Vec3,
    /// Reads the mesh's vertex colour blue as the liquid's thickness behind the surface, in
    /// metres along its normal, and never takes the liquid for thicker: a jet or a drop in the
    /// air, with the scene metres behind it, stays clear, and the sky shows through it. Alpha 0
    /// marks a film that lies on what is behind it, which is not drawn where that is centimetres
    /// further away (past the edge of a step); alpha 1 is liquid in the air. For the
    /// closed surfaces of moving liquid ([`crate::fluid::LiquidSurface`]) rather than a water
    /// level over a bed; such a surface mirrors nothing in a plane of its own
    /// ([`WaterReflections`]).
    pub vertex_thickness: bool,
    /// How much of a film of liquid ([`Self::vertex_thickness`]) seethes: the share (0 off, at
    /// most 1) of its surface where bubbles rise, swell and burst. With [`Self::marbling`] and
    /// [`Self::sheen`] switched by [`WaterEffects::foam`]; liquid in the air has none of the three.
    pub bubbles: f32,
    /// How wide the largest bubbles are, in metres (0.005 to 1).
    pub bubble_size: f32,
    /// How unevenly a film shows its own colour and [`Self::glow`] (0 even, at most 1): slow bright
    /// veins between darker, deeper cells, [`Self::ripple_scale`] wide.
    pub marbling: f32,
    /// How strongly a film shows the colours of a thin skin of oil (0 none, at most 1): bands of
    /// interference that wander over it in patches.
    pub sheen: f32,
    /// Draws the underside too, its normal flipped.
    pub double_sided: bool,
}

/// A body of water the camera may look through from inside (#230), handed to
/// [`Viewport::set_water_volume`](crate::renderer::Viewport::set_water_volume) by the consumer,
/// which owns its geography and decides which body the camera is in or next to: the engine
/// infers no volume from meshes and owns no swimming, breath or physics.
///
/// The volume is the axis-aligned box `min`..`max`; its top face (`max.y`) is the flat water
/// surface, so it should match the consumer's [`WaterMaterial`] surface mesh at that height and
/// enclose the water under it (banks and the bed may stand inside it; they are drawn and hide
/// what is behind them). Where a view ray starts inside the box (at the camera's near plane, per
/// pixel, so a camera half under water sees a waterline across the frame) light along it loses
/// `exp(-absorption · d)` over the `d` metres it runs inside the box and gains the water's
/// in-scattered light; blended instances and particles inside it are attenuated the same way
/// from above or below, and whatever is seen across the top face loses its Fresnel reflection
/// (total internal reflection from below beyond the critical angle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterVolume {
    pub min: Vec3,
    pub max: Vec3,
    /// Absorption coefficients in 1/m, linear RGB, as [`WaterMaterial::absorption`].
    pub absorption: Vec3,
    /// The in-scattering albedo, as [`WaterMaterial::scattering`]: lit by the sun, moon,
    /// environment and ambient light, it is the colour deep water tends to from inside.
    pub scattering: Vec3,
}

impl WaterVolume {
    /// The box `min`..`max` filled with `water`'s absorption and scattering, so the view from
    /// inside matches the surface seen from above.
    pub fn new(min: Vec3, max: Vec3, water: &WaterMaterial) -> Self {
        Self {
            min,
            max,
            absorption: water.absorption,
            scattering: water.scattering,
        }
    }

    /// Whether `point` is inside the box (its faces included).
    pub fn contains(&self, point: Vec3) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }
}

/// Local reflections on water (#228), switched on per viewport with
/// [`Viewport::set_water_reflections`](crate::renderer::Viewport::set_water_reflections): the
/// opaque scene mirrored in each visible water surface's plane, rendered into a texture the water
/// reads in place of the environment's reflection wherever the mirrored scene has something; the
/// environment (or sky) stays the reflection of everything else. Off by default: the low quality
/// tier keeps the environment-only reflection.
///
/// Planes come from the water surfaces in view: an instance of a
/// [`WaterMaterial`] reflects in the horizontal plane through the middle of its bounds, and
/// surfaces whose planes lie within [`Self::plane_tolerance`] of one another share one (a lake
/// and the stream that feeds it at the same level). The nearest [`Self::max_planes`] planes are
/// drawn; a water fragment farther than the tolerance from every drawn plane (a steep stream far
/// from its plane's height) keeps the environment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterReflections {
    /// The reflection textures' size as a share of the render size per axis (0.25 to 1).
    pub scale: f32,
    /// Planes drawn per frame, at most 4: each is one more pass over the opaque scene.
    pub max_planes: u32,
    /// Draws the reflections every this many frames (1: every frame); in between, the water reads
    /// the last ones, which lag a moving camera.
    pub update_interval: u32,
    /// How far in metres a water surface may lie from a plane to use it.
    pub plane_tolerance: f32,
    /// Skips a plane whose water reflects less than this anywhere in view (#271): water's
    /// Fresnel reflectance where the camera sees it nearest grazing, 0.02 looking straight down.
    /// Looking steeply down, its water keeps the environment's reflection. 0 draws every plane.
    pub min_reflectance: f32,
    /// Skips a plane whose water covers less than this share of the frame (#271), a far pond:
    /// its surfaces' bounds on the plane, clipped to the frustum, and with
    /// [`Self::skip_hidden`] also the share of the frame's samples its water was seen to cover
    /// (#357), a strip of a stream past a roof. Every plane's pass is cut to the part of the
    /// frame its water's bounds cover (with the reach of its ripples), so its cost follows their
    /// size. 0 draws every plane whose water is seen.
    pub min_coverage: f32,
    /// How many levels of detail coarser than the camera the mirrored views draw (#294): each
    /// instance's mesh follows that many of the links
    /// [`World::set_coarser_level`](crate::world::World::set_coarser_level) declares, stopping
    /// at a mesh without one; a mesh without links draws itself. 0 draws the camera's levels.
    pub lod_bias: u32,
    /// Skips a plane whose water the camera did not see in a recent frame (#301), or saw cover
    /// less than [`Self::min_coverage`] of it (#357): the main pass counts the samples of each
    /// water draw that pass its depth test, read back a few frames later without waiting, so a
    /// lake behind a ruin or a sliver of a stream between roofs draws no pass. A plane whose
    /// water covered `min_coverage` keeps drawing for 30 frames as its share falls (not when
    /// it is hidden), so it does not pop or flicker at the threshold. A counted share is
    /// scaled by how much the plane's bounds grew since, so a sliver draws again at once as the
    /// camera turns to its water; water that was hidden draws again once its count arrives
    /// (2–3 frames, while it shows the environment's reflection). Only Vulkan counts samples:
    /// on Metal, D3D12 and GL wgpu's queries say only whether any passed, so there only hidden
    /// water is skipped. `false` draws every plane. No effect
    /// in browsers (#317): wgpu's WebGPU backend cannot attach the queries, so every plane draws.
    pub skip_hidden: bool,
}

impl Default for WaterReflections {
    /// Half resolution, two planes, every frame, 0.25 m, skipping planes that reflect under
    /// 2.5 % or cover under 0.1 % of the frame (about 2 000 pixels at 1920 × 1080), one level
    /// of detail coarser than the camera, skipping planes whose water is hidden or seen to
    /// cover under 0.1 %.
    fn default() -> Self {
        Self {
            scale: 0.5,
            max_planes: 2,
            update_interval: 1,
            plane_tolerance: 0.25,
            min_reflectance: 0.025,
            min_coverage: 0.001,
            lod_bias: 1,
            skip_hidden: true,
        }
    }
}

/// Which of the water's #229 effects a viewport draws
/// ([`Viewport::set_water_effects`](crate::renderer::Viewport::set_water_effects)), each switched
/// independently: the quality profiles' water tier
/// ([`QualitySettings::water`](crate::quality::QualitySettings::water)). With none of them the
/// water shades as before them (the low tier's cheap fallback); a material whose parameter for
/// an effect is zero skips it whatever this says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaterEffects {
    /// Local currents from the vertex colour ([`WaterMaterial::vertex_inputs`]); off, the
    /// material's current translates the ripples everywhere.
    pub local_flow: bool,
    /// [`WaterMaterial::waves`].
    pub waves: bool,
    /// [`WaterMaterial::foam`].
    pub foam: bool,
    /// [`WaterMaterial::caustics`].
    pub caustics: bool,
}

impl WaterEffects {
    pub const ALL: Self = Self {
        local_flow: true,
        waves: true,
        foam: true,
        caustics: true,
    };
    pub const NONE: Self = Self {
        local_flow: false,
        waves: false,
        foam: false,
        caustics: false,
    };

    /// The shader's bits (`water.wgsl`'s `WATER_*` constants).
    pub(crate) fn bits(self) -> u32 {
        u32::from(self.local_flow)
            | u32::from(self.waves) << 1
            | u32::from(self.foam) << 2
            | u32::from(self.caustics) << 3
    }
}

impl Default for WaterEffects {
    /// All of them.
    fn default() -> Self {
        Self::ALL
    }
}

impl WaterMaterial {
    /// Moving liquid for a [`LiquidSurface`](crate::fluid::LiquidSurface): water that splashes,
    /// runs and stands centimetres deep. For another liquid set `absorption` (blood, acid and
    /// slime take away most light within centimetres: 50 to 200 per metre), `scattering` (its
    /// own colour) and `glow`; a thick one has weaker ripples.
    pub fn liquid() -> Self {
        Self {
            ripple_scale: 0.22,
            ripple_strength: 0.06,
            ripple_drift: 0.05,
            perceptual_roughness: 0.05,
            refraction: 0.35,
            foam: 0.8,
            foam_depth: 0.5,
            foam_width: 1.0,
            vertex_inputs: true,
            vertex_thickness: true,
            ..Self::default()
        }
    }
}

impl Default for WaterMaterial {
    /// Clear, calm fresh water.
    fn default() -> Self {
        Self {
            absorption: Vec3::new(0.5, 0.2, 0.18),
            scattering: Vec3::new(0.004, 0.012, 0.012),
            flow: Vec2::ZERO,
            flow_space: FlowSpace::World,
            ripple_scale: 1.2,
            ripple_strength: 0.03,
            ripple_drift: 0.04,
            perceptual_roughness: 0.06,
            refraction: 0.02,
            fallback_depth: 4.0,
            waves: 0.0,
            wave_length: 0.3,
            wave_direction: Vec2::ZERO,
            foam: 0.0,
            foam_depth: 0.06,
            foam_width: 0.3,
            caustics: 0.0,
            caustic_scale: 0.35,
            vertex_inputs: false,
            glow: Vec3::ZERO,
            vertex_thickness: false,
            bubbles: 0.0,
            bubble_size: 0.08,
            marbling: 0.0,
            sheen: 0.0,
            double_sided: false,
        }
    }
}
