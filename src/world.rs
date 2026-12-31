//! The consumer's GPU-resident content: meshes, textures and materials uploaded once and kept
//! under stable handles until removed. [`Instance`]s (a mesh, a material and a transform) reach
//! the renderer two ways: retained in the world ([`World::add_instance`], drawn every frame until
//! removed and rewritten only when edited) or listed per frame to [`Renderer::prepare`]. Nothing
//! else is uploaded again.
//! Particle emitters live here too: the consumer advances them with [`World::step_particles`]
//! and the renderer draws every alive particle.

use crate::{
    cull::Aabb,
    grass::{GrassSpecies, GrassTile},
    impostor::ImpostorLayout,
    irradiance_volume::{IrradianceStore, IrradianceVolume},
    material::{
        AlphaMode, FlowSpace, ParallaxMappingMethod, Sampler, StandardMaterial, TextureData,
        UvChannel, WaterMaterial,
    },
    mesh::MeshData,
    mesh_pool::{MeshPool, Placement, VertexBytes, VertexKind},
    particle_sim::ParticlePool,
    particles::{Emitter, EmitterState, ParticleState},
    renderer::{FrameTimestamps, Renderer},
    scene::MAX_CASCADES,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::{collections::VecDeque, sync::Arc};

/// A slot of a [`World`]'s storage and the generation that filled it: what every handle holds
/// (#397). Removing an item frees its slot for the next one, which gets the next generation, so
/// an old handle never names the newer item: using it panics like any removed handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Key {
    pub(crate) index: u32,
    generation: u32,
}

/// A mesh in a [`World`]; valid until [`World::remove_mesh`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId(pub(crate) Key);

/// A texture in a [`World`]; valid until [`World::remove_texture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId(pub(crate) Key);

/// A material in a [`World`]; valid until [`World::remove_material`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub(crate) Key);

/// A particle emitter in a [`World`]; valid until [`World::remove_emitter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EmitterId(pub(crate) Key);

/// A joint palette in a [`World`]; valid until [`World::remove_skin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SkinId(pub(crate) Key);

/// A grass tile in a [`World`] (#298); its blades grow until [`World::remove_grass_tile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GrassTileId(pub(crate) Key);

/// An irradiance volume in a [`World`] (#669); lights until [`World::remove_irradiance_volume`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IrradianceVolumeId(pub(crate) Key);

/// A retained instance in a [`World`]; drawn every frame until [`World::remove_instance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstanceId(pub(crate) Key);

/// One drawn copy of a mesh: listed for one frame, or retained in a [`World`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub mesh: MeshId,
    pub material: MaterialId,
    /// Model matrix. A negative determinant (mirroring) flips the winding, which the renderer
    /// accounts for.
    pub world_from_local: Mat4,
    /// The joint palette a skinned mesh (one with [`MeshData::joints`]) is posed with; `None`
    /// for every other mesh. Instances may share a skin.
    pub skin: Option<SkinId>,
    /// Which shadow views it casts into, and with what mesh. The default is Bevy's: its own
    /// mesh, into every view.
    pub shadow: ShadowCasting,
    /// Its tint and dither fade (#277); the default draws it as its material says.
    pub appearance: Appearance,
    /// Its model matrix the frame before, which temporal anti-aliasing's motion vectors
    /// reproject from (#356, `Viewport::set_temporal_anti_aliasing`); `None` where it stood still
    /// (the camera alone moves it). Only listed instances read it: a viewport remembers where
    /// the world's retained ones were.
    pub previous_world_from_local: Option<Mat4>,
}

/// How one instance looks beyond its material (#277): a colour tint, so one material serves many
/// biome or variety tints, and a dither fade for LOD and distance cross-fades that dissolve
/// instead of popping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Appearance {
    /// Linear RGB multiplying the base colour (with the material's and the vertex colour); may
    /// exceed 1. White (the default) changes nothing.
    pub tint: Vec3,
    /// The share of the instance's pixels drawn, in −1..=1: 1 (the default) draws it whole, `t`
    /// in (0, 1) keeps a screen-space dither pattern's share `t`, and a negative `t − 1` keeps
    /// exactly the complement of `t`'s pixels, so an outgoing LOD at `t` and its incoming
    /// replacement at `t − 1` cover each pixel once. 0 draws nothing. Opaque instances that fade
    /// draw with the masked pipelines (the opaque ones keep early depth testing); shadows and the
    /// SSAO prepass dither alike. Blended materials multiply their alpha by `|fade|` instead.
    pub fade: f32,
}

impl Appearance {
    /// No tint, no fade.
    pub const DEFAULT: Self = Self {
        tint: Vec3::ONE,
        fade: 1.0,
    };

    /// Whether the instance fades (`fade` below 1 once stored).
    pub(crate) fn fades(&self) -> bool {
        self.fade_bits() < u16::MAX
    }

    /// `fade` stored in 16 bits: its [`fade_steps`] plus 32 768, so 1 is exactly 65 535.
    pub(crate) fn fade_bits(&self) -> u16 {
        (fade_steps(self.fade) + 32_768) as u16
    }
}

/// A fade in 32 767 steps per unit, −32 767..=32 767 (NaN draws whole), rounded down so `t` and
/// `t − 1` land exactly 32 767 steps apart.
fn fade_steps(fade: f32) -> i32 {
    if fade.is_nan() {
        return 32_767;
    }
    (fade.clamp(-1.0, 1.0) * 32_767.0).floor() as i32
}

impl Default for Appearance {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Whether a pixel of an instance at `fade` (as [`Appearance::fade`]) is drawn, by its dither
/// value `noise` in [0, 1): the reference of `lit.wgsl`'s `faded_out` and three-lighting's. Both
/// compare in 32 767 steps, so `t` and `t − 1` keep complementary pixels exactly.
pub fn fade_keeps(fade: f32, noise: f32) -> bool {
    let v = fade_steps(fade);
    let n = (noise * 32_767.0) as i32;
    if v >= 0 { n < v } else { n >= 32_767 + v }
}

/// How an instance casts shadows (#185; `packages/three-lighting`'s `notShadowCaster`,
/// `shadowCascades` and `shadowGeometry`). Not Bevy's beyond `casts` (Bevy `NotShadowCaster`);
/// the default casts as Bevy does.
///
/// An instance with anything but the default is culled on the CPU under
/// [`Culling::GpuIndirect`](crate::renderer::Culling::GpuIndirect), and one with a proxy is
/// culled by grid cell like any other when it is retained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowCasting {
    /// Whether it casts into any shadow view: sun cascades, spot maps and point-light faces.
    pub casts: bool,
    /// How many sun cascades, nearest first, it casts into (0 none; [`MAX_CASCADES`] or more
    /// every one). Spot and point views ignore it. Small detail need not darken far cascades,
    /// whose texels are larger than it.
    pub sun_cascades: u8,
    /// The mesh it casts with into each sun cascade, nearest first; `None` casts its own. Spot
    /// and point views take the first. A proxy draws with the instance's transform, material
    /// and skin, so it needs the streams the shadow pass reads: positions, the joints and
    /// weights of a skinned instance (the same skeleton), and the UVs under an alpha-masked
    /// material.
    pub proxies: [Option<MeshId>; MAX_CASCADES],
}

impl ShadowCasting {
    /// Its own mesh into every view (the default).
    pub const ALL: Self = Self {
        casts: true,
        sun_cascades: MAX_CASCADES as u8,
        proxies: [None; MAX_CASCADES],
    };
    /// No shadow anywhere (Bevy `NotShadowCaster`).
    pub const NONE: Self = Self {
        casts: false,
        ..Self::ALL
    };

    /// The same proxy for every cascade and for spot and point views.
    pub const fn proxy(mesh: MeshId) -> Self {
        Self {
            proxies: [Some(mesh); MAX_CASCADES],
            ..Self::ALL
        }
    }

    /// Whether it casts into sun cascade `cascade` (0 the nearest).
    pub(crate) fn casts_into_cascade(&self, cascade: u32) -> bool {
        self.casts && cascade < u32::from(self.sun_cascades)
    }

    /// The sun cascades it casts into, at most `MAX_CASCADES`.
    pub(crate) fn cascades(&self) -> u8 {
        if self.casts {
            self.sun_cascades.min(MAX_CASCADES as u8)
        } else {
            0
        }
    }

    /// Whether it casts with another mesh than it draws with into any view.
    pub(crate) fn has_proxy(&self) -> bool {
        self.proxies.iter().any(Option::is_some)
    }
}

impl Default for ShadowCasting {
    fn default() -> Self {
        Self::ALL
    }
}

/// What a mesh is one level of detail coarser ([`World::set_coarser_level`], #294): the views
/// that draw coarser than the camera, the water reflections' mirrored views
/// ([`WaterReflections::lod_bias`](crate::material::WaterReflections::lod_bias)), draw an
/// instance of the mesh with this instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoarserLevel {
    /// The coarser level's mesh, drawn with the instance's transform, material and skin: the
    /// same vertex streams (skinned exactly when the mesh is, neither compact; the second UV set,
    /// #337, may differ) and a material both levels share, as one level's primitives share their
    /// materials with the next.
    Mesh(MeshId),
    /// The coarser level has no such part (a tree's leaf cards, which its coarser shell
    /// replaces): the instance is not drawn there.
    Dropped,
}

/// The vertex streams as the shaders read them: positions (location 0) and normals (1) on
/// their own, so a new pose rewrites just those, then [`SurfaceVertex`], for skinned meshes
/// [`SkinVertex`], and for meshes with a second UV set ([`MeshData::uvs_1`], #337) that set.
///
/// The second UV set (location 8) costs a mesh without one nothing: its pipelines read
/// location 8 from the first set's bytes ([`SURFACE`], [`CONSTANT_SURFACE`]), so `TEXCOORD_1`
/// falls back to `TEXCOORD_0` as in Bevy, and only a mesh with one takes the 8-byte stream
/// [`UV1`] (and pipelines of its own vertex kind).
///
/// [`SURFACE`]: streams::SURFACE
/// [`CONSTANT_SURFACE`]: streams::CONSTANT_SURFACE
/// [`UV1`]: streams::UV1
pub(crate) mod streams {
    pub const POSITIONS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    pub const NORMALS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![1 => Float32x3];
    /// A mesh with a second UV set's and a second surface mask's surface stream: uv, tangent,
    /// colour and wind weights (or the first surface mask).
    pub const SURFACE_UV1_MASK1: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        2 => Float32x2, 3 => Float32x4, 4 => Float32x4, 7 => Unorm8x4
    ];
    /// Those and location 9 over the wind weights' bytes, for meshes without a second surface
    /// mask (#549; `lit.wgsl`'s `SURFACE_MASK_1` is off for them, so it reads as zero).
    pub const SURFACE_UV1: [wgpu::VertexAttribute; 5] = with_alias(SURFACE_UV1_MASK1, 9, 7);
    /// [`SURFACE_UV1_MASK1`] and location 8 over the uv's bytes, for meshes without a second UV
    /// set.
    pub const SURFACE_MASK1: [wgpu::VertexAttribute; 5] = with_alias(SURFACE_UV1_MASK1, 8, 2);
    /// Both aliases: meshes with neither.
    pub const SURFACE: [wgpu::VertexAttribute; 6] = with_alias(SURFACE_UV1, 8, 2);
    /// `TEXCOORD_1` (#337), in a stream of its own.
    pub const UV1: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![8 => Float32x2];
    /// `_SURFACE_MASK_1` (#549), in a stream of its own.
    pub const MASK1: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![9 => Unorm8x4];
    pub const SKIN: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![5 => Uint16x4, 6 => Float32x4];
    /// Compact vertices (`crate::compact`): quantized positions, the normal and colour in one
    /// stream, and uv, tangent and wind weights read at stride 0 from a constant buffer.
    pub const COMPACT_POSITIONS: [wgpu::VertexAttribute; 1] =
        wgpu::vertex_attr_array![0 => Unorm16x4];
    pub const COMPACT_NORMALS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![1 => Snorm8x4, 4 => Unorm8x4];
    pub const CONSTANT_SURFACE: [wgpu::VertexAttribute; 5] = with_alias(
        with_alias::<3, 4>(
            wgpu::vertex_attr_array![2 => Float32x2, 3 => Float32x4, 7 => Unorm8x4],
            8,
            2,
        ),
        9,
        7,
    );
    /// The constant buffer [`CONSTANT_SURFACE`] reads: all zeros.
    pub const CONSTANT_SURFACE_BYTES: usize = 28;
    // It ends with the wind weights' four bytes.
    const _: () = assert!(CONSTANT_SURFACE[2].offset + 4 == CONSTANT_SURFACE_BYTES as u64);

    /// `attributes` and location `location` reading the bytes of the one at `source`: vertex
    /// attributes may overlap within a stream.
    const fn with_alias<const N: usize, const M: usize>(
        attributes: [wgpu::VertexAttribute; N],
        location: u32,
        source: u32,
    ) -> [wgpu::VertexAttribute; M] {
        assert!(M == N + 1);
        let mut i = 0;
        while attributes[i].shader_location != source {
            i += 1;
        }
        let mut out = [wgpu::VertexAttribute {
            shader_location: location,
            ..attributes[i]
        }; M];
        let mut i = 0;
        while i < N {
            out[i] = attributes[i];
            i += 1;
        }
        out
    }
}

/// The attributes a pose leaves alone: uv, tangent, colour and the wind's weights (#312).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SurfaceVertex {
    uv: [f32; 2],
    tangent: [f32; 4],
    color: [f32; 4],
    wind: [u8; 4],
}

/// `JOINTS_0` and `WEIGHTS_0`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SkinVertex {
    joints: [u16; 4],
    weights: [f32; 4],
}

/// `MaterialUniform::flags` (mirrored in `lit.wgsl`).
pub(crate) mod flags {
    pub const BASE_COLOR_TEXTURE: u32 = 1;
    pub const EMISSIVE_TEXTURE: u32 = 2;
    pub const METALLIC_ROUGHNESS_TEXTURE: u32 = 4;
    pub const OCCLUSION_TEXTURE: u32 = 8;
    pub const NORMAL_MAP: u32 = 16;
    pub const DOUBLE_SIDED: u32 = 32;
    pub const UNLIT: u32 = 64;
    pub const ALPHA_MASK: u32 = 128;
    pub const ALPHA_BLEND: u32 = 256;
    /// A [`Wear`](crate::material::Wear) mask is bound (#215); its kind is in [`WEAR_KIND_SHIFT`]'s
    /// two bits.
    pub const WEAR: u32 = 512;
    pub const WEAR_KIND_SHIFT: u32 = 10;
    /// A [`Sampling`](crate::material::Sampling) that is not plain (#263); its modes are in
    /// `MaterialUniform::sampling_mode`.
    pub const SAMPLING: u32 = 4096;
    /// [`SpecularAntiAliasing`](crate::material::SpecularAntiAliasing) (#264): its variance and
    /// threshold are `MaterialUniform::sampling[2].yz`.
    pub const SPECULAR_AA: u32 = 8192;
    /// A double-sided material's [`BackFaceNormals`](crate::material::BackFaceNormals) (#278),
    /// two bits.
    pub const BACK_FACE_SHIFT: u32 = 14;
    /// A [`FoliageWind`](crate::wind::FoliageWind) (#273): `MaterialUniform::wind`.
    pub const WIND: u32 = 1 << 16;
    /// Its branch and leaf weights come from the vertex colour.
    pub const WIND_VERTEX_COLOR: u32 = 1 << 17;
    /// [`AlphaMode::AlphaToCoverage`] (#276), with [`ALPHA_MASK`].
    pub const ALPHA_TO_COVERAGE: u32 = 1 << 18;
    /// A [`CardFade`](crate::material::CardFade) (#299): `MaterialUniform::card_fade`.
    pub const CARD_FADE: u32 = 1 << 19;
    /// The wind's branch and leaf weights come from their own attribute, `_WIND` (#312).
    pub const WIND_ATTRIBUTE: u32 = 1 << 20;
    /// A [`DetailNormal`](crate::material::DetailNormal) (#314): `MaterialUniform::detail`.
    pub const DETAIL_NORMAL: u32 = 1 << 21;
    /// [`Moss`](crate::material::Moss) (#314): `MaterialUniform::moss_color`, `moss`.
    pub const MOSS: u32 = 1 << 22;
    /// [`Wetness`](crate::material::Wetness) (#314): `MaterialUniform::wetness`.
    pub const WETNESS: u32 = 1 << 23;
    /// Its [`WetHeight`](crate::material::WetHeight): `MaterialUniform::wet_height`.
    pub const WET_HEIGHT: u32 = 1 << 24;
    /// An object-space normal map (#329, `NormalMapSpace::Object`), with `NORMAL_MAP`.
    pub const OBJECT_NORMAL_MAP: u32 = 1 << 25;
    /// A [`FoliageVolume`](crate::material::FoliageVolume) (#342): `MaterialUniform::volume_centre`
    /// to `volume_sheen`.
    pub const FOLIAGE_VOLUME: u32 = 1 << 26;
    /// A [`StandardMaterial::depth_map`] (#362): `MaterialUniform::parallax`.
    pub const DEPTH_MAP: u32 = 1 << 27;
    /// [`BakedOcclusion::micro_shadowing`](crate::material::BakedOcclusion) (#373), with
    /// `OCCLUSION_TEXTURE`.
    pub const MICRO_SHADOWING: u32 = 1 << 28;
    /// [`BakedOcclusion::specular_occlusion`](crate::material::BakedOcclusion) (#373), with
    /// `OCCLUSION_TEXTURE`.
    pub const BAKED_SPECULAR_OCCLUSION: u32 = 1 << 29;
    /// An [`OctahedralImpostor`](crate::impostor::OctahedralImpostor) (#388):
    /// `MaterialUniform::impostor`, `impostor_grid`.
    pub const IMPOSTOR: u32 = 1 << 30;
    /// A [`LayeredSurface`](crate::layered::LayeredSurface) (#393): `MaterialUniform::layered_*`;
    /// its layers' textures in the texture slots, none of the texture flags set.
    pub const LAYERED: u32 = 1 << 31;
}

/// Texture slots a lit material's bind group holds (base colour, emissive, metallic-roughness,
/// occlusion, normal map, wear mask, detail normal and surface mask, #314, and depth map, #362),
/// each with its sampler.
pub(crate) const MATERIAL_TEXTURES: usize = 9;
/// The first slots, which a water material's group holds: the water part's lighting group
/// already reads the scene's depth, colour and reflections, and a stage holds at most 16
/// sampled textures.
pub(crate) const WATER_MATERIAL_TEXTURES: usize = 6;
/// The slots a layered surface's texture arrays take (#549): the emissive's and the depth
/// map's, which a layered material does not read. They are 2D array bindings for every
/// material; a plain texture binds as an array of one layer, read at layer 0. The stage's 16
/// sampled textures are full, so the arrays take slots rather than add bindings.
pub(crate) const LAYER_COLOR_SLOT: usize = 1;
pub(crate) const LAYER_NORMAL_SLOT: usize = 8;
pub(crate) const ARRAY_SLOTS: [usize; 2] = [LAYER_COLOR_SLOT, LAYER_NORMAL_SLOT];

/// `MaterialUniform::uv_channels` (mirrored in `lit.wgsl`'s `uv_of`): bit `i` set when texture
/// slot `i` (in [`MATERIAL_TEXTURES`]' order) holds a texture read at [`UvChannel::Uv1`] (#337).
/// The first five bits are the texture flags' own, bit 8 the depth map's (#362). Unbound slots, the
/// wear mask and the detail normal (which tile with `TEXCOORD_0`) and a water material's (`lit`
/// false) stay clear, so a material without a texture on `Uv1` is byte-identical.
fn uv_channel_bits(m: &StandardMaterial, lit: bool, active: crate::features::FeatureSet) -> u32 {
    let bit = |texture: Option<TextureId>, channel: UvChannel, slot: u32| {
        u32::from(texture.is_some() && channel == UvChannel::Uv1) << slot
    };
    if lit && active.contains(crate::features::Feature::Layered) {
        // A layered surface's (#393) slots hold its layers, which are projected: only the mask
        // texture and an object-space normal map (#609) are read at a UV set.
        let object_map = m
            .normal_map_texture
            .filter(|_| active.contains(crate::features::Feature::ObjectNormalMap));
        return bit(object_map, m.normal_map_channel, 4)
            | bit(m.surface_mask_texture, m.surface_mask_channel, 7);
    }
    bit(m.base_color_texture, m.base_color_channel, 0)
        | bit(m.emissive_texture, m.emissive_channel, 1)
        | bit(
            m.metallic_roughness_texture,
            m.metallic_roughness_channel,
            2,
        )
        | bit(m.occlusion_texture, m.occlusion_channel, 3)
        | bit(m.normal_map_texture, m.normal_map_channel, 4)
        | bit(
            m.surface_mask_texture.filter(|_| lit),
            m.surface_mask_channel,
            7,
        )
        | bit(m.depth_map.filter(|_| lit), m.depth_map_channel, 8)
}

/// The features a lit material is drawn with (#399): resolved once per add or set.
///
/// # Panics
///
/// On conflicting features, naming them.
fn lit_features(m: &StandardMaterial) -> crate::features::ResolvedFeatures {
    m.features().unwrap_or_else(|conflict| panic!("{conflict}"))
}

/// `MaterialUniform::sampling_mode.x` (mirrored in `lit.wgsl`'s `SAMPLING_*`): the mapping in
/// bits 0–1, the planar axis in 2–3, hex tiling in 4, its rotation in 5–6, its weight in 7 and
/// macro noise in 8.
mod sampling_bits {
    pub const PLANAR: u32 = 1;
    pub const TRIPLANAR: u32 = 2;
    pub const AXIS_SHIFT: u32 = 2;
    pub const HEX: u32 = 1 << 4;
    pub const ROTATION_SHIFT: u32 = 5;
    pub const HEIGHT_ALPHA: u32 = 1 << 7;
    pub const MACRO: u32 = 1 << 8;
}

/// A [`Sampling`](crate::material::Sampling)'s uniform: the mode bits and seed, and
/// `[metres per tile, hex scale, exponent, contrast]`, `[hex skip, triplanar sharpness,
/// triplanar skip, macro scale (m)]`, `[macro strength, specular AA variance, specular AA
/// threshold (#264, filled in by `material_uniform`), 0]`.
fn sampling_uniform(s: &crate::material::Sampling) -> ([u32; 4], [Vec4; 3]) {
    use crate::material::{Axis, HexRotation, HexWeight, MacroVariation, Mapping, Stochastic};
    use sampling_bits::*;
    let (mut bits, mut seed) = (0, 0);
    let (mut metres, mut sharpness, mut tri_skip) = (1.0, 4.0, 0.0);
    match s.mapping {
        Mapping::Uv0 => {}
        Mapping::WorldPlanar {
            up,
            metres_per_tile,
        } => {
            let axis = match up {
                Axis::X => 0,
                Axis::Y => 1,
                Axis::Z => 2,
            };
            bits |= PLANAR | axis << AXIS_SHIFT;
            metres = metres_per_tile;
        }
        Mapping::Triplanar {
            metres_per_tile,
            sharpness: k,
            skip_below,
        } => {
            bits |= TRIPLANAR;
            metres = metres_per_tile;
            sharpness = k.clamp(1.0, 64.0);
            tri_skip = skip_below.clamp(0.0, 0.3);
        }
    }
    let mut hex = [1.0, 7.0, 0.6, 0.0];
    if let Stochastic::Hex(h) = s.stochastic {
        bits |= HEX;
        bits |= match h.rotation {
            HexRotation::Free => 0,
            HexRotation::Flip => 1,
            HexRotation::None => 2,
        } << ROTATION_SHIFT;
        if h.weight == HexWeight::HeightAlpha {
            bits |= HEIGHT_ALPHA;
        }
        hex = [
            h.scale.max(1e-3),
            h.exponent.clamp(1.0, 64.0),
            h.contrast.clamp(0.01, 0.99),
            h.skip_below.clamp(0.0, 0.3),
        ];
        seed = h.seed;
    }
    let (mut macro_scale, mut strength) = (1.0, 0.0);
    if let MacroVariation::Noise {
        scale_m,
        strength: k,
    } = s.macro_variation
    {
        bits |= MACRO;
        macro_scale = scale_m.max(1e-3);
        strength = k.clamp(0.0, 1.0);
    }
    (
        [bits, seed, 0, 0],
        [
            Vec4::new(metres.max(1e-4), hex[0], hex[1], hex[2]),
            Vec4::new(hex[3], sharpness, tri_skip, macro_scale),
            Vec4::new(strength, 0.0, 0.0, 0.0),
        ],
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialColors {
    base_color: Vec4,
    emissive: Vec4,
}

impl MaterialColors {
    fn new(base_color: Vec4, emissive: Vec3) -> Self {
        Self {
            base_color,
            emissive: emissive.extend(1.0),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    colors: MaterialColors,
    metallic: f32,
    perceptual_roughness: f32,
    reflectance: f32,
    /// Mask: the material's cutoff. Blend: the shadow-pass cutoff (Bevy
    /// `PREMULTIPLIED_ALPHA_CUTOFF`).
    alpha_cutoff: f32,
    flags: u32,
    /// The texture slots read at `TEXCOORD_1` (#337, [`uv_channel_bits`]).
    uv_channels: u32,
    /// The [`CardFade`](crate::material::CardFade) (#299; zero without): the facing at which
    /// a card starts to fade, and at which it is gone.
    card_fade: [f32; 2],
    /// A [`WaterMaterial`]'s parameters (zero for others): xyz absorption (1/m), w ripple
    /// strength.
    water_absorption: Vec4,
    /// rgb scattering albedo, w ripple drift (m/s).
    water_scattering: Vec4,
    /// xy current (m/s), z ripple scale (m), w 1 for [`FlowSpace::Uv`].
    water_flow: Vec4,
    /// x fallback depth (m), y refraction, z bits: 1 for [`WaterMaterial::vertex_inputs`], 2 for
    /// [`WaterMaterial::vertex_thickness`], w foam width (m).
    water_params: Vec4,
    /// x wave slope, y longest wavelength (m), zw wave direction (unit; zero: downstream).
    water_waves: Vec4,
    /// x foam, y foam depth (m), z caustics, w caustic cell (m).
    water_effects: Vec4,
    /// x bubbles, y bubble size (m), z marbling, w sheen.
    water_liquid: Vec4,
    /// x the [`Wear`](crate::material::Wear) amount in [0, 1] (zero without a mask).
    wear: Vec4,
    /// The [`Sampling`](crate::material::Sampling) (#263; zero when plain): x the mode bits, y
    /// the hex seed ([`sampling_uniform`]).
    sampling_mode: [u32; 4],
    sampling: [Vec4; 3],
    /// The [`FoliageWind`](crate::wind::FoliageWind) (#273; zero without): sway, height, branch,
    /// flutter.
    wind: Vec4,
    /// The [`Translucency`](crate::material::Translucency) (#274; zero without): diffuse
    /// transmission, thickness, forward scatter, its exponent.
    translucency: Vec4,
    /// The [`DetailNormal`](crate::material::DetailNormal) (#314; zero without): repeats per
    /// base repeat, strength, fade start and end (m).
    detail: Vec4,
    /// The [`Moss`](crate::material::Moss) (#314; zero without): rgb albedo, w roughness;
    /// facing, softness, amount, flatten.
    moss_color: Vec4,
    moss: Vec4,
    /// The [`Wetness`](crate::material::Wetness) (#314; zero without): amount, darkening,
    /// roughness; its height's level (m) and fade (m).
    wetness: Vec4,
    wet_height: Vec4,
    /// The moss's and the wetness's [`SurfaceMask`](crate::material::SurfaceMask) sources.
    surface_masks: [u32; 4],
    /// The [`FoliageVolume`](crate::material::FoliageVolume) (#342; zero without): its centre (mesh
    /// frame, m) and near share; its half-axes (m) and far share; the distance (m) of the far
    /// share, the interior shade, the density and the self-shadow share; the sheen (linear RGB)
    /// and its perceptual roughness.
    volume_centre: Vec4,
    volume_radii: Vec4,
    volume: Vec4,
    volume_sheen: Vec4,
    /// The parallax mapping (#362; zero without a depth map): depth scale (UV units of the
    /// depth map's set), most layers, relief mapping's binary steps and 1 for relief mapping;
    /// the [`ParallaxFade`](crate::material::ParallaxFade)'s start and end (m; zero without).
    parallax: Vec4,
    parallax_fade: Vec4,
    /// The [`OctahedralImpostor`](crate::impostor::OctahedralImpostor) (#388; zero without): the
    /// sphere's centre (mesh frame, m) and radius; frames per side, 1 for the whole-sphere
    /// layout, the depth range (m; zero without a normal map, which holds the depth).
    impostor: Vec4,
    impostor_grid: Vec4,
    /// The [`LayeredSurface`](crate::layered::LayeredSurface) (#393, #549; zero without,
    /// `crate::layered::uniform`): the mode bits, mask channels, cover terms and aliases; per
    /// layer 1 / metres per tile, roughness and normal strength, and its array layers; per
    /// overlay its cover (threshold start and width, amount), its slope and aspect terms and its
    /// aspect direction; the cavity colour and strength; the triplanar sharpness and skip.
    layered_mode: [u32; 4],
    layered_layers: [Vec4; crate::layered::MAX_LAYERS],
    layered_index: [[u32; 4]; 2],
    layered_cover: [Vec4; crate::layered::MAX_OVERLAYS],
    layered_terms: [Vec4; crate::layered::MAX_OVERLAYS],
    layered_aspect: [Vec4; crate::layered::MAX_OVERLAYS],
    layered_cavity: Vec4,
    layered_projection: Vec4,
    /// The layers' hex tiling (#550; zero without): its bits (`crate::layered::bits::HEX`),
    /// and per layer its lattice scale, exponent, contrast and skip, and its seed.
    layered_hex_mode: [u32; 4],
    layered_hex: [Vec4; crate::layered::MAX_LAYERS],
    layered_seed: [[u32; 4]; 2],
}

/// The reflectance that gives water's F0: (1.333 − 1)² / (1.333 + 1)² ≈ 0.02 = 0.16 · r².
const WATER_REFLECTANCE: f32 = 0.353_553_4;

impl WaterMaterial {
    /// The [`StandardMaterial`] fields a water material shares with the lit path: its faces,
    /// roughness and dielectric F0, drawn like a blended material (sorted, no depth writes).
    fn standard(&self) -> StandardMaterial {
        StandardMaterial {
            perceptual_roughness: self.perceptual_roughness,
            reflectance: WATER_REFLECTANCE,
            alpha_mode: AlphaMode::Blend,
            emissive: self.glow.max(Vec3::ZERO),
            double_sided: self.double_sided,
            ..StandardMaterial::default()
        }
    }
}

impl GpuMesh {
    /// Its box in the coordinates its instance rows place (`InstanceData::world_from_local`):
    /// a compact mesh's quantized ones.
    pub(crate) fn row_aabb(&self) -> Aabb {
        match self.compact {
            Some(local_from_quantized) => self.aabb.transformed(local_from_quantized.inverse()),
            None => self.aabb,
        }
    }

    /// The vertex streams it is drawn from.
    pub(crate) fn vertex_kind(&self) -> VertexKind {
        VertexKind::of(self.skinned, self.compact.is_some(), self.uv1, self.mask1)
    }
}

pub(crate) struct GpuMesh {
    /// Its vertices and indices in the world's [`MeshPool`].
    pub at: Placement,
    /// Whether it has a skin stream (joints and weights).
    pub skinned: bool,
    /// Whether it has a second UV set's stream (#337).
    pub uv1: bool,
    /// Whether it has a second surface mask's stream (#549).
    pub mask1: bool,
    pub vertex_count: u32,
    pub index_count: u32,
    /// The indices it takes in the pool: `index_count` but for a cluster mesh, whose every
    /// level is there.
    pub pool_indices: u32,
    pub has_tangents: bool,
    /// Local bounds for frustum culling, computed per upload.
    pub aabb: Aabb,
    /// Skinned meshes: the bind-pose box of the vertices each joint moves (Bevy
    /// `SkinnedMeshBounds`), by joint index.
    pub joint_bounds: Vec<(u16, Aabb)>,
    /// A cluster mesh's hierarchy (`World::add_cluster_mesh`); `index_count` is then its source
    /// clusters', which it draws without virtual geometry.
    pub clusters: Option<std::sync::Arc<crate::virtual_geometry::ClusterTable>>,
    /// A compact mesh's way back from its quantized positions to its own coordinates
    /// (`crate::compact`), which every instance row of it carries; `None` for full vertices.
    pub compact: Option<Mat4>,
    /// The [`World`] tick of its last upload or edit; retained instances of it are derived
    /// again when it is newer than a viewport's copy.
    pub changed: u64,
}

/// An uploaded texture's image, shared by the world's entry for it and every material binding
/// it: removing the texture's handle leaves the materials still using it their image (#397).
struct TextureImage {
    /// Unique per upload (a [`World`] tick; 0 for the white fallback).
    serial: u64,
    texture: wgpu::Texture,
    /// A 2D view (a texture array's first layer).
    view: wgpu::TextureView,
    /// A 2D array view of all its layers (one for a plain texture), for the slots that hold a
    /// layered surface's arrays (#549, [`LAYER_COLOR_SLOT`], [`LAYER_NORMAL_SLOT`]).
    array_view: wgpu::TextureView,
    /// Its array layers: 1 but for [`World::add_texture_array`]'s.
    layers: u32,
    /// What it was uploaded with, for [`World::set_texture_anisotropy`].
    desc: Sampler,
}

/// A texture as a bind group holds it: its image and a sampler at an anisotropy level. A
/// material keeps its own copies, so it never resolves a handle again after it was built or
/// edited.
#[derive(Clone)]
struct BoundTexture {
    /// The handle it was bound through; `None` for the white fallback.
    id: Option<TextureId>,
    image: Arc<TextureImage>,
    /// The anisotropy `sampler` was created with.
    anisotropy: u16,
    sampler: wgpu::Sampler,
}

impl BoundTexture {
    fn serial(&self) -> u64 {
        self.image.serial
    }
}

struct GpuTexture {
    bound: BoundTexture,
    /// The texture and its sampler for the particle pass, built once with the texture rather
    /// than per emitter and frame (#85).
    particle: wgpu::BindGroup,
}

pub(crate) struct GpuMaterial {
    pub material: StandardMaterial,
    /// The features it is drawn with, resolved when it was built or set (#399): draws read
    /// these instead of deciding again.
    pub features: crate::features::FeatureSet,
    /// A [`WaterMaterial`] (`World::add_water_material`): drawn in the water part of the main
    /// pass, never into shadow maps.
    pub water: bool,
    /// Water whose plane may take a planar reflection: a level, not the closed surface of
    /// moving liquid ([`WaterMaterial::vertex_thickness`]), which would ask for one per drop.
    pub mirrors: bool,
    pub group: wgpu::BindGroup,
    /// The uniform the bind group holds; `set_material` writes it in place while the
    /// textures stay the same.
    uniform: wgpu::Buffer,
    /// The textures the bind group holds, in binding order: removed textures stay alive here
    /// for as long as the material binds them.
    textures: [BoundTexture; MATERIAL_TEXTURES],
    /// The [`World`] tick of the last edit that changed how its instances draw
    /// ([`Self::draws_as`]).
    pub changed: u64,
}

impl GpuMaterial {
    /// All of a material an instance's draw, face and phase depend on; an edit that leaves it
    /// (a colour, a roughness) leaves every instance's row and draw as they are.
    fn draws_as(&self) -> impl PartialEq + use<> {
        (
            std::mem::discriminant(&self.material.alpha_mode),
            self.material.double_sided,
            self.features,
        )
    }
}

/// Slot storage with stable, dense indices; removed slots are reused under a new generation
/// ([`Key`]), so lookups by an old key find nothing.
pub(crate) struct Slots<T> {
    /// Per slot, the generation of its current (or next) item, and the item.
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> Slots<T> {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub(crate) fn insert(&mut self, item: T) -> Key {
        let index = if let Some(i) = self.free.pop() {
            self.slots[i as usize].1 = Some(item);
            i
        } else {
            self.slots.push((0, Some(item)));
            (self.slots.len() - 1) as u32
        };
        Key {
            index,
            generation: self.slots[index as usize].0,
        }
    }

    pub(crate) fn remove(&mut self, key: Key) -> Option<T> {
        let (generation, item) = self.slots.get_mut(key.index as usize)?;
        if *generation != key.generation || item.is_none() {
            return None;
        }
        *generation = generation.wrapping_add(1);
        self.free.push(key.index);
        item.take()
    }

    pub(crate) fn get(&self, key: Key) -> Option<&T> {
        match self.slots.get(key.index as usize)? {
            (generation, Some(item)) if *generation == key.generation => Some(item),
            _ => None,
        }
    }

    pub(crate) fn get_mut(&mut self, key: Key) -> Option<&mut T> {
        match self.slots.get_mut(key.index as usize)? {
            (generation, Some(item)) if *generation == key.generation => Some(item),
            _ => None,
        }
    }

    /// The item in slot `index`, whatever its generation.
    pub(crate) fn at(&self, index: u32) -> Option<&T> {
        self.slots.get(index as usize)?.1.as_ref()
    }

    /// The live item at a known slot, for updating a moved row's storage location.
    pub(crate) fn at_mut(&mut self, index: u32) -> Option<&mut T> {
        self.slots.get_mut(index as usize)?.1.as_mut()
    }

    /// Slots, the empty ones included.
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Every slot's item, `None` where removed.
    fn slots(&self) -> impl Iterator<Item = Option<&T>> {
        self.slots.iter().map(|(_, t)| t.as_ref())
    }

    /// Every item.
    fn values(&self) -> impl Iterator<Item = &T> {
        self.slots().flatten()
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots.iter_mut().filter_map(|(_, t)| t.as_mut())
    }

    /// `(key, item)` of every item.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (Key, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, (generation, t))| {
                let key = Key {
                    index: i as u32,
                    generation: *generation,
                };
                Some((key, t.as_ref()?))
            })
    }

    /// `(key, item)` of every item, mutably.
    fn iter_mut(&mut self) -> impl Iterator<Item = (Key, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, (generation, t))| {
                let key = Key {
                    index: i as u32,
                    generation: *generation,
                };
                Some((key, t.as_mut()?))
            })
    }
}

// Keep sparse frame-to-frame edits cheap without accumulating history for dormant viewports.
const RECENT_INSTANCE_EDITS: usize = 256;

/// What a world keeps on its device; a mirrored world ([`World::mirrored`]) has none.
struct WorldGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    material_layout: wgpu::BindGroupLayout,
    /// Water materials' (#314): without the slots past [`WATER_MATERIAL_TEXTURES`].
    water_material_layout: wgpu::BindGroupLayout,
    particle_layout: wgpu::BindGroupLayout,
    /// Bound for every texture slot a material leaves empty (the shader skips it).
    white: GpuTexture,
    particles: ParticlePool,
    /// The cluster meshes' hierarchies as the GPU reads them (`CutSelection::Gpu`).
    cut_tables: crate::cut_tables::CutTables,
}

const ON_A_DEVICE: &str = "a mirrored World (World::mirrored) has no GPU resources: it is drawn by three-lighting on WebGL 2, not by the Renderer";

/// The device half of a world on a device.
macro_rules! gpu {
    ($w:ident) => {
        $w.gpu.as_deref().expect(ON_A_DEVICE)
    };
}

/// The device half, mutably.
macro_rules! gpu_mut {
    ($w:ident) => {
        $w.gpu.as_deref_mut().expect(ON_A_DEVICE)
    };
}

/// Meshes, textures and materials on one device, or, mirrored ([`World::mirrored`]), for
/// three-lighting to draw on WebGL 2. Handles stay valid until removed and are never
/// handed out again; removing a texture that a material still binds keeps it alive, and
/// bound, for that material (#397).
pub struct World {
    /// `None` when mirrored.
    gpu: Option<Box<WorldGpu>>,
    /// Some when mirrored: its handles and the changes the page has not taken (#551).
    mirror: Option<Box<crate::mirror::store::Store>>,
    meshes: Slots<GpuMesh>,
    /// Each mesh's next coarser level ([`World::set_coarser_level`]), by mesh slot.
    coarser: Vec<Option<CoarserLevel>>,
    /// The meshes' vertex and index buffers.
    pub(crate) mesh_pool: MeshPool,
    textures: Slots<GpuTexture>,
    materials: Slots<GpuMaterial>,
    skins: Slots<Vec<Mat4>>,
    emitters: Slots<EmitterState>,
    /// [`World::set_cosmetic_particle_scale`].
    cosmetic_particle_scale: f32,
    /// [`World::set_texture_anisotropy`].
    texture_anisotropy: u16,
    instances: Slots<Instance>,
    /// Per instance slot, the tick of its last add, set or removal.
    instance_ticks: Vec<u64>,
    /// Recent edits in tick order, shared by viewports preparing at different rates.
    recent_instances: VecDeque<(u64, u32)>,
    /// Counts the edits retained instances depend on (instances, meshes, materials); every
    /// such edit stamps what it changed with the new value.
    tick: u64,
    /// The tick of the last mesh edit, or material edit its instances' draws depend on.
    content_tick: u64,
    /// Tells worlds apart, so a viewport's retained copy follows the world it is given.
    id: u64,
    work: WorldWork,
    /// Texture writes not submitted yet.
    unsubmitted: crate::upload::Unsubmitted,
    /// The grass species and tiles (#298).
    grass: crate::grass::GrassStore,
    /// The irradiance volumes (#669).
    irradiance: IrradianceStore,
}

/// GPU work a [`World`] has done for the consumer's edits since it was created, counted where
/// it is done. Subtract two readings for the work between them: a single edit costs the
/// edited mesh, texture or material alone, whatever else the world holds, and
/// [`Renderer::prepare`] never adds to it (see "Work contracts" in
/// `docs/consumer-integration.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldWork {
    /// Meshes whose GPU buffers were created: `add_mesh`, and `set_mesh` when the vertex or
    /// index count or the skinning changed.
    pub mesh_builds: u64,
    /// Meshes rewritten in their buffers: `set_mesh` of the same topology and
    /// `set_mesh_positions_normals`.
    pub mesh_rewrites: u64,
    /// Textures uploaded (`add_texture`).
    pub texture_uploads: u64,
    /// Materials built (`add_material`, and `set_material` when the textures changed), or bound
    /// again with new samplers (`set_texture_anisotropy`).
    pub material_builds: u64,
    /// Materials rewritten in their uniform buffers: `set_material` with the same textures.
    pub material_rewrites: u64,
    /// Retained instances added, changed or removed (`add_instance`, `set_instance` with a
    /// different value, `remove_instance`). They upload nothing here: the next
    /// [`Renderer::prepare`] of each viewport writes the edited instances alone.
    pub instance_edits: u64,
    /// Times buffers the meshes share grew (doubling) and copied their contents over on the GPU,
    /// uploading nothing (#197). Unskinned and skinned meshes share buffers of their kind (#221);
    /// a kind whose buffers are full opens new ones, and only a mesh too large for them gets
    /// buffers of its own.
    pub mesh_buffer_growths: u64,
    /// Emitter and burst rows uploaded by particle simulation steps.
    pub particle_step_rows: u64,
    /// Free slot ranges examined while placing new or resized particle emitters.
    pub particle_allocation_probes: u64,
    /// Bytes written to GPU staging buffers by particle feeds and simulation steps.
    pub particle_upload_bytes: u64,
    /// Content upload bytes, excluding the particle simulation.
    pub upload_bytes: u64,
}

impl std::ops::Sub for WorldWork {
    type Output = Self;

    fn sub(self, earlier: Self) -> Self {
        Self {
            particle_step_rows: self.particle_step_rows - earlier.particle_step_rows,
            particle_upload_bytes: self.particle_upload_bytes - earlier.particle_upload_bytes,
            particle_allocation_probes: self.particle_allocation_probes
                - earlier.particle_allocation_probes,
            mesh_builds: self.mesh_builds - earlier.mesh_builds,
            mesh_rewrites: self.mesh_rewrites - earlier.mesh_rewrites,
            texture_uploads: self.texture_uploads - earlier.texture_uploads,
            material_builds: self.material_builds - earlier.material_builds,
            material_rewrites: self.material_rewrites - earlier.material_rewrites,
            instance_edits: self.instance_edits - earlier.instance_edits,
            upload_bytes: self.upload_bytes - earlier.upload_bytes,
            mesh_buffer_growths: self.mesh_buffer_growths - earlier.mesh_buffer_growths,
        }
    }
}

impl World {
    /// An empty world on the renderer's device.
    pub fn new(renderer: &Renderer) -> Self {
        let device = renderer.device().clone();
        let queue = renderer.queue().clone();
        let particle_layout = renderer.particle_texture_layout().clone();
        let (white, _) = upload_texture(
            &device,
            &queue,
            &particle_layout,
            &TextureData {
                width: 1,
                height: 1,
                format: wgpu::TextureFormat::Rgba8Unorm,
                levels: vec![vec![255; 4]],
                sampler: Default::default(),
            },
            1,
            1,
            0,
        );
        Self::with(
            Some(Box::new(WorldGpu {
                material_layout: renderer.material_layout().clone(),
                water_material_layout: renderer.water_material_layout().clone(),
                cut_tables: crate::cut_tables::CutTables::new(renderer.device()),
                particle_layout,
                device,
                queue,
                white,
                particles: ParticlePool::new(
                    renderer.device(),
                    renderer.queue(),
                    renderer.sim_pipelines(),
                ),
            })),
            None,
        )
    }

    /// An empty world without a device, which three-lighting draws on WebGL 2 (#551): a page
    /// whose browser has no WebGPU builds the same world it would build on a device, takes its
    /// [`World::mirror_frame`] (or [`World::mirror_changes`]) each frame and applies them to
    /// three-lighting's `WorldMirror` ([`crate::mirror`]). Meshes (compact and cluster ones at
    /// full precision, cluster meshes at their source clusters), textures, materials, water
    /// materials, skins, coarser levels, retained and listed instances, grass (species,
    /// scatter, tiles and interactors) and particle emitters, stepped by
    /// [`World::mirror_step_particles`], are mirrored. Irradiance volumes are kept and
    /// not drawn. [`Renderer`] calls with it panic: it has no GPU resources.
    pub fn mirrored() -> Self {
        Self::with(None, Some(Box::default()))
    }

    /// Whether this world is mirrored ([`World::mirrored`]).
    pub fn is_mirrored(&self) -> bool {
        self.mirror.is_some()
    }

    /// What a mirrored world changed since the last call, for three-lighting's
    /// `WorldMirror.apply` ([`crate::mirror`]): resources added, set and removed, and the
    /// batches, rows and counts of its retained instances and of `listed`, this frame's listed
    /// instances (as [`Renderer::prepare`] takes them). Instances are sorted into batches here,
    /// so the page only writes what it is sent.
    ///
    /// # Panics
    ///
    /// On a world on a device, and when an instance uses a removed mesh, material or skin.
    pub fn mirror_changes(&mut self, listed: &[Instance]) -> crate::mirror::MirrorChanges {
        let mirror = self
            .mirror
            .as_deref_mut()
            .expect("mirror_changes of a World on a device: World::mirrored makes one to mirror");
        mirror.changes(&self.instances, &self.skins, listed, None)
    }

    /// [`World::mirror_changes`] with the frame (#551): after the world's changes, the scene's
    /// environment cube maps when they are not those the page has (by `Arc` identity: they cross
    /// once), and `scene` and `view` (the settings the WebGPU lane sets with
    /// [`Viewport::set_view_settings`](crate::renderer::Viewport::set_view_settings)), which
    /// three-lighting's `WorldMirror.prepare` sets on `Lighting` and the mirror's grass field.
    /// The view settings cross when they changed. The WebGL 2 lane's counterpart of
    /// [`Renderer::prepare`]: a page calls one or the other each frame, with the same world,
    /// scene, settings and listed instances.
    ///
    /// # Panics
    ///
    /// As [`World::mirror_changes`], and on environment cube maps in a format other than
    /// `Rgb9e5Ufloat` or `Rgba16Float`.
    pub fn mirror_frame(
        &mut self,
        scene: &crate::scene::Scene,
        view: &crate::renderer::ViewSettings,
        listed: &[Instance],
    ) -> crate::mirror::MirrorChanges {
        let mirror = self
            .mirror
            .as_deref_mut()
            .expect("mirror_frame of a World on a device: World::mirrored makes one to mirror");
        mirror.changes(&self.instances, &self.skins, listed, Some((scene, view)))
    }

    /// Reserve a handle for texels already on the page, without staging them in this world.
    /// Call `WorldMirror.importTexture` with the returned numeric id and owned RGBA8 levels
    /// before applying any changes that use the handle. Writes and removal use the ordinary
    /// texture methods. For texels in Rust use [`World::add_texture`].
    ///
    /// # Panics
    ///
    /// On a world on a device.
    pub fn reserve_mirror_texture(&mut self) -> (TextureId, u32) {
        self.mirror
            .as_deref_mut()
            .expect("reserve_mirror_texture of a World on a device")
            .reserve_texture()
    }

    /// The id a mirrored world's texture has on the page (`WorldMirror.texture(id)`), for page
    /// code that uses the texture beside the world (an emitter's or an overlay's on WebGL 2);
    /// `None` on a device or for a removed texture.
    pub fn mirror_texture_id(&self, texture: TextureId) -> Option<u32> {
        self.mirror.as_deref()?.textures.get(texture.0).copied()
    }

    /// The edge of the cells a mirrored world batches its instances by, in metres
    /// ([`MIRROR_CELL`](crate::mirror::MIRROR_CELL), 256 m, by default): smaller cells cull closer
    /// to the view, larger ones draw fewer batches; `f32::INFINITY` batches by mesh, material,
    /// fade and shadow casting alone. Every instance is sorted again with the next changes.
    ///
    /// # Panics
    ///
    /// On a world on a device, or for a cell of 0 m or less.
    pub fn set_mirror_cell(&mut self, metres: f32) {
        self.mirror
            .as_deref_mut()
            .expect("set_mirror_cell of a World on a device")
            .set_cell(metres);
    }

    /// Batches a mirrored world's instances are drawn in now (after the last
    /// [`World::mirror_changes`]); 0 on a device.
    pub fn mirror_batches(&self) -> usize {
        self.mirror.as_deref().map_or(0, |m| m.batch_count())
    }

    fn with(gpu: Option<Box<WorldGpu>>, mirror: Option<Box<crate::mirror::store::Store>>) -> Self {
        Self {
            gpu,
            mirror,
            meshes: Slots::new(),
            coarser: Vec::new(),
            mesh_pool: MeshPool::default(),
            textures: Slots::new(),
            materials: Slots::new(),
            skins: Slots::new(),
            emitters: Slots::new(),
            cosmetic_particle_scale: 1.0,
            texture_anisotropy: 1,
            instances: Slots::new(),
            instance_ticks: Vec::new(),
            recent_instances: VecDeque::new(),
            tick: 0,
            content_tick: 0,
            id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            work: WorldWork::default(),
            unsubmitted: Default::default(),
            grass: crate::grass::GrassStore::new(),
            irradiance: IrradianceStore::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_content(&mut self) -> u64 {
        self.content_tick = self.next_tick();
        self.content_tick
    }

    /// Adds an instance that is drawn every frame, in every viewport, until removed, beside
    /// the frame's listed instances (Bevy: a mesh entity in the retained render world). A
    /// viewport writes it to the GPU once and again only after it changes, so static scenery
    /// costs no instance upload per frame. Its mesh, material and skin must outlive it.
    pub fn add_instance(&mut self, instance: Instance) -> InstanceId {
        let slot = self.instances.insert(instance);
        self.stamp_instance(slot.index);
        InstanceId(slot)
    }

    /// Replaces a retained instance (a new transform, mesh, material or skin); the next
    /// [`Renderer::prepare`] draws the new value. Setting the value it already has costs
    /// nothing.
    pub fn set_instance(&mut self, id: InstanceId, instance: Instance) {
        let slot = self
            .instances
            .get_mut(id.0)
            .expect("set_instance on a removed instance");
        if *slot != instance {
            *slot = instance;
            self.stamp_instance(id.0.index);
        }
    }

    /// A retained instance's current value.
    pub fn instance(&self, id: InstanceId) -> Instance {
        *self
            .instances
            .get(id.0)
            .expect("instance() of a removed instance")
    }

    /// Stops drawing a retained instance; its slot may be reused, never its handle.
    pub fn remove_instance(&mut self, id: InstanceId) {
        if self.instances.remove(id.0).is_some() {
            self.stamp_instance(id.0.index);
        }
    }

    fn stamp_instance(&mut self, slot: u32) {
        if let Some(m) = self.mirror.as_deref_mut() {
            m.instance_edited(slot);
        }
        let tick = self.next_tick();
        if self.recent_instances.len() == RECENT_INSTANCE_EDITS {
            self.recent_instances.pop_front();
        }
        self.recent_instances.push_back((tick, slot));
        let slot = slot as usize;
        if self.instance_ticks.len() <= slot {
            self.instance_ticks.resize(slot + 1, 0);
        }
        self.instance_ticks[slot] = tick;
        self.work.instance_edits += 1;
    }

    /// Slots to check when this viewport has seen every edit before the journal starts.
    /// A content edit can invalidate any instance referring to that mesh or material.
    pub(crate) fn recent_instance_slots(
        &self,
        since: u64,
    ) -> Option<impl Iterator<Item = u32> + '_> {
        if since == 0
            || since < self.content_tick
            || (self.recent_instances.len() == RECENT_INSTANCE_EDITS
                && since + 1 < self.recent_instances.front()?.0)
        {
            return None;
        }
        Some(
            self.recent_instances
                .iter()
                .rev()
                .take_while(move |&&(tick, _)| tick > since)
                .map(|&(_, slot)| slot),
        )
    }

    pub(crate) fn instance_slot(&self, slot: u32) -> (Option<(&Instance, u32)>, u64) {
        let (generation, instance) = &self.instances.slots[slot as usize];
        (
            instance.as_ref().map(|i| (i, *generation)),
            self.instance_ticks[slot as usize],
        )
    }

    /// The retained instance in `slot`.
    pub(crate) fn instance_at(&self, slot: u32) -> Option<&Instance> {
        self.instances.at(slot)
    }

    /// Retained-instance slots, the removed ones included.
    pub(crate) fn instance_slot_count(&self) -> usize {
        self.instances.len()
    }

    /// Tells this world apart from every other one.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The tick of the last edit retained instances depend on.
    pub(crate) fn tick(&self) -> u64 {
        self.tick
    }

    /// The tick of the last mesh edit, or material edit its instances' draws depend on.
    pub(crate) fn content_tick(&self) -> u64 {
        self.content_tick
    }

    /// The work done for the consumer's edits so far.
    pub fn work(&self) -> WorldWork {
        WorldWork {
            mesh_buffer_growths: self.mesh_pool.growths,
            particle_allocation_probes: self
                .gpu
                .as_deref()
                .map_or(0, |g| g.particles.allocation_probes),
            particle_upload_bytes: self
                .gpu
                .as_deref()
                .map_or(0, |g| g.particles.uploaded_bytes()),
            ..self.work
        }
    }

    /// Uploads a mesh. Missing uvs and tangents read as zero, missing colours as white.
    pub fn add_mesh(&mut self, mesh: &MeshData) -> MeshId {
        if let Some(m) = self.mirror.as_deref_mut() {
            self.work.mesh_builds += 1;
            return m.add_mesh(mesh, &mesh.indices);
        }
        let gpu = self.gpu_mesh(mesh, Streams::new(mesh));
        MeshId(self.meshes.insert(gpu))
    }

    /// Replaces a mesh's data under the same handle, rewriting its vertices and indices in place
    /// when the vertex and index counts and the skinning are unchanged. A compact mesh becomes a
    /// full one. For a new pose of the
    /// same topology, [`World::set_mesh_positions_normals`] (CPU skinning) or a skinned mesh and
    /// [`World::set_skin`] (GPU skinning) upload far less.
    pub fn set_mesh(&mut self, id: MeshId, mesh: &MeshData) {
        if let Some(m) = self.mirror.as_deref_mut() {
            self.work.mesh_rewrites += 1;
            return m.set_mesh(id, mesh);
        }
        let streams = Streams::new(mesh);
        let old = self.meshes.get(id.0).expect("set_mesh on a removed mesh");
        let in_place = old.vertex_count as usize == mesh.positions.len()
            && old.pool_indices as usize == mesh.indices.len()
            && old.skinned == streams.skin.is_some()
            && old.uv1 == !mesh.uvs_1.is_empty()
            && old.mask1 == !mesh.surface_mask_1.is_empty()
            && old.compact.is_none();
        if !in_place || old.index_count != old.pool_indices {
            self.grass.scatter.draw_revision += 1;
        }
        if !in_place {
            let (at, vertices, indices) = (old.at, old.vertex_count, old.pool_indices);
            if let Some(table) = &old.clusters {
                gpu_mut!(self).cut_tables.remove(&table.rows);
            }
            self.mesh_pool.free(at, vertices, indices);
            let mut gpu = self.gpu_mesh(mesh, streams);
            gpu.changed = self.touch_content();
            *self.meshes.get_mut(id.0).expect("checked above") = gpu;
            return;
        }
        let changed = self.touch_content();
        let slot = self.meshes.get_mut(id.0).expect("checked above");
        slot.changed = changed;
        if let Some(table) = slot.clusters.take() {
            gpu_mut!(self).cut_tables.remove(&table.rows);
        }
        slot.index_count = slot.pool_indices;
        streams.write(&self.mesh_pool, gpu!(self), slot.at, mesh);
        slot.has_tangents = !mesh.tangents.is_empty();
        slot.aabb = Aabb::from_points(&mesh.positions);
        slot.joint_bounds = joint_bounds(mesh);
        self.work.mesh_rewrites += 1;
        self.work.upload_bytes += streams.bytes(mesh);
    }

    /// Rewrites only a mesh's positions and normals, one per vertex, keeping its other
    /// attributes and its indices: a CPU-skinned or morphed pose of an unchanged topology. Two
    /// buffer writes of 12 bytes per vertex each, no re-interleaving. Not for compact meshes. Skinned meshes take their
    /// poses through [`World::set_skin`] instead (their per-joint bounds stay those of the
    /// first upload).
    pub fn set_mesh_positions_normals(&mut self, id: MeshId, positions: &[Vec3], normals: &[Vec3]) {
        if let Some(m) = self.mirror.as_deref_mut() {
            self.work.mesh_rewrites += 1;
            return m.set_positions_normals(id, positions, normals);
        }
        let changed = self.touch_content();
        let slot = self
            .meshes
            .get_mut(id.0)
            .expect("set_mesh_positions_normals on a removed mesh");
        assert!(
            slot.compact.is_none(),
            "set_mesh_positions_normals on a compact mesh: use set_mesh or a new compact mesh"
        );
        slot.changed = changed;
        let n = slot.vertex_count as usize;
        assert!(
            positions.len() == n && normals.len() == n,
            "{} positions and {} normals for a mesh of {n} vertices",
            positions.len(),
            normals.len()
        );
        self.mesh_pool.write(
            &gpu!(self).device,
            &gpu!(self).queue,
            slot.at,
            VertexBytes {
                positions: Some(bytemuck::cast_slice(positions)),
                normals: Some(bytemuck::cast_slice(normals)),
                ..VertexBytes::default()
            },
            &[],
        );
        slot.aabb = Aabb::from_points(positions);
        self.work.mesh_rewrites += 1;
        self.work.upload_bytes += (size_of_val(positions) + size_of_val(normals)) as u64;
    }

    fn gpu_mesh(&mut self, mesh: &MeshData, streams: Streams) -> GpuMesh {
        self.work.mesh_builds += 1;
        self.work.upload_bytes += streams.bytes(mesh);
        let (vertices, indices) = (mesh.positions.len() as u32, mesh.indices.len() as u32);
        let (skinned, uv1) = (streams.skin.is_some(), !mesh.uvs_1.is_empty());
        let mask1 = !mesh.surface_mask_1.is_empty();
        let at = self.mesh_pool.place(
            &gpu!(self).device,
            &gpu!(self).queue,
            vertices,
            indices,
            VertexKind::of(skinned, false, uv1, mask1),
            false,
        );
        streams.write(&self.mesh_pool, gpu!(self), at, mesh);
        GpuMesh {
            at,
            skinned,
            uv1,
            mask1,
            vertex_count: vertices,
            index_count: indices,
            pool_indices: indices,
            has_tangents: !mesh.tangents.is_empty(),
            aabb: Aabb::from_points(&mesh.positions),
            joint_bounds: joint_bounds(mesh),
            clusters: None,
            compact: None,
            changed: 0,
        }
    }

    /// Places and writes `mesh` in compact vertices (`crate::compact`).
    fn gpu_compact_mesh(
        &mut self,
        mesh: &MeshData,
        quantum: f32,
    ) -> Result<GpuMesh, crate::compact::CompactError> {
        let encoded = crate::compact::encode(mesh, quantum)?;
        self.work.mesh_builds += 1;
        let (vertices, indices) = (mesh.positions.len() as u32, mesh.indices.len() as u32);
        // 16-bit indices where every vertex is within reach of one (#165).
        let index16 = vertices <= crate::compact::MAX_INDEX16_VERTICES;
        self.work.upload_bytes += u64::from(vertices) * crate::compact::COMPACT_VERTEX_BYTES;
        let at = self.mesh_pool.place(
            &gpu!(self).device,
            &gpu!(self).queue,
            vertices,
            indices,
            VertexKind::Compact,
            index16,
        );
        self.work.upload_bytes += self.mesh_pool.write(
            &gpu!(self).device,
            &gpu!(self).queue,
            at,
            VertexBytes {
                positions: Some(bytemuck::cast_slice(&encoded.positions)),
                normals: Some(bytemuck::cast_slice(&encoded.normal_color)),
                ..VertexBytes::default()
            },
            &mesh.indices,
        );
        Ok(GpuMesh {
            at,
            skinned: false,
            uv1: false,
            mask1: false,
            vertex_count: vertices,
            index_count: indices,
            pool_indices: indices,
            has_tangents: false,
            aabb: encoded.aabb,
            joint_bounds: Vec::new(),
            clusters: None,
            compact: Some(encoded.local_from_quantized),
            changed: 0,
        })
    }

    /// Uploads a mesh in compact vertices (#165, `crate::compact`): 16 bytes a vertex instead
    /// of 68, positions rounded to a grid of `quantum` metres (meshes that share border
    /// vertices keep sharing them exactly when they share the quantum), normals and colours to
    /// 8 bits. It draws through the usual pipelines and materials, like any mesh. Errors for a
    /// mesh with UVs, tangents, wind weights or a skin, or one more than 65 535 quanta across.
    pub fn add_compact_mesh(
        &mut self,
        mesh: &MeshData,
        quantum: f32,
    ) -> Result<MeshId, crate::compact::CompactError> {
        if let Some(m) = self.mirror.as_deref_mut() {
            crate::compact::encode(mesh, quantum)?;
            self.work.mesh_builds += 1;
            let id = m.add_mesh(mesh, &mesh.indices);
            return Ok(m.mark_compact(id));
        }
        let gpu = self.gpu_compact_mesh(mesh, quantum)?;
        Ok(MeshId(self.meshes.insert(gpu)))
    }

    /// Uploads a mesh with its cluster hierarchy (#165, experimental; see
    /// [`crate::virtual_geometry`]): every level's vertices and indices once. Its instances draw
    /// like any mesh's, at the source clusters, unless a viewport turns on
    /// [`VirtualGeometry::Cut`](crate::virtual_geometry::VirtualGeometry::Cut). Errors when
    /// the hierarchy is inconsistent. [`World::set_mesh`] on it drops the hierarchy.
    pub fn add_cluster_mesh(
        &mut self,
        data: &crate::virtual_geometry::ClusterMeshData,
    ) -> Result<MeshId, crate::virtual_geometry::ClusterError> {
        if let Some(m) = self.mirror.as_deref_mut() {
            let table = data.table()?;
            self.work.mesh_builds += 1;
            let id = m.add_mesh(
                &data.mesh,
                &data.mesh.indices[..table.source_indices as usize],
            );
            return Ok(m.mark_compact(id));
        }
        let table = data.table()?;
        let gpu = self.gpu_mesh(&data.mesh, Streams::new(&data.mesh));
        Ok(self.insert_cluster_mesh(gpu, table))
    }

    /// [`World::add_cluster_mesh`] in compact vertices ([`World::add_compact_mesh`]): the
    /// hierarchy's every level at 16 bytes a vertex. Errors like both.
    pub fn add_compact_cluster_mesh(
        &mut self,
        data: &crate::virtual_geometry::ClusterMeshData,
        quantum: f32,
    ) -> Result<MeshId, crate::virtual_geometry::ClusterError> {
        if let Some(m) = self.mirror.as_deref_mut() {
            let table = data.table()?;
            crate::compact::encode(&data.mesh, quantum)
                .map_err(crate::virtual_geometry::ClusterError::Compact)?;
            self.work.mesh_builds += 1;
            let id = m.add_mesh(
                &data.mesh,
                &data.mesh.indices[..table.source_indices as usize],
            );
            return Ok(m.mark_compact(id));
        }
        let table = data.table()?;
        let gpu = self
            .gpu_compact_mesh(&data.mesh, quantum)
            .map_err(crate::virtual_geometry::ClusterError::Compact)?;
        Ok(self.insert_cluster_mesh(gpu, table))
    }

    /// Uploads a checked hierarchy's tables for `gpu` and keeps it.
    fn insert_cluster_mesh(
        &mut self,
        mut gpu: GpuMesh,
        mut table: crate::virtual_geometry::ClusterTable,
    ) -> MeshId {
        let bytes;
        (table.rows, bytes) = {
            let g = gpu_mut!(self);
            g.cut_tables.add(&g.device, &g.queue, &table)
        };
        self.work.upload_bytes += bytes;
        gpu.index_count = table.source_indices;
        gpu.clusters = Some(std::sync::Arc::new(table));
        MeshId(self.meshes.insert(gpu))
    }

    /// A removed mesh's coarser-level links go with it, from it and to it, so a reused slot
    /// starts without any.
    fn unlink_coarser(&mut self, mesh: MeshId) {
        if let Some(link) = self.coarser.get_mut(mesh.0.index as usize) {
            *link = None;
        }
        for link in &mut self.coarser {
            if *link == Some(CoarserLevel::Mesh(mesh)) {
                *link = None;
            }
        }
    }

    pub fn remove_mesh(&mut self, mesh: MeshId) {
        if let Some(m) = self.mirror.as_deref_mut() {
            if m.remove_mesh(mesh) {
                self.unlink_coarser(mesh);
            }
            return;
        }
        // An old handle removes nothing, least of all the links of the slot's newer mesh.
        if self.meshes.get(mesh.0).is_none() {
            return;
        }
        self.unlink_coarser(mesh);
        if let Some(gpu) = self.meshes.remove(mesh.0) {
            self.mesh_pool
                .free(gpu.at, gpu.vertex_count, gpu.pool_indices);
            if let Some(table) = &gpu.clusters {
                gpu_mut!(self).cut_tables.remove(&table.rows);
            }
        }
    }

    /// Declares `mesh`'s next coarser level of detail (#294), or with `None` that it has none
    /// (the default). The engine picks no level itself: the consumer draws the level it chooses
    /// for the camera, and views that draw coarser, the water reflections' mirrored views
    /// ([`WaterReflections::lod_bias`](crate::material::WaterReflections::lod_bias)), follow
    /// these links from it, one per level, stopping at a mesh without one. A link to a
    /// [`CoarserLevel::Mesh`] of other vertex streams (skinned where `mesh` is not, or either
    /// compact) is not followed. Removing either mesh removes the link.
    pub fn set_coarser_level(&mut self, mesh: MeshId, coarser: Option<CoarserLevel>) {
        if let Some(m) = self.mirror.as_deref() {
            assert!(
                m.meshes.get(mesh.0).is_some(),
                "set_coarser_level on a removed mesh"
            );
            if let Some(CoarserLevel::Mesh(c)) = coarser {
                assert!(m.meshes.get(c.0).is_some(), "a removed coarser level");
                assert_ne!(c, mesh, "a mesh is not its own coarser level");
            }
            let i = mesh.0.index as usize;
            if self.coarser.len() <= i {
                self.coarser.resize(i + 1, None);
            }
            self.coarser[i] = coarser;
            return;
        }
        assert!(
            self.meshes.get(mesh.0).is_some(),
            "set_coarser_level on a removed mesh"
        );
        if let Some(CoarserLevel::Mesh(c)) = coarser {
            assert!(self.meshes.get(c.0).is_some(), "a removed coarser level");
            assert_ne!(c, mesh, "a mesh is not its own coarser level");
        }
        let i = mesh.0.index as usize;
        if self.coarser.len() <= i {
            self.coarser.resize(i + 1, None);
        }
        self.coarser[i] = coarser;
    }

    /// The level `levels` coarser than `mesh` ([`World::set_coarser_level`]): `None` when one
    /// on the way is [`CoarserLevel::Dropped`], else the coarsest reached when the links end
    /// first.
    pub(crate) fn coarser_level(&self, mesh: MeshId, levels: u32) -> Option<MeshId> {
        let mut at = mesh;
        for _ in 0..levels {
            match self.coarser.get(at.0.index as usize).copied().flatten() {
                None => break,
                Some(CoarserLevel::Dropped) => return None,
                Some(CoarserLevel::Mesh(next)) => {
                    // A level of other streams would read the instance's row wrongly; the second
                    // UV set (#337) may come and go.
                    let kind = self.mesh(at).vertex_kind().without_uv1();
                    if kind == VertexKind::Compact
                        || self
                            .meshes
                            .get(next.0)
                            .is_none_or(|m| m.vertex_kind().without_uv1() != kind)
                    {
                        break;
                    }
                    at = next;
                }
            }
        }
        Some(at)
    }

    /// The cluster meshes' group and cluster tables.
    pub(crate) fn cut_tables(&self) -> &crate::cut_tables::CutTables {
        &gpu!(self).cut_tables
    }

    /// A joint palette for skinned meshes: per joint, the mesh-local matrix that moves a
    /// bind-pose vertex with that joint, `local_from_joint * joint_from_bind` (glTF: the joint's
    /// transform relative to the skinned mesh times its inverse bind matrix). The instance's
    /// `world_from_local` then places the skinned mesh, so a palette is independent of where
    /// the figure stands. Bevy's equivalent is `SkinnedMesh` with joint entities.
    pub fn add_skin(&mut self, joints: &[Mat4]) -> SkinId {
        if self.mirror.is_some() {
            let id = SkinId(self.skins.insert(joints.to_vec()));
            if let Some(m) = self.mirror.as_deref_mut() {
                m.skin_added(id.0.index, joints.len());
            }
            return id;
        }
        SkinId(self.skins.insert(joints.to_vec()))
    }

    /// A skin's next pose: the whole palette, uploaded by the next [`Renderer::prepare`] that
    /// draws it.
    pub fn set_skin(&mut self, id: SkinId, joints: &[Mat4]) {
        let palette = self
            .skins
            .get_mut(id.0)
            .expect("set_skin on a removed skin");
        if let Some(m) = self.mirror.as_deref_mut() {
            // Moving a figure need not change its local pose. Compare the exact
            // bytes the mirror sends, keeping signed zero and NaN payloads.
            if bytemuck::cast_slice::<_, u8>(palette) == bytemuck::cast_slice::<_, u8>(joints) {
                return;
            }
            m.skin_set(id.0.index, joints.len());
        }
        palette.clear();
        palette.extend_from_slice(joints);
    }

    pub fn remove_skin(&mut self, id: SkinId) {
        if let Some(m) = self.mirror.as_deref_mut()
            && self.skins.get(id.0).is_some()
        {
            m.skin_removed(id.0.index);
        }
        self.skins.remove(id.0);
    }

    pub(crate) fn skin(&self, id: SkinId) -> &[Mat4] {
        self.skins.get(id.0).expect("instance of a removed skin")
    }

    /// Uploads a texture with all its mip levels.
    pub fn add_texture(&mut self, texture: &TextureData) -> TextureId {
        if let Some(m) = self.mirror.as_deref_mut() {
            self.work.texture_uploads += 1;
            return m.add_texture(texture, 1);
        }
        self.insert_texture(texture, 1)
    }

    /// Uploads a 2D texture array of `layers`, in order, with all their mip levels: a layered
    /// surface's colours or normal maps ([`LayerLibrary`](crate::layered::LayerLibrary), #549).
    /// Every layer has the same size, format, mip count and sampler (the library's colours one
    /// sRGB size, its normal maps another). Bound where a material takes a plain texture, it
    /// reads its first layer.
    ///
    /// # Panics
    ///
    /// If `layers` is empty, more than the device's `max_texture_array_layers`, or the layers
    /// differ in size, format, mip levels or sampler.
    pub fn add_texture_array(&mut self, layers: &[TextureData]) -> TextureId {
        let first = layers
            .first()
            .expect("a texture array of at least one layer");
        // A mirrored world's page checks WebGL 2's limit (`MAX_ARRAY_TEXTURE_LAYERS`, at least 256).
        if let Some(gpu) = self.gpu.as_deref() {
            let max = gpu.device.limits().max_texture_array_layers;
            assert!(
                layers.len() as u64 <= u64::from(max),
                "{} layers, more than the device's {max}",
                layers.len()
            );
        }
        for (i, l) in layers.iter().enumerate() {
            assert!(
                (l.width, l.height, l.format, l.levels.len(), l.sampler)
                    == (
                        first.width,
                        first.height,
                        first.format,
                        first.levels.len(),
                        first.sampler
                    )
                    && l.levels
                        .iter()
                        .zip(&first.levels)
                        .all(|(a, b)| a.len() == b.len()),
                "texture array layer {i} ({}×{} {:?}, {} levels) differs from layer 0 ({}×{} {:?}, \
                 {} levels): a texture array has one size, format, mip count and sampler",
                l.width,
                l.height,
                l.format,
                l.levels.len(),
                first.width,
                first.height,
                first.format,
                first.levels.len(),
            );
        }
        let levels = (0..first.levels.len())
            .map(|mip| {
                let layers: Vec<&[u8]> = layers.iter().map(|l| l.levels[mip].as_slice()).collect();
                layers.concat()
            })
            .collect();
        let packed = TextureData {
            width: first.width,
            height: first.height,
            format: first.format,
            levels,
            sampler: first.sampler,
        };
        if let Some(m) = self.mirror.as_deref_mut() {
            self.work.texture_uploads += 1;
            return m.add_texture(&packed, layers.len() as u32);
        }
        self.insert_texture(&packed, layers.len() as u32)
    }

    fn insert_texture(&mut self, texture: &TextureData, layers: u32) -> TextureId {
        let serial = self.next_tick();
        let (gpu, bytes) = upload_texture(
            &gpu!(self).device,
            &gpu!(self).queue,
            &gpu!(self).particle_layout,
            texture,
            layers,
            self.texture_anisotropy,
            serial,
        );
        self.work.texture_uploads += 1;
        self.work.upload_bytes += bytes;
        self.unsubmitted
            .wrote(&gpu!(self).device, &gpu!(self).queue, bytes);
        let id = TextureId(self.textures.insert(gpu));
        self.textures.get_mut(id.0).expect("just added").bound.id = Some(id);
        id
    }

    /// The anisotropic filtering level (#262) of every texture whose
    /// [`Sampler::anisotropy_clamp`] is `None`, 1 (plain trilinear, the default) to 16: sharper
    /// ground towards the horizon for more texture reads at grazing angles. Textures follow it
    /// from the next frame, those added later at once; samplers whose level changes are created
    /// again and the materials using them bind them again (no texel uploads). A quality profile
    /// sets it ([`ResolvedQuality::apply_textures`](crate::quality::ResolvedQuality::apply_textures)).
    /// Removed textures a material still binds follow it too: the material rebinds its own
    /// copies of them, never what their old handles name now (#397).
    pub fn set_texture_anisotropy(&mut self, level: u16) {
        if let Some(m) = self.mirror.as_deref_mut() {
            let level = level.clamp(1, 16);
            if level != self.texture_anisotropy {
                self.texture_anisotropy = level;
                m.set_anisotropy(level);
            }
            return;
        }
        let level = level.clamp(1, 16);
        if level == self.texture_anisotropy {
            return;
        }
        self.texture_anisotropy = level;
        // The new samplers by texture serial, shared by the texture and its materials.
        let mut samplers = std::collections::HashMap::new();
        for t in self.textures.values_mut() {
            let b = &mut t.bound;
            let anisotropy = b.image.desc.anisotropy(level);
            if anisotropy != b.anisotropy {
                b.anisotropy = anisotropy;
                b.sampler = gpu!(self)
                    .device
                    .create_sampler(&b.image.desc.descriptor(level));
                t.particle = particle_group(
                    &gpu!(self).device,
                    &gpu!(self).particle_layout,
                    &b.image.view,
                    &b.sampler,
                );
                samplers.insert(b.image.serial, b.sampler.clone());
            }
        }
        // Materials, removed textures included (never the white fallback, serial 0).
        let stale =
            |b: &BoundTexture| b.serial() != 0 && b.image.desc.anisotropy(level) != b.anisotropy;
        let mut tick = None;
        for i in 0..self.materials.len() {
            let Some(gpu) = self.materials.slots[i].1.as_mut() else {
                continue;
            };
            if !gpu.textures.iter().any(stale) {
                continue;
            }
            for b in gpu.textures.iter_mut().filter(|b| stale(b)) {
                b.anisotropy = b.image.desc.anisotropy(level);
                b.sampler = samplers
                    .entry(b.image.serial)
                    .or_insert_with(|| {
                        gpu!(self)
                            .device
                            .create_sampler(&b.image.desc.descriptor(level))
                    })
                    .clone();
            }
            let gpu = self.materials.slots[i].1.as_ref().expect("checked above");
            let group = self.material_group(&gpu.uniform, &gpu.textures, gpu.water);
            let changed = *tick.get_or_insert_with(|| self.touch_content());
            self.work.material_builds += 1;
            let gpu = self.materials.slots[i].1.as_mut().expect("checked above");
            gpu.group = group;
            gpu.changed = changed;
        }
    }

    /// [`World::set_texture_anisotropy`].
    pub fn texture_anisotropy(&self) -> u16 {
        self.texture_anisotropy
    }

    /// Frees a texture's handle: from now on it names nothing, and a texture added later never
    /// takes it over. Materials that bind the texture keep it alive, unchanged, until they are
    /// removed or set to other textures; emitters and overlay images must stop using it first.
    pub fn remove_texture(&mut self, texture: TextureId) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.remove_texture(texture);
        }
        self.textures.remove(texture.0);
    }

    /// Overwrites a `size` (width, height) region of `texture`'s level 0 at `origin` (texels from
    /// its top-left corner) with `pixels`, tightly packed rows in the texture's format: a glyph
    /// added to a text atlas or an icon swapped in place, with no new GPU objects. Lower mip
    /// levels are left as they were. Compressed updates use whole format blocks and tightly
    /// packed block rows.
    ///
    /// # Panics
    ///
    /// If `texture` was removed, the region does not fit the texture, or `pixels` is not exactly
    /// the region's size, or a nonempty compressed region is misaligned.
    pub fn write_texture(
        &mut self,
        texture: TextureId,
        origin: (u32, u32),
        size: (u32, u32),
        pixels: &[u8],
    ) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.write_texture(texture, origin, size, pixels);
        }
        let gpu = self
            .textures
            .get(texture.0)
            .expect("write to a removed texture");
        let texture = &gpu.bound.image.texture;
        let extent = texture.size();
        assert!(
            u64::from(origin.0) + u64::from(size.0) <= u64::from(extent.width)
                && u64::from(origin.1) + u64::from(size.1) <= u64::from(extent.height),
            "texture region {origin:?}+{size:?} outside {}×{}",
            extent.width,
            extent.height
        );
        self.work.upload_bytes += crate::upload::write_texture_blocks(
            &gpu!(self).queue,
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: origin.0,
                    y: origin.1,
                    z: 0,
                },
                ..texture.as_image_copy()
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            pixels,
        );
    }

    /// Adds a material; its textures must be in this world. Its features are resolved here, once
    /// ([`StandardMaterial::features`], #399).
    ///
    /// # Panics
    ///
    /// On a material whose features conflict ([`crate::features::FeatureConflict`]).
    pub fn add_material(&mut self, material: &StandardMaterial) -> MaterialId {
        if let Some(m) = self.mirror.as_deref_mut() {
            // three-lighting resolves them again; reject here as the GPU path does.
            lit_features(material);
            return m.add_material(material, None);
        }
        let gpu = self.gpu_material(material, None);
        MaterialId(self.materials.insert(gpu))
    }

    /// Adds a water surface's material (#200). Its instances draw after the opaque scene and the
    /// sky, reading their depth and colour behind the surface; they cast no shadow. Their mesh
    /// needs normals (pointing out of the water) and, for [`FlowSpace::Uv`], `TEXCOORD_0` in
    /// metres; its vertex colour alpha scales [`WaterMaterial::fallback_depth`]. Water meshes
    /// are not skinned.
    pub fn add_water_material(&mut self, water: &WaterMaterial) -> MaterialId {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.add_material(&water.standard(), Some(water));
        }
        let gpu = self.gpu_material(&water.standard(), Some(water));
        MaterialId(self.materials.insert(gpu))
    }

    /// Replaces a material in place; instances using it pick up the change next frame. With
    /// the same textures it only writes the material's uniform buffer, so per-frame tints
    /// create no GPU objects; other texture choices build it again. Panics as
    /// [`World::add_material`] does on conflicting features.
    pub fn set_material(&mut self, id: MaterialId, material: &StandardMaterial) {
        if let Some(m) = self.mirror.as_deref_mut() {
            lit_features(material);
            m.set_material(id, material, None);
            return;
        }
        self.replace_material(id, material, None);
    }

    /// Updates a standard material's linear base colour (including alpha) and emissive
    /// radiance. Keeps its textures and all other settings. On a mirrored world only the
    /// colours cross to the page, including for batches drawn with instance fade.
    ///
    /// # Panics
    ///
    /// If the material was removed or is a water material.
    pub fn set_material_colors(&mut self, id: MaterialId, base_color: Vec4, emissive: Vec3) {
        if let Some(mirror) = self.mirror.as_deref_mut() {
            mirror.set_material_colors(id, base_color, emissive);
            return;
        }
        let gpu = self
            .materials
            .get(id.0)
            .expect("set_material_colors on a removed material");
        assert!(!gpu.water, "set_material_colors on a water material");
        // Neither colour selects features or texture bindings. Keep the rest of the
        // uniform and the material's retained textures in place.
        let colors = MaterialColors::new(base_color, emissive);
        gpu!(self).queue.write_buffer(
            &gpu.uniform,
            std::mem::offset_of!(MaterialUniform, colors) as u64,
            bytemuck::bytes_of(&colors),
        );
        self.work.material_rewrites += 1;
        self.work.upload_bytes += size_of::<MaterialColors>() as u64;
        // No instance's row, box or draw depends on them: `content_tick` stays.
        let gpu = self.materials.get_mut(id.0).expect("checked above");
        gpu.material.base_color = base_color;
        gpu.material.emissive = emissive;
    }

    /// Replaces a material in place with a water material ([`World::add_water_material`]);
    /// from a water material it only writes the uniform buffer.
    pub fn set_water_material(&mut self, id: MaterialId, water: &WaterMaterial) {
        if let Some(m) = self.mirror.as_deref_mut() {
            m.set_material(id, &water.standard(), Some(water));
            return;
        }
        self.replace_material(id, &water.standard(), Some(water));
    }

    fn replace_material(
        &mut self,
        id: MaterialId,
        material: &StandardMaterial,
        water: Option<&WaterMaterial>,
    ) {
        let gpu = self
            .materials
            .get(id.0)
            .expect("set_material on a removed material");
        if gpu.material.double_sided != material.double_sided {
            self.grass.scatter.draw_revision += 1;
        }
        // A removed texture's old handle still names what this material binds through it.
        let (uniform, textures, active) = self.material_uniform(material, water, &gpu.textures);
        if gpu.water != water.is_some()
            || textures
                .iter()
                .zip(&gpu.textures)
                .any(|(t, b)| t.serial() != b.serial())
        {
            let textures = textures.map(BoundTexture::clone);
            let mut built = self.build_material(material, water, &uniform, textures, active);
            built.changed = self.touch_content();
            *self.materials.get_mut(id.0).expect("checked above") = built;
            return;
        }
        gpu!(self)
            .queue
            .write_buffer(&gpu.uniform, 0, bytemuck::bytes_of(&uniform));
        self.work.material_rewrites += 1;
        self.work.upload_bytes += size_of::<MaterialUniform>() as u64;
        let gpu = self.materials.get_mut(id.0).expect("checked above");
        let before = gpu.draws_as();
        gpu.material = *material;
        gpu.features = active;
        gpu.mirrors = water.is_some_and(|w| !w.vertex_thickness);
        if gpu.draws_as() != before {
            let changed = self.touch_content();
            self.materials.get_mut(id.0).expect("checked above").changed = changed;
        }
    }

    /// Frees a material's handle, and the removed textures only it still bound.
    pub fn remove_material(&mut self, material: MaterialId) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.remove_material(material);
        }
        self.materials.remove(material.0);
    }

    /// Emitters draw their texture by handle every frame, so it must be live.
    fn check_emitter_texture(&self, emitter: &Emitter) {
        if let Some(t) = &emitter.texture {
            assert!(
                self.textures.get(t.texture.0).is_some(),
                "an emitter uses a removed texture"
            );
        }
    }

    /// Adds a particle emitter with no particles yet. Its seed chain starts with the next
    /// [`World::step_particles`]. On a mirrored world the page simulates it on the CPU
    /// (three-lighting's `ParticleEmitter`), stepped by [`World::mirror_step_particles`].
    pub fn add_emitter(&mut self, emitter: &Emitter) -> EmitterId {
        emitter.validate();
        if let Some(m) = self.mirror.as_deref_mut() {
            return EmitterId(m.add_emitter(emitter));
        }
        self.check_emitter_texture(emitter);
        EmitterId(self.emitters.insert(EmitterState::new(emitter)))
    }

    /// Replaces an emitter's description (e.g. to stop its spawner with `active: false`). Alive
    /// particles keep their attributes and keep moving; the new update and render modifiers
    /// apply to them. A different capacity drops them.
    pub fn set_emitter(&mut self, id: EmitterId, emitter: &Emitter) {
        emitter.validate();
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.set_emitter(id.0, emitter);
        }
        self.check_emitter_texture(emitter);
        let e = self.emitters.get_mut(id.0).expect("emitter is removed");
        if emitter.capacity != e.desc.capacity
            && let Some(base) = e.base.take()
        {
            gpu_mut!(self).particles.free(base, e.desc.capacity);
            e.may_have_particles = false;
        }
        e.desc.replace_description(emitter);
    }

    /// Where new particles spawn: init positions and velocities are transformed by it. Alive
    /// particles stay where they are (the simulation runs in world space).
    pub fn set_emitter_transform(&mut self, id: EmitterId, world_from_emitter: Mat4) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.set_emitter_transform(id.0, &world_from_emitter);
        }
        self.emitters_mut(id).transform = world_from_emitter;
    }

    pub fn remove_emitter(&mut self, id: EmitterId) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.remove_emitter(id.0);
        }
        if let Some(e) = self.emitters.remove(id.0)
            && let Some(base) = e.base
        {
            gpu_mut!(self).particles.free(base, e.desc.capacity);
        }
    }

    /// Places an irradiance volume (#669, [`IrradianceVolume`]): the baked indirect light of an
    /// interior or a cave, which replaces the environment map's diffuse light inside its box. Its
    /// voxels are uploaded here, once. Every viewport reads the
    /// [`MAX_VIEW_IRRADIANCE_VOLUMES`](crate::irradiance_volume::MAX_VIEW_IRRADIANCE_VOLUMES)
    /// nearest its camera from its next frame. Grass blades do not take their light. A mirrored
    /// world keeps the volume and draws without it: a gap of the WebGL 2 tier.
    ///
    /// # Panics
    ///
    /// For a transform without a volume, a negative intensity or a falloff outside 0..=1.
    pub fn add_irradiance_volume(&mut self, volume: &IrradianceVolume) -> IrradianceVolumeId {
        let gpu = self.gpu.as_deref().map(|g| (&g.device, &g.queue));
        let (key, bytes) = self.irradiance.add(gpu, volume);
        self.work.upload_bytes += bytes;
        IrradianceVolumeId(key)
    }

    /// Replaces an irradiance volume, for instance to dim it with the day. Its voxels are uploaded
    /// only when they are not those it had (by `Arc`).
    ///
    /// # Panics
    ///
    /// As [`World::add_irradiance_volume`], and for a removed volume.
    pub fn set_irradiance_volume(&mut self, id: IrradianceVolumeId, volume: &IrradianceVolume) {
        let gpu = self.gpu.as_deref().map(|g| (&g.device, &g.queue));
        let bytes = self.irradiance.set(gpu, id.0, volume);
        self.work.upload_bytes += bytes.expect("irradiance volume is removed");
    }

    pub fn remove_irradiance_volume(&mut self, id: IrradianceVolumeId) {
        self.irradiance.remove(id.0);
    }

    pub(crate) fn irradiance(&self) -> &IrradianceStore {
        &self.irradiance
    }

    /// The grass species (#298, at most [`MAX_GRASS_SPECIES`](crate::grass::MAX_GRASS_SPECIES)):
    /// species `k` grows where a [`GrassTile`]'s coverage channel `k` is above zero (species 4 to
    /// 7 in [`GrassTile::coverage_1`], #591). Replaces the
    /// previous set; every viewport draws them from its next frame.
    pub fn set_grass_species(&mut self, species: &[GrassSpecies]) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.set_grass_species(species);
        }
        self.grass
            .set_species(&gpu!(self).device, &gpu!(self).queue, species);
    }

    /// The small meshes scattered through the grass (#368, at most
    /// [`MAX_SCATTER_SPECIES`](crate::grass::MAX_SCATTER_SPECIES)): species `k` grows where a
    /// [`GrassTile`]'s scatter channel [`ScatterSpecies::channel`] is above zero, placed each
    /// frame by the grass's compute pass and drawn as instances of its levels' meshes. Replaces
    /// the previous set; every viewport draws them from its next frame. The meshes and materials
    /// must stay in the world while they are set.
    ///
    /// # Panics
    ///
    /// On more than the maximum species, a species without levels or with more than
    /// [`MAX_SCATTER_LEVELS`](crate::grass::MAX_SCATTER_LEVELS), a level without parts or with
    /// more than [`MAX_SCATTER_PARTS`](crate::grass::MAX_SCATTER_PARTS), a skinned, compact or
    /// cluster mesh, or a blended or water material.
    pub fn set_grass_scatter(&mut self, species: &[crate::grass::ScatterSpecies]) {
        use crate::grass::{MAX_SCATTER_LEVELS, MAX_SCATTER_PARTS, MAX_SCATTER_SPECIES};
        assert!(
            species.len() <= MAX_SCATTER_SPECIES,
            "a world scatters at most {MAX_SCATTER_SPECIES} species"
        );
        for s in species {
            assert!(
                (1..=MAX_SCATTER_LEVELS).contains(&s.levels.len()),
                "a scatter species has 1 to {MAX_SCATTER_LEVELS} levels"
            );
            for level in &s.levels {
                assert!(
                    (1..=MAX_SCATTER_PARTS).contains(&level.parts.len()),
                    "a scatter level has 1 to {MAX_SCATTER_PARTS} parts"
                );
            }
        }
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.set_grass_scatter(species);
        }
        let mut bounds = Vec::with_capacity(species.len());
        let mut tangents = Vec::new();
        for s in species {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for level in &s.levels {
                for &(mesh, material) in &level.parts {
                    let m = self.mesh(mesh);
                    assert!(
                        !m.skinned && m.compact.is_none() && m.clusters.is_none(),
                        "scatter meshes are full, unskinned meshes"
                    );
                    let mat = self.material(material);
                    assert!(
                        !mat.water && mat.material.alpha_mode != AlphaMode::Blend,
                        "scatter materials are opaque, masked or alpha-to-coverage"
                    );
                    lo = lo.min(m.aabb.center - m.aabb.half_extents);
                    hi = hi.max(m.aabb.center + m.aabb.half_extents);
                    tangents.push(m.has_tangents);
                }
            }
            bounds.push((0.5 * (lo + hi), 0.5 * (hi - lo).length()));
        }
        if self.grass.species_buffer.is_none() {
            let grass = self.grass.species.clone();
            self.grass
                .set_species(&gpu!(self).device, &gpu!(self).queue, &grass);
        }
        self.grass.scatter.set(
            &gpu!(self).device,
            &gpu!(self).queue,
            species,
            &bounds,
            &tangents,
        );
    }

    /// Adds a square of ground the grass grows on (#298); the engine generates its blades each
    /// frame (`grass`). Tiles may have different sample counts.
    pub fn add_grass_tile(&mut self, tile: &GrassTile) -> GrassTileId {
        if let Some(m) = self.mirror.as_deref_mut() {
            return GrassTileId(m.add_grass_tile(tile));
        }
        GrassTileId(
            self.grass
                .add_tile(&gpu!(self).device, &gpu!(self).queue, tile),
        )
    }

    /// Removes a grass tile: its blades are gone from the next frame. A removed tile's handle
    /// removes nothing, even once a newer tile took its slot.
    pub fn remove_grass_tile(&mut self, id: GrassTileId) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.remove_grass_tile(id.0);
        }
        self.grass.remove_tile(id.0);
    }

    /// What moves through the grass this frame (#590): spheres and capsules in world space, the
    /// player's body, a ball, a wheel. Blades they reach bend away, lie flattened behind them and
    /// stand up again over their species' [`recovery`](GrassSpecies::recovery); each viewport
    /// keeps the trail in a trample map around its eye ([`GrassView::trample_extent`]). Set the
    /// list every frame the interactors move (it stays until set again); an empty list stops
    /// stamping, and once every trail has recovered the grass costs what it did without
    /// interactors. On a mirrored world the list crosses when it changed, and three-lighting's
    /// `GrassField` does the same on WebGL 2.
    ///
    /// [`GrassView::trample_extent`]: crate::grass::GrassView::trample_extent
    pub fn set_grass_interactors(&mut self, interactors: &[crate::grass::GrassInteractor]) {
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.set_grass_interactors(interactors);
        }
        self.grass.interactors.clear();
        self.grass.interactors.extend_from_slice(interactors);
    }

    pub(crate) fn grass(&self) -> &crate::grass::GrassStore {
        &self.grass
    }

    /// GPU buffer capacity reserved for grass and scatter species, tile headers and sample data.
    /// Each sample uses 8 bytes plus 4 when its tile has scatter coverage. Removing tiles
    /// leaves the buffers available for later uploads.
    pub fn grass_memory(&self) -> u64 {
        self.grass.memory()
    }

    /// Triggers a burst (an impact, a muzzle flash): the next [`World::step_particles`] spawns
    /// `count` particles at `world_from_emitter` through the emitter's init modifiers, on top of
    /// what its spawner spawns, active or not. Each burst of a step spawns at its own transform;
    /// the emitter's own transform is left alone. Spawns beyond the capacity are dropped.
    pub fn burst(&mut self, id: EmitterId, count: u32, world_from_emitter: Mat4) {
        if count == 0 {
            return;
        }
        if let Some(m) = self.mirror.as_deref_mut() {
            return m.burst(id.0, count, &world_from_emitter);
        }
        self.emitters_mut(id)
            .bursts
            .push((count, world_from_emitter));
    }

    /// Records into `encoder` replacing the emitter's particles with `particles`, world-space
    /// states from outside the engine (physics debris, server-authoritative projectiles): the
    /// frame encoded next draws them through the emitter's render modifiers
    /// ([`ParticleState`]). Those whose age has reached their lifetime are left out, and those
    /// beyond the emitter's capacity. Later steps age, accelerate and move them like spawned
    /// particles, and the spawner keeps spawning beside them; a consumer that feeds every frame
    /// usually sets the emitter inactive and calls this after its step.
    pub fn set_particles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        id: EmitterId,
        particles: &[ParticleState],
    ) {
        let e = self.emitters.get_mut(id.0).expect("emitter is removed");
        gpu_mut!(self)
            .particles
            .set_particles(encoder, id.0.index, e, particles);
    }

    /// The cosmetic particle budget (#204): from the next [`World::step_particles`], emitters
    /// marked [`Emitter::cosmetic`] spawn `scale` (0 to 1) of what their spawners and bursts ask
    /// for, the fraction carried from step to step; the others are untouched. 1, the default,
    /// spawns everything. A quality profile sets it
    /// ([`ResolvedQuality::apply_particles`](crate::quality::ResolvedQuality::apply_particles)).
    pub fn set_cosmetic_particle_scale(&mut self, scale: f32) {
        self.cosmetic_particle_scale = if scale.is_nan() {
            1.0
        } else {
            scale.clamp(0.0, 1.0)
        };
    }

    /// [`World::set_cosmetic_particle_scale`].
    pub fn cosmetic_particle_scale(&self) -> f32 {
        self.cosmetic_particle_scale
    }

    /// Particles the emitter's spawner and triggered bursts asked for in the last step (hanabi
    /// `EffectSpawner::spawn_count`); spawns beyond its capacity are dropped on the GPU.
    pub fn spawn_count(&self, id: EmitterId) -> u32 {
        self.emitters
            .get(id.0)
            .expect("spawn_count on a removed emitter")
            .spawn_count
    }

    /// Every emitter's alive-particle count after the last submitted
    /// [`World::step_particles`]. Reads the GPU counters back, so it is meant for tests and
    /// tools, not for every frame of a game. Natively the future completes on its first poll
    /// (`pollster::block_on`); in the browser, once the GPU has written the counters.
    pub async fn read_alive_particles(&self) -> Vec<(EmitterId, u32)> {
        let counts = gpu!(self).particles.read_alive(&gpu!(self).queue).await;
        self.emitters
            .iter()
            .map(|(key, e)| {
                let n = e.base.and_then(|_| counts.get(key.index as usize).copied());
                (EmitterId(key), n.unwrap_or(0))
            })
            .collect()
    }

    /// Records one simulation step of `dt` seconds for every emitter into `encoder`: the
    /// spawners tick on the CPU, then a compute pass spawns, initialises, ages, reaps and moves
    /// the particles on the GPU. Call it at the game's simulation rate (a fixed step keeps runs
    /// repeatable), before [`Renderer::encode`] of the frame that shows the result; several
    /// steps may go into one encoder. With `timestamps`, the pass writes its begin and end
    /// timestamps at `first` and `first + 1`.
    pub fn step_particles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        timestamps: Option<FrameTimestamps<'_>>,
    ) {
        let emitters = self.emitters.iter_mut().map(|(key, e)| (key.index, e));
        self.work.particle_step_rows += u64::from(gpu_mut!(self).particles.step(
            encoder,
            emitters,
            dt,
            self.cosmetic_particle_scale,
            timestamps,
        ));
    }

    /// [`World::step_particles`] of a mirrored world, which records nothing on a device: the page
    /// steps every emitter by `dt` seconds when it applies the changes, in the order of the calls
    /// around it.
    pub fn mirror_step_particles(&mut self, dt: f32) {
        self.mirror
            .as_deref_mut()
            .expect("mirror_step_particles of a World on a device: World::step_particles steps it")
            .step_particles(dt, self.cosmetic_particle_scale);
    }

    fn emitters_mut(&mut self, id: EmitterId) -> &mut EmitterState {
        self.emitters.get_mut(id.0).expect("emitter is removed")
    }

    /// `(slot, emitter)` of every emitter; the slot indexes the particle pool.
    pub(crate) fn emitter_ids(&self) -> impl Iterator<Item = (u32, &EmitterState)> {
        self.emitters.iter().map(|(key, e)| (key.index, e))
    }

    pub(crate) fn emitter_may_have_particles(&self, slot: u32) -> bool {
        self.emitters.at(slot).is_some_and(|e| e.may_have_particles)
    }

    pub(crate) fn particle_pool(&self) -> &ParticlePool {
        &gpu!(self).particles
    }

    /// A texture's bind group (texture and sampler) for the particle pass and the overlay; white
    /// for none. Emitters and overlay images name textures by handle, resolved per draw: a
    /// removed texture's handle panics, never naming a texture added later.
    pub(crate) fn particle_texture(&self, id: Option<TextureId>) -> &wgpu::BindGroup {
        let t = match id {
            Some(id) => self
                .textures
                .get(id.0)
                .expect("an emitter or overlay image uses a removed texture"),
            None => &gpu!(self).white,
        };
        &t.particle
    }

    pub(crate) fn mesh(&self, id: MeshId) -> &GpuMesh {
        self.meshes.get(id.0).expect("instance uses a removed mesh")
    }

    pub(crate) fn material(&self, id: MaterialId) -> &GpuMaterial {
        self.materials
            .get(id.0)
            .expect("instance uses a removed material")
    }

    /// Every material, for `Warmup::of`.
    pub(crate) fn materials(&self) -> impl Iterator<Item = &GpuMaterial> {
        self.materials.values()
    }

    /// Whether any mesh is in compact vertices, for `Warmup::of`.
    pub(crate) fn has_compact(&self) -> bool {
        self.meshes.values().any(|m| m.compact.is_some())
    }

    /// Whether any mesh has a second UV set (#337).
    pub(crate) fn has_uv1(&self) -> bool {
        self.meshes.values().any(|m| m.uv1)
    }

    /// Whether any mesh has a second surface mask (#549).
    pub(crate) fn has_mask1(&self) -> bool {
        self.meshes.values().any(|m| m.mask1)
    }

    /// Whether any mesh is skinned, whether any retained instance mirrors it (a negative
    /// determinant), and whether any retained instance fades (#277), for `Warmup::of`.
    pub(crate) fn skinned_mirrored_and_fading(&self) -> (bool, bool, bool) {
        let skinned = self.meshes.values().any(|m| m.skinned);
        let instances = || self.instances.values();
        let mirrored =
            instances().any(|i| glam::Mat3::from_mat4(i.world_from_local).determinant() < 0.0);
        let fading = instances().any(|i| i.appearance.fades());
        (skinned, mirrored, fading)
    }

    /// A material's bind group: its uniform and its textures with their samplers.
    fn material_group(
        &self,
        uniform: &wgpu::Buffer,
        textures: &[BoundTexture; MATERIAL_TEXTURES],
        water: bool,
    ) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        // A water material's layout holds the first slots only: the water part already reads
        // the scene's depth, colour and reflections (#314).
        let slots = if water {
            WATER_MATERIAL_TEXTURES
        } else {
            MATERIAL_TEXTURES
        };
        for (i, t) in textures[..slots].iter().enumerate() {
            let view = if ARRAY_SLOTS.contains(&i) {
                &t.image.array_view
            } else {
                &t.image.view
            };
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + 2 * i as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2 + 2 * i as u32,
                resource: wgpu::BindingResource::Sampler(&t.sampler),
            });
        }
        gpu!(self)
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material"),
                layout: if water {
                    &gpu!(self).water_material_layout
                } else {
                    &gpu!(self).material_layout
                },
                entries: &entries,
            })
    }

    /// Builds a new material from live texture handles.
    fn gpu_material(&mut self, m: &StandardMaterial, water: Option<&WaterMaterial>) -> GpuMaterial {
        let (uniform, textures, active) = self.material_uniform(m, water, &[]);
        let textures = textures.map(BoundTexture::clone);
        self.build_material(m, water, &uniform, textures, active)
    }

    /// Builds a material's buffer and bind group. Only replacing an existing resource can
    /// invalidate retained instances; a new handle has no users yet.
    fn build_material(
        &mut self,
        m: &StandardMaterial,
        water: Option<&WaterMaterial>,
        uniform: &MaterialUniform,
        textures: [BoundTexture; MATERIAL_TEXTURES],
        features: crate::features::FeatureSet,
    ) -> GpuMaterial {
        self.work.material_builds += 1;
        self.work.upload_bytes += size_of::<MaterialUniform>() as u64;
        let uniform = crate::upload::buffer(
            &gpu!(self).device,
            &gpu!(self).queue,
            "material",
            bytemuck::bytes_of(uniform),
            wgpu::BufferUsages::UNIFORM,
        );
        let group = self.material_group(&uniform, &textures, water.is_some());
        GpuMaterial {
            material: *m,
            features,
            water: water.is_some(),
            mirrors: water.is_some_and(|w| !w.vertex_thickness),
            group,
            textures,
            uniform,
            changed: 0,
        }
    }

    /// A material's uniform and the textures its bind group holds, in binding order. A handle
    /// resolves to the live texture it names, else to the texture `retained` (the material's
    /// current bindings) holds through it: a removed texture the material keeps. With them the
    /// features it is drawn with (#399): a lit material's resolved ones; a water material's as
    /// asked, of which it reads its own few.
    ///
    /// # Panics
    ///
    /// On a removed texture's handle that `retained` does not hold, and on a lit material's
    /// conflicting features.
    fn material_uniform<'a>(
        &'a self,
        m: &StandardMaterial,
        water: Option<&WaterMaterial>,
        retained: &'a [BoundTexture],
    ) -> (
        MaterialUniform,
        [&'a BoundTexture; MATERIAL_TEXTURES],
        crate::features::FeatureSet,
    ) {
        use crate::features::Feature as F;
        let active = match water {
            None => lit_features(m).active,
            Some(_) => m.requested_features(),
        };
        let mut f = 0;
        let gpu_texture = |texture: Option<TextureId>| match texture {
            Some(id) => self
                .textures
                .get(id.0)
                .map(|t| &t.bound)
                .or_else(|| retained.iter().find(|b| b.id == Some(id)))
                .expect("material uses a removed texture"),
            None => &gpu!(self).white.bound,
        };
        // A layered surface (#393, #549): its library's arrays take the emissive's and the depth
        // map's slots, a second mask texture the occlusion's; its detail normal, the surface mask
        // and an object-space normal map (#609) keep theirs. Not on an impostor (#388), whose
        // atlas needs them.
        let layered = m
            .layered
            .as_ref()
            .filter(|_| water.is_none() && active.contains(F::Layered));
        let textures = if let Some(l) = layered {
            f |= flags::LAYERED;
            let colors = gpu_texture(Some(l.library.colors));
            let normals = gpu_texture(l.library.normals);
            for (k, layer) in l.layer_refs().iter().enumerate() {
                let Some(layer) = layer else { continue };
                assert!(
                    layer.color < colors.image.layers,
                    "layer {k}'s colour is layer {} of a colour array of {}",
                    layer.color,
                    colors.image.layers
                );
                if let (Some(n), Some(_)) = (layer.normal, l.library.normals) {
                    assert!(
                        n < normals.image.layers,
                        "layer {k}'s normal map is layer {n} of a normal array of {}",
                        normals.image.layers
                    );
                }
            }
            let detail = m.detail_normal.filter(|_| active.contains(F::DetailNormal));
            if detail.is_some() {
                f |= flags::DETAIL_NORMAL;
            }
            let second_mask = match l.masks {
                crate::layered::LayerMasks::Texture { second } => second,
                crate::layered::LayerMasks::Attribute => None,
            };
            // An object-space normal map (#609) keeps its slot: the base the layers build on.
            let object_map = m
                .normal_map_texture
                .filter(|_| active.contains(F::ObjectNormalMap));
            if object_map.is_some() {
                f |= flags::NORMAL_MAP;
            }
            [
                &gpu!(self).white.bound,
                colors,
                &gpu!(self).white.bound,
                gpu_texture(second_mask),
                gpu_texture(object_map),
                &gpu!(self).white.bound,
                gpu_texture(detail.map(|d| d.texture)),
                gpu_texture(m.surface_mask_texture),
                normals,
            ]
        } else {
            let mut slot = |texture: Option<TextureId>, flag: u32| {
                if texture.is_some() {
                    f |= flag;
                }
                gpu_texture(texture)
            };
            [
                slot(m.base_color_texture, flags::BASE_COLOR_TEXTURE),
                slot(m.emissive_texture, flags::EMISSIVE_TEXTURE),
                slot(
                    m.metallic_roughness_texture,
                    flags::METALLIC_ROUGHNESS_TEXTURE,
                ),
                slot(m.occlusion_texture, flags::OCCLUSION_TEXTURE),
                slot(m.normal_map_texture, flags::NORMAL_MAP),
                slot(m.wear.map(|w| w.mask), flags::WEAR),
                // Lit materials only (#314): a water material's group holds the slots before these.
                slot(
                    m.detail_normal
                        .filter(|_| water.is_none() && active.contains(F::DetailNormal))
                        .map(|d| d.texture),
                    flags::DETAIL_NORMAL,
                ),
                slot(m.surface_mask_texture.filter(|_| water.is_none()), 0),
                // Parallax mapping (#362): lit materials only.
                slot(m.depth_map.filter(|_| water.is_none()), flags::DEPTH_MAP),
            ]
        };
        if m.double_sided {
            f |= flags::DOUBLE_SIDED;
            if water.is_none() {
                f |= m.back_face_normals.index() << flags::BACK_FACE_SHIFT;
            }
        }
        if let Some(w) = m.wear.filter(|_| layered.is_none()) {
            f |= w.kind.index() << flags::WEAR_KIND_SHIFT;
        }
        if m.unlit {
            f |= flags::UNLIT;
        }
        let (sampling_mode, mut sampling) = match (m.sampling.filter(|s| !s.is_plain()), layered) {
            (Some(s), None) if water.is_none() => {
                f |= flags::SAMPLING;
                sampling_uniform(&s)
            }
            // A layered surface's detail normal (#314) is world-mapped by the base layer's tile
            // through the layers' projections (`detail_slope`), without the sampling flag.
            (_, Some(l)) => sampling_uniform(&crate::material::Sampling {
                mapping: crate::material::Mapping::Triplanar {
                    metres_per_tile: l.base.metres_per_tile,
                    sharpness: l.sharpness,
                    skip_below: l.skip_below,
                },
                ..Default::default()
            }),
            _ => ([0; 4], [Vec4::ZERO; 3]),
        };
        let wind = m.wind.filter(|_| water.is_none());
        if let Some(w) = wind {
            f |= flags::WIND;
            f |= match w.weights {
                crate::wind::WindWeights::Height => 0,
                crate::wind::WindWeights::VertexColor => flags::WIND_VERTEX_COLOR,
                crate::wind::WindWeights::Attribute => flags::WIND_ATTRIBUTE,
            };
        }
        // Baked occlusion (#373): shaded lit materials with an occlusion map only.
        if let Some(b) = m
            .baked_occlusion
            .filter(|_| water.is_none() && active.contains(F::BakedOcclusion))
        {
            if b.micro_shadowing {
                f |= flags::MICRO_SHADOWING;
            }
            if b.specular_occlusion {
                f |= flags::BAKED_SPECULAR_OCCLUSION;
            }
        }
        if let Some(aa) = m.specular_anti_aliasing.filter(|_| water.is_none()) {
            f |= flags::SPECULAR_AA;
            sampling[2].y = aa.variance.max(0.0);
            sampling[2].z = aa.threshold.clamp(0.0, 1.0);
        }
        // An impostor (#388): lit materials only, always cut out (at 0.5 unless masked or
        // alpha-to-coverage), its normal map in the mesh's frame.
        let impostor = m.impostor.filter(|_| water.is_none());
        let alpha_mode = if impostor.is_some() {
            m.drawn_alpha_mode()
        } else {
            m.alpha_mode
        };
        if impostor.is_some() {
            f |= flags::IMPOSTOR;
        }
        let alpha_cutoff = match alpha_mode {
            AlphaMode::Opaque => 0.0,
            AlphaMode::Mask(cutoff) => {
                f |= flags::ALPHA_MASK;
                cutoff
            }
            AlphaMode::Blend => {
                f |= flags::ALPHA_BLEND;
                m.blend_shadow_alpha_cutoff
            }
            // Bevy's: the main pass sharpens around 0.5, its prepasses cut out at 0.05.
            AlphaMode::AlphaToCoverage => {
                f |= flags::ALPHA_MASK | flags::ALPHA_TO_COVERAGE;
                0.5
            }
        };
        // Surface detail (#314): the detail normal's flag came with its slot.
        let detail = m
            .detail_normal
            .filter(|_| f & flags::DETAIL_NORMAL != 0)
            .map_or(Vec4::ZERO, |d| {
                let start = d.fade_start.max(0.0);
                Vec4::new(
                    d.uv_scale.max(1e-4),
                    d.strength.max(0.0),
                    start,
                    d.fade_end.max(start + 1e-3),
                )
            });
        let mask_texture = m.surface_mask_texture.is_some();
        // Shaded lit materials only (#314, #399).
        let moss = m
            .moss
            .filter(|_| water.is_none() && active.contains(F::Moss));
        if moss.is_some() {
            f |= flags::MOSS;
        }
        let wetness = m
            .wetness
            .filter(|_| water.is_none() && active.contains(F::Wetness));
        if let Some(w) = wetness {
            f |= flags::WETNESS;
            if w.height.is_some() {
                f |= flags::WET_HEIGHT;
            }
        }
        // The edge-on card fade (#299): cut-out cards only, not impostors (#399).
        let card_fade = m
            .card_fade
            .filter(|_| water.is_none() && active.contains(F::CardFade));
        if card_fade.is_some() {
            f |= flags::CARD_FADE;
        }
        if f & flags::NORMAL_MAP != 0
            && (m.normal_map_space == crate::material::NormalMapSpace::Object || impostor.is_some())
        {
            f |= flags::OBJECT_NORMAL_MAP;
        }
        // The crown's volume (#342): lit materials only.
        let volume = m
            .foliage_volume
            .filter(|_| water.is_none() && active.contains(F::FoliageVolume));
        if volume.is_some() {
            f |= flags::FOLIAGE_VOLUME;
        }
        let layered_uniform = layered.map_or_else(Default::default, crate::layered::uniform);
        let uniform = MaterialUniform {
            colors: MaterialColors::new(m.base_color, m.emissive),
            metallic: m.metallic,
            perceptual_roughness: m.perceptual_roughness,
            reflectance: m.reflectance,
            alpha_cutoff,
            flags: f,
            uv_channels: uv_channel_bits(m, water.is_none(), active),
            card_fade: card_fade.map_or([0.0; 2], |c| {
                let start = c.start.clamp(0.0, 1.0);
                [start, c.end.clamp(0.0, start)]
            }),
            water_absorption: water.map_or(Vec4::ZERO, |w| {
                w.absorption.max(Vec3::ZERO).extend(w.ripple_strength)
            }),
            water_scattering: water.map_or(Vec4::ZERO, |w| {
                w.scattering.max(Vec3::ZERO).extend(w.ripple_drift)
            }),
            water_flow: water.map_or(Vec4::ZERO, |w| {
                w.flow
                    .extend(w.ripple_scale.max(1e-3))
                    .extend(match w.flow_space {
                        FlowSpace::World => 0.0,
                        FlowSpace::Uv => 1.0,
                    })
            }),
            water_params: water.map_or(Vec4::ZERO, |w| {
                Vec4::new(
                    w.fallback_depth.max(0.0),
                    w.refraction.max(0.0),
                    f32::from(u8::from(w.vertex_inputs) | u8::from(w.vertex_thickness) << 1),
                    w.foam_width.clamp(0.02, 4.0),
                )
            }),
            water_waves: water.map_or(Vec4::ZERO, |w| {
                let direction = w.wave_direction.normalize_or_zero();
                Vec4::new(
                    w.waves.max(0.0),
                    w.wave_length.clamp(0.02, 8.0),
                    direction.x,
                    direction.y,
                )
            }),
            water_effects: water.map_or(Vec4::ZERO, |w| {
                Vec4::new(
                    w.foam.clamp(0.0, 1.0),
                    w.foam_depth.clamp(0.01, 1.0),
                    w.caustics.clamp(0.0, 1.0),
                    w.caustic_scale.clamp(0.05, 4.0),
                )
            }),
            water_liquid: water
                .filter(|w| w.vertex_thickness)
                .map_or(Vec4::ZERO, |w| {
                    Vec4::new(
                        w.bubbles.clamp(0.0, 1.0),
                        w.bubble_size.clamp(0.005, 1.0),
                        w.marbling.clamp(0.0, 1.0),
                        w.sheen.clamp(0.0, 1.0),
                    )
                }),
            // A NaN amount is no wear.
            wear: Vec4::new(
                m.wear
                    .filter(|w| !w.amount.is_nan())
                    .map_or(0.0, |w| w.amount.clamp(0.0, 1.0)),
                0.0,
                0.0,
                0.0,
            ),
            sampling_mode,
            sampling,
            wind: wind.map_or(Vec4::ZERO, |w| crate::wind::material_fields(&w)),
            translucency: m
                .translucency
                .filter(|t| water.is_none() && t.diffuse_transmission > 0.0)
                .map_or(Vec4::ZERO, |t| {
                    Vec4::new(
                        t.diffuse_transmission.min(1.0),
                        t.thickness.max(0.0),
                        t.forward_scatter.max(0.0),
                        t.forward_scatter_exponent.max(1.0),
                    )
                }),
            detail,
            moss_color: moss.map_or(Vec4::ZERO, |s| {
                s.color
                    .max(Vec3::ZERO)
                    .extend(s.perceptual_roughness.clamp(0.0, 1.0))
            }),
            moss: moss.map_or(Vec4::ZERO, |s| {
                Vec4::new(
                    s.facing.clamp(-1.0, 1.0),
                    s.softness.max(1e-3),
                    s.amount.min(1.0),
                    s.flatten.clamp(0.0, 1.0),
                )
            }),
            wetness: wetness.map_or(Vec4::ZERO, |w| {
                Vec4::new(
                    w.amount.min(1.0),
                    w.darkening.clamp(0.0, 1.0),
                    w.perceptual_roughness.clamp(0.0, 1.0),
                    0.0,
                )
            }),
            wet_height: wetness.and_then(|w| w.height).map_or(Vec4::ZERO, |h| {
                Vec4::new(h.level, h.fade.max(1e-3), 0.0, 0.0)
            }),
            surface_masks: [
                moss.map_or(0, |s| s.mask.index(mask_texture)),
                wetness.map_or(0, |w| w.mask.index(mask_texture)),
                0,
                0,
            ],
            volume_centre: volume.map_or(Vec4::ZERO, |v| {
                v.centre.extend(v.near_share.clamp(0.0, 1.0))
            }),
            volume_radii: volume.map_or(Vec4::ZERO, |v| {
                v.radii
                    .max(Vec3::splat(1e-3))
                    .extend(v.far_share.clamp(0.0, 1.0))
            }),
            volume: volume.map_or(Vec4::ZERO, |v| {
                Vec4::new(
                    v.far.max(1e-3),
                    v.interior_shade.clamp(0.0, 1.0),
                    v.density.max(0.0),
                    v.self_shadow.clamp(0.0, 1.0),
                )
            }),
            volume_sheen: volume.map_or(Vec4::ZERO, |v| {
                v.sheen
                    .max(Vec3::ZERO)
                    .extend(v.sheen_roughness.clamp(0.0, 1.0))
            }),
            parallax: if f & flags::DEPTH_MAP != 0 {
                let (steps, relief) = match m.parallax_mapping_method {
                    ParallaxMappingMethod::Occlusion => (0, 0.0),
                    ParallaxMappingMethod::Relief { max_steps } => (max_steps.min(32), 1.0),
                };
                Vec4::new(
                    m.parallax_depth_scale,
                    m.max_parallax_layer_count.min(256.0),
                    steps as f32,
                    relief,
                )
            } else {
                Vec4::ZERO
            },
            parallax_fade: m
                .parallax_fade
                .filter(|_| f & flags::DEPTH_MAP != 0)
                .map_or(Vec4::ZERO, |p| {
                    let start = p.start.max(0.0);
                    Vec4::new(start, p.end.max(start + 1e-3), 0.0, 0.0)
                }),
            impostor: impostor.map_or(Vec4::ZERO, |i| i.center.extend(i.radius.max(1e-4))),
            impostor_grid: impostor.map_or(Vec4::ZERO, |i| {
                let depth = if f & flags::NORMAL_MAP != 0 {
                    i.depth_range
                } else {
                    Vec2::ZERO
                };
                Vec4::new(
                    i.frames.clamp(1, 64) as f32,
                    f32::from(u8::from(i.layout == ImpostorLayout::Octahedral)),
                    depth.x,
                    depth.y,
                )
            }),
            layered_mode: layered_uniform.mode,
            layered_layers: layered_uniform.layers,
            layered_index: layered_uniform.index,
            layered_cover: layered_uniform.cover,
            layered_terms: layered_uniform.terms,
            layered_aspect: layered_uniform.aspect,
            layered_cavity: layered_uniform.cavity,
            layered_projection: layered_uniform.projection,
            layered_hex_mode: layered_uniform.hex_mode,
            layered_hex: layered_uniform.hex,
            layered_seed: layered_uniform.seed,
        };
        (uniform, textures, active)
    }
}

/// Uploads `t` as a texture of `layers` array layers: each of its levels holds every layer's
/// texels, layer after layer.
fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    particle_layout: &wgpu::BindGroupLayout,
    t: &TextureData,
    layers: u32,
    level: u16,
    serial: u64,
) -> (GpuTexture, u64) {
    let descriptor = wgpu::TextureDescriptor {
        label: Some(if layers == 1 {
            "material texture"
        } else {
            "material texture array"
        }),
        size: wgpu::Extent3d {
            width: t.width,
            height: t.height,
            depth_or_array_layers: layers,
        },
        mip_level_count: t.levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: t.format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    };
    let (texture, bytes) = crate::upload::texture_levels(device, queue, &descriptor, &t.levels);
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        array_layer_count: Some(1),
        ..Default::default()
    });
    let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let anisotropy = t.sampler.anisotropy(level);
    let sampler = device.create_sampler(&t.sampler.descriptor(level));
    let particle = particle_group(device, particle_layout, &view, &sampler);
    let gpu = GpuTexture {
        bound: BoundTexture {
            id: None,
            image: Arc::new(TextureImage {
                serial,
                texture,
                view,
                array_view,
                layers,
                desc: t.sampler,
            }),
            anisotropy,
            sampler,
        },
        particle,
    };
    (gpu, bytes)
}

/// A texture's bind group for the particle pass and the overlay.
fn particle_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("particle texture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// A mesh's interleaved streams besides positions and normals (which upload as they are).
struct Streams {
    surface: Vec<SurfaceVertex>,
    skin: Option<Vec<SkinVertex>>,
}

impl Streams {
    /// Writes `mesh` with these streams where it is placed.
    fn write(&self, pool: &MeshPool, gpu: &WorldGpu, at: Placement, mesh: &MeshData) {
        pool.write(
            &gpu.device,
            &gpu.queue,
            at,
            VertexBytes {
                positions: Some(bytemuck::cast_slice(&mesh.positions)),
                normals: Some(bytemuck::cast_slice(&mesh.normals)),
                surface: Some(bytemuck::cast_slice(&self.surface)),
                skin: self.skin.as_deref().map(bytemuck::cast_slice),
                uv1: Some(bytemuck::cast_slice(&mesh.uvs_1)),
                mask1: Some(bytemuck::cast_slice(&mesh.surface_mask_1)),
            },
            &mesh.indices,
        );
    }

    /// Bytes a full upload of `mesh` with these streams writes.
    fn bytes(&self, mesh: &MeshData) -> u64 {
        (size_of_val(mesh.positions.as_slice())
            + size_of_val(mesh.normals.as_slice())
            + size_of_val(self.surface.as_slice())
            + self.skin.as_deref().map_or(0, size_of_val)
            + size_of_val(mesh.uvs_1.as_slice())
            + size_of_val(mesh.surface_mask_1.as_slice())
            + size_of_val(mesh.indices.as_slice())) as u64
    }

    fn new(mesh: &MeshData) -> Self {
        let n = mesh.positions.len();
        assert_eq!(mesh.normals.len(), n, "mesh needs one normal per position");
        for (name, len) in [
            ("uvs", mesh.uvs.len()),
            ("uvs_1", mesh.uvs_1.len()),
            ("tangents", mesh.tangents.len()),
            ("colors", mesh.colors.len()),
            ("wind", mesh.wind.len()),
            ("surface_mask", mesh.surface_mask.len()),
            ("surface_mask_1", mesh.surface_mask_1.len()),
            ("joints", mesh.joints.len()),
        ] {
            assert!(
                len == 0 || len == n,
                "mesh {name}: {len} values for {n} positions"
            );
        }
        // The surface masks (#393) take the wind weights' bytes.
        assert!(
            mesh.wind.is_empty() || mesh.surface_mask.is_empty(),
            "mesh has both wind weights and surface masks: they share a stream"
        );
        let skinned = !mesh.joints.is_empty();
        assert_eq!(
            mesh.weights.len(),
            if skinned { n } else { 0 },
            "mesh weights: one per position with joints, none without"
        );
        #[cfg(test)]
        mesh_upload_tests::STREAM_PACKS.set(mesh_upload_tests::STREAM_PACKS.get() + 1);
        Self {
            surface: (0..n)
                .map(|i| SurfaceVertex {
                    uv: mesh.uvs.get(i).map_or([0.0; 2], |v| v.to_array()),
                    tangent: mesh.tangents.get(i).map_or([0.0; 4], |v| v.to_array()),
                    color: mesh.colors.get(i).map_or([1.0; 4], |v| v.to_array()),
                    wind: mesh
                        .wind
                        .get(i)
                        .or(mesh.surface_mask.get(i))
                        .copied()
                        .unwrap_or_default(),
                })
                .collect(),
            skin: skinned.then(|| {
                mesh.joints
                    .iter()
                    .zip(&mesh.weights)
                    .map(|(j, w)| SkinVertex {
                        joints: *j,
                        weights: w.to_array(),
                    })
                    .collect()
            }),
        }
    }
}

/// Bevy `SkinnedMeshBounds::from_mesh`: per joint, the box around the bind-pose positions it
/// has a non-zero weight on.
pub(crate) fn joint_bounds(mesh: &MeshData) -> Vec<(u16, Aabb)> {
    let mut extrema = std::collections::BTreeMap::new();
    for ((p, j), w) in mesh.positions.iter().zip(&mesh.joints).zip(&mesh.weights) {
        for k in 0..4 {
            if w[k] != 0.0 {
                let (min, max) = extrema.entry(j[k]).or_insert((*p, *p));
                *min = min.min(*p);
                *max = max.max(*p);
            }
        }
    }
    extrema
        .into_iter()
        .map(|(joint, (min, max))| (joint, Aabb::from_min_max(min, max)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texel() -> TextureData {
        TextureData {
            width: 1,
            height: 1,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            levels: vec![vec![255; 4]],
            sampler: Sampler::default(),
        }
    }

    /// A removed texture lives exactly as long as a material binds it (#397).
    #[test]
    fn the_last_material_binding_a_removed_texture_releases_it() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let texture = world.add_texture(&texel());
        let image =
            |world: &World| Arc::downgrade(&world.textures.get(texture.0).unwrap().bound.image);
        let weak = image(&world);
        let material = StandardMaterial {
            base_color_texture: Some(texture),
            ..StandardMaterial::default()
        };
        let (a, b) = (world.add_material(&material), world.add_material(&material));
        world.remove_texture(texture);
        assert!(weak.upgrade().is_some(), "two materials bind it");
        world.set_texture_anisotropy(8);
        world.remove_material(a);
        assert!(weak.upgrade().is_some(), "one material binds it");
        world.set_material(b, &StandardMaterial::default());
        assert!(weak.upgrade().is_none(), "released with its last owner");

        // Without materials, removing the handle releases it at once.
        let texture = world.add_texture(&texel());
        let weak = Arc::downgrade(&world.textures.get(texture.0).unwrap().bound.image);
        world.remove_texture(texture);
        assert!(weak.upgrade().is_none());
    }
}

#[cfg(test)]
mod mesh_upload_tests;
