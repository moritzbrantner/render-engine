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
/// glTF's: repeat, trilinear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    pub address_mode_u: wgpu::AddressMode,
    pub address_mode_v: wgpu::AddressMode,
    pub mag_filter: wgpu::FilterMode,
    pub min_filter: wgpu::FilterMode,
    pub mipmap_filter: wgpu::MipmapFilterMode,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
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
}

/// A metallic-roughness PBR material (Bevy `StandardMaterial`, the subset glTF core uses). Every
/// texture factor multiplies its texture; textures sample `TEXCOORD_0`. The defaults are Bevy's.
#[derive(Clone, Copy, Debug)]
pub struct StandardMaterial {
    /// Linear RGBA (glTF `baseColorFactor`).
    pub base_color: Vec4,
    /// sRGB colour texture; alpha feeds the [`AlphaMode`].
    pub base_color_texture: Option<TextureId>,
    /// Linear RGB radiance in cd/m², exposed with the frame (glTF `emissiveFactor` ×
    /// `KHR_materials_emissive_strength`).
    pub emissive: Vec3,
    pub emissive_texture: Option<TextureId>,
    pub metallic: f32,
    pub perceptual_roughness: f32,
    /// Green channel scales roughness, blue scales metallic (glTF).
    pub metallic_roughness_texture: Option<TextureId>,
    /// Dielectric specular reflectance, 0.5 = 4% F0.
    pub reflectance: f32,
    /// Tangent-space normal map (OpenGL convention, +Y up); needs mesh tangents.
    pub normal_map_texture: Option<TextureId>,
    /// Red channel darkens ambient and environment diffuse light.
    pub occlusion_texture: Option<TextureId>,
    pub alpha_mode: AlphaMode,
    /// Shadow-only discard threshold for [`AlphaMode::Blend`]. Defaults to Bevy's 0.05.
    /// Set to 1.0 for translucent water that receives light/shadows without casting an
    /// opaque silhouette. Does not change main-pass blending or opaque/masked shadows.
    pub blend_shadow_alpha_cutoff: f32,
    /// Draws back faces too, with the normal flipped (glTF `doubleSided`; Bevy `double_sided`
    /// with `cull_mode: None`).
    pub double_sided: bool,
    /// Outputs the base colour as is, without lighting or exposure (glTF `KHR_materials_unlit`).
    pub unlit: bool,
}

impl Default for StandardMaterial {
    fn default() -> Self {
        Self {
            base_color: Vec4::ONE,
            base_color_texture: None,
            emissive: Vec3::ZERO,
            emissive_texture: None,
            metallic: 0.0,
            perceptual_roughness: 0.5,
            metallic_roughness_texture: None,
            reflectance: 0.5,
            normal_map_texture: None,
            occlusion_texture: None,
            alpha_mode: AlphaMode::Opaque,
            blend_shadow_alpha_cutoff: 0.05,
            double_sided: false,
            unlit: false,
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
    /// Draws the underside too, its normal flipped.
    pub double_sided: bool,
}

impl Default for WaterMaterial {
    /// Clear, calm fresh water.
    fn default() -> Self {
        Self {
            absorption: Vec3::new(0.45, 0.09, 0.06),
            scattering: Vec3::new(0.004, 0.012, 0.012),
            flow: Vec2::ZERO,
            flow_space: FlowSpace::World,
            ripple_scale: 1.2,
            ripple_strength: 0.03,
            ripple_drift: 0.04,
            perceptual_roughness: 0.06,
            refraction: 0.02,
            fallback_depth: 4.0,
            double_sided: false,
        }
    }
}
