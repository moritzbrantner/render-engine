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
    /// Ages the material from a wear mask (#215; `None`, the default, draws it exactly as
    /// without).
    pub wear: Option<Wear>,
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
            wear: None,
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
}

impl Default for WaterReflections {
    /// Half resolution, two planes, every frame, 0.25 m.
    fn default() -> Self {
        Self {
            scale: 0.5,
            max_planes: 2,
            update_interval: 1,
            plane_tolerance: 0.25,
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
            double_sided: false,
        }
    }
}
