//! Layered surfaces (#393, #549): rock and ground blended from a small library of tiling
//! materials by masks, rather than baked into a texture atlas per piece.
//!
//! asset-tooling's layered kits (its `docs/limestone-rocks.md`, "Layered surface trial";
//! `docs/kit-standard.md#baked-or-layered-surfaces`) ship scatter-scale stone as geometry without
//! UVs or tangents, a `_SURFACE_MASK` vertex attribute (R soil, G moss, B grass, A cavity) and
//! one untextured material, over a shared library of tileable materials (limestone colour and
//! normal, moss, soil). A [`LayeredSurface`] on a
//! [`StandardMaterial`](crate::material::StandardMaterial) blends that library in the lit pass:
//! each layer read triplanar in the instance's frame or the world (the projections of #263's
//! world mapping: no UVs, no tangents), laid over the ones before it by its cover (a mask
//! channel through a weathering threshold, times slope and aspect terms), then darkened in the
//! cavities. [`LayeredSurface::shares`] is the CPU reference of the blend's weights; `lit.wgsl`'s
//! `sample_material_layered` and three-lighting's `LIT_LAYERED` compute the same.
//!
//! The layers' textures are two 2D texture arrays, a [`LayerLibrary`]: every layer's colour in
//! one ([`World::add_texture_array`](crate::world::World::add_texture_array)), their normal maps
//! in the other. Two bindings serve any number of layers, up to [`MAX_LAYERS`]: a base and seven
//! overlays, whose masks come from two RGBA8 vertex streams (or two mask textures,
//! [`LayerMasks`]).
//!
//! A layer may take #263's hex tiling ([`SurfaceLayer::stochastic`], #550): each of its
//! projections then reads three randomly offset and rotated copies of its textures, hashed in
//! the layer's projection space, so a world-projected layer stays continuous across instances
//! and terrain chunks.

use crate::material::{Channel, HexRotation, HexWeight, Stochastic};
use crate::world::TextureId;
use glam::{Vec2, Vec3, Vec4};

/// The most layers a surface blends: a base and [`MAX_OVERLAYS`] overlays.
pub const MAX_LAYERS: usize = 8;
/// The most overlays over the base.
pub const MAX_OVERLAYS: usize = MAX_LAYERS - 1;

/// A layered surface: a base layer everywhere, up to seven overlays laid over it in order, and
/// cavity darkening, read from the textures of its [`LayerLibrary`]. Its masks come from the
/// mesh's [`MeshData::surface_mask`] and [`MeshData::surface_mask_1`] or from mask textures
/// ([`LayerMasks`]).
///
/// [`MeshData::surface_mask`]: crate::mesh::MeshData::surface_mask
/// [`MeshData::surface_mask_1`]: crate::mesh::MeshData::surface_mask_1
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredSurface {
    /// The texture arrays its layers' colours and normal maps are layers of.
    pub library: LayerLibrary,
    /// The layer under all others (rock).
    pub base: SurfaceLayer,
    /// Overlays in blend order: each covers what is below it by its [`Cover`] (a later one on
    /// top). `None` entries are skipped. [`LayeredSurface::with`] adds one.
    pub overlays: [Option<Overlay>; MAX_OVERLAYS],
    /// Where the masks the covers and the cavity read come from.
    pub masks: LayerMasks,
    /// Darkening in the cavities, after the layers (`None`: none).
    pub cavity: Option<Cavity>,
    /// The frame the layers are projected in.
    pub projection: LayerProjection,
    /// The triplanar blend's sharpness: each projection weighs `|n|^sharpness` of the normal in
    /// that frame (as [`Mapping::Triplanar`](crate::material::Mapping::Triplanar)'s).
    pub sharpness: f32,
    /// Projections whose share falls below this (at most 0.3) are not read, the others
    /// renormalised.
    pub skip_below: f32,
}

/// A layered surface's textures: two 2D texture arrays
/// ([`World::add_texture_array`](crate::world::World::add_texture_array)), one size and format
/// each. Each [`SurfaceLayer`] names its colour's and its normal map's layer in them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayerLibrary {
    /// The layers' colours: sRGB (`Rgba8UnormSrgb` or another filterable colour format),
    /// repeating.
    pub colors: TextureId,
    /// Their tangent-space normal maps (OpenGL convention, +Y up, as data; `Rgba8Unorm`),
    /// repeating. `None`: every layer is flat.
    pub normals: Option<TextureId>,
}

/// One tiling material of a layer library, read triplanar: its colour and, optionally, its
/// normal map, as layers of the [`LayerLibrary`]'s arrays, plainly or hex tiled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceLayer {
    /// Its colour's layer in [`LayerLibrary::colors`].
    pub color: u32,
    /// Its normal map's layer in [`LayerLibrary::normals`] (`None`: flat).
    pub normal: Option<u32>,
    /// Metres one repeat of its textures covers.
    pub metres_per_tile: f32,
    pub perceptual_roughness: f32,
    /// Scales the normal map's slopes: 0 flat, 1 as authored.
    pub normal_strength: f32,
    /// Hex tiling (#550, #263's [`Stochastic::Hex`]): each projection reads the layer's colour
    /// and normal map as the copies of the three vertices of a triangle lattice in the layer's
    /// projection space (the [`LayeredSurface::projection`] frame, in repeats), each offset and
    /// rotated at random, blended by the sharpened barycentric weights and each copy's luminance
    /// or height (its colour's alpha, [`HexWeight::HeightAlpha`]), normals turned back by each
    /// copy's angle, as a sampled material's maps. For stochastic layers (grass, litter, gravel,
    /// rock, sand); structured ones (cobbles, planks) keep [`Stochastic::None`], one read per
    /// projection. Layers that share [`HexTiling::seed`](crate::material::HexTiling::seed) and
    /// tile share the lattice.
    pub stochastic: Stochastic,
}

impl SurfaceLayer {
    /// A layer of colour layer `color` repeating every `metres_per_tile`, without a normal map,
    /// rough, tiling plainly.
    pub fn new(color: u32, metres_per_tile: f32) -> Self {
        Self {
            color,
            normal: None,
            metres_per_tile,
            perceptual_roughness: 0.95,
            normal_strength: 1.0,
            stochastic: Stochastic::None,
        }
    }
}

/// A layer over the ones before it, where its [`Cover`] says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overlay {
    pub layer: SurfaceLayer,
    pub cover: Cover,
}

/// A channel of a layered surface's two masks: R–A of the first ([`MeshData::surface_mask`], or
/// the material's `surface_mask_texture`), R1–A1 of the second ([`MeshData::surface_mask_1`], or
/// [`LayerMasks::Texture`]'s `second`). A [`Channel`] names the first mask's.
///
/// [`MeshData::surface_mask`]: crate::mesh::MeshData::surface_mask
/// [`MeshData::surface_mask_1`]: crate::mesh::MeshData::surface_mask_1
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerChannel {
    #[default]
    R,
    G,
    B,
    A,
    R1,
    G1,
    B1,
    A1,
}

impl From<Channel> for LayerChannel {
    fn from(c: Channel) -> Self {
        match c {
            Channel::R => Self::R,
            Channel::G => Self::G,
            Channel::B => Self::B,
            Channel::A => Self::A,
        }
    }
}

impl LayerChannel {
    /// Its value in the masks `[first, second]`.
    fn of(self, masks: [Vec4; 2]) -> f32 {
        let i = self as usize;
        masks[i / 4][i % 4]
    }

    /// `lit.wgsl`'s 4-bit code: 1–8 for R–A1 (0 is no channel).
    fn code(self) -> u32 {
        1 + self as u32
    }
}

/// How much of what lies below an overlay covers: `amount` × the mask channel (through
/// `threshold` when set) × the slope term × the aspect term, each in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    /// The mask channel that scales it (`None`: 1).
    pub mask: Option<LayerChannel>,
    /// Weathering as a threshold on the mask (`None`: the mask as it is).
    pub threshold: Option<Threshold>,
    /// The most it covers, in [0, 1].
    pub amount: f32,
    /// Only on surfaces facing up (`None`: any slope).
    pub slope: Option<Slope>,
    /// Only on surfaces facing a compass direction (`None`: any).
    pub aspect: Option<Aspect>,
}

impl Cover {
    /// All of the mask channel `mask` (a [`Channel`] of the first mask or a [`LayerChannel`]),
    /// as it is.
    pub fn mask(mask: impl Into<LayerChannel>) -> Self {
        Self {
            mask: Some(mask.into()),
            threshold: None,
            amount: 1.0,
            slope: None,
            aspect: None,
        }
    }
}

/// A mask value's cover: none below `start`, all from `start + width` (a smoothstep).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold {
    pub start: f32,
    pub width: f32,
}

/// Cover by the slope: none while the surface's up component (world +Y of its vertex normal) is
/// below `facing − softness`, all above `facing + softness` (moss on tops, grass on gentle
/// slopes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slope {
    pub facing: f32,
    pub softness: f32,
}

/// Cover by aspect: by the cosine between the surface's vertex normal and `direction` (a world
/// horizontal direction, x and z; normalised), none below `facing − softness`, all above
/// `facing + softness` (moss on north faces).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aspect {
    pub direction: Vec2,
    pub facing: f32,
    pub softness: f32,
}

/// The cavities darkened towards `color` (a multiplier, linear RGB) by `strength` × the mask
/// channel, at most fully, after the layers: crevices read under any light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cavity {
    pub mask: LayerChannel,
    pub strength: f32,
    pub color: Vec3,
}

/// Where a layered surface's two masks come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerMasks {
    /// The mesh's [`MeshData::surface_mask`](crate::mesh::MeshData::surface_mask)
    /// (`_SURFACE_MASK`) and [`MeshData::surface_mask_1`](crate::mesh::MeshData::surface_mask_1)
    /// (`_SURFACE_MASK_1`); zero where a mesh has none.
    #[default]
    Attribute,
    /// The material's `surface_mask_texture` (a terrain's splat map, at its
    /// `surface_mask_channel`'s UV set; 1 without one) and `second` (the same UV set; zero
    /// without one).
    Texture { second: Option<TextureId> },
}

/// The frame a layered surface's projections are taken in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerProjection {
    /// The instance's: the layers move, turn and scale with it (a rock's strata stay on it), as
    /// asset-tooling's reference blend ("triplanar in object space").
    #[default]
    Object,
    /// The world's: continuous across instances (terrain, walls built of pieces).
    World,
}

/// The blend's weights at one point: each layer's share of the colour, roughness and normal
/// (base first, then the overlays; they sum to 1), and the cavity's darkening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerShares {
    pub shares: [f32; MAX_LAYERS],
    /// In [0, 1]: the colour is multiplied by `mix(1, cavity.color, cavity)`.
    pub cavity: f32,
}

impl LayerShares {
    /// The blended colour of layers whose colours (linear RGB) are `colors`, in
    /// [`LayerShares::shares`]' order (missing ones black), darkened in the cavity towards
    /// `cavity_color`.
    pub fn color(&self, colors: &[Vec3], cavity_color: Vec3) -> Vec3 {
        let blend: Vec3 = self.shares.iter().zip(colors).map(|(s, v)| *s * *v).sum();
        blend * Vec3::ONE.lerp(cavity_color, self.cavity)
    }
}

/// WGSL's `smoothstep`.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    #[cfg(test)]
    work::SMOOTHSTEPS.set(work::SMOOTHSTEPS.get() + 1);
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl LayeredSurface {
    /// A surface of `base` alone from `library`, projected in the instance's frame (sharpness
    /// 4, projections below 0.05 skipped), its masks from the mesh.
    pub fn new(library: LayerLibrary, base: SurfaceLayer) -> Self {
        Self {
            library,
            base,
            overlays: [None; MAX_OVERLAYS],
            masks: LayerMasks::Attribute,
            cavity: None,
            projection: LayerProjection::Object,
            sharpness: 4.0,
            skip_below: 0.05,
        }
    }

    /// The surface with `overlay` laid over its overlays, in the first free entry.
    ///
    /// # Panics
    ///
    /// When it has [`MAX_OVERLAYS`] already.
    pub fn with(mut self, overlay: Overlay) -> Self {
        let free = self
            .overlays
            .iter_mut()
            .find(|o| o.is_none())
            .expect("a layered surface has at most seven overlays");
        *free = Some(overlay);
        self
    }

    /// The CPU reference of the blend (`lit.wgsl`'s `layer_shares`): each layer's share where the
    /// masks are `masks` (the first and the second, RGBA in [0, 1]) and the surface's world vertex
    /// normal is `normal` (unit). Overlays are laid on in order, each covering its cover's share
    /// of everything below it.
    pub fn shares(&self, masks: [Vec4; 2], normal: Vec3) -> LayerShares {
        let mut shares = [0.0; MAX_LAYERS];
        shares[0] = 1.0;
        for (k, overlay) in self.overlays.iter().enumerate() {
            if let Some(o) = overlay {
                let w = o.cover.weight(masks, normal);
                for s in &mut shares[..=k] {
                    *s *= 1.0 - w;
                }
                shares[k + 1] = w;
            }
        }
        let cavity = self.cavity.map_or(0.0, |c| {
            (c.strength.max(0.0) * c.mask.of(masks)).clamp(0.0, 1.0)
        });
        LayerShares { shares, cavity }
    }

    /// The layers in [`LayerShares::shares`]' order.
    pub fn layers(&self) -> [Option<SurfaceLayer>; MAX_LAYERS] {
        #[cfg(test)]
        work::OWNED_LISTS.set(work::OWNED_LISTS.get() + 1);
        let mut out = [None; MAX_LAYERS];
        out[0] = Some(self.base);
        for (o, overlay) in out[1..].iter_mut().zip(&self.overlays) {
            *o = overlay.map(|o| o.layer);
        }
        out
    }

    pub(crate) fn layer_refs(&self) -> [Option<&SurfaceLayer>; MAX_LAYERS] {
        let mut out = [None; MAX_LAYERS];
        out[0] = Some(&self.base);
        for (o, overlay) in out[1..].iter_mut().zip(&self.overlays) {
            *o = overlay.as_ref().map(|o| &o.layer);
        }
        out
    }

    /// Whether any cover or the cavity reads the second mask.
    pub fn reads_second_mask(&self) -> bool {
        let second = |c: LayerChannel| c as usize >= 4;
        self.overlays
            .iter()
            .flatten()
            .any(|o| o.cover.mask.is_some_and(second))
            || self.cavity.is_some_and(|c| second(c.mask))
    }
}

impl Cover {
    /// Its weight in [0, 1] at the masks `[first, second]` (`lit.wgsl`'s `layer_cover`).
    pub fn weight(&self, masks: [Vec4; 2], normal: Vec3) -> f32 {
        #[cfg(test)]
        work::COVERS.set(work::COVERS.get() + 1);
        let mut w = self.mask.map_or(1.0, |c| c.of(masks));
        if let Some(t) = self.threshold {
            w = smoothstep(t.start, t.start + t.width.max(1e-3), w);
        }
        if let Some(s) = self.slope {
            let soft = s.softness.max(1e-3);
            w *= smoothstep(s.facing - soft, s.facing + soft, normal.y);
        }
        if let Some(a) = self.aspect {
            let soft = a.softness.max(1e-3);
            let d = a.direction.normalize_or_zero();
            let cos = normal.x * d.x + normal.z * d.y;
            w *= smoothstep(a.facing - soft, a.facing + soft, cos);
        }
        (w * self.amount.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    }
}

/// `MaterialUniform::layered_mode` (mirrored in `lit.wgsl`'s `LAYERED_*`).
pub(crate) mod bits {
    /// `x`: world projection (else the instance's frame).
    pub const WORLD: u32 = 1;
    /// `x`: masks from the surface mask texture (else the vertex streams).
    pub const MASK_TEXTURE: u32 = 2;
    /// `x`: the second mask from a texture (with [`MASK_TEXTURE`]; else zero).
    pub const SECOND_MASK_TEXTURE: u32 = 4;
    /// `x`: there is a cavity term.
    pub const CAVITY: u32 = 8;
    /// `x`: a cover or the cavity reads the second mask (else it is not read).
    pub const SECOND_MASK: u32 = 16;
    /// `x`: layer `k` (0 the base) has a normal map: bit `NORMAL << k`.
    pub const NORMAL: u32 = 1 << 8;
    /// `x`: overlay `k` is present: bit `OVERLAY << k`.
    pub const OVERLAY: u32 = 1 << 16;
    /// `z`: overlay `k` has a slope term, an aspect term, a threshold.
    pub const SLOPE: u32 = 1;
    pub const ASPECT: u32 = 1 << 8;
    pub const THRESHOLD: u32 = 1 << 16;
    /// `y`: the cavity's mask channel code, after the overlays' (4 bits each).
    pub const CAVITY_CHANNEL_SHIFT: u32 = 28;
    /// `hex_mode.x`: layer `k` is hex tiled, bit `HEX << k`; its copies weigh by their colour's
    /// alpha as height, bit `HEIGHT_ALPHA << k` (else by luminance).
    pub const HEX: u32 = 1;
    pub const HEIGHT_ALPHA: u32 = 1 << 8;
    /// `hex_mode.y`: layer `k`'s hex rotation in bits `2k` and `2k + 1` (0 free, 1 flip, 2 none).
    pub const ROTATION_BITS: u32 = 2;
}

/// A layered surface's uniform fields (`MaterialUniform::layered_*`): in `mode.x` the mode bits
/// ([`bits`]), in `y` each overlay's mask channel (4 bits each, 0 none, 1–8 R–A1) and the
/// cavity's (bits 28–31), in `z` the overlays' slope, aspect and threshold bits, in `w` the layer
/// each layer is read as (3 bits each); per layer 1 / metres per tile, roughness and normal
/// strength, and its colour's and normal map's array layers (16 bits each); per overlay its
/// threshold's start and width, amount, and its slope's facing and softness, aspect's facing and
/// softness, and aspect direction; the cavity colour and strength; the triplanar sharpness and
/// skip; the layers' hex tiling bits ([`bits::HEX`]), and per hex-tiled layer its lattice scale,
/// exponent, contrast and skip, and its seed.
pub(crate) fn uniform(l: &LayeredSurface) -> LayeredUniform {
    use bits::*;
    let mut u = LayeredUniform::default();
    let (mut mode, mut masks, mut terms_bits) = (0, 0, 0);
    if l.projection == LayerProjection::World {
        mode |= WORLD;
    }
    if l.reads_second_mask() {
        mode |= SECOND_MASK;
    }
    if let LayerMasks::Texture { second } = l.masks {
        mode |= MASK_TEXTURE;
        if second.is_some() {
            mode |= SECOND_MASK_TEXTURE;
        }
    }
    let has_normals = l.library.normals.is_some();
    let layers = l.layer_refs();
    for (k, layer) in layers.iter().enumerate() {
        let Some(layer) = layer else { continue };
        if has_normals && layer.normal.is_some() && layer.normal_strength > 0.0 {
            mode |= NORMAL << k;
        }
        u.layers[k] = Vec4::new(
            1.0 / layer.metres_per_tile.max(1e-4),
            layer.perceptual_roughness.clamp(0.0, 1.0),
            layer.normal_strength.max(0.0),
            0.0,
        );
        u.index[k / 4][k % 4] =
            layer.color.min(0xffff) | layer.normal.unwrap_or(0).min(0xffff) << 16;
        // Hex tiling, clamped as `world.rs`'s `sampling_uniform` clamps a material's.
        if let Stochastic::Hex(h) = layer.stochastic {
            u.hex_mode[0] |= HEX << k;
            if h.weight == HexWeight::HeightAlpha {
                u.hex_mode[0] |= HEIGHT_ALPHA << k;
            }
            let rotation = match h.rotation {
                HexRotation::Free => 0,
                HexRotation::Flip => 1,
                HexRotation::None => 2,
            };
            u.hex_mode[1] |= rotation << (ROTATION_BITS * k as u32);
            u.hex[k] = Vec4::new(
                h.scale.max(1e-3),
                h.exponent.clamp(1.0, 64.0),
                h.contrast.clamp(0.01, 0.99),
                h.skip_below.clamp(0.0, 0.3),
            );
            u.seed[k / 4][k % 4] = h.seed;
        }
    }
    for (k, overlay) in l.overlays.iter().enumerate() {
        let Some(o) = overlay else { continue };
        mode |= OVERLAY << k;
        let c = o.cover;
        masks |= c.mask.map_or(0, LayerChannel::code) << (4 * k);
        let mut cover = Vec4::new(0.0, 0.0, c.amount.clamp(0.0, 1.0), 0.0);
        if let Some(t) = c.threshold {
            terms_bits |= THRESHOLD << k;
            cover.x = t.start;
            cover.y = t.width.max(1e-3);
        }
        u.cover[k] = cover;
        let mut terms = Vec4::ZERO;
        if let Some(s) = c.slope {
            terms_bits |= SLOPE << k;
            terms.x = s.facing;
            terms.y = s.softness.max(1e-3);
        }
        if let Some(a) = c.aspect {
            terms_bits |= ASPECT << k;
            terms.z = a.facing;
            terms.w = a.softness.max(1e-3);
            let d = a.direction.normalize_or_zero();
            u.aspect[k] = Vec4::new(d.x, d.y, 0.0, 0.0);
        }
        u.terms[k] = terms;
    }
    if let Some(c) = l.cavity {
        mode |= CAVITY;
        masks |= c.mask.code() << CAVITY_CHANNEL_SHIFT;
        u.cavity = c.color.max(Vec3::ZERO).extend(c.strength.max(0.0));
    }
    // A layer the same as an earlier one (the grass overlay that is the moss) is read once, its
    // share added to that one's: 3 bits per layer, the layer it is read as.
    let mut alias = 0;
    for (k, layer) in layers.iter().enumerate() {
        let first = layers[..k]
            .iter()
            .position(|l| l.is_some() && l == layer)
            .unwrap_or(k);
        alias |= (first as u32) << (3 * k);
    }
    u.mode = [mode, masks, terms_bits, alias];
    u.projection = Vec4::new(
        l.sharpness.clamp(1.0, 64.0),
        l.skip_below.clamp(0.0, 0.3),
        0.0,
        0.0,
    );
    u
}

/// `layered_mode.w` when every layer is read as itself: `k` in the 3 bits of each layer `k`
/// (`lit.wgsl`'s `LAYERS_UNALIASED`).
#[cfg(test)]
pub(crate) const UNALIASED: u32 = 0o76543210;

/// See [`uniform`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LayeredUniform {
    pub mode: [u32; 4],
    pub layers: [Vec4; MAX_LAYERS],
    pub index: [[u32; 4]; 2],
    pub cover: [Vec4; MAX_OVERLAYS],
    pub terms: [Vec4; MAX_OVERLAYS],
    pub aspect: [Vec4; MAX_OVERLAYS],
    pub cavity: Vec4,
    pub projection: Vec4,
    pub hex_mode: [u32; 4],
    pub hex: [Vec4; MAX_LAYERS],
    pub seed: [[u32; 4]; 2],
}

#[cfg(test)]
mod work;
