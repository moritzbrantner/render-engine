//! Layered surfaces (#393): rock and ground blended from a small library of tiling materials by
//! masks, rather than baked into a texture atlas per piece.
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
//! The layers' textures take the material's own texture slots (a stage holds at most 16
//! sampled textures and the lit pass's are full), so a layered material reads none of its own
//! maps: see [`StandardMaterial::layered`](crate::material::StandardMaterial::layered).

use crate::material::Channel;
use crate::world::TextureId;
use glam::{Vec2, Vec3, Vec4};

/// A layered surface: a base layer everywhere, up to three overlays laid over it in order, and
/// cavity darkening. Its masks come from the mesh's [`MeshData::surface_mask`] or the material's
/// `surface_mask_texture` ([`LayerMasks`]).
///
/// [`MeshData::surface_mask`]: crate::mesh::MeshData::surface_mask
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredSurface {
    /// The layer under all others (rock).
    pub base: SurfaceLayer,
    /// Overlays in blend order: each covers what is below it by its [`Cover`] (a later one on
    /// top). `None` entries are skipped.
    pub overlays: [Option<Overlay>; 3],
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

/// One tiling material of a layer library: an sRGB colour texture and, optionally, a
/// tangent-space normal map (OpenGL convention, +Y up, as data), both repeating, read triplanar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceLayer {
    pub color: TextureId,
    pub normal: Option<TextureId>,
    /// Metres one repeat of its textures covers.
    pub metres_per_tile: f32,
    pub perceptual_roughness: f32,
    /// Scales the normal map's slopes: 0 flat, 1 as authored.
    pub normal_strength: f32,
}

impl SurfaceLayer {
    /// A layer of `color` repeating every `metres_per_tile`, without a normal map, rough.
    pub fn new(color: TextureId, metres_per_tile: f32) -> Self {
        Self {
            color,
            normal: None,
            metres_per_tile,
            perceptual_roughness: 0.95,
            normal_strength: 1.0,
        }
    }
}

/// A layer over the ones before it, where its [`Cover`] says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overlay {
    pub layer: SurfaceLayer,
    pub cover: Cover,
}

/// How much of what lies below an overlay covers: `amount` × the mask channel (through
/// `threshold` when set) × the slope term × the aspect term, each in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    /// The mask channel that scales it (`None`: 1).
    pub mask: Option<Channel>,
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
    /// All of the mask channel `mask`, as it is.
    pub fn mask(mask: Channel) -> Self {
        Self {
            mask: Some(mask),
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
    pub mask: Channel,
    pub strength: f32,
    pub color: Vec3,
}

/// Where a layered surface's masks come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerMasks {
    /// The mesh's [`MeshData::surface_mask`](crate::mesh::MeshData::surface_mask) (`_SURFACE_MASK`;
    /// zero without one, the base layer alone).
    #[default]
    Attribute,
    /// The material's `surface_mask_texture` at its `surface_mask_channel` (a terrain's splat
    /// map; 1 without one).
    Texture,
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
    pub shares: [f32; 4],
    /// In [0, 1]: the colour is multiplied by `mix(1, cavity.color, cavity)`.
    pub cavity: f32,
}

/// The four layers' values in the order of [`LayerShares::shares`].
fn blend(shares: [f32; 4], values: [Vec3; 4]) -> Vec3 {
    shares.iter().zip(values).map(|(s, v)| *s * v).sum()
}

impl LayerShares {
    /// The blended colour of layers whose colours (linear RGB) are `colors`, base first,
    /// darkened in the cavity towards `cavity_color`.
    pub fn color(&self, colors: [Vec3; 4], cavity_color: Vec3) -> Vec3 {
        blend(self.shares, colors) * Vec3::ONE.lerp(cavity_color, self.cavity)
    }
}

/// WGSL's `smoothstep`.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    #[cfg(test)]
    work::SMOOTHSTEPS.set(work::SMOOTHSTEPS.get() + 1);
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn channel(mask: Vec4, c: Channel) -> f32 {
    mask[c as usize]
}

impl LayeredSurface {
    /// A surface of `base` alone, projected in the instance's frame (sharpness 4, projections
    /// below 0.05 skipped), its masks from the mesh.
    pub fn new(base: SurfaceLayer) -> Self {
        Self {
            base,
            overlays: [None; 3],
            masks: LayerMasks::Attribute,
            cavity: None,
            projection: LayerProjection::Object,
            sharpness: 4.0,
            skip_below: 0.05,
        }
    }

    /// The CPU reference of the blend (`lit.wgsl`'s `layer_shares`): each layer's share where the
    /// masks are `mask` (RGBA in [0, 1]) and the surface's world vertex normal is `normal` (unit).
    /// Overlays are laid on in order, each covering its cover's share of everything below it.
    pub fn shares(&self, mask: Vec4, normal: Vec3) -> LayerShares {
        let mut shares = [1.0, 0.0, 0.0, 0.0];
        for (k, overlay) in self.overlays.iter().enumerate() {
            if let Some(o) = overlay {
                let w = o.cover.weight(mask, normal);
                for s in &mut shares[..=k] {
                    *s *= 1.0 - w;
                }
                shares[k + 1] = w;
            }
        }
        let cavity = self.cavity.map_or(0.0, |c| {
            (c.strength.max(0.0) * channel(mask, c.mask)).clamp(0.0, 1.0)
        });
        LayerShares { shares, cavity }
    }

    /// The layers in [`LayerShares::shares`]' order.
    pub fn layers(&self) -> [Option<SurfaceLayer>; 4] {
        #[cfg(test)]
        work::OWNED_LISTS.set(work::OWNED_LISTS.get() + 1);
        let [a, b, c] = self.overlays.map(|o| o.map(|o| o.layer));
        [Some(self.base), a, b, c]
    }

    pub(crate) fn layer_refs(&self) -> [Option<&SurfaceLayer>; 4] {
        let [a, b, c] = self
            .overlays
            .each_ref()
            .map(|o| o.as_ref().map(|o| &o.layer));
        [Some(&self.base), a, b, c]
    }
}

impl Cover {
    /// Its weight in [0, 1] (`lit.wgsl`'s `layer_cover`).
    pub fn weight(&self, mask: Vec4, normal: Vec3) -> f32 {
        #[cfg(test)]
        work::COVERS.set(work::COVERS.get() + 1);
        let mut w = self.mask.map_or(1.0, |c| channel(mask, c));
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

/// `MaterialUniform::layered_mode.x` (mirrored in `lit.wgsl`'s `LAYERED_*`).
pub(crate) mod bits {
    /// World projection (else the instance's frame).
    pub const WORLD: u32 = 1;
    /// Masks from the surface mask texture (else the vertex attribute).
    pub const MASK_TEXTURE: u32 = 2;
    /// Overlay `k` is present: bit `OVERLAY << k`.
    pub const OVERLAY: u32 = 4;
    /// Layer `k` (0 the base) has a normal map: bit `NORMAL << k`.
    pub const NORMAL: u32 = 1 << 5;
    /// Overlay `k` has a slope term, an aspect term.
    pub const SLOPE: u32 = 1 << 9;
    pub const ASPECT: u32 = 1 << 12;
    /// Overlay `k` has a threshold.
    pub const THRESHOLD: u32 = 1 << 15;
    /// There is a cavity term.
    pub const CAVITY: u32 = 1 << 18;
}

/// A layered surface's uniform fields (`MaterialUniform::layered_*`): the mode bits and, in
/// `y`, each overlay's mask channel (3 bits each, 0 none, 1–4 R–A) and the cavity's (bits 9–11),
/// in `z` the layer each layer is read as (2 bits each); per layer 1 / metres per tile, roughness
/// and normal strength; per overlay its threshold's start and width, amount, and its slope's
/// facing and softness, aspect's facing and softness, and aspect direction; the cavity colour
/// and strength; the triplanar sharpness and skip.
/// `normal_slot_free`: whether the third overlay's normal map has a slot (the detail normal's,
/// unless the material has one).
pub(crate) fn uniform(l: &LayeredSurface, normal_slot_free: bool) -> LayeredUniform {
    use bits::*;
    let mut u = LayeredUniform::default();
    let mut mode = 0;
    let mut masks = 0;
    if l.projection == LayerProjection::World {
        mode |= WORLD;
    }
    if l.masks == LayerMasks::Texture {
        mode |= MASK_TEXTURE;
    }
    let layers = l.layer_refs();
    for (k, layer) in layers.iter().enumerate() {
        let Some(layer) = layer else { continue };
        let has_normal = layer.normal.is_some() && (k < 3 || normal_slot_free);
        if has_normal && layer.normal_strength > 0.0 {
            mode |= NORMAL << k;
        }
        u.tiles[k] = 1.0 / layer.metres_per_tile.max(1e-4);
        u.roughness[k] = layer.perceptual_roughness.clamp(0.0, 1.0);
        u.normal_strength[k] = layer.normal_strength.max(0.0);
    }
    for (k, overlay) in l.overlays.iter().enumerate() {
        let Some(o) = overlay else { continue };
        mode |= OVERLAY << k;
        let c = o.cover;
        masks |= c.mask.map_or(0, |c| 1 + c as u32) << (3 * k);
        let mut cover = Vec4::new(0.0, 0.0, c.amount.clamp(0.0, 1.0), 0.0);
        if let Some(t) = c.threshold {
            mode |= THRESHOLD << k;
            cover.x = t.start;
            cover.y = t.width.max(1e-3);
        }
        u.cover[k] = cover;
        let mut terms = Vec4::ZERO;
        if let Some(s) = c.slope {
            mode |= SLOPE << k;
            terms.x = s.facing;
            terms.y = s.softness.max(1e-3);
        }
        if let Some(a) = c.aspect {
            mode |= ASPECT << k;
            terms.z = a.facing;
            terms.w = a.softness.max(1e-3);
            let d = a.direction.normalize_or_zero();
            u.aspect[k] = Vec4::new(d.x, d.y, 0.0, 0.0);
        }
        u.terms[k] = terms;
    }
    if let Some(c) = l.cavity {
        mode |= CAVITY;
        masks |= (1 + c.mask as u32) << 9;
        u.cavity = c.color.max(Vec3::ZERO).extend(c.strength.max(0.0));
    }
    // A layer the same as an earlier one (the grass overlay that is the moss) is read once, its
    // share added to that one's: 2 bits per layer, the layer it is read as.
    let mut alias = 0;
    for (k, layer) in layers.iter().enumerate() {
        let first = layers[..k]
            .iter()
            .position(|l| l.is_some() && l == layer)
            .unwrap_or(k);
        alias |= (first as u32) << (2 * k);
    }
    u.mode = [mode, masks, alias, 0];
    u.projection = Vec4::new(
        l.sharpness.clamp(1.0, 64.0),
        l.skip_below.clamp(0.0, 0.3),
        0.0,
        0.0,
    );
    u
}

/// See [`uniform`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LayeredUniform {
    pub mode: [u32; 4],
    pub tiles: Vec4,
    pub roughness: Vec4,
    pub normal_strength: Vec4,
    pub cover: [Vec4; 3],
    pub terms: [Vec4; 3],
    pub aspect: [Vec4; 3],
    pub cavity: Vec4,
    pub projection: Vec4,
}

#[cfg(test)]
mod work;
