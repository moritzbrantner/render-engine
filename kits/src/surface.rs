//! Surface detail (asset-tooling#1007, render-engine #314): the `surface-detail` set's tiling
//! detail normal maps, and the `surfaceDetail` fields a kit's descriptor gives its materials.

use crate::{Error, Files, Kit, scene::TextureRef};
use render_engine::{
    glam::Vec3,
    material::{Channel, DetailNormal, Moss, StandardMaterial, SurfaceMask, Wetness},
    world::TextureId,
};
use serde_json::Value as Json;
use std::collections::BTreeMap;

/// One map of the `surface-detail` set (`surface-detail-descriptor-v1`'s `maps`).
#[derive(Clone, Debug, PartialEq)]
pub struct DetailMap {
    /// The swatch entry whose normal texture is the map (`surface-detail.bark-broadleaf`).
    pub key: String,
    /// The metres one repeat covers.
    pub tile_metres: f32,
    /// The strength recommended for its material classes (`DetailNormal::strength`).
    pub strength: f32,
    /// The map itself: data, repeating.
    pub texture: TextureRef,
}

/// asset-tooling's `surface-detail` set: its maps by name (`bark-broadleaf`, `stone-coursed`, …)
/// and the fade it recommends.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceDetailSet {
    pub maps: BTreeMap<String, DetailMap>,
    /// Full strength to `fade.0` m, gone beyond `fade.1` m.
    pub fade: (f32, f32),
}

impl SurfaceDetailSet {
    /// The set's descriptor and each map's texture (its swatch's normal texture).
    pub fn read<F: Files>(kit: &Kit<F>) -> Result<Self, Error> {
        let d = kit
            .descriptor()
            .ok_or_else(|| Error::new("manifest.json", "the set has no descriptor"))?;
        let mut maps = BTreeMap::new();
        for m in d["maps"].as_array().into_iter().flatten() {
            let (Some(name), Some(key)) = (m["map"].as_str(), m["key"].as_str()) else {
                continue;
            };
            let path = kit
                .scene_path(key, "default")
                .ok_or_else(|| Error::new(key, "the set's swatch is not in the manifest"))?;
            let texture = crate::scene::read_materials(kit.files(), path)?
                .into_iter()
                .find_map(|m| m.normal_map_texture)
                .ok_or_else(|| Error::new(path, "the swatch has no normal texture"))?;
            maps.insert(
                name.to_owned(),
                DetailMap {
                    key: key.to_owned(),
                    tile_metres: m["tileMetres"].as_f64().unwrap_or(1.0) as f32,
                    strength: m["strength"].as_f64().unwrap_or(1.0) as f32,
                    texture,
                },
            );
        }
        Ok(Self {
            maps,
            fade: (
                d["fade"]["start"].as_f64().unwrap_or(8.0) as f32,
                d["fade"]["end"].as_f64().unwrap_or(24.0) as f32,
            ),
        })
    }
}

/// What a kit's descriptor says about one material's surface detail (`surface-detail-fields-v1`):
/// which detail map, how often it repeats per UV unit, how strong, how it fades, and its moss
/// or wetness by a mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceDetailFields<'a> {
    /// The `surface-detail` map's name (`stone-coursed`).
    pub map: &'a str,
    /// The set's entry whose normal texture is the map.
    pub key: &'a str,
    pub uv_scale: f32,
    pub strength: f32,
    pub fade_start: f32,
    pub fade_end: f32,
    pub moss: Option<Moss>,
    pub wetness: Option<Wetness>,
}

/// A mask in three-lighting's notation (`vertexColor.a`, `texture.r`).
fn mask(v: &Json) -> SurfaceMask {
    let Some((source, channel)) = v.as_str().and_then(|s| s.split_once('.')) else {
        return SurfaceMask::None;
    };
    let channel = match channel {
        "r" => Channel::R,
        "g" => Channel::G,
        "b" => Channel::B,
        "a" => Channel::A,
        _ => return SurfaceMask::None,
    };
    match source {
        "vertexColor" => SurfaceMask::VertexColor(channel),
        "texture" => SurfaceMask::Texture(channel),
        _ => SurfaceMask::None,
    }
}

fn f(v: &Json, default: f32) -> f32 {
    v.as_f64().map_or(default, |v| v as f32)
}

impl<'a> SurfaceDetailFields<'a> {
    /// From a material's fields, at `uv_scale` where the caller has the entry's own.
    pub(crate) fn from_json(fields: &'a Json, uv_scale: Option<f32>) -> Option<Self> {
        let d = &fields["detailNormal"];
        let moss = &fields["moss"];
        let wet = &fields["wetness"];
        Some(Self {
            map: d["map"].as_str()?,
            key: d["key"].as_str()?,
            uv_scale: uv_scale.unwrap_or(f(&d["uvScale"], 1.0)),
            strength: f(&d["strength"], 1.0),
            fade_start: f(&d["fadeStart"], 8.0),
            fade_end: f(&d["fadeEnd"], 24.0),
            moss: moss.is_object().then(|| Moss {
                color: Vec3::new(
                    f(&moss["color"][0], Moss::FOREST.color.x),
                    f(&moss["color"][1], Moss::FOREST.color.y),
                    f(&moss["color"][2], Moss::FOREST.color.z),
                ),
                perceptual_roughness: f(
                    &moss["perceptualRoughness"],
                    Moss::FOREST.perceptual_roughness,
                ),
                amount: f(&moss["amount"], Moss::FOREST.amount),
                facing: f(&moss["facing"], Moss::FOREST.facing),
                softness: f(&moss["softness"], Moss::FOREST.softness),
                flatten: f(&moss["flatten"], Moss::FOREST.flatten),
                mask: mask(&moss["mask"]),
            }),
            wetness: wet.is_object().then(|| Wetness {
                amount: f(&wet["amount"], Wetness::SOAKED.amount),
                darkening: f(&wet["darkening"], Wetness::SOAKED.darkening),
                perceptual_roughness: f(
                    &wet["perceptualRoughness"],
                    Wetness::SOAKED.perceptual_roughness,
                ),
                mask: mask(&wet["mask"]),
                // A shore line is the consumer's: only it knows the water level.
                height: None,
            }),
        })
    }

    /// The detail normal with the map's `texture` in the world.
    pub fn detail_normal(&self, texture: TextureId) -> DetailNormal {
        DetailNormal {
            strength: self.strength,
            fade_start: self.fade_start,
            fade_end: self.fade_end,
            ..DetailNormal::new(texture, self.uv_scale)
        }
    }

    /// `material` with this detail normal (the map's `texture`), moss and wetness.
    pub fn apply(&self, material: StandardMaterial, texture: TextureId) -> StandardMaterial {
        StandardMaterial {
            detail_normal: Some(self.detail_normal(texture)),
            moss: self.moss.or(material.moss),
            wetness: self.wetness.or(material.wetness),
            ..material
        }
    }
}
