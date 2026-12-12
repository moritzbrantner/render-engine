//! Layered surfaces (render-engine #393): asset-tooling's layered kits (its
//! `docs/limestone-rocks.md`, "Layered surface trial"; `docs/kit-standard.md#baked-or-layered-surfaces`)
//! ship pieces without UVs or tangents, their masks in `_SURFACE_MASK` (read into
//! [`MeshData::surface_mask`](render_engine::mesh::MeshData::surface_mask)) and one untextured
//! material, over a shared library of tiling materials: a bundle entry whose glTF materials
//! (`surface.limestone`, `surface.moss`, `surface.soil`) carry each layer's colour and normal map.
//! The descriptor's `surface` block names the library, each layer's metres per repeat, the mask
//! channels (R soil, G moss, B grass, A cavity) and the weathering levels (light, medium, heavy:
//! a moss threshold and a cavity strength).
//!
//! [`SurfaceBlock`] reads the block; [`Loader::layered_surface`] uploads the library and builds
//! the [`LayeredSurface`] its blend describes (the descriptor's `blend`, which is prose):
//! the base layer is the library's layer no channel names (limestone); over it, in order, moss
//! by G through the weathering's threshold, soil by R, the grass layer by B (moss where the
//! library has no grass, as asset-tooling's reference blend does); then the cavities darken by A
//! times the weathering's strength. three-lighting's `kits` reads the same block the same way.

use crate::{Error, Files, Kit, Loader, Model, scene::TextureRef};
use render_engine::{
    glam::Vec3,
    layered::{Cavity, Cover, LayeredSurface, Overlay, SurfaceLayer, Threshold},
    material::{Channel, StandardMaterial},
    world::World,
};
use serde_json::Value as Json;
use std::collections::BTreeMap;

/// How wide the moss threshold's ramp is and how much moss covers at most: asset-tooling's
/// `SURFACE_WEATHERING` (`smoothstep(moss, moss + 0.3, G) * 0.9`), not in the descriptor.
pub const MOSS_WIDTH: f32 = 0.3;
pub const MOSS_AMOUNT: f32 = 0.9;
/// What the cavities darken towards (the descriptor's `blend`: "(0.18, 0.17, 0.16)").
pub const CAVITY_COLOR: Vec3 = Vec3::new(0.18, 0.17, 0.16);

/// A layer of the shared library: its glTF material and the metres one repeat covers.
#[derive(Clone, Debug, PartialEq)]
pub struct LibraryLayer {
    pub material: String,
    pub tile_metres: f32,
}

/// A weathering level: the moss mask's threshold and the cavity's strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weathering {
    pub moss: f32,
    pub cavity: f32,
}

/// A layered kit's `surface` block.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceBlock {
    /// The pieces' one material (`limestone-rock-layered`): the parts the blend replaces.
    pub material: String,
    /// What each mask channel (R, G, B, A) holds: `soil`, `moss`, `grass`, `cavity`.
    pub channels: [Option<String>; 4],
    /// The library's bundle entry.
    pub library: String,
    /// Its layers by name (`limestone`, `moss`, `soil`).
    pub layers: BTreeMap<String, LibraryLayer>,
    /// The weathering levels by name (`light`, `medium`, `heavy`).
    pub weathering: BTreeMap<String, Weathering>,
}

impl SurfaceBlock {
    /// The block of a descriptor, `None` when it has none or is not layered.
    pub fn from_descriptor(descriptor: &Json) -> Option<Self> {
        let s = &descriptor["surface"];
        if s["mode"].as_str() != Some("layered") {
            return None;
        }
        let f = |v: &Json| v.as_f64().map(|v| v as f32);
        let channels = ["r", "g", "b", "a"].map(|c| s["channels"][c].as_str().map(str::to_owned));
        let layers = s["library"]["layers"]
            .as_object()?
            .iter()
            .filter_map(|(name, l)| {
                Some((
                    name.clone(),
                    LibraryLayer {
                        material: l["material"].as_str()?.to_owned(),
                        tile_metres: f(&l["tileMetres"]).unwrap_or(1.0),
                    },
                ))
            })
            .collect();
        let weathering = s["weathering"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(name, w)| {
                (
                    name.clone(),
                    Weathering {
                        moss: f(&w["moss"]).unwrap_or(0.25),
                        cavity: f(&w["cavity"]).unwrap_or(1.0),
                    },
                )
            })
            .collect();
        Some(Self {
            material: s["material"].as_str()?.to_owned(),
            channels,
            library: s["library"]["key"].as_str()?.to_owned(),
            layers,
            weathering,
        })
    }

    /// The channel that holds `what` (`moss`), if any.
    pub fn channel(&self, what: &str) -> Option<Channel> {
        let at = self
            .channels
            .iter()
            .position(|c| c.as_deref() == Some(what))?;
        Some([Channel::R, Channel::G, Channel::B, Channel::A][at])
    }

    /// The base layer: the first the channels do not name (limestone).
    pub fn base(&self) -> Option<&str> {
        self.layers
            .keys()
            .find(|name| self.channel(name).is_none())
            .map(String::as_str)
    }
}

impl<F: Files> Kit<F> {
    /// The descriptor's layered `surface` block, if the kit is a layered one.
    pub fn surface_block(&self) -> Option<SurfaceBlock> {
        SurfaceBlock::from_descriptor(self.descriptor()?)
    }
}

/// One library material's textures: colour, normal map, roughness.
#[derive(Clone, Debug)]
struct LibraryMaterial {
    color: TextureRef,
    normal: Option<TextureRef>,
    perceptual_roughness: f32,
}

impl Loader {
    /// The kit's layered surface at `weathering` (`light`, `medium`, `heavy`), its library's
    /// textures uploaded once: `None` for a kit without a layered `surface` block. Errors when
    /// the library or one of its layers is missing.
    pub fn layered_surface<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        weathering: &str,
    ) -> Result<Option<LayeredSurface>, Error> {
        let Some(block) = kit
            .layered_block
            .get_or_init(|| kit.surface_block().map(Box::new))
            .as_deref()
        else {
            return Ok(None);
        };
        let path = kit
            .scene_path(&block.library, "default")
            .ok_or_else(|| {
                Error::new(&block.library, "the surface library is not in the manifest")
            })?
            .to_owned();
        let materials: BTreeMap<String, LibraryMaterial> =
            crate::scene::read_materials(kit.files(), &path)?
                .into_iter()
                .filter_map(|m| {
                    Some((
                        m.name.clone(),
                        LibraryMaterial {
                            color: m.base_color_texture?,
                            normal: m.normal_map_texture,
                            perceptual_roughness: m.material.perceptual_roughness,
                        },
                    ))
                })
                .collect();
        let mut layer = |name: &str| -> Result<SurfaceLayer, Error> {
            let l = block
                .layers
                .get(name)
                .ok_or_else(|| Error::new(&path, format!("the library has no layer {name}")))?;
            let m = materials.get(&l.material).ok_or_else(|| {
                Error::new(&path, format!("the library has no material {}", l.material))
            })?;
            Ok(SurfaceLayer {
                normal: m
                    .normal
                    .as_ref()
                    .map(|t| self.texture(world, kit, t))
                    .transpose()?,
                perceptual_roughness: m.perceptual_roughness,
                ..SurfaceLayer::new(self.texture(world, kit, &m.color)?, l.tile_metres)
            })
        };
        let base = block
            .base()
            .ok_or_else(|| Error::new(&path, "the library has no base layer"))?;
        let base = layer(base)?;
        let w = block
            .weathering
            .get(weathering)
            .copied()
            .ok_or_else(|| Error::new(&path, format!("no weathering {weathering}")))?;
        let has = |name: &str| block.layers.contains_key(name);
        let moss = has("moss").then(|| layer("moss")).transpose()?;
        let mut overlays = [None; 3];
        if let (Some(moss), Some(g)) = (moss, block.channel("moss")) {
            overlays[0] = Some(Overlay {
                layer: moss,
                cover: Cover {
                    threshold: Some(Threshold {
                        start: w.moss,
                        width: MOSS_WIDTH,
                    }),
                    amount: MOSS_AMOUNT,
                    ..Cover::mask(g)
                },
            });
        }
        if let (true, Some(r)) = (has("soil"), block.channel("soil")) {
            overlays[1] = Some(Overlay {
                layer: layer("soil")?,
                cover: Cover::mask(r),
            });
        }
        let grass = if has("grass") {
            Some(layer("grass")?)
        } else {
            moss
        };
        if let (Some(grass), Some(b)) = (grass, block.channel("grass")) {
            overlays[2] = Some(Overlay {
                layer: grass,
                cover: Cover::mask(b),
            });
        }
        Ok(Some(LayeredSurface {
            overlays,
            cavity: block.channel("cavity").map(|a| Cavity {
                mask: a,
                strength: w.cavity,
                color: CAVITY_COLOR,
            }),
            ..LayeredSurface::new(base)
        }))
    }
}

impl Model {
    /// Its parts of the layered material `name` (the [`SurfaceBlock::material`]) drawn with
    /// `surface`: their materials replaced in `world`.
    pub fn set_layered(&mut self, world: &mut World, name: &str, surface: LayeredSurface) {
        for part in self.parts.iter_mut().filter(|p| p.name == name) {
            part.standard = StandardMaterial {
                layered: Some(surface),
                ..part.standard
            };
            world.set_material(part.material, &part.standard);
        }
    }
}
