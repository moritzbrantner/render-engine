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
//! [`SurfaceBlock`] reads the block; [`Loader::layered_surface`] uploads the library once (#549:
//! every layer's colour in one texture array, the normal maps in another) and builds
//! the [`LayeredSurface`] its blend describes (the descriptor's `blend`, which is prose):
//! the base layer is the library's layer no channel names (limestone); over it, in order, moss
//! by G through the weathering's threshold, soil by R, the grass layer by B (moss where the
//! library has no grass, as asset-tooling's reference blend does); then the cavities darken by A
//! times the weathering's strength. three-lighting's `kits` reads the same block the same way.

use crate::{Error, Files, Kit, Loader, Model, scene::TextureRef, texture};
use render_engine::{
    glam::Vec3,
    layered::{Cavity, Cover, LayerLibrary, LayeredSurface, Overlay, SurfaceLayer, Threshold},
    material::{Channel, StandardMaterial, TextureData},
    wgpu,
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

/// A kit's surface library in a world: its two texture arrays and each layer by name.
#[derive(Clone, Debug)]
pub(crate) struct KitLibrary {
    library: LayerLibrary,
    layers: BTreeMap<String, SurfaceLayer>,
}

impl KitLibrary {
    /// Its texture arrays: the colours', and the normal maps' when any layer has one.
    pub(crate) fn arrays(&self) -> usize {
        1 + usize::from(self.library.normals.is_some())
    }
}

/// `textures` as layers of one texture array: at the largest one's size (smaller RGBA8 ones
/// resized and mipmapped again), the first's sampler.
fn array_layers(mut textures: Vec<TextureData>, srgb: bool) -> Result<Vec<TextureData>, String> {
    let (width, height) = textures
        .iter()
        .fold((0, 0), |(w, h), t| (w.max(t.width), h.max(t.height)));
    let levels = textures
        .iter()
        .find(|t| (t.width, t.height) == (width, height))
        .map_or(1, |t| t.levels.len());
    let sampler = textures[0].sampler;
    for t in &mut textures {
        t.sampler = sampler;
        if (t.width, t.height) == (width, height) && t.levels.len() == levels {
            continue;
        }
        if !matches!(
            t.format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
        ) {
            return Err(format!(
                "library textures of {}×{} and {width}×{height} in {:?}: a texture array has one \
                 size, and compressed textures are not resized",
                t.width, t.height, t.format
            ));
        }
        let resized = resize_rgba8(&t.levels[0], t.width, t.height, width, height);
        let mut mips = texture::box_mips(resized, width, height, srgb);
        mips.truncate(levels);
        (t.width, t.height, t.levels) = (width, height, mips);
    }
    Ok(textures)
}

/// Bilinear resampling of RGBA8 texels (repeating, as the layers tile).
fn resize_rgba8(src: &[u8], w: u32, h: u32, nw: u32, nh: u32) -> Vec<u8> {
    let (w, h) = (w as usize, h as usize);
    let texel = |x: isize, y: isize, c: usize| {
        let (x, y) = (
            x.rem_euclid(w as isize) as usize,
            y.rem_euclid(h as isize) as usize,
        );
        f32::from(src[(y * w + x) * 4 + c])
    };
    let mut out = Vec::with_capacity(nw as usize * nh as usize * 4);
    for y in 0..nh {
        for x in 0..nw {
            let fx = (x as f32 + 0.5) * w as f32 / nw as f32 - 0.5;
            let fy = (y as f32 + 0.5) * h as f32 / nh as f32 - 0.5;
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = (fx - x0, fy - y0);
            let (x0, y0) = (x0 as isize, y0 as isize);
            for c in 0..4 {
                let top = texel(x0, y0, c) * (1.0 - tx) + texel(x0 + 1, y0, c) * tx;
                let bottom = texel(x0, y0 + 1, c) * (1.0 - tx) + texel(x0 + 1, y0 + 1, c) * tx;
                out.push((top * (1.0 - ty) + bottom * ty).round() as u8);
            }
        }
    }
    out
}

impl Loader {
    /// The kit's layered surface at `weathering` (`light`, `medium`, `heavy`): `None` for a kit
    /// without a layered `surface` block. Its library is uploaded once, every layer's colour in
    /// one texture array and the normal maps in another (smaller PNG layers resized to the
    /// largest). Errors when the library or one of its layers is missing, or its compressed
    /// textures differ in size.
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
        let loaded = self
            .libraries
            .get(&kit.id)
            .is_some_and(|l| l.contains_key(&block.library));
        if !loaded {
            let lib = self.kit_library(world, kit, block, &path)?;
            self.libraries
                .entry(kit.id)
                .or_default()
                .insert(block.library.clone(), lib);
        }
        let lib = &self.libraries[&kit.id][&block.library];
        let layer = |name: &str| -> Result<SurfaceLayer, Error> {
            lib.layers
                .get(name)
                .copied()
                .ok_or_else(|| Error::new(&path, format!("the library has no layer {name}")))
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
        let mut surface = LayeredSurface::new(lib.library, base);
        if let (Some(moss), Some(g)) = (moss, block.channel("moss")) {
            surface.overlays[0] = Some(Overlay {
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
            surface.overlays[1] = Some(Overlay {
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
            surface.overlays[2] = Some(Overlay {
                layer: grass,
                cover: Cover::mask(b),
            });
        }
        surface.cavity = block.channel("cavity").map(|a| Cavity {
            mask: a.into(),
            strength: w.cavity,
            color: CAVITY_COLOR,
        });
        Ok(Some(surface))
    }

    /// Uploads `block`'s library (the scene at `path`): every layer's colour, in name order, as
    /// one texture array, the normal maps of those with one as another.
    fn kit_library<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        block: &SurfaceBlock,
        path: &str,
    ) -> Result<KitLibrary, Error> {
        let materials: BTreeMap<String, LibraryMaterial> =
            crate::scene::read_materials(kit.files(), path)?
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
        let decode = |t: &TextureRef| {
            texture::decode(&kit.read(&t.path)?, t.srgb, t.sampler, self.encoding)
                .map_err(|e| Error::new(t.path.clone(), e))
        };
        let (mut colors, mut normals, mut layers) = (Vec::new(), Vec::new(), BTreeMap::new());
        for (name, l) in &block.layers {
            let m = materials.get(&l.material).ok_or_else(|| {
                Error::new(path, format!("the library has no material {}", l.material))
            })?;
            let normal = match &m.normal {
                Some(t) => {
                    normals.push(decode(t)?);
                    Some(normals.len() as u32 - 1)
                }
                None => None,
            };
            colors.push(decode(&m.color)?);
            layers.insert(
                name.clone(),
                SurfaceLayer {
                    normal,
                    perceptual_roughness: m.perceptual_roughness,
                    ..SurfaceLayer::new(colors.len() as u32 - 1, l.tile_metres)
                },
            );
        }
        if colors.is_empty() {
            return Err(Error::new(path, "the library has no layers"));
        }
        let array = |textures, srgb| array_layers(textures, srgb).map_err(|e| Error::new(path, e));
        let library = LayerLibrary {
            colors: world.add_texture_array(&array(colors, true)?),
            normals: if normals.is_empty() {
                None
            } else {
                Some(world.add_texture_array(&array(normals, false)?))
            },
        };
        Ok(KitLibrary { library, layers })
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
