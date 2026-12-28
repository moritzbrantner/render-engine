//! A humanoid body wearing garments of asset-tooling's garment library
//! (`humanoid-garment-library-v1`, `docs/humanoid-clothing.md` there): one rig, one set of clips,
//! and a garment as three independent choices, its mesh, a texture for each of its material zones
//! and a palette colour for each.
//!
//! The library's rules are applied here once for every consumer. The body regions a garment
//! `hides` are left out, so nothing pokes through it. A zone's material is its texture's, tiled
//! every `metresPerTile` over the garment's UVs in metres and multiplied by its colour. The
//! garments have the body's joints, so whoever poses the body's skin poses theirs with the same
//! pose.
//!
//! Not applied: the body's morph targets (the reader reads none) and the parts a garment
//! `forcesOff` (hair is a kit of its own, which the consumer adds or leaves out).

use crate::{
    Error, Files, Kit, Loader, Model, Skeleton,
    scene::{self, KitMaterial, Scene},
};
use render_engine::{glam::Vec4, world::World};
use serde_json::Value as Json;

/// How one material zone of a garment looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneLook<'a> {
    /// The zone's id in the garment (`cloth`, `trim`, `sole`).
    pub zone: &'a str,
    /// A texture of the zone's family (`wool`, `leather.dark`).
    pub texture: &'a str,
    /// A palette colour (`madder`).
    pub colour: &'a str,
}

/// A garment as worn: its mesh, and a look for every zone it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Garment<'a> {
    /// The mesh's entry (`humanoid-clothing.belt`).
    pub key: &'a str,
    /// The body it is cut for (`male`, `female`).
    pub variant: &'a str,
    /// Looks for its zones; one of a zone the garment lacks is not used, so garments can share a
    /// list.
    pub looks: &'a [ZoneLook<'a>],
}

/// The entries of `library` that `worn` reads (key, variant): the garments and their families'
/// textures, each once. What a page fetches.
pub fn reads<F: Files>(library: &Kit<F>, worn: &[Garment]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut add = |key: &str, variant: &str| {
        let entry = (key.to_owned(), variant.to_owned());
        if !out.contains(&entry) {
            out.push(entry);
        }
    };
    for garment in worn {
        add(garment.key, garment.variant);
        let Ok(mesh) = mesh(library, garment) else {
            continue;
        };
        for zone in list(&mesh["zones"]) {
            if let Ok((key, variant)) = family(library, zone) {
                add(key, variant);
            }
        }
    }
    out
}

/// `key` in `variant` of `body` without what `worn` covers, and the garments, each zone in its
/// look: read, not yet in a world.
pub fn scenes<B: Files, F: Files>(
    (body, key, variant): (&Kit<B>, &str, &str),
    library: &Kit<F>,
    worn: &[Garment],
) -> Result<(Scene, Vec<Scene>), Error> {
    let mut figure = body.scene(key, variant)?;
    let skeleton = match figure.skins.first() {
        Some(skin) => skin.skeleton.clone(),
        None => return Err(Error::new(format!("{key} {variant}"), "no skin to dress")),
    };
    let garments = worn
        .iter()
        .map(|garment| {
            let hidden = list(&cut(library, garment)?["hides"]);
            figure
                .parts
                .retain(|part| !hidden.iter().any(|region| region == part.node.as_str()));
            read_garment(library, garment, &skeleton)
        })
        .collect::<Result<_, _>>()?;
    Ok((figure, garments))
}

impl Loader {
    /// `key` in `variant` of `body` wearing `worn` of the garment `library` ([`scenes`]), as one
    /// model: its first skins are the body's, and every one of them takes the body's pose.
    pub fn dressed<B: Files, F: Files>(
        &mut self,
        world: &mut World,
        figure: (&Kit<B>, &str, &str),
        library: &Kit<F>,
        worn: &[Garment],
    ) -> Result<Model, Error> {
        let (body, garments) = scenes(figure, library, worn)?;
        let mut model = self.add_scene(world, figure.0, &body)?;
        for garment in &garments {
            let mut added = self.add_scene(world, library, garment)?;
            let first = model.skins.len();
            for part in &mut added.parts {
                part.skin = part.skin.map(|skin| first + skin);
            }
            model.parts.append(&mut added.parts);
            model.skins.append(&mut added.skins);
            model.min = model.min.min(added.min);
            model.max = model.max.max(added.max);
            model.triangles += added.triangles;
        }
        Ok(model)
    }
}

fn list(json: &Json) -> &[Json] {
    json.as_array().map_or(&[], Vec::as_slice)
}

/// The entry of the descriptor's `list` whose `field` is `value`.
fn entry<'a, F: Files>(
    library: &'a Kit<F>,
    name: &str,
    field: &str,
    value: &str,
) -> Result<&'a Json, Error> {
    let descriptor = library
        .descriptor()
        .ok_or_else(|| Error::new(value, "the garment library has no descriptor"))?;
    list(&descriptor[name])
        .iter()
        .find(|entry| entry[field] == value)
        .ok_or_else(|| Error::new(value, format!("not in the garment library's {name}")))
}

/// The library's record of the garment's mesh.
fn mesh<'a, F: Files>(library: &'a Kit<F>, garment: &Garment) -> Result<&'a Json, Error> {
    entry(library, "meshes", "entry", garment.key)
}

/// The garment's record for the body it is worn on.
fn cut<'a, F: Files>(library: &'a Kit<F>, garment: &Garment) -> Result<&'a Json, Error> {
    list(&mesh(library, garment)?["variants"])
        .iter()
        .find(|cut| cut["variant"] == garment.variant)
        .ok_or_else(|| Error::new(garment.key, format!("not cut for {:?}", garment.variant)))
}

/// The entry (key, variant) of the textures `zone` can take.
fn family<'a, F: Files>(library: &'a Kit<F>, zone: &Json) -> Result<(&'a str, &'a str), Error> {
    let id = zone["family"].as_str().unwrap_or_default();
    let family = entry(library, "families", "id", id)?;
    family["entry"]
        .as_str()
        .zip(family["variant"].as_str())
        .ok_or_else(|| Error::new(id, "a texture family without an entry"))
}

/// The garment's scene, every part in its zone's look.
fn read_garment<F: Files>(
    library: &Kit<F>,
    garment: &Garment,
    body: &Skeleton,
) -> Result<Scene, Error> {
    let fail = |message: String| Error::new(garment.key, message);
    let mut scene = library.scene(garment.key, garment.variant)?;
    let same_joints = |skeleton: &Skeleton| {
        let (own, body) = (skeleton.joints(), body.joints());
        own.len() == body.len() && own.iter().zip(body).all(|(a, b)| a.name == b.name)
    };
    if scene.skins.is_empty() || !scene.skins.iter().all(|s| same_joints(&s.skeleton)) {
        return Err(fail("its joints are not the body's".into()));
    }
    let zones = list(&mesh(library, garment)?["zones"]);
    for part in &mut scene.parts {
        let zone = zones
            .iter()
            .find(|zone| zone["material"] == part.material.name.as_str())
            .ok_or_else(|| fail(format!("no zone for material {:?}", part.material.name)))?;
        let id = zone["id"].as_str().unwrap_or_default();
        let look = garment
            .looks
            .iter()
            .find(|look| look.zone == id)
            .ok_or_else(|| fail(format!("no look for zone {id:?}")))?;
        let texture = entry(library, "textures", "id", look.texture)?;
        if texture["family"] != zone["family"] {
            return Err(fail(format!("{:?} is no texture for {id:?}", look.texture)));
        }
        let (key, variant) = family(library, zone)?;
        let path = library
            .scene_path(key, variant)
            .ok_or_else(|| Error::new(key, "not in the kit's manifest"))?;
        let cloth = scene::read_materials(library.files(), path)?
            .into_iter()
            .find(|material| material.name == look.texture)
            .ok_or_else(|| Error::new(key, format!("no material {:?}", look.texture)))?;
        let rgb = &entry(library, "palette", "id", look.colour)?["rgb"];
        let channel = |i: usize| rgb[i].as_f64().map(|v| v as f32);
        let (Some(r), Some(g), Some(b)) = (channel(0), channel(1), channel(2)) else {
            return Err(Error::new(look.colour, "a colour without three channels"));
        };
        let tile = texture["metresPerTile"]
            .as_f64()
            .filter(|metres| *metres > 0.)
            .ok_or_else(|| Error::new(look.texture, "no metresPerTile"))? as f32;
        for uv in &mut part.mesh.uvs {
            *uv /= tile;
        }
        let own = std::mem::take(&mut part.material);
        part.material = KitMaterial {
            name: own.name,
            extras: own.extras,
            ..cloth
        };
        part.material.material.base_color *= Vec4::new(r, g, b, 1.);
        part.material.material.double_sided = own.material.double_sided;
        // A garment states no normal map, so it was read without the tangents its texture's needs.
        if part.material.normal_map_texture.is_some() && part.mesh.generate_tangents().is_err() {
            part.mesh.tangents.clear();
            part.material.normal_map_texture = None;
        }
    }
    Ok(scene)
}
