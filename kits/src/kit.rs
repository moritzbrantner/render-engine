use crate::{
    Clip, Error, Files, Skeleton,
    lod::{LodChain, LodPolicy},
    scene::{self, Scene, TextureRef},
    surface::SurfaceDetailFields,
    texture::{self, Encoding},
};
use render_engine::{glam::Vec3, material::TextureData};
use serde_json::Value as Json;
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
};

/// One kit: its manifest's entries in their variants, and its descriptor, over the [`Files`]
/// they are read from.
pub struct Kit<F> {
    files: F,
    /// Tells kits apart in a [`Loader`](crate::Loader)'s texture cache.
    pub(crate) id: u64,
    /// Entry key → variant → its scene and the resources it reads.
    entries: BTreeMap<String, BTreeMap<String, Entry>>,
    descriptor: Option<Json>,
    // The descriptor is immutable. Only a kit used for layered rendering needs this index.
    pub(crate) layered_block: std::sync::OnceLock<Option<Box<crate::layered::SurfaceBlock>>>,
}

struct Entry {
    scene: String,
    resources: Vec<String>,
}

/// A manifest asset's attachments that are the kit's descriptor: named `<kit>-descriptor` (or
/// of a descriptor `kind`), in JSON.
fn descriptor_attachments(manifest: &Json) -> impl Iterator<Item = &str> {
    manifest["assets"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|a| a["attachments"].as_array().into_iter().flatten())
        .filter(|a| {
            let named = |v: &Json| v.as_str().is_some_and(|s| s.ends_with("descriptor"));
            a["mediaType"] == "application/json"
                && (named(&a["name"]) || named(&a["source"]["kind"]))
        })
        .filter_map(|a| a["path"].as_str())
}

fn parse(path: &str, bytes: &[u8]) -> Result<Json, Error> {
    serde_json::from_slice(bytes).map_err(|e| Error::new(path, format!("JSON: {e}")))
}

impl<F: Files> Kit<F> {
    /// Reads `manifest.json` and the descriptor attachment (if the kit has one).
    pub fn open(files: F) -> Result<Self, Error> {
        static IDS: AtomicU64 = AtomicU64::new(0);
        let manifest = parse("manifest.json", &files.read("manifest.json")?)?;
        let mut entries: BTreeMap<String, BTreeMap<String, Entry>> = BTreeMap::new();
        for a in manifest["assets"].as_array().into_iter().flatten() {
            let (Some(key), Some(variant), Some(scene)) =
                (a["key"].as_str(), a["variant"].as_str(), a["path"].as_str())
            else {
                continue;
            };
            let resources = a["resources"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| r["path"].as_str().map(str::to_owned))
                .collect();
            entries.entry(key.to_owned()).or_default().insert(
                variant.to_owned(),
                Entry {
                    scene: scene.to_owned(),
                    resources,
                },
            );
        }
        let descriptor = match descriptor_attachments(&manifest).next() {
            Some(path) => Some(parse(path, &files.read(path)?)?),
            None => None,
        };
        Ok(Self {
            files,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            entries,
            descriptor,
            layered_block: Default::default(),
        })
    }

    /// The kit-relative files [`Kit::open`] reads beside `manifest.json` (`manifest` its
    /// bytes): what a page fetches before opening a kit.
    pub fn descriptor_paths(manifest: &[u8]) -> Result<Vec<String>, Error> {
        let manifest = parse("manifest.json", manifest)?;
        Ok(descriptor_attachments(&manifest)
            .map(str::to_owned)
            .collect())
    }

    /// Where its files come from.
    pub fn files(&self) -> &F {
        &self.files
    }

    /// The bytes of a kit-relative file.
    pub fn read(&self, path: &str) -> Result<Cow<'_, [u8]>, Error> {
        self.files.read(path)
    }

    /// A texture's levels: as its [`Files`] transcoded it to `encoding`, else read and decoded
    /// here. What [`Loader`](crate::Loader) uploads; a consumer that keeps or merges the levels
    /// itself takes them here too, so that maps transcoded in a worker reach it.
    pub fn texture_data(&self, t: &TextureRef, encoding: Encoding) -> Result<TextureData, Error> {
        let data = match self.files.decoded(&t.path, encoding) {
            Some(map) if map.encoding() == encoding => Ok(map.texture(t.srgb, t.sampler)),
            Some(map) => Err(format!(
                "decoded to {}, not {}",
                map.encoding().name(),
                encoding.name()
            )),
            None => texture::decode(&self.read(&t.path)?, t.srgb, t.sampler, encoding),
        };
        data.map_err(|e| Error::new(t.path.clone(), e))
    }

    /// Every entry key, sorted.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// The variants the manifest ships `key` in, sorted (`default`, `lod1`, `lod2.baked`, …).
    pub fn variants(&self, key: &str) -> impl Iterator<Item = &str> {
        self.entries
            .get(key)
            .into_iter()
            .flat_map(|v| v.keys().map(String::as_str))
    }

    /// Whether the manifest ships `key` in `variant`.
    pub fn has(&self, key: &str, variant: &str) -> bool {
        self.entries
            .get(key)
            .is_some_and(|v| v.contains_key(variant))
    }

    /// The kit-relative glTF of `key` in `variant`.
    pub fn scene_path(&self, key: &str, variant: &str) -> Option<&str> {
        Some(self.entries.get(key)?.get(variant)?.scene.as_str())
    }

    /// The kit-relative files [`Kit::scene`] reads for `key` in `variant`: the glTF and its
    /// buffers and images. Empty for an entry the kit does not have.
    pub fn files_of(&self, key: &str, variant: &str) -> Vec<String> {
        let Some(e) = self.entries.get(key).and_then(|v| v.get(variant)) else {
            return Vec::new();
        };
        std::iter::once(e.scene.clone())
            .chain(e.resources.iter().cloned())
            .collect()
    }

    /// `key` in `variant`, read ([`scene::read`]).
    pub fn scene(&self, key: &str, variant: &str) -> Result<Scene, Error> {
        let path = self
            .scene_path(key, variant)
            .ok_or_else(|| Error::new(format!("{key} {variant}"), "not in the kit's manifest"))?;
        scene::read(&self.files, path)
    }

    /// The clips of `key` in `variant`, an entry of clips alone, as they move `skeleton`
    /// ([`scene::read_clips`]).
    pub fn clips(&self, key: &str, variant: &str, skeleton: &Skeleton) -> Result<Vec<Clip>, Error> {
        let path = self
            .scene_path(key, variant)
            .ok_or_else(|| Error::new(format!("{key} {variant}"), "not in the kit's manifest"))?;
        scene::read_clips(&self.files, path, skeleton)
    }

    /// The kit's descriptor (`<kit>-descriptor-v<n>`), as written.
    pub fn descriptor(&self) -> Option<&Json> {
        self.descriptor.as_ref()
    }

    /// The descriptor's entry for `key`: in its `assets` or any other list of keyed entries
    /// (the crag's `outcrops.entries`, the surface-detail set's `maps`, the effects' `effects`).
    pub fn piece(&self, key: &str) -> Option<Piece<'_>> {
        self.descriptor_entries()
            .find(|entry| entry["key"] == key)
            .map(|json| Piece { json })
    }

    fn descriptor_entries(&self) -> impl Iterator<Item = &Json> {
        let entries = self
            .descriptor
            .as_ref()
            .and_then(Json::as_object)
            .into_iter()
            .flat_map(|d| d.values())
            .filter_map(|v| v.as_array().or_else(|| v["entries"].as_array()))
            .flatten();
        #[cfg(test)]
        let entries = entries.inspect(|_| tests::ENTRY_VISITS.set(tests::ENTRY_VISITS.get() + 1));
        entries
    }

    /// The individuals of `key`'s species (asset-tooling#987): `key` itself (individual 1) and
    /// every `<key>-<n>` the kit ships, in order. Each has its own silhouette; mix them.
    pub fn individuals(&self, key: &str) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some((base, _)) = self.entries.get_key_value(key) {
            out.push((1u32, base.as_str()));
        }
        // ':' follows '9' in ASCII. Only suffixes starting with a digit can be individuals.
        let numeric = format!("{key}-0")..format!("{key}-:");
        for (candidate, _) in self.entries.range(numeric) {
            #[cfg(test)]
            tests::INDIVIDUAL_VISITS.set(tests::INDIVIDUAL_VISITS.get() + 1);
            if let Ok(number) = candidate[key.len() + 1..].parse::<u32>() {
                out.push((number, candidate.as_str()));
            }
        }
        out.sort_unstable();
        out.into_iter().map(|(_, k)| k).collect()
    }

    /// The species the descriptor's entries belong to (their `kind`), each with its entries'
    /// keys, individual 1 first.
    pub fn species(&self) -> BTreeMap<&str, Vec<&str>> {
        let mut out: BTreeMap<&str, Vec<(u32, &str)>> = BTreeMap::new();
        let mut remaining: HashSet<_> = self.keys().collect();
        if !remaining.is_empty() {
            for entry in self.descriptor_entries() {
                let Some(key) = entry["key"].as_str().and_then(|k| remaining.take(k)) else {
                    continue;
                };
                let piece = Piece { json: entry };
                if let Some(kind) = piece.kind() {
                    out.entry(kind)
                        .or_default()
                        .push((piece.individual().unwrap_or(1), key));
                }
                if remaining.is_empty() {
                    break;
                }
            }
        }
        out.into_iter()
            .map(|(kind, mut keys)| {
                keys.sort_unstable();
                (kind, keys.into_iter().map(|(_, k)| k).collect())
            })
            .collect()
    }

    /// The descriptor's LOD policy: its tiers and reference field of view (asset-tooling's
    /// `LOD_TIERS` at 60° where it states none).
    pub fn lod_policy(&self) -> LodPolicy {
        self.descriptor
            .as_ref()
            .map_or_else(LodPolicy::default, LodPolicy::from_descriptor)
    }

    /// `key`'s LOD chain from the descriptor (its `lodChain`, else its `lods`), with each
    /// level's baked variant where the kit ships one. `None` when the descriptor declares none:
    /// [`Kit::lod_variants`] then lists the levels without switches.
    pub fn lod_chain(&self, key: &str) -> Option<LodChain> {
        let piece = self.piece(key)?;
        LodChain::from_piece(piece.json, self.lod_policy(), |variant| {
            self.has(key, variant)
        })
    }

    /// `key`'s mesh levels as the manifest ships them, finest first: `default`, `lod1`, `lod2`, …
    /// (then `impostor`), without their baked variants.
    pub fn lod_variants(&self, key: &str) -> Vec<&str> {
        let mut levels: Vec<(u32, &str)> = self
            .variants(key)
            .filter_map(|v| match v {
                "default" => Some((0, v)),
                "impostor" => Some((u32::MAX, v)),
                _ => Some((v.strip_prefix("lod")?.parse().ok()?, v)),
            })
            .collect();
        levels.sort_unstable();
        levels.into_iter().map(|(_, v)| v).collect()
    }

    /// The descriptor's surface detail for `material` (asset-tooling#1007,
    /// `surface-detail-fields-v1`): its detail normal map and recommended strength, fade and
    /// moss or wetness, at `key`'s own UV scale where the entry gives one, else the kit's.
    pub fn surface_detail(
        &self,
        material: &str,
        key: Option<&str>,
    ) -> Option<SurfaceDetailFields<'_>> {
        let fields = &self.descriptor.as_ref()?["surfaceDetail"]["materials"][material];
        let own = key
            .and_then(|k| self.piece(k))
            .and_then(|p| p.json["surfaceDetail"][material]["uvScale"].as_f64());
        SurfaceDetailFields::from_json(fields, own.map(|s| s as f32))
    }
}

/// A piece's entry in the descriptor.
#[derive(Clone, Copy, Debug)]
pub struct Piece<'a> {
    /// The entry as written, for the fields a kit has of its own.
    pub json: &'a Json,
}

fn vec3(v: &Json) -> Option<Vec3> {
    Some(Vec3::new(
        v[0].as_f64()? as f32,
        v[1].as_f64()? as f32,
        v[2].as_f64()? as f32,
    ))
}

/// A tree's crown (asset-tooling#1023): the axis-aligned ellipsoid round its full-detail leaf
/// or needle cards, in the piece's frame (metres, +Y up), for crown-volume shading
/// (render-engine#342).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    pub center: Vec3,
    pub radii: Vec3,
}

impl<'a> Piece<'a> {
    pub fn key(&self) -> &'a str {
        self.json["key"].as_str().unwrap_or_default()
    }

    /// Its species or kind of piece (`oak`, `outcrop`, `grass-short`).
    pub fn kind(&self) -> Option<&'a str> {
        self.json["kind"].as_str()
    }

    /// Which individual of its species it is: 1 keeps the species' key, the others are
    /// `<key>-<n>`.
    pub fn individual(&self) -> Option<u32> {
        self.json["individual"].as_u64().map(|n| n as u32)
    }

    /// Its bounding box in its own frame.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        Some((
            vec3(&self.json["bounds"]["min"])?,
            vec3(&self.json["bounds"]["max"])?,
        ))
    }

    /// Its crown ellipsoid, for trees with foliage.
    pub fn crown(&self) -> Option<Crown> {
        let c = &self.json["crown"];
        Some(Crown {
            center: vec3(&c["center"])?,
            radii: vec3(&c["radii"])?,
        })
    }

    /// Its octahedral impostor's layout (`impostor`, asset-tooling#1060), as its last level's
    /// material states it too.
    pub fn impostor(&self) -> Option<render_engine::impostor::OctahedralImpostor> {
        crate::scene::impostor(&self.json["impostor"], render_engine::glam::Mat4::IDENTITY)
    }

    /// The distance (m) beyond which the kit wants it not drawn at all, whatever its scale or
    /// the field of view (the scatter rule: grass, flowers, litter).
    pub fn max_distance(&self) -> Option<f32> {
        self.json["maxDistance"].as_f64().map(|d| d as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{cell::Cell, collections::HashMap};

    thread_local! { pub(super) static ENTRY_VISITS: Cell<usize> = const { Cell::new(0) }; }

    thread_local! { pub(super) static INDIVIDUAL_VISITS: Cell<usize> = const { Cell::new(0) }; }

    #[test]
    fn individual_lookup_work() {
        for unrelated in [16, 256, 4096] {
            for matches in [1, 8, 32] {
                let keys: Vec<_> = (0..unrelated)
                    .map(|i| json!(format!("other-{i}")))
                    .chain((1..=matches).map(|i| json!(format!("oak-{i}"))))
                    .collect();
                let kit = species_kit(&keys, &json!({}));
                INDIVIDUAL_VISITS.set(0);
                assert_eq!(kit.individuals("oak").len(), matches);
                let keys_yielded = INDIVIDUAL_VISITS.get();
                assert_eq!(keys_yielded, matches);
                crate::evidence::record(
                    "kit-individuals-native",
                    json!({"unrelated": unrelated, "matches": matches}),
                    json!({"keys_yielded": keys_yielded}),
                );
            }
        }
    }

    fn species_kit(keys: &[Json], descriptor: &Json) -> Kit<HashMap<String, Vec<u8>>> {
        let mut assets: Vec<_> = keys
            .iter()
            .map(|key| json!({"key": key, "variant":"default", "path":"model.gltf"}))
            .collect();
        assets.push(json!({"attachments": [{"name": "kit-descriptor", "mediaType":"application/json", "path":"descriptor.json"}]}));
        let files = HashMap::from([
            (
                "manifest.json".to_owned(),
                serde_json::to_vec(&json!({"assets": assets})).unwrap(),
            ),
            (
                "descriptor.json".to_owned(),
                serde_json::to_vec(descriptor).unwrap(),
            ),
        ]);
        Kit::open(files).unwrap()
    }

    #[test]
    fn species_groups_the_first_descriptor_match_for_each_shipped_key() {
        let fixture: Json =
            serde_json::from_str(include_str!("../tests/fixtures/species.json")).unwrap();
        let kit = species_kit(fixture["keys"].as_array().unwrap(), &fixture["descriptor"]);
        assert_eq!(json!(kit.species()), fixture["expected"]);
    }

    #[test]
    fn species_scans_the_descriptor_once_as_the_manifest_grows() {
        let mut samples = Vec::new();
        for models in [16, 64, 256] {
            let keys: Vec<_> = (0..models).map(|i| json!(format!("model-{i}"))).collect();
            for entries in [32, 128, 512] {
                let pieces: Vec<_> = (0..entries)
                    .rev()
                    .map(|i| json!({"key":format!("model-{i}"), "kind":"oak"}))
                    .collect();
                let kit = species_kit(&keys, &json!({"models":{"entries":pieces}}));
                ENTRY_VISITS.set(0);
                assert_eq!(kit.species()["oak"].len(), models.min(entries));
                let visits = ENTRY_VISITS.get();
                samples.push(json!({"dimensions":{"models":models,"entries":entries},"metrics":{"descriptor_reads":visits}}).to_string());
                assert_eq!(visits, entries);
            }
        }
        if let Some(dir) = std::env::var_os("RENDER_WORK_DIR") {
            std::fs::write(
                std::path::Path::new(&dir).join("kit-species-native.jsonl"),
                samples.join("\n"),
            )
            .unwrap();
        }
    }
}
