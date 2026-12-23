use crate::{
    Clip, Error, Files, Kit, Skeleton,
    lod::LodChain,
    scene::{KitMaterial, Scene, TextureRef},
    texture::Encoding,
};
use render_engine::{
    glam::{Mat4, Vec3},
    material::StandardMaterial,
    scene::MAX_CASCADES,
    world::{CoarserLevel, Instance, MaterialId, MeshId, ShadowCasting, SkinId, TextureId, World},
};
use std::{borrow::Cow, collections::HashMap};

/// Kits in a [`World`]: each texture uploaded once (per kit, image and colour space, whichever
/// material names it first sets its sampler), meshes and materials as scenes are added.
#[derive(Debug, Default)]
pub struct Loader {
    // Stored paths are owned; a lookup borrows the path from the incoming reference.
    textures: HashMap<(u64, Cow<'static, str>, bool), TextureId>,
    /// Layered kits' surface libraries (#393, #549) by kit and library entry.
    pub(crate) libraries: HashMap<u64, HashMap<String, crate::layered::KitLibrary>>,
    /// What KTX2 maps are transcoded to (RGBA8 by default).
    pub encoding: Encoding,
}

/// A kit scene in a world: one part per primitive.
#[derive(Clone, Debug)]
pub struct Model {
    pub parts: Vec<ModelPart>,
    /// The skins of its skinned parts.
    pub skins: Vec<ModelSkin>,
    /// Its box in its own frame (zero for an empty scene).
    pub min: Vec3,
    pub max: Vec3,
    pub triangles: usize,
}

/// A skin of a [`Model`].
#[derive(Clone, Debug)]
pub struct ModelSkin {
    pub skeleton: Skeleton,
    /// The animations that move it, in the file's order: `render-engine-animation` plays them
    /// (#668).
    pub clips: Vec<Clip>,
    /// The skeleton at rest, in the world: what [`Model::instances`] draws with.
    pub rest: SkinId,
}

impl ModelSkin {
    /// The clip named `name`.
    pub fn clip(&self, name: &str) -> Option<&Clip> {
        self.clips.iter().find(|c| c.name() == name)
    }
}

/// One primitive of a [`Model`].
#[derive(Clone, Debug)]
pub struct ModelPart {
    pub mesh: MeshId,
    /// The kit material as the glTF states it, added to the world.
    pub material: MaterialId,
    /// That material, with its textures, to derive treated ones from (`foliage_card`, `bark`,
    /// [`presets`](crate::presets)).
    pub standard: StandardMaterial,
    /// The glTF material's name: the same on every level of a piece.
    pub name: String,
    /// Whether its mesh carries `_WIND` (render-engine `WindWeights::Attribute`).
    pub wind_weights: bool,
    /// The skin a skinned part is posed with: one of [`Model::skins`].
    pub skin: Option<usize>,
    /// Its box in the piece's frame, a skinned part's at rest.
    pub min: Vec3,
    pub max: Vec3,
}

impl Model {
    fn named_parts(&self) -> impl Iterator<Item = (&str, &ModelPart)> {
        let parts = self.parts.iter();
        #[cfg(test)]
        let parts = parts.inspect(|_| link_tests::NAME_READS.set(link_tests::NAME_READS.get() + 1));
        parts.map(|part| (part.name.as_str(), part))
    }

    /// Whether any part carries the foliage wind's `_WIND` weights.
    pub fn wind_weights(&self) -> bool {
        self.parts.iter().any(|p| p.wind_weights)
    }

    /// Whether it is an octahedral impostor's card (render-engine #388): every part's material
    /// has [`StandardMaterial::impostor`].
    pub fn impostor(&self) -> bool {
        !self.parts.is_empty() && self.parts.iter().all(|p| p.standard.impostor.is_some())
    }

    fn skeleton(&self, part: &ModelPart) -> Option<&Skeleton> {
        part.skin.map(|skin| &self.skins[skin].skeleton)
    }

    /// An instance of each part at `world_from_local`, with its kit material. A figure stands at
    /// rest, on the skins every one drawn so shares ([`ModelSkin::rest`]); one that moves has its
    /// own ([`Model::add_skins`]).
    pub fn instances(&self, world_from_local: Mat4) -> impl Iterator<Item = Instance> + '_ {
        self.posed(world_from_local, |skin| self.skins[skin].rest)
    }

    /// A figure's own skins in the world, at rest: one per [`Model::skins`]. The caller poses them
    /// ([`Skeleton::palette`] into [`World::set_skin`]) and removes them.
    pub fn add_skins(&self, world: &mut World) -> Vec<SkinId> {
        self.skins
            .iter()
            .map(|s| world.add_skin(&s.skeleton.rest_palette()))
            .collect()
    }

    /// [`Model::instances`] of a figure with its own `skins` ([`Model::add_skins`]).
    pub fn skinned_instances<'a>(
        &'a self,
        world_from_local: Mat4,
        skins: &'a [SkinId],
    ) -> impl Iterator<Item = Instance> + 'a {
        self.posed(world_from_local, |skin| skins[skin])
    }

    fn posed(
        &self,
        world_from_local: Mat4,
        skin: impl Fn(usize) -> SkinId,
    ) -> impl Iterator<Item = Instance> {
        self.parts.iter().map(move |p| {
            #[cfg(test)]
            assembly_tests::INSTANCES.set(assembly_tests::INSTANCES.get() + 1);
            Instance {
                mesh: p.mesh,
                material: p.material,
                world_from_local,
                skin: p.skin.map(&skin),
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
                previous_world_from_local: None,
            }
        })
    }
}

/// A piece's levels in a world, finest first, as its chain declares them (or as the manifest
/// ships them, without switches).
#[derive(Clone, Debug)]
pub struct LodModel {
    pub chain: Option<LodChain>,
    pub levels: Vec<Model>,
    /// The variant each level was read from (`lod2.baked` where its baked variant was loaded).
    pub variants: Vec<String>,
}

impl LodModel {
    /// The mesh levels: all but a last impostor level (render-engine #388).
    pub fn mesh_levels(&self) -> usize {
        let n = self.levels.len();
        if n > 1 && self.levels[n - 1].impostor() {
            n - 1
        } else {
            n
        }
    }

    /// Links each part to the part of the next mesh level with the same material name
    /// ([`World::set_coarser_level`], #294: water reflections draw a level coarser); a part the
    /// next level lacks is dropped there. The last mesh level keeps itself (not the impostor), and
    /// so does a part whose next level has another skeleton: it is drawn with the instance's skin.
    pub fn link_levels(&self, world: &mut World) {
        self.for_each_link(|mesh, target| world.set_coarser_level(mesh, Some(target)));
    }

    fn for_each_link(&self, mut link: impl FnMut(MeshId, CoarserLevel)) {
        for pair in self.levels[..self.mesh_levels()].windows(2) {
            let fine = &pair[0];
            let coarse = &pair[1];
            // Scanning a few parts costs less than building a name index. Bounding the
            // smaller side also keeps a many-part level linked to a simple hull linear.
            let indexed = (fine.parts.len().min(coarse.parts.len()) > 16).then(|| {
                let mut names = HashMap::with_capacity(coarse.parts.len());
                for (name, part) in coarse.named_parts() {
                    names.entry(name).or_insert(part);
                }
                names
            });
            for (name, part) in fine.named_parts() {
                let target = match &indexed {
                    Some(names) => names.get(name).copied(),
                    None => coarse
                        .named_parts()
                        .find_map(|(key, target)| (key == name).then_some(target)),
                };
                match target {
                    None => link(part.mesh, CoarserLevel::Dropped),
                    Some(target) if fine.skeleton(part) == coarse.skeleton(target) => {
                        link(part.mesh, CoarserLevel::Mesh(target.mesh));
                    }
                    Some(_) => {}
                }
            }
        }
    }

    /// How part `part` of `level` casts: into the sun cascades before `far_cascade` itself,
    /// into the rest through the part of the last mesh level with its material name, the
    /// piece's hull (`ShadowCasting::proxies`), or not at all where the hull has no such part
    /// (the leaf cards a crown shell replaces). The last mesh level, an impostor (#388) and a part
    /// whose hull has another skeleton cast themselves everywhere. Fewer, smoother far shadows, and
    /// cheaper.
    pub fn shadow(&self, level: usize, part: usize, far_cascade: usize) -> ShadowCasting {
        let mut shadow = ShadowCasting::ALL;
        let last = self.mesh_levels() - 1;
        if level >= last || far_cascade >= MAX_CASCADES {
            return shadow;
        }
        let (fine, coarse) = (&self.levels[level], &self.levels[last]);
        let part = &fine.parts[part];
        match coarse.parts.iter().find(|p| p.name == part.name) {
            Some(hull) if fine.skeleton(part) != coarse.skeleton(hull) => {}
            Some(hull) => {
                for proxy in &mut shadow.proxies[far_cascade..] {
                    *proxy = Some(hull.mesh);
                }
            }
            None => shadow.sun_cascades = far_cascade as u8,
        }
        shadow
    }
}

impl Loader {
    pub fn new(encoding: Encoding) -> Self {
        Self {
            textures: HashMap::new(),
            libraries: HashMap::new(),
            encoding,
        }
    }

    /// How many textures it has uploaded, layered kits' library arrays (#549) among them.
    pub fn texture_count(&self) -> usize {
        let arrays = self.libraries.values().flat_map(HashMap::values);
        self.textures.len()
            + arrays
                .map(crate::layered::KitLibrary::arrays)
                .sum::<usize>()
    }

    /// A kit texture in the world, uploaded the first time.
    pub fn texture<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        t: &TextureRef,
    ) -> Result<TextureId, Error> {
        let key = (kit.id, Cow::Borrowed(t.path.as_str()), t.srgb);
        if let Some(&id) = self.textures.get(&key) {
            return Ok(id);
        }
        let data = kit.texture_data(t, self.encoding)?;
        let id = world.add_texture(&data);
        self.textures
            .insert((kit.id, Cow::Owned(t.path.clone()), t.srgb), id);
        Ok(id)
    }

    /// A kit material with its textures in the world.
    pub fn material<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        m: &KitMaterial,
    ) -> Result<StandardMaterial, Error> {
        let mut texture = |t: &Option<TextureRef>| -> Result<Option<TextureId>, Error> {
            t.as_ref().map(|t| self.texture(world, kit, t)).transpose()
        };
        Ok(StandardMaterial {
            base_color_texture: texture(&m.base_color_texture)?,
            metallic_roughness_texture: texture(&m.metallic_roughness_texture)?,
            normal_map_texture: texture(&m.normal_map_texture)?,
            occlusion_texture: texture(&m.occlusion_texture)?,
            emissive_texture: texture(&m.emissive_texture)?,
            ..m.material
        })
    }

    /// A read scene of `kit` in the world: its meshes, its materials and their textures, and its
    /// skins at rest.
    pub fn add_scene<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        scene: &Scene,
    ) -> Result<Model, Error> {
        let mut parts = Vec::with_capacity(scene.parts.len());
        let (mut min, mut max) = (Vec3::MAX, Vec3::MIN);
        let mut has_positions = false;
        let mut triangles = 0;
        for p in &scene.parts {
            let standard = self.material(world, kit, &p.material)?;
            let (mut part_min, mut part_max) = (Vec3::MAX, Vec3::MIN);
            for position in scene.positions(p) {
                #[cfg(test)]
                assembly_tests::BOUNDS_POSITIONS.set(assembly_tests::BOUNDS_POSITIONS.get() + 1);
                part_min = part_min.min(position);
                part_max = part_max.max(position);
                min = min.min(position);
                max = max.max(position);
            }
            has_positions |= !p.mesh.positions.is_empty();
            triangles += p.mesh.indices.len() / 3;
            parts.push(ModelPart {
                mesh: world.add_mesh(&p.mesh),
                material: world.add_material(&standard),
                standard,
                name: p.material.name.clone(),
                wind_weights: !p.mesh.wind.is_empty(),
                skin: p.skin,
                min: part_min,
                max: part_max,
            });
        }
        let (min, max) = if has_positions {
            (min, max)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        let skins = scene.skins.iter().map(|skin| ModelSkin {
            skeleton: skin.skeleton.clone(),
            clips: skin.clips.clone(),
            rest: world.add_skin(&skin.skeleton.rest_palette()),
        });
        Ok(Model {
            parts,
            skins: skins.collect(),
            min,
            max,
            triangles,
        })
    }

    /// `key` in `variant`, read and added.
    pub fn model<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        key: &str,
        variant: &str,
    ) -> Result<Model, Error> {
        let scene = kit.scene(key, variant)?;
        self.add_scene(world, kit, &scene)
    }

    /// `key`'s levels, finest first: its chain's (with each level's baked variant where `baked`
    /// and the kit ships one), else the manifest's `default`, `lod1`, …
    pub fn lods<F: Files>(
        &mut self,
        world: &mut World,
        kit: &Kit<F>,
        key: &str,
        baked: bool,
    ) -> Result<LodModel, Error> {
        let chain = kit.lod_chain(key);
        let variants: Vec<String> = match &chain {
            Some(c) => c
                .levels
                .iter()
                .map(|l| {
                    if baked {
                        l.baked.as_ref().unwrap_or(&l.variant)
                    } else {
                        &l.variant
                    }
                })
                .cloned()
                .collect(),
            None => kit
                .lod_variants(key)
                .into_iter()
                .map(str::to_owned)
                .collect(),
        };
        if variants.is_empty() {
            return Err(Error::new(key, "not in the kit's manifest"));
        }
        let levels = variants
            .iter()
            .map(|v| self.model(world, kit, key, v))
            .collect::<Result<_, _>>()?;
        Ok(LodModel {
            chain,
            levels,
            variants,
        })
    }
}

#[cfg(test)]
#[path = "load_link_tests.rs"]
mod link_tests;

#[cfg(test)]
#[path = "load_assembly_tests.rs"]
pub(crate) mod assembly_tests;
