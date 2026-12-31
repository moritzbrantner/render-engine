//! A mirrored [`World`](crate::world::World)'s half (#551): the handles it hands out, what each
//! names as three-lighting draws it, the instances sorted into batches, and the changes the page
//! has not taken yet.
//!
//! Retained and listed instances are sorted here, on the CPU, into batches: one per mesh,
//! material, fade, shadow casting and [`MIRROR_CELL`] cell of the instance's box centre (an
//! `InstancedMesh` on the page, culled whole by three.js against its sphere, which this module
//! keeps); blended instances one each (sorted back to front by origin, as three.js sorts
//! objects); mirrored instances (a negative determinant) apart, under an object that mirrors in x.
//! A skinned instance batches like any other: every palette is a range of one list of joints, and
//! its row says where its own starts. Each batch keeps its rows
//! dense: an instance that leaves one moves the last row into its place. The page only writes the
//! rows and counts it is sent.

use super::{
    MIRROR_CELL, MirrorChanges, MirrorData, MirrorWork,
    json::{J, obj},
};
use crate::{
    cull::Aabb,
    free_ranges::FreeRanges,
    grass::{
        GrassInteractor, GrassSpecies, GrassTile, MAX_GRASS_SPECIES, ScatterSpecies, TileSplit,
    },
    material::{AlphaMode, StandardMaterial, TextureData, WaterMaterial},
    mesh::MeshData,
    particles::Emitter,
    renderer::ViewSettings,
    scene::{Cubemap, MAX_CASCADES, Scene},
    world::{Instance, Key, MaterialId, MeshId, Slots, TextureId, joint_bounds},
};
use glam::{IVec3, Mat4, Vec3, Vec4};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

pub(crate) struct MeshEntry {
    pub serial: u32,
    pub aabb: Aabb,
    pub vertex_count: u32,
    pub skinned: bool,
    /// Per joint, the box around the bind-pose positions it moves.
    joint_bounds: Vec<(u16, Aabb)>,
    /// Added as a compact or cluster mesh (drawn here at full precision); grass scatter takes
    /// full meshes only, as on a device.
    pub compact: bool,
}

impl MeshEntry {
    /// The box around the mesh posed by `palette`, in its own space.
    fn posed(&self, palette: &[Mat4]) -> Aabb {
        self.joint_bounds
            .iter()
            .filter_map(|(joint, aabb)| Some(aabb.transformed(*palette.get(usize::from(*joint))?)))
            .reduce(|a, b| a.union(&b))
            .unwrap_or(self.aabb)
    }
}

pub(crate) struct MaterialEntry {
    pub serial: u32,
    /// Blended: its instances are batches of one, sorted by origin.
    pub blend: bool,
    pub water: bool,
}

/// Which instance a row holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Owner {
    Retained(u32),
    Listed(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Place {
    Cell(IVec3),
    /// A batch of its own.
    Own(Owner),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BatchKey {
    mesh: u32,
    material: u32,
    /// Its rows name their palettes.
    skinned: bool,
    fade: bool,
    /// Its instances mirror (a negative determinant): the batch's object mirrors in x, so three.js
    /// turns the winding as the engine does, and its rows are in that object's frame.
    mirrored: bool,
    casts: bool,
    cascades: u8,
    proxies: [Option<u32>; MAX_CASCADES],
    place: Place,
}

struct Batch {
    serial: u32,
    key: BatchKey,
    rows: Vec<Owner>,
    /// Rows written, the count or the bounds changed since the last changes.
    touched: bool,
}

#[derive(Clone, Copy, Debug)]
struct Placed {
    batch: u32,
    row: u32,
}

/// Words per row write: batch, row, the matrix, the tint and the fade.
pub(crate) const ROW_WORDS: usize = 22;

/// Joints on the page at once: a row names its first one in an f32, exact up to here.
const MAX_JOINTS: u32 = 1 << 24;

#[derive(Default)]
pub(crate) struct Store {
    serials: u32,
    pub meshes: Slots<MeshEntry>,
    pub textures: Slots<u32>,
    pub materials: Slots<MaterialEntry>,
    /// By skin slot, its palette's joints in the page's list; what of the list is free; the slots
    /// whose palettes changed, and those whose palettes moved in the list.
    skins: Vec<Option<Range<u32>>>,
    joints: FreeRanges,
    skins_dirty: Vec<u32>,
    skins_moved: HashSet<u32>,
    /// Resource commands in order, then removals, which go after the batch updates.
    commands: Vec<J>,
    removals: Vec<J>,
    data: MirrorData,
    /// Per retained-instance slot, its row; the slots edited since the last changes.
    retained: Vec<Option<Placed>>,
    dirty: Vec<u32>,
    dirty_flags: Vec<bool>,
    /// Last changes' listed instances and their rows.
    listed: Vec<Instance>,
    listed_placed: Vec<Option<Placed>>,
    /// Every instance is sorted again (the cell changed).
    relist: bool,
    /// Serials of the meshes and materials whose batches are sorted again: a mesh's new bounds
    /// may move its instances to other cells, a material may start to blend.
    resort: HashSet<u32>,
    batches: Vec<Option<Batch>>,
    free_batches: Vec<u32>,
    by_key: HashMap<BatchKey, u32>,
    /// The batching cell's edge (`World::set_mirror_cell`); 0 until set, read as [`MIRROR_CELL`].
    cell: f32,
    work: MirrorWork,
    /// Grass tile serials by the world's tile handles (#551, slice 2).
    grass_tiles: Slots<u32>,
    /// The interactors last sent (#590).
    grass_interactors: Vec<GrassInteractor>,
    /// Particle emitters' serials by the world's handles.
    emitters: Slots<u32>,
    /// The scene's environment maps the page has (`mirror_frame`), by identity.
    environment: Option<(Arc<Cubemap>, Arc<Cubemap>)>,
    /// Whether any frame was sent, and the view settings it last sent.
    framed: bool,
    view: Option<ViewSettings>,
}

impl Default for Slots<MeshEntry> {
    fn default() -> Self {
        Self::new()
    }
}
impl Default for FreeRanges {
    fn default() -> Self {
        Self::new(MAX_JOINTS)
    }
}
impl Default for Slots<u32> {
    fn default() -> Self {
        Self::new()
    }
}
impl Default for Slots<MaterialEntry> {
    fn default() -> Self {
        Self::new()
    }
}

/// Appends `bytes` 4-byte aligned; returns `[offset, length]` in elements of `T`.
fn push<T: bytemuck::Pod>(data: &mut MirrorData, items: &[T]) -> J {
    let offset = data.push(bytemuck::cast_slice(items));
    J::Arr(vec![offset.into(), items.len().into()])
}

fn optional<T: bytemuck::Pod>(data: &mut MirrorData, items: &[T]) -> J {
    if items.is_empty() {
        J::Null
    } else {
        push(data, items)
    }
}

/// The sphere around a box, `[x, y, z, r]`.
fn sphere(aabb: &Aabb) -> J {
    let c = aabb.center;
    J::Arr(vec![
        c.x.into(),
        c.y.into(),
        c.z.into(),
        aabb.half_extents.length().into(),
    ])
}

impl Store {
    fn serial(&mut self) -> u32 {
        self.serials += 1;
        self.serials
    }

    // Meshes.

    fn mesh_command(&mut self, op: &'static str, serial: u32, mesh: &MeshData, indices: &[u32]) {
        let d = &mut self.data;
        let aabb = Aabb::from_points(&mesh.positions);
        let command = obj! {
            "op" => op,
            "id" => serial,
            "positions" => push(d, &mesh.positions),
            "normals" => optional(d, &mesh.normals),
            "uvs" => optional(d, &mesh.uvs),
            "uvs1" => optional(d, &mesh.uvs_1),
            "tangents" => optional(d, &mesh.tangents),
            "colors" => optional(d, &mesh.colors),
            "joints" => optional(d, &mesh.joints),
            "weights" => optional(d, &mesh.weights),
            "wind" => optional(d, &mesh.wind),
            "surfaceMask" => optional(d, &mesh.surface_mask),
            "surfaceMask1" => optional(d, &mesh.surface_mask_1),
            "indices" => push(d, indices),
            "sphere" => sphere(&aabb),
        };
        self.commands.push(command);
        self.work.mesh_bytes += mesh_bytes(mesh, indices.len());
    }

    pub fn add_mesh(&mut self, mesh: &MeshData, indices: &[u32]) -> MeshId {
        let serial = self.serial();
        self.mesh_command("mesh", serial, mesh, indices);
        MeshId(self.meshes.insert(MeshEntry {
            serial,
            aabb: Aabb::from_points(&mesh.positions),
            vertex_count: mesh.positions.len() as u32,
            skinned: !mesh.joints.is_empty(),
            joint_bounds: joint_bounds(mesh),
            compact: false,
        }))
    }

    pub fn set_mesh(&mut self, id: MeshId, mesh: &MeshData) {
        let entry = self.meshes.get(id.0).expect("set_mesh on a removed mesh");
        let serial = entry.serial;
        self.mesh_command("setMesh", serial, mesh, &mesh.indices);
        let entry = self.meshes.get_mut(id.0).expect("checked above");
        entry.aabb = Aabb::from_points(&mesh.positions);
        entry.vertex_count = mesh.positions.len() as u32;
        entry.skinned = !mesh.joints.is_empty();
        entry.joint_bounds = joint_bounds(mesh);
        entry.compact = false;
        self.resort.insert(serial);
    }

    pub fn set_positions_normals(
        &mut self,
        id: MeshId,
        positions: &[glam::Vec3],
        normals: &[glam::Vec3],
    ) {
        let entry = self
            .meshes
            .get(id.0)
            .expect("set_mesh_positions_normals on a removed mesh");
        let n = entry.vertex_count as usize;
        assert!(
            positions.len() == n && normals.len() == n,
            "{} positions and {} normals for a mesh of {n} vertices",
            positions.len(),
            normals.len()
        );
        let serial = entry.serial;
        let aabb = Aabb::from_points(positions);
        let command = obj! {
            "op" => "positionsNormals",
            "id" => serial,
            "positions" => push(&mut self.data, positions),
            "normals" => push(&mut self.data, normals),
            "sphere" => sphere(&aabb),
        };
        self.commands.push(command);
        self.work.mesh_bytes += (size_of_val(positions) + size_of_val(normals)) as u64;
        self.meshes.get_mut(id.0).expect("checked above").aabb = aabb;
        self.resort.insert(serial);
    }

    pub fn remove_mesh(&mut self, id: MeshId) -> bool {
        let Some(entry) = self.meshes.remove(id.0) else {
            return false;
        };
        self.removals
            .push(obj! { "op" => "dropMesh", "id" => entry.serial });
        true
    }

    /// A mesh added as a compact or cluster mesh ([`MeshEntry::compact`]).
    pub fn mark_compact(&mut self, id: MeshId) -> MeshId {
        self.meshes
            .get_mut(id.0)
            .expect("a mesh just added")
            .compact = true;
        id
    }

    pub fn mesh(&self, id: MeshId) -> &MeshEntry {
        self.meshes.get(id.0).expect("instance uses a removed mesh")
    }

    // Textures.

    pub fn reserve_texture(&mut self) -> (TextureId, u32) {
        let serial = self.serial();
        (TextureId(self.textures.insert(serial)), serial)
    }

    /// A texture, or with `layers` above 1 a 2D texture array whose levels hold its layers in
    /// order. An array crosses at level 0 alone: WebGL 2 builds its mips (`mipmapped`).
    pub fn add_texture(&mut self, texture: &TextureData, layers: u32) -> TextureId {
        let (id, serial) = self.reserve_texture();
        let crossing = if layers > 1 {
            &texture.levels[..1]
        } else {
            &texture.levels[..]
        };
        let levels: Vec<J> = crossing.iter().map(|l| push(&mut self.data, l)).collect();
        let command = obj! {
            "op" => "texture",
            "id" => serial,
            "width" => texture.width,
            "height" => texture.height,
            "layers" => layers,
            "mipmapped" => texture.levels.len() > 1,
            "format" => super::material::format(texture),
            "levels" => levels,
            "sampler" => super::material::sampler(&texture.sampler),
        };
        self.commands.push(command);
        self.work.texture_bytes += crossing.iter().map(|l| l.len() as u64).sum::<u64>();
        id
    }

    pub fn remove_texture(&mut self, id: TextureId) {
        if let Some(serial) = self.textures.remove(id.0) {
            self.removals
                .push(obj! { "op" => "dropTexture", "id" => serial });
        }
    }

    pub fn write_texture(
        &mut self,
        id: TextureId,
        origin: (u32, u32),
        size: (u32, u32),
        pixels: &[u8],
    ) {
        let serial = *self.textures.get(id.0).expect("write to a removed texture");
        let command = obj! {
            "op" => "writeTexture",
            "id" => serial,
            "origin" => vec![origin.0, origin.1],
            "size" => vec![size.0, size.1],
            "pixels" => push(&mut self.data, pixels),
        };
        self.commands.push(command);
        self.work.texture_bytes += pixels.len() as u64;
    }

    pub fn set_anisotropy(&mut self, level: u16) {
        self.commands
            .push(obj! { "op" => "anisotropy", "level" => level });
    }

    fn texture_serial(&self, id: TextureId) -> u32 {
        *self
            .textures
            .get(id.0)
            .expect("a material uses a texture that is not in this world")
    }

    // Materials.

    fn material_command(
        &mut self,
        serial: u32,
        m: &StandardMaterial,
        water: Option<&WaterMaterial>,
    ) -> MaterialEntry {
        let command = match water {
            Some(w) => {
                obj! { "op" => "material", "id" => serial, "water" => super::material::water(w) }
            }
            None => {
                let lit = super::material::lit(m, &|t| self.texture_serial(t));
                obj! { "op" => "material", "id" => serial, "lit" => lit }
            }
        };
        self.commands.push(command);
        MaterialEntry {
            serial,
            blend: water.is_none() && m.alpha_mode == AlphaMode::Blend,
            water: water.is_some(),
        }
    }

    pub fn add_material(
        &mut self,
        m: &StandardMaterial,
        water: Option<&WaterMaterial>,
    ) -> MaterialId {
        let serial = self.serial();
        let entry = self.material_command(serial, m, water);
        MaterialId(self.materials.insert(entry))
    }

    /// Replaces a material; true when its instances sort into other batches now.
    pub fn set_material(
        &mut self,
        id: MaterialId,
        m: &StandardMaterial,
        water: Option<&WaterMaterial>,
    ) -> bool {
        let old = self
            .materials
            .get(id.0)
            .expect("set_material on a removed material");
        let (serial, blend, was_water) = (old.serial, old.blend, old.water);
        let entry = self.material_command(serial, m, water);
        let moved = entry.blend != blend || entry.water != was_water;
        *self.materials.get_mut(id.0).expect("checked above") = entry;
        if moved {
            self.resort.insert(serial);
        }
        moved
    }

    pub fn set_material_colors(&mut self, id: MaterialId, base_color: Vec4, emissive: Vec3) {
        let entry = self
            .materials
            .get(id.0)
            .expect("set_material_colors on a removed material");
        assert!(!entry.water, "set_material_colors on a water material");
        self.commands.push(obj! {
            "op" => "materialColors", "id" => entry.serial,
            "baseColor" => base_color.truncate(), "alpha" => base_color.w, "emissive" => emissive,
        });
    }

    pub fn remove_material(&mut self, id: MaterialId) {
        if let Some(entry) = self.materials.remove(id.0) {
            self.removals
                .push(obj! { "op" => "dropMaterial", "id" => entry.serial });
        }
    }

    // Grass (#551, slice 2): the species, the scatter and the tiles cross once each, in order;
    // three-lighting's `GrassField` places the blades on the CPU (#304) and draws them.

    pub fn set_grass_species(&mut self, species: &[GrassSpecies]) {
        assert!(
            species.len() <= MAX_GRASS_SPECIES,
            "a world's grass has at most {MAX_GRASS_SPECIES} species"
        );
        let species: Vec<J> = species.iter().map(super::view::grass_species).collect();
        self.commands
            .push(obj! { "op" => "grassSpecies", "species" => J::Arr(species) });
    }

    /// The scatter, checked as on a device ([`World::set_grass_scatter`]'s panics): full,
    /// unskinned meshes, materials neither blended nor water.
    ///
    /// [`World::set_grass_scatter`]: crate::world::World::set_grass_scatter
    pub fn set_grass_scatter(&mut self, species: &[ScatterSpecies]) {
        let part = |&(mesh, material): &(MeshId, MaterialId)| {
            let m = self.mesh(mesh);
            assert!(
                !m.skinned && !m.compact,
                "scatter meshes are full, unskinned meshes"
            );
            let mat = self
                .materials
                .get(material.0)
                .expect("a scatter part uses a removed material");
            assert!(
                !mat.water && !mat.blend,
                "scatter materials are opaque, masked or alpha-to-coverage"
            );
            [m.serial, mat.serial]
        };
        let species: Vec<J> = species
            .iter()
            .map(|s| {
                super::view::scatter_species(s, &|l| s.levels[l].parts.iter().map(part).collect())
            })
            .collect();
        self.commands
            .push(obj! { "op" => "grassScatter", "species" => J::Arr(species) });
    }

    /// A tile, checked as on a device; its heights and coverage cross once.
    pub fn add_grass_tile(&mut self, tile: &GrassTile) -> Key {
        tile.validate();
        let serial = self.serial();
        let d = &mut self.data;
        let command = obj! {
            "op" => "grassTile",
            "id" => serial,
            "origin" => tile.origin,
            "size" => tile.size,
            "samples" => tile.samples,
            "heights" => push(d, &tile.heights),
            "coverage" => push(d, &tile.coverage),
            "coverage1" => optional(d, &tile.coverage_1),
            "scatter" => optional(d, &tile.scatter),
            "split" => match tile.split {
                TileSplit::MainDiagonal => "mainDiagonal",
                TileSplit::AntiDiagonal => "antiDiagonal",
            },
        };
        self.commands.push(command);
        self.work.grass_bytes += (size_of_val(tile.heights.as_slice())
            + size_of_val(tile.coverage.as_slice())
            + size_of_val(tile.coverage_1.as_slice())
            + size_of_val(tile.scatter.as_slice())) as u64;
        self.grass_tiles.insert(serial)
    }

    pub fn remove_grass_tile(&mut self, key: Key) {
        if let Some(serial) = self.grass_tiles.remove(key) {
            self.commands
                .push(obj! { "op" => "dropGrassTile", "id" => serial });
        }
    }

    /// The frame's interactors (#590): they cross when they changed, and `GrassField` stamps
    /// its trample map with them every frame until they change again.
    pub fn set_grass_interactors(&mut self, interactors: &[GrassInteractor]) {
        if self.grass_interactors == interactors {
            return;
        }
        self.grass_interactors = interactors.to_vec();
        let list: Vec<J> = interactors
            .iter()
            .map(|i| obj! { "start" => i.start, "end" => i.end, "radius" => i.radius })
            .collect();
        self.commands
            .push(obj! { "op" => "grassInteractors", "interactors" => J::Arr(list) });
    }

    // Particles: the page simulates them (`ParticleEmitter`), one step a `stepParticles`.

    pub fn add_emitter(&mut self, emitter: &Emitter) -> Key {
        let serial = self.serial();
        self.emitter_command(serial, emitter);
        self.emitters.insert(serial)
    }

    pub fn set_emitter(&mut self, key: Key, emitter: &Emitter) {
        let serial = self.emitter_serial(key);
        self.emitter_command(serial, emitter);
    }

    fn emitter_command(&mut self, serial: u32, emitter: &Emitter) {
        let description = super::particles::emitter(emitter, &|t| self.texture_serial(t));
        self.commands
            .push(obj! { "op" => "emitter", "id" => serial, "emitter" => description });
    }

    fn emitter_serial(&self, key: Key) -> u32 {
        *self.emitters.get(key).expect("emitter is removed")
    }

    pub fn set_emitter_transform(&mut self, key: Key, world_from_emitter: &Mat4) {
        let command = obj! {
            "op" => "emitterTransform",
            "id" => self.emitter_serial(key),
            "transform" => super::particles::matrix(world_from_emitter),
        };
        self.commands.push(command);
    }

    pub fn burst(&mut self, key: Key, count: u32, world_from_emitter: &Mat4) {
        let command = obj! {
            "op" => "burst",
            "id" => self.emitter_serial(key),
            "count" => count,
            "transform" => super::particles::matrix(world_from_emitter),
        };
        self.commands.push(command);
    }

    /// A step of every emitter; nothing without one.
    pub fn step_particles(&mut self, dt: f32, cosmetic_scale: f32) {
        if self.emitters.iter().next().is_none() {
            return;
        }
        self.commands.push(obj! {
            "op" => "stepParticles", "dt" => dt, "cosmeticScale" => cosmetic_scale,
        });
    }

    /// In the commands' order, so a step before it is still the emitter's; its texture goes later.
    pub fn remove_emitter(&mut self, key: Key) {
        if let Some(serial) = self.emitters.remove(key) {
            self.commands
                .push(obj! { "op" => "dropEmitter", "id" => serial });
        }
    }

    // The frame (#551, slice 4): the scene's environment maps when they changed, then the scene
    // and the view settings when they changed, last.

    /// The commands of a frame: `environment` when the scene's maps are not those the page has,
    /// then `frame` with the scene and, when they changed, the view settings.
    fn frame(&mut self, scene: &Scene, view: &ViewSettings) -> Vec<J> {
        let mut commands = Vec::new();
        let maps = scene
            .environment
            .as_ref()
            .map(|e| (e.diffuse.clone(), e.specular.clone()));
        let same = match (&self.environment, &maps) {
            (None, None) => true,
            (Some((d0, s0)), Some((d1, s1))) => Arc::ptr_eq(d0, d1) && Arc::ptr_eq(s0, s1),
            _ => false,
        };
        if !same || !self.framed {
            let command = match &maps {
                Some((diffuse, specular)) => {
                    let diffuse = self.cubemap(diffuse);
                    let specular = self.cubemap(specular);
                    obj! { "op" => "environment", "diffuse" => diffuse, "specular" => specular }
                }
                None => obj! { "op" => "environment", "diffuse" => J::Null, "specular" => J::Null },
            };
            commands.push(command);
            self.environment = maps;
        }
        let changed = self.view.as_ref() != Some(view);
        if changed {
            self.view = Some(view.clone());
        }
        commands.push(obj! {
            "op" => "frame",
            "scene" => super::scene::scene(scene),
            "view" => if changed { super::view::view(view) } else { J::Null },
        });
        self.framed = true;
        commands
    }

    /// A cube map's levels (six faces each, in order) as data.
    fn cubemap(&mut self, c: &Cubemap) -> J {
        let format = match c.format {
            wgpu::TextureFormat::Rgb9e5Ufloat => "rgb9e5ufloat",
            wgpu::TextureFormat::Rgba16Float => "rgba16float",
            other => panic!(
                "an environment cube map in {other:?} is not drawn on WebGL 2 (Rgb9e5Ufloat or Rgba16Float)"
            ),
        };
        let levels: Vec<J> = c.levels.iter().map(|l| push(&mut self.data, l)).collect();
        self.work.texture_bytes += c.levels.iter().map(|l| l.len() as u64).sum::<u64>();
        obj! { "size" => c.size, "format" => format, "levels" => J::Arr(levels) }
    }

    // Skins: their palettes cross with the next changes.

    pub fn skin_added(&mut self, slot: u32, joints: usize) {
        let i = slot as usize;
        if self.skins.len() <= i {
            self.skins.resize(i + 1, None);
        }
        let len = u32::try_from(joints).expect("a palette's joints");
        let at = self
            .joints
            .take(len)
            .expect("a mirrored world's palettes hold up to 2^24 joints");
        self.skins[i] = Some(at..at + len);
        self.skins_dirty.push(slot);
    }

    pub fn skin_set(&mut self, slot: u32, joints: usize) {
        let held = self.skins[slot as usize]
            .as_ref()
            .map(ExactSizeIterator::len);
        if held == Some(joints) {
            self.skins_dirty.push(slot);
        } else {
            self.skin_removed(slot);
            self.skin_added(slot, joints);
            self.skins_moved.insert(slot);
        }
    }

    pub fn skin_removed(&mut self, slot: u32) {
        if let Some(joints) = self.skins.get_mut(slot as usize).and_then(Option::take) {
            self.joints.give(joints);
        }
    }

    /// The first joint of `instance`'s palette in the page's list, on a skinned mesh.
    fn first_joint(&self, instance: &Instance) -> Option<u32> {
        let skin = instance.skin?;
        let joints = self.skins.get(skin.0.index as usize);
        let joints = joints
            .and_then(Option::as_ref)
            .expect("instance of a removed skin");
        self.mesh(instance.mesh).skinned.then_some(joints.start)
    }

    /// The box around `mesh` as `instance` poses it, in its own space.
    fn local_box(&self, mesh: MeshId, instance: &Instance, skins: &Slots<Vec<Mat4>>) -> Aabb {
        let mesh = self.mesh(mesh);
        match instance.skin.and_then(|skin| skins.get(skin.0)) {
            Some(palette) => mesh.posed(palette),
            None => mesh.aabb,
        }
    }

    // Instances.

    /// A retained instance in `slot` was added, set or removed.
    pub fn instance_edited(&mut self, slot: u32) {
        let i = slot as usize;
        if self.dirty_flags.len() <= i {
            self.dirty_flags.resize(i + 1, false);
        }
        if !self.dirty_flags[i] {
            self.dirty_flags[i] = true;
            self.dirty.push(slot);
        }
    }

    fn key(&self, owner: Owner, instance: &Instance) -> BatchKey {
        let mesh = self.mesh(instance.mesh);
        let material = self
            .materials
            .get(instance.material.0)
            .expect("instance uses a removed material");
        let shadow = instance.shadow;
        let own = material.blend;
        let place = if own {
            Place::Own(owner)
        } else {
            let centre = mesh.aabb.transformed(instance.world_from_local).center;
            let cell = if self.cell > 0.0 {
                self.cell
            } else {
                MIRROR_CELL
            };
            Place::Cell(if cell.is_finite() {
                (centre / cell).floor().as_ivec3()
            } else {
                IVec3::ZERO
            })
        };
        BatchKey {
            mesh: mesh.serial,
            material: material.serial,
            skinned: self.first_joint(instance).is_some(),
            fade: instance.appearance.fades(),
            mirrored: !own && glam::Mat3::from_mat4(instance.world_from_local).determinant() < 0.0,
            casts: shadow.casts && !material.water,
            cascades: shadow.cascades(),
            proxies: shadow.proxies.map(|p| p.map(|m| self.mesh(m).serial)),
            place,
        }
    }

    fn batch(&self, index: u32) -> &Batch {
        self.batches[index as usize].as_ref().expect("a live batch")
    }

    fn batch_mut(&mut self, index: u32) -> &mut Batch {
        self.batches[index as usize].as_mut().expect("a live batch")
    }

    /// The batch for `key`, created (and announced) when new.
    fn batch_for(&mut self, key: BatchKey, new_batches: &mut Vec<J>) -> u32 {
        if let Some(&b) = self.by_key.get(&key) {
            return b;
        }
        let serial = self.serial();
        let kind = match key.place {
            Place::Own(_) => "single",
            Place::Cell(_) => "instanced",
        };
        new_batches.push(obj! {
            "op" => "batch",
            "id" => serial,
            "kind" => kind,
            "mesh" => key.mesh,
            "material" => key.material,
            "skinned" => key.skinned,
            "fade" => key.fade,
            "mirrored" => key.mirrored,
            "shadow" => obj! {
                "casts" => key.casts,
                "cascades" => key.cascades,
                "proxies" => key.proxies.to_vec(),
            },
        });
        self.work.batches_created += 1;
        let batch = Batch {
            serial,
            key,
            rows: Vec::new(),
            touched: true,
        };
        let index = match self.free_batches.pop() {
            Some(i) => {
                self.batches[i as usize] = Some(batch);
                i
            }
            None => {
                self.batches.push(Some(batch));
                (self.batches.len() - 1) as u32
            }
        };
        self.by_key.insert(key, index);
        index
    }

    fn placed_mut(&mut self, owner: Owner) -> &mut Option<Placed> {
        let (list, i) = match owner {
            Owner::Retained(s) => (&mut self.retained, s as usize),
            Owner::Listed(s) => (&mut self.listed_placed, s as usize),
        };
        if list.len() <= i {
            list.resize(i + 1, None);
        }
        &mut list[i]
    }

    /// Takes `owner` out of its batch, moving the batch's last row into its place.
    fn unplace(&mut self, at: Placed, moved: &mut Vec<(u32, u32, Owner)>) {
        let batch = self.batch_mut(at.batch);
        batch.touched = true;
        let last = batch.rows.pop().expect("a placed row");
        if at.row as usize != batch.rows.len() {
            batch.rows[at.row as usize] = last;
            *self.placed_mut(last) = Some(at);
            moved.push((at.batch, at.row, last));
        }
    }

    /// Writes one row.
    fn write_row(&self, rows: &mut Vec<u32>, batch: &Batch, row: u32, instance: &Instance) {
        rows.push(batch.serial);
        rows.push(row);
        let mut matrix = row_matrix(&batch.key, instance).to_cols_array();
        if let Some(first) = self.first_joint(instance) {
            // An affine matrix's bottom row says nothing.
            matrix[3] = first as f32;
        }
        rows.extend(matrix.iter().map(|v| v.to_bits()));
        rows.extend(
            instance
                .appearance
                .tint
                .to_array()
                .iter()
                .map(|v| v.to_bits()),
        );
        rows.push(instance.appearance.fade.to_bits());
    }

    /// Everything the page has not taken: resource commands, the batches the instances moved to
    /// and their rows, counts and spheres, then removals, then the `frame` (with a scene and
    /// view settings).
    pub fn changes(
        &mut self,
        retained: &Slots<Instance>,
        skins: &Slots<Vec<Mat4>>,
        listed: &[Instance],
        frame: Option<(&Scene, &ViewSettings)>,
    ) -> MirrorChanges {
        let mut commands = std::mem::take(&mut self.commands);
        // Palettes.
        let mut dirty_skins = std::mem::take(&mut self.skins_dirty);
        dirty_skins.sort_unstable();
        dirty_skins.dedup();
        let mut posed = HashSet::new();
        for slot in dirty_skins {
            let (Some(Some(range)), Some(palette)) =
                (self.skins.get(slot as usize), skins.at(slot))
            else {
                continue;
            };
            let at = range.start;
            let joints: &[f32] = bytemuck::cast_slice(palette);
            commands.push(
                obj! { "op" => "skin", "at" => at, "joints" => push(&mut self.data, joints) },
            );
            self.work.skin_bytes += (joints.len() * 4) as u64;
            posed.insert(slot);
        }
        let moved_skins = std::mem::take(&mut self.skins_moved);

        // Which owners to sort again: those edited, then those whose instance is as it was but
        // whose batch may not be.
        let mut owners: Vec<Owner> = std::mem::take(&mut self.dirty)
            .into_iter()
            .map(Owner::Retained)
            .collect();
        for i in 0..self.listed.len().max(listed.len()) {
            if self.listed.get(i) != listed.get(i) {
                owners.push(Owner::Listed(i as u32));
            }
        }
        // A new pose moves its batch's sphere; a palette that moved in the page's list is in its
        // instances' rows.
        if !posed.is_empty() {
            for batch in self.batches.iter_mut().flatten() {
                if !batch.key.skinned {
                    continue;
                }
                for &owner in &batch.rows {
                    let (instance, edited) = match owner {
                        Owner::Retained(s) => (retained.at(s), self.dirty_flags[s as usize]),
                        Owner::Listed(i) => {
                            let i = i as usize;
                            (listed.get(i), self.listed.get(i) != listed.get(i))
                        }
                    };
                    let Some(skin) = instance.and_then(|i| i.skin).map(|s| s.0.index) else {
                        continue;
                    };
                    batch.touched |= posed.contains(&skin);
                    if moved_skins.contains(&skin) && !edited {
                        owners.push(owner);
                    }
                }
            }
        }
        let edited = owners.len();
        let relist = std::mem::take(&mut self.relist);
        let resort = std::mem::take(&mut self.resort);
        if relist || !resort.is_empty() {
            for batch in self.batches.iter().flatten() {
                let key = &batch.key;
                if relist || resort.contains(&key.mesh) || resort.contains(&key.material) {
                    owners.extend(batch.rows.iter().filter(|&&owner| match owner {
                        Owner::Retained(s) => !self.dirty_flags[s as usize],
                        Owner::Listed(i) => self.listed.get(i as usize) == listed.get(i as usize),
                    }));
                }
            }
        }
        for owner in &owners {
            if let Owner::Retained(s) = owner {
                self.dirty_flags[*s as usize] = false;
            }
        }
        let instance_of = |owner: Owner| -> Option<&Instance> {
            match owner {
                Owner::Retained(s) => retained.at(s),
                Owner::Listed(i) => listed.get(i as usize),
            }
        };

        let mut new_batches = Vec::new();
        let mut rows: Vec<u32> = Vec::new();
        let mut moved = Vec::new();
        for (n, &owner) in owners.iter().enumerate() {
            let current = *self.placed_mut(owner);
            let wanted = instance_of(owner).map(|i| (self.key(owner, i), i));
            match (current, wanted) {
                (None, None) => {}
                (Some(at), None) => {
                    self.unplace(at, &mut moved);
                    *self.placed_mut(owner) = None;
                }
                (current, Some((key, instance))) => {
                    let row = match current {
                        Some(at) if self.batch(at.batch).key == key => {
                            if n >= edited {
                                // The page has this row; the batch's sphere may have moved.
                                self.batch_mut(at.batch).touched = true;
                                continue;
                            }
                            at
                        }
                        _ => {
                            if let Some(at) = current {
                                self.unplace(at, &mut moved);
                            }
                            let b = self.batch_for(key, &mut new_batches);
                            let batch = self.batch_mut(b);
                            batch.rows.push(owner);
                            let at = Placed {
                                batch: b,
                                row: (batch.rows.len() - 1) as u32,
                            };
                            *self.placed_mut(owner) = Some(at);
                            at
                        }
                    };
                    self.batch_mut(row.batch).touched = true;
                    self.write_row(&mut rows, self.batch(row.batch), row.row, instance);
                }
            }
        }
        // Rows moved into a vacated place, unless they were written since.
        for (b, row, owner) in moved {
            let Some(batch) = self.batches[b as usize].as_ref() else {
                continue;
            };
            if batch.rows.get(row as usize) != Some(&owner) {
                continue;
            }
            let instance = instance_of(owner).expect("a placed instance exists");
            self.write_row(&mut rows, batch, row, instance);
        }
        self.listed.clear();
        self.listed.extend_from_slice(listed);
        self.listed_placed.truncate(listed.len());

        commands.extend(new_batches);
        let row_count = rows.len() / ROW_WORDS;
        if row_count > 0 {
            commands.push(obj! { "op" => "rows", "rows" => push(&mut self.data, &rows) });
        }
        self.work.rows += row_count as u64;

        // Counts and spheres of the touched batches; empty ones go.
        for b in 0..self.batches.len() {
            let Some(batch) = self.batches[b].as_mut() else {
                continue;
            };
            if !std::mem::take(&mut batch.touched) {
                continue;
            }
            if batch.rows.is_empty() {
                let (serial, key) = (batch.serial, batch.key);
                commands.push(obj! { "op" => "dropBatch", "id" => serial });
                self.by_key.remove(&key);
                self.batches[b] = None;
                self.free_batches.push(b as u32);
                continue;
            }
            let batch = self.batches[b].as_ref().expect("checked above");
            let own = matches!(batch.key.place, Place::Own(_));
            let mut bounds: Option<Aabb> = None;
            // Around every pose of its meshes, in their own space.
            let mut poses: Option<Aabb> = None;
            for &owner in &batch.rows {
                let instance = instance_of(owner).expect("a placed instance exists");
                let aabb = self.local_box(instance.mesh, instance, skins);
                if batch.key.skinned {
                    let proxies = instance.shadow.proxies.iter().flatten();
                    poses = proxies
                        .map(|&proxy| self.local_box(proxy, instance, skins))
                        .chain([aabb])
                        .chain(poses)
                        .reduce(|a, b| a.union(&b));
                }
                // A batch of one is placed by its object's matrix: its sphere is the mesh's.
                let aabb = if own {
                    aabb
                } else {
                    aabb.transformed(row_matrix(&batch.key, instance))
                };
                bounds = Some(bounds.map_or(aabb, |b| b.union(&aabb)));
            }
            let bounds = bounds.expect("a batch with rows");
            let mut count = obj! {
                "op" => "count",
                "id" => batch.serial,
                "count" => batch.rows.len(),
                "sphere" => sphere(&bounds),
            };
            if let (J::Obj(fields), Some(poses)) = (&mut count, poses) {
                fields.push(("posed", sphere(&poses)));
            }
            commands.push(count);
        }
        commands.append(&mut self.removals);
        if let Some((scene, view)) = frame {
            commands.extend(self.frame(scene, view));
        }
        let mut text = String::new();
        J::Arr(commands).write(&mut text);
        let data = std::mem::take(&mut self.data);
        let mut work = std::mem::take(&mut self.work);
        work.data_bytes = data.len() as u64;
        work.command_bytes = text.len() as u64;
        MirrorChanges {
            commands: text,
            data,
            work,
        }
    }

    /// Batches instances by cells of `metres`; every instance is sorted again.
    pub fn set_cell(&mut self, metres: f32) {
        assert!(metres > 0.0, "a mirror cell is longer than 0 m");
        if metres != self.cell {
            self.cell = metres;
            self.relist = true;
        }
    }

    /// Batches the instances are drawn in now.
    pub fn batch_count(&self) -> usize {
        self.by_key.len()
    }
}

fn mesh_bytes(mesh: &MeshData, indices: usize) -> u64 {
    (size_of_val(mesh.positions.as_slice())
        + size_of_val(mesh.normals.as_slice())
        + size_of_val(mesh.uvs.as_slice())
        + size_of_val(mesh.uvs_1.as_slice())
        + size_of_val(mesh.tangents.as_slice())
        + size_of_val(mesh.colors.as_slice())
        + size_of_val(mesh.joints.as_slice())
        + size_of_val(mesh.weights.as_slice())
        + size_of_val(mesh.wind.as_slice())
        + size_of_val(mesh.surface_mask.as_slice())
        + size_of_val(mesh.surface_mask_1.as_slice())
        + indices * 4) as u64
}

/// The matrix a row of `key`'s batch holds for `instance`: its model matrix, in a mirrored batch
/// under the object's mirror in x (which is its own inverse), so object × row is the model matrix.
fn row_matrix(key: &BatchKey, instance: &Instance) -> Mat4 {
    if key.mirrored {
        Mat4::from_scale(glam::Vec3::new(-1.0, 1.0, 1.0)) * instance.world_from_local
    } else {
        instance.world_from_local
    }
}
