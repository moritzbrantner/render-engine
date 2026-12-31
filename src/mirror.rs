//! One [`World`](crate::world::World) for both browser lanes (#551): a world built with
//! [`World::mirrored`](crate::world::World::mirrored) keeps no GPU resources and is drawn on
//! WebGL 2 by three-lighting's `WorldMirror` (`packages/three-lighting/src/world-mirror.ts`).
//! The consumer builds it exactly as a world on a device (meshes, textures, materials, water,
//! skins, retained and listed instances, grass; `render-engine-kits`' `Loader` fills it
//! unchanged), and hands what changed to the page once per frame:
//! [`World::mirror_frame`](crate::world::World::mirror_frame) returns the [`MirrorChanges`]
//! the page applies before it renders with `Lighting`, the world's changes followed by the
//! frame's [`Scene`] and [`ViewSettings`](crate::renderer::ViewSettings) (`WorldMirror.prepare`
//! sets them on `Lighting`): the WebGL 2 lane's `Renderer::prepare`.
//! [`World::mirror_changes`](crate::world::World::mirror_changes) is the world's part alone, and
//! [`scene_json`] the frame's [`Scene`] as `Lighting`'s fields (`applyScene` on the page).
//!
//! The CPU work is done here, once, for both drawers: handles and their lifetimes, the batches
//! the instances draw in (per mesh, material, fade, shadow casting and [`MIRROR_CELL`] cell),
//! their dense rows and bounding spheres, the grass's species, scatter and tiles (checked as on a
//! device), and which of the frame's environment maps and settings the page has. The page writes
//! the rows it is sent; three.js culls a batch by its sphere, three-lighting's `ShadowCulling`
//! its instances per shadow view; three-lighting's `GrassField` places the grass on the CPU
//! (#304) from the tiles that crossed once.
//!
//! # Changes
//!
//! [`MirrorChanges::commands`] is a JSON array of commands, applied in order;
//! [`MirrorChanges::data`] the bytes they point into as `[offset, count]` (elements of the
//! attribute's type, 4-byte aligned). Ids are serials, never reused. Resource commands come
//! first, in the order the world was edited, then the batches the instances need, their rows,
//! counts and spheres, then the removals, so nothing is removed while a batch still uses it, and
//! with [`World::mirror_frame`](crate::world::World::mirror_frame) the frame last.
//!
//! | `op` | Fields |
//! | --- | --- |
//! | `mesh`, `setMesh` | `id`; `positions`, `normals`, `uvs`, `uvs1`, `tangents`, `colors` (f32), `joints` (u16 × 4), `weights` (f32), `wind`, `surfaceMask` (u8 × 4, normalized), `indices` (u32), each `null` where absent; `sphere` `[x, y, z, r]` |
//! | `positionsNormals` | `id`, `positions`, `normals`, `sphere` |
//! | `texture` | `id`, `width`, `height`, `format`, `levels` (bytes, level 0 first), `sampler` |
//! | `writeTexture` | `id`, `origin`, `size`, `pixels` |
//! | `anisotropy` | `level`: the world's texture anisotropy |
//! | `material` | `id` and `lit` (`LitMaterialParameters`, textures as `{"$texture": id}`) or `water` (`WaterParameters`); an existing id replaces it |
//! | `materialColors` | `id` of a standard material, `baseColor` (linear RGB), `alpha`, `emissive` (RGB radiance). Updates the existing material in place |
//! | `skin` | `at`: where its joints start in the one list of them, `joints` (f32 × 16 per joint, the palette) |
//! | `grassSpecies` | `species`: `GrassSpeciesParams` (`World::set_grass_species`) |
//! | `grassScatter` | `species`: `ScatterSpeciesParams`, each level's `parts` as `[mesh, material]` ids (`World::set_grass_scatter`) |
//! | `grassTile` | `id`, `origin` `[x, z]`, `size`, `samples`, `heights` (f32), `coverage`, `scatter` (u8 × 4, or `null`), `split` (`mainDiagonal`, `antiDiagonal`) |
//! | `emitter` | `id`, `emitter`: `EmitterDescription` (`World::add_emitter`, its texture as `{"$texture": id}`); an existing id replaces its description (`World::set_emitter`) |
//! | `emitterTransform` | `id`, `transform` (column-major) |
//! | `burst` | `id`, `count`, `transform`: spawned by the next step |
//! | `stepParticles` | `dt`, `cosmeticScale`: a step of every emitter (`World::mirror_step_particles`) |
//! | `batch` | `id`, `kind` (`instanced`, `single`), `mesh`, `material`, `skinned`, `fade`, `mirrored` (its object mirrors in x and its rows are in that frame, so three.js turns the winding), `shadow` (`casts`, `cascades`, `proxies`: a mesh id per cascade or `null`) |
//! | `rows` | `rows` (u32 × 22 per row: batch id, row, then as f32 the matrix, the tint and the fade; in a skinned batch the matrix's fourth value, 0 otherwise, is the first joint of the row's palette) |
//! | `count` | `id`, `count`, `sphere` (the batch's, in its object's frame) and, of a skinned batch, `posed` (around its mesh and proxies in every pose it holds, in their own space) |
//! | `dropBatch`, `dropMesh`, `dropTexture`, `dropMaterial`, `dropGrassTile`, `dropEmitter` | `id` |
//! | `environment` | `diffuse`, `specular`: the scene's cube maps (`size`, `format` `rgb9e5ufloat` or `rgba16float`, `levels` as bytes, six faces each), or `null` for none; sent when the scene's maps (by `Arc`) are not those last sent |
//! | `frame` | `scene` ([`scene_json`]'s fields), `view` (`wind`, `grass`, `waterEffects`, `heightFog`, `cloudShadows`, `colorGrading`, `debandDither`, as `Lighting` names them), or `null` when unchanged since the last frame |
//!
//! A `single` batch holds one instance; its row's matrix is the object's.

pub(crate) mod json;
mod material;
mod particles;
mod scene;
pub(crate) mod store;
mod view;

use crate::scene::Scene;
use std::borrow::Cow;

/// The edge of the cells retained and listed instances are batched by, in metres: a batch holds
/// the instances of one mesh and material whose boxes' centres lie in one cell, so the page draws
/// a few instanced draws per cell in view and three.js culls whole cells. Draws cost the page more
/// than the triangles outside the view: 256 m drew a streamed world with 44 % fewer than 64 m in the
/// same GPU time (#560). A world streamed around the camera may do without cells
/// (`World::set_mirror_cell(f32::INFINITY)`).
pub const MIRROR_CELL: f32 = 256.0;

/// What a mirrored world changed since the last time ([`World::mirror_changes`]).
///
/// [`World::mirror_changes`]: crate::world::World::mirror_changes
#[derive(Clone, Debug, Default)]
pub struct MirrorChanges {
    /// A JSON array of commands (module docs).
    pub commands: String,
    /// The bytes the commands point into.
    pub data: MirrorData,
    pub work: MirrorWork,
}

impl MirrorChanges {
    /// Whether there is nothing to apply.
    pub fn is_empty(&self) -> bool {
        self.commands == "[]"
    }
}

/// The bytes of one [`MirrorChanges`], in segments of up to 4 MiB (or one larger item): a world
/// staging a kit's maps never copies what it staged into a larger buffer. In wasm that growth
/// would stay: its memory never shrinks. The commands' offsets count through the segments in
/// order; an item never straddles two.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MirrorData {
    segments: Vec<Vec<u8>>,
    len: usize,
}

impl MirrorData {
    const SEGMENT: usize = 4 << 20;

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn segments(&self) -> impl Iterator<Item = &[u8]> {
        self.segments.iter().map(Vec::as_slice)
    }

    /// All bytes as one slice, copied only when they are in several segments (a frame that
    /// loads; most frames' fit one).
    pub fn contiguous(&self) -> Cow<'_, [u8]> {
        match self.segments.as_slice() {
            [] => Cow::Borrowed(&[]),
            [one] => Cow::Borrowed(one),
            many => Cow::Owned(many.concat()),
        }
    }

    /// Appends `bytes`, padded to 4; returns their offset.
    fn push(&mut self, bytes: &[u8]) -> usize {
        let offset = self.len;
        let size = bytes.len().next_multiple_of(4);
        let segment = match self.segments.last_mut() {
            Some(last) if last.len() + size <= Self::SEGMENT => last,
            _ => self.segments.push_mut(Vec::with_capacity(size)),
        };
        segment.extend_from_slice(bytes);
        segment.resize(segment.len().next_multiple_of(4), 0);
        self.len += size;
        offset
    }
}

/// What one [`MirrorChanges`] carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MirrorWork {
    /// Vertex and index bytes of meshes added or set.
    pub mesh_bytes: u64,
    /// Texel bytes of textures added or written, and of environment cube maps sent.
    pub texture_bytes: u64,
    /// Palette bytes of skins added or set.
    pub skin_bytes: u64,
    /// Height and coverage bytes of grass tiles added.
    pub grass_bytes: u64,
    /// Instance rows written.
    pub rows: u64,
    /// Batches created.
    pub batches_created: u64,
    /// The commands' JSON and the data, in bytes.
    pub command_bytes: u64,
    pub data_bytes: u64,
}

/// `scene` as three-lighting's `Lighting` fields, for the page's `applyScene`: the camera
/// (`eye`, `target`, `fovY`, `near`), exposure, tone mapping, shadow filter, clear colour, sun
/// and its cascades, moon, sky, point and spot lights, ambient light, fog, the shadow map sizes
/// (the page creates its `Lighting` with them), the environment map's intensity (its cube maps
/// are the page's) and the scene time. The HUD overlay is not drawn on WebGL 2 (D8).
pub fn scene_json(scene: &Scene) -> String {
    let mut text = String::new();
    scene::scene(scene).write(&mut text);
    text
}
