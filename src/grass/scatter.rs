//! Small meshes scattered through the grass field (#368, epic #319): flowers, ferns, pebbles,
//! mushrooms, twigs, whatever the consumer's [`ScatterSpecies`] name, placed by the grass
//! field's compute pass on the same nested global lattice as the blades and drawn as instances
//! of their kit meshes.
//!
//! Each species has its own lattice of cells `1 / √density` on a side, nested in [`LEVELS`]
//! levels with a rank per candidate as the blades' are (`grass.rs`), and a coverage channel of the
//! consumer's tiles ([`GrassTile::scatter`]). Coverage picks drifts, not plants: Voronoi cells of
//! [`ScatterSpecies::drift_size`] with a rank each, the lowest-ranked growing first and from their
//! centres out, as low grass coverage grows whole clumps (#340, `clump_cover`), so a meadow's
//! flowers come in drifts with plain grass between. A species may also gather where a grass
//! species is lush ([`ScatterSpecies::grass`]): it keeps more plants in that grass's taller
//! clumps (#340, #341) and none where the grass is bare.
//!
//! A candidate is kept where its rank is at most the share its coverage keeps there, times the
//! view's [`GrassView::scatter_density`]; beyond [`ScatterSpecies::near`] the distance thins
//! them (the share falls with the distance squared) and over the last quarter of
//! [`ScatterSpecies::distance`] they are gone. Each plant dithers in and out over the last
//! tenth of the distance that keeps it (`Appearance::fade`, #277), so the thinning never pops
//! and there is no dead stop; within 0.89 of that distance a plant is whole. Nothing depends on
//! tiles: no seams, any tiling, any order. A plant's level of detail switches by its distance
//! ([`ScatterLevel::distance`]), cross-fading over the last tenth before each switch, the two
//! levels' dithers complementary.
//!
//! [`scatter`] is the CPU reference of the placement (`grass_scatter.wgsl`).

use super::{
    GrassSpecies, GrassTile, GrassView, LevelBlocks, MAX_GRASS_SPECIES, clump_cover, first_level,
    level_blocks, nearest_distance, rank, salt, smoothstep, species_salt,
};
use crate::{
    material::sampling::hash3,
    wind::noise as value_noise,
    world::{MaterialId, MeshId},
};
use glam::{IVec2, Mat3, Mat4, Vec2, Vec3, Vec4};

/// How many scatter species a world has at most.
pub const MAX_SCATTER_SPECIES: usize = 16;
/// How many scatter coverage channels a tile has ([`GrassTile::scatter`]).
pub const SCATTER_CHANNELS: usize = 4;
/// How many levels of detail a scatter species has at most.
pub const MAX_SCATTER_LEVELS: usize = 4;
/// How many parts (meshes with their materials) a level has at most.
pub const MAX_SCATTER_PARTS: usize = 8;

/// One level of detail of a [`ScatterSpecies`]: its parts, each a mesh with its material (a kit
/// model's primitives), drawn alike at the plant's transform.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterLevel {
    pub parts: Vec<(MeshId, MaterialId)>,
    /// A plant nearer than this (m) draws this level, else the next; the last level draws to
    /// the species' [`distance`](ScatterSpecies::distance). The levels cross-fade over the last
    /// tenth before the switch.
    pub distance: f32,
}

/// One kind of small plant or stone scattered through the grass field (#368): kit meshes in
/// levels of detail, how densely and where they grow, and how each placement varies. Every
/// length is in metres.
///
/// The parts' meshes are full, unskinned meshes (no compact or cluster meshes); their materials
/// draw as the kit declares them (opaque, masked or alpha-to-coverage, with translucency,
/// card fade, `FoliageWind` and the grass's gusts), not blended. Every placement is drawn
/// through the masked pipelines, since any may be dithering.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterSpecies {
    /// Its levels, finest first (1 to [`MAX_SCATTER_LEVELS`]).
    pub levels: Vec<ScatterLevel>,
    /// Plants per square metre where its coverage is full, near the camera.
    pub density: f32,
    /// The [`GrassTile::scatter`] channel it grows by (0 to 3). Species may share a channel:
    /// three flowers of one meadow, each in its own share of it.
    pub channel: u32,
    /// The share of its channel's coverage it grows in, 0 to 1: species sharing a channel each
    /// take a share and grow in drifts of their own (a meadow's flowers a few colours, each in
    /// its own drifts).
    pub coverage: f32,
    /// The size of its drifts: low coverage grows a few whole drifts at full density with bare
    /// ground between, higher coverage more and larger ones (as grass clumps grow, #340).
    pub drift_size: f32,
    /// How strongly coverage picks drifts rather than single plants, 0 to 1: twice it of the
    /// share goes by drifts (whole drifts from ½), the rest by single plants.
    pub drifting: f32,
    /// The grass species (0 to 7) whose lush clumps it gathers in, if any: more plants in that
    /// grass's taller clumps, fewer in its short ones, none where it does not grow.
    pub grass: Option<u32>,
    /// How strongly it follows [`grass`](Self::grass), 0 (not at all) to 1.
    pub lushness: f32,
    /// The smallest and largest scale of a placement.
    pub scale: [f32; 2],
    /// How far a placement sinks into the ground along its up axis, before its scale.
    pub sink: f32,
    /// How far a placement turns with the ground's slope: 0 upright (plants), 1 along the
    /// ground's normal (stones, litter).
    pub align: f32,
    /// The largest random lean of a placement (radians).
    pub tilt: f32,
    /// A tint multiplying its materials' colour (linear RGB).
    pub tint: Vec3,
    /// How much brightness varies between placements and hue between drifts, 0 to 1.
    pub variation: f32,
    /// Within this distance every plant grows; beyond it the density falls with the square of
    /// the distance, each plant dithering out on its own.
    pub near: f32,
    /// Beyond this distance no plant is drawn; they dither out over its last quarter (and never
    /// beyond [`GrassView::distance`]).
    pub distance: f32,
}

impl ScatterSpecies {
    /// Meadow flowers in drifts of about 7 m, among the lush clumps of grass species 0 (the
    /// meadow), upright, out to 60 m.
    pub fn flowers(levels: Vec<ScatterLevel>, density: f32) -> Self {
        Self {
            levels,
            density,
            channel: 0,
            coverage: 1.0,
            drift_size: 7.0,
            drifting: 0.8,
            grass: Some(0),
            lushness: 0.6,
            scale: [0.8, 1.2],
            sink: 0.0,
            align: 0.2,
            tilt: 0.08,
            tint: Vec3::ONE,
            variation: 0.3,
            near: 24.0,
            distance: 60.0,
        }
    }

    /// Ferns, bracken and woodland flowers in drifts of about 5 m, leaning with the slope.
    pub fn ferns(levels: Vec<ScatterLevel>, density: f32) -> Self {
        Self {
            drift_size: 5.0,
            drifting: 0.7,
            grass: None,
            lushness: 0.0,
            align: 0.35,
            tilt: 0.12,
            variation: 0.35,
            near: 20.0,
            distance: 55.0,
            ..Self::flowers(levels, density)
        }
    }

    /// Stones and pebbles: lying along the ground's slope, a little sunk, scattered on their
    /// own rather than in drifts, out to 70 m.
    pub fn stones(levels: Vec<ScatterLevel>, density: f32) -> Self {
        Self {
            drift_size: 4.0,
            drifting: 0.4,
            grass: None,
            lushness: 0.0,
            scale: [0.6, 1.3],
            sink: 0.02,
            align: 0.9,
            tilt: 0.15,
            variation: 0.25,
            near: 30.0,
            distance: 70.0,
            ..Self::flowers(levels, density)
        }
    }

    /// The side of a cell of the finest level: one candidate plant each.
    pub(crate) fn cell(&self) -> f32 {
        1.0 / self.density.max(1e-4).sqrt()
    }

    /// How far it is drawn under `view`.
    fn reach(&self, view: &GrassView) -> f32 {
        self.distance.min(view.distance)
    }
}

/// One kept plant as the placement decides it (the CPU reference of `grass_scatter.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plant {
    pub species: u32,
    /// The lattice cell of its candidate, on its species' finest level.
    pub cell: IVec2,
    /// Where it stands on the ground (m), before it sinks.
    pub ground: Vec3,
    /// Its rank and the threshold that kept it (`rank ≤ threshold`).
    pub rank: f32,
    pub threshold: f32,
    /// The share of its pixels drawn (#277's fade): 1 but over the last tenth of the distance
    /// that keeps it.
    pub visibility: f32,
    /// Its placement: turned, leaned, scaled and sunk.
    pub world_from_local: Mat4,
    /// Its tint (linear RGB).
    pub tint: Vec3,
    /// The level it draws, and the share of the next one while they cross-fade (0 otherwise).
    pub level: u32,
    pub blend: f32,
}

impl Plant {
    /// The levels it is drawn at this frame with each one's fade (`Appearance::fade`): its level
    /// at `visibility · (1 − blend)` and, while it cross-fades, the next at the complementary
    /// `−visibility · blend`. A level whose fade keeps no pixel is left out.
    pub fn draws(&self) -> impl Iterator<Item = (u32, f32)> {
        let v = self.visibility;
        [
            (self.level, v * (1.0 - self.blend)),
            (self.level + 1, -v * self.blend),
        ]
        .into_iter()
        .filter(|(_, fade)| fade.abs() * 32_767.0 >= 1.0)
    }
}

/// A scatter species' salt for `stream`: its own, not a grass species'.
pub(crate) fn scatter_salt(species: u32, stream: u32) -> u32 {
    species.wrapping_add(1).wrapping_mul(salt::SCATTER) ^ stream
}

/// The nearest of the 3 × 3 jittered centres around `q`'s lattice cell (`salt`'s jitter): its
/// squared distance, its cell and the centre.
fn voronoi(q: Vec2, salt: u32) -> (f32, IVec2, Vec2) {
    let qc = IVec2::new(q.x.floor() as i32, q.y.floor() as i32);
    let mut best = (f32::MAX, IVec2::ZERO, Vec2::ZERO);
    for dz in -1..=1 {
        for dx in -1..=1 {
            let k = qc + IVec2::new(dx, dz);
            let h = hash3(k, salt);
            let centre = Vec2::new(k.x as f32 + h.x, k.y as f32 + h.y);
            let d = (q - centre).length_squared();
            if d < best.0 {
                best = (d, k, centre);
            }
        }
    }
    best
}

/// How lush grass species `g` grows at `p`, about 1 on average where it is full: the share of
/// blades its coverage and clumps keep there (#340: edge noise, clump cover and tuft, as the
/// blades' placement has them) times twice a smooth step of its clump's height trait (#341), so
/// its short clumps hold nothing and its tall ones twice the mean.
fn lushness(at: &super::TileCell<'_>, gs: &GrassSpecies, g: u32, p: Vec2) -> f32 {
    let cov = at.coverage(g);
    if cov <= 0.0 {
        return 0.0;
    }
    let edge = value_noise(p / 1.3, species_salt(g, salt::EDGE));
    let cov = ((cov - 0.5) * (1.0 + 2.0 * gs.edge_noise) + 0.5 + gs.edge_noise * (edge - 0.5))
        .clamp(0.0, 1.0);
    let (d2, clump, _) = voronoi(p / gs.clump_size, species_salt(g, salt::CLUMP));
    let t = hash3(clump, species_salt(g, salt::CLUMP_TRAITS));
    let tuft = 1.0 - 0.5 * gs.clumping * d2.min(1.0);
    clump_cover(cov, t.z, d2, gs.cover_clumping.clamp(0.0, 1.0))
        * tuft
        * 2.0
        * smoothstep(0.2, 0.8, t.x)
}

/// The share of candidates `view` keeps of a species at `d` metres for a coverage share `cover`:
/// what the coverage and the view's density keep, and that times the distance's falloff (not
/// capped at 1 within `near`) and far fade, by which each plant dithers in and out.
fn shares(s: &ScatterSpecies, view: &GrassView, d: f32, cover: f32) -> (f32, f32) {
    let keep = cover * view.scatter_density.clamp(0.0, 1.0);
    let near = s.near.max(0.01);
    let reach = s.reach(view);
    let r = near / d.max(1e-3);
    let fade = 1.0 - smoothstep(0.75 * reach, reach, d);
    (keep, keep * (r * r) * fade)
}

/// The rotation taking +y to the unit `up` the shortest way (`up.y > −1`).
fn basis(up: Vec3) -> Mat3 {
    let k = 1.0 / (1.0 + up.y);
    Mat3::from_cols(
        Vec3::new(1.0 - k * up.x * up.x, -up.x, -k * up.x * up.z),
        up,
        Vec3::new(-k * up.x * up.z, -up.z, 1.0 - k * up.z * up.z),
    )
}

/// The candidate of `cell` (a level-`level` cell of scatter species `k`) and whether it is kept
/// on `tile` for an eye at `eye`; the reference of `grass_scatter.wgsl`'s `scatter`.
#[allow(clippy::too_many_arguments)]
fn candidate(
    grid: super::CoverageGrid<'_>,
    grass: &[GrassSpecies],
    s: &ScatterSpecies,
    k: u32,
    cell: IVec2,
    level: u32,
    view: &GrassView,
    eye: Vec3,
) -> Option<Plant> {
    #[cfg(test)]
    super::placement_work::CANDIDATES.set(super::placement_work::CANDIDATES.get() + 1);
    let tile = grid.tile;
    let c = s.cell();
    let block = (1u32 << level) as f32;
    let u = hash3(cell, scatter_salt(k, salt::CANDIDATE));
    let p = Vec2::new(
        (cell.x as f32 + u.x * block) * c,
        (cell.y as f32 + u.y * block) * c,
    );
    let end = tile.origin + Vec2::splat(tile.size);
    if p.x < tile.origin.x || p.y < tile.origin.y || p.x >= end.x || p.y >= end.y {
        return None;
    }
    #[cfg(test)]
    super::placement_work::IN_TILE.set(super::placement_work::IN_TILE.get() + 1);
    let at = tile.locate(p);
    let cov = at.bilinear(&tile.scatter)[s.channel as usize % SCATTER_CHANNELS]
        * s.coverage.clamp(0.0, 1.0);
    if cov <= 0.0 {
        return None;
    }
    // Drifts: coverage picks whole drifts, from their centres out (#340's clumps).
    let (d2, drift, _) = voronoi(p / s.drift_size.max(0.01), scatter_salt(k, salt::DRIFT));
    let t = hash3(drift, scatter_salt(k, salt::DRIFT_TRAITS));
    let mut cover = clump_cover(cov, t.z, d2, (2.0 * s.drifting.clamp(0.0, 1.0)).min(1.0));
    if let Some(g) = s
        .grass
        .filter(|&g| (g as usize) < grass.len().min(MAX_GRASS_SPECIES))
    {
        let a = s.lushness.clamp(0.0, 1.0);
        cover *= 1.0 + a * (lushness(&at.on_coverage(grid), &grass[g as usize], g, p) - 1.0);
    }
    let cover = cover.clamp(0.0, 1.0);
    let ground = Vec3::new(p.x, at.height(), p.y);
    let d = (ground - eye).length();
    let (keep, reach) = shares(s, view, d, cover);
    let threshold = keep.min(reach);
    let g = rank(level, u.z);
    if g > threshold {
        return None;
    }
    let visibility = smoothstep(0.0, 1.0, (reach - g) / (0.25 * g).max(1e-12));
    // Its placement: a turn, the ground's slope by `align` and a lean of its own, a scale.
    let b = hash3(cell, scatter_salt(k, salt::PLANT));
    let w = hash3(cell, scatter_salt(k, salt::TILT));
    let yaw = b.x * std::f32::consts::TAU;
    let scale = s.scale[0] + (s.scale[1] - s.scale[0]) * b.y;
    let n = at.normal();
    let lean = s.tilt * w.x;
    let towards = w.y * std::f32::consts::TAU;
    let up = (Vec3::Y.lerp(n, s.align.clamp(0.0, 1.0))
        + lean.sin() * Vec3::new(towards.cos(), 0.0, towards.sin()))
    .normalize();
    let rotation = basis(up) * Mat3::from_rotation_y(yaw);
    let origin = ground - up * (s.sink * scale);
    let bright = 1.0 + 0.3 * s.variation * (2.0 * w.z - 1.0);
    let warm = s.variation * (t.x - 0.5);
    let tint = s.tint
        * Vec3::new(
            bright * (1.0 + 0.1 * warm),
            bright,
            bright * (1.0 - 0.12 * warm),
        );
    // Its level, cross-fading into the next over the last tenth before the switch.
    let last = s.levels.len().saturating_sub(1);
    let level_at = (0..last)
        .find(|&l| d < s.levels[l].distance)
        .unwrap_or(last);
    let blend = if level_at < last {
        let e = s.levels[level_at].distance;
        ((d - 0.9 * e) / (0.1 * e)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Some(Plant {
        species: k,
        cell,
        ground,
        rank: g,
        threshold,
        visibility,
        world_from_local: Mat4::from_mat3(rotation * scale).with_translation(origin),
        tint,
        level: level_at as u32,
        blend,
    })
}

trait WithTranslation {
    fn with_translation(self, t: Vec3) -> Self;
}

impl WithTranslation for Mat4 {
    fn with_translation(mut self, t: Vec3) -> Self {
        self.w_axis = t.extend(1.0);
        self
    }
}

/// The finest lattice level a species' candidates within a square whose nearest point is
/// `nearest` metres away can keep: none below it reaches the square's highest threshold.
pub(crate) fn scatter_first_level(
    s: &ScatterSpecies,
    view: &GrassView,
    nearest: f32,
) -> Option<u32> {
    let (keep, reach) = shares(s, view, nearest, 1.0);
    first_level(keep.min(reach))
}

/// The jobs a square `[min, max)` needs for scatter species `s` (as `grass::tile_levels`).
pub(crate) fn scatter_levels(
    min: Vec2,
    max: Vec2,
    s: &ScatterSpecies,
    view: &GrassView,
    nearest: f32,
) -> Vec<LevelBlocks> {
    match scatter_first_level(s, view, nearest) {
        Some(first) => level_blocks(min, max, s.cell(), first),
        None => Vec::new(),
    }
}

/// Every plant of `tile` that `view` keeps with the eye at `eye`, ignoring the frustum and any
/// cap: the CPU reference of the GPU placement, in candidate order per species and level.
/// `grass` are the world's grass species, which [`ScatterSpecies::grass`] names.
pub fn scatter(
    tile: &GrassTile,
    grass: &[GrassSpecies],
    species: &[ScatterSpecies],
    view: &GrassView,
    eye: Vec3,
) -> Vec<Plant> {
    tile.validate();
    if tile.scatter.is_empty() || species.is_empty() {
        return Vec::new();
    }
    let nearest = nearest_distance(tile.origin, tile.size, tile.height_range(), eye);
    let end = tile.origin + Vec2::splat(tile.size);
    let grid = tile.coverage_grid();
    let mut plants = Vec::new();
    for (k, s) in species.iter().enumerate().take(MAX_SCATTER_SPECIES) {
        for job in scatter_levels(tile.origin, end, s, view, nearest) {
            for i in 0..job.candidates() {
                let Some(cell) = job.cell(i) else { continue };
                if let Some(plant) = candidate(grid, grass, s, k as u32, cell, job.level, view, eye)
                {
                    plants.push(plant);
                }
            }
        }
    }
    plants
}

// ------------------------------------------------------------------------------ GPU storage

/// A [`ScatterSpecies`] as `grass_scatter.wgsl` reads it (`ScatterSpecies` there).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ScatterSpeciesUniform {
    placement: Vec4,
    shape: Vec4,
    look: Vec4,
    tint: Vec4,
    bounds: Vec4,
    levels: Vec4,
    draws: [u32; 4],
    ids: [u32; 4],
}

/// One draw list: a part of a level of a species, drawn indirectly with the instances the
/// placement appends to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScatterList {
    pub species: u32,
    pub level: u32,
    pub mesh: MeshId,
    pub material: MaterialId,
}

/// A world's scatter species on the GPU (#368).
#[derive(Default)]
pub(crate) struct ScatterStore {
    pub species: Vec<ScatterSpecies>,
    pub buffer: Option<wgpu::Buffer>,
    /// Every species' draw lists, species by species, level by level, part by part.
    pub lists: Vec<ScatterList>,
    /// The tallest a placement stands above its ground (m), for culling squares.
    pub tallest: f32,
    /// Bumped when a mesh changes its draw range or vertex layout, or a material changes face culling.
    pub draw_revision: u64,
    /// Bumped whenever the lists change, so viewports rebuild theirs.
    pub serial: u64,
}

impl ScatterStore {
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }

    /// Sets the species: `bounds` each one's levels' bounding sphere in its mesh frame (centre,
    /// radius) and `tangents` whether each list's mesh has tangents, in [`Self::lists`] order.
    pub fn set(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        species: &[ScatterSpecies],
        bounds: &[(Vec3, f32)],
        tangents: &[bool],
    ) {
        self.species = species.to_vec();
        self.lists.clear();
        self.tallest = 0.0;
        let mut rows = [ScatterSpeciesUniform::default(); MAX_SCATTER_SPECIES];
        for (k, (s, &(centre, radius))) in species.iter().zip(bounds).enumerate() {
            let mut levels = [0.0f32; 4];
            let mut draws = [0u32; 4];
            let mut tangent_bits = 0u32;
            for (l, level) in s.levels.iter().enumerate() {
                levels[l] = level.distance;
                draws[l] = self.lists.len() as u32 | (level.parts.len() as u32) << 16;
                for (p, &(mesh, material)) in level.parts.iter().enumerate() {
                    if tangents[self.lists.len()] {
                        tangent_bits |= 1 << (l * MAX_SCATTER_PARTS + p);
                    }
                    self.lists.push(ScatterList {
                        species: k as u32,
                        level: l as u32,
                        mesh,
                        material,
                    });
                }
            }
            let largest = s.scale[0].max(s.scale[1]);
            self.tallest = self.tallest.max((centre.length() + radius) * largest);
            rows[k] = ScatterSpeciesUniform {
                placement: Vec4::new(
                    s.cell(),
                    s.drift_size.max(0.01),
                    s.drifting.clamp(0.0, 1.0),
                    s.lushness.clamp(0.0, 1.0),
                ),
                shape: Vec4::new(s.scale[0], s.scale[1], s.sink, s.align.clamp(0.0, 1.0)),
                look: Vec4::new(s.tilt, s.variation, s.near.max(0.01), s.distance),
                tint: s.tint.extend(s.coverage.clamp(0.0, 1.0)),
                bounds: centre.extend(radius),
                levels: Vec4::from_array(levels),
                draws,
                ids: [
                    s.channel % SCATTER_CHANNELS as u32,
                    s.grass.map_or(MAX_GRASS_SPECIES as u32, |g| {
                        g.min(MAX_GRASS_SPECIES as u32)
                    }),
                    s.levels.len() as u32,
                    tangent_bits,
                ],
            };
        }
        self.serial += 1;
        let buffer = self.buffer.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass scatter species"),
                size: std::mem::size_of_val(&rows) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&rows));
    }

    pub fn memory(&self) -> u64 {
        self.buffer.as_ref().map_or(0, wgpu::Buffer::size)
    }
}

#[cfg(test)]
mod tests {
    use super::super::TileSplit;
    use super::*;

    fn level(distance: f32) -> ScatterLevel {
        ScatterLevel {
            parts: Vec::new(),
            distance,
        }
    }

    /// A 32 m tile from `origin` (spacing 1 m): gentle relief, the grass's meadow everywhere but
    /// for a clearing, scatter channel 0 rising across x and channel 1 a band.
    fn tile(origin: Vec2, size: f32) -> GrassTile {
        let samples = size as u32 + 1;
        let mut heights = Vec::new();
        let mut coverage = Vec::new();
        let mut scatter = Vec::new();
        for r in 0..samples {
            for c in 0..samples {
                let p = origin + Vec2::new(c as f32, r as f32);
                heights.push(0.3 * (p.x * 0.11).sin() + 0.2 * (p.y * 0.07).cos());
                let d = (p - Vec2::new(16.0, 16.0)).length();
                let cov = ((d - 4.0) / 6.0).clamp(0.0, 1.0);
                coverage.push([(cov * 255.0) as u8, 0, 0, 0]);
                let a = (p.x / 32.0).clamp(0.0, 1.0);
                let band = if (p.y - 20.0).abs() < 6.0 { 200 } else { 0 };
                scatter.push([(a * 255.0) as u8, band, 0, 0]);
            }
        }
        GrassTile {
            origin,
            size,
            samples,
            heights,
            coverage,
            coverage_1: Vec::new(),
            scatter,
            split: TileSplit::MainDiagonal,
        }
    }

    fn species() -> Vec<ScatterSpecies> {
        vec![
            ScatterSpecies::flowers(vec![level(15.0), level(40.0)], 1.2),
            ScatterSpecies {
                channel: 1,
                ..ScatterSpecies::stones(vec![level(20.0), level(70.0)], 0.8)
            },
        ]
    }

    #[test]
    fn tiles_do_not_change_the_plants() {
        let view = GrassView::HIGH;
        let grass = [GrassSpecies::MEADOW];
        let eye = Vec3::new(3.0, 1.7, -2.0);
        let whole = scatter(&tile(Vec2::ZERO, 32.0), &grass, &species(), &view, eye);
        let mut parts = Vec::new();
        for (x, z) in [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0), (16.0, 16.0)] {
            let t = tile(Vec2::new(x, z), 16.0);
            parts.extend(scatter(&t, &grass, &species(), &view, eye));
        }
        let key = |p: &Plant| (p.species, p.cell.x, p.cell.y);
        let mut a: Vec<_> = whole.iter().map(|p| (key(p), p.world_from_local)).collect();
        let mut b: Vec<_> = parts.iter().map(|p| (key(p), p.world_from_local)).collect();
        a.sort_by_key(|x| x.0);
        b.sort_by_key(|x| x.0);
        assert!(a.len() > 300, "{} plants", a.len());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.0, y.0);
            assert!(x.1.abs_diff_eq(y.1, 1e-4), "{x:?} {y:?}");
        }
    }

    #[test]
    fn farther_eyes_keep_a_subset_and_dither_out() {
        let view = GrassView::HIGH;
        let grass = [GrassSpecies::MEADOW];
        let t = tile(Vec2::new(32.0, 0.0), 32.0);
        let near = scatter(&t, &grass, &species(), &view, Vec3::new(40.0, 1.7, 16.0));
        let far = scatter(&t, &grass, &species(), &view, Vec3::new(-20.0, 1.7, 16.0));
        assert!(far.len() < near.len(), "{} {}", far.len(), near.len());
        let cells: std::collections::HashSet<_> =
            near.iter().map(|p| (p.species, p.cell)).collect();
        assert!(far.iter().all(|p| cells.contains(&(p.species, p.cell))));
        // Near the eye every plant is whole; far off some dither.
        let close = near
            .iter()
            .filter(|p| (p.ground - Vec3::new(40.0, 1.7, 16.0)).length() < 10.0);
        assert!(close.clone().count() > 10);
        assert!(close.clone().all(|p| p.visibility == 1.0));
        assert!(far.iter().any(|p| p.visibility < 1.0));
    }

    #[test]
    fn coverage_grows_drifts_at_its_share() {
        // A uniform channel at a third: the kept share of plants within the full-density
        // radius is the coverage, gathered in drifts.
        let n = 65;
        let mut t = tile(Vec2::ZERO, 64.0);
        t.scatter = vec![[85, 0, 0, 0]; n * n];
        let s = ScatterSpecies {
            grass: None,
            near: 200.0,
            distance: 400.0,
            ..ScatterSpecies::flowers(vec![level(500.0)], 2.0)
        };
        let view = GrassView {
            distance: 400.0,
            ..GrassView::HIGH
        };
        let eye = Vec3::new(32.0, 1.0, 32.0);
        let kept = scatter(&t, &[], std::slice::from_ref(&s), &view, eye).len() as f32;
        let full = {
            t.scatter = vec![[255, 0, 0, 0]; n * n];
            scatter(&t, &[], std::slice::from_ref(&s), &view, eye).len() as f32
        };
        let share = kept / full;
        assert!((share - 1.0 / 3.0).abs() < 0.06, "kept {share}");
    }

    #[test]
    fn levels_cross_fade_complementarily() {
        let plant = Plant {
            species: 0,
            cell: IVec2::ZERO,
            ground: Vec3::ZERO,
            rank: 0.1,
            threshold: 0.5,
            visibility: 0.8,
            world_from_local: Mat4::IDENTITY,
            tint: Vec3::ONE,
            level: 0,
            blend: 0.25,
        };
        let draws: Vec<_> = plant.draws().collect();
        assert_eq!(draws.len(), 2);
        assert!((draws[0].1 - 0.6).abs() < 1e-6 && (draws[1].1 + 0.2).abs() < 1e-6);
        // The two dithers cover the plant's share of pixels once.
        let noise = (0..32_767).map(|i| i as f32 / 32_767.0);
        let covered = noise
            .map(|n| {
                usize::from(crate::world::fade_keeps(draws[0].1, n))
                    + usize::from(crate::world::fade_keeps(draws[1].1, n))
            })
            .collect::<Vec<_>>();
        assert!(covered.iter().all(|&c| c <= 1));
        let share = covered.iter().sum::<usize>() as f32 / 32_767.0;
        assert!((share - 0.8).abs() < 1e-3, "{share}");
    }

    #[test]
    fn placements_stand_on_the_ground() {
        let t = tile(Vec2::ZERO, 32.0);
        let plants = scatter(
            &t,
            &[GrassSpecies::MEADOW],
            &species(),
            &GrassView::HIGH,
            Vec3::new(16.0, 2.0, 16.0),
        );
        for p in &plants {
            let s = &species()[p.species as usize];
            let xz = Vec2::new(p.ground.x, p.ground.z);
            assert!((p.ground.y - t.height_at(xz)).abs() < 1e-5);
            let m = p.world_from_local;
            let scale = m.x_axis.truncate().length();
            assert!(scale >= s.scale[0] - 1e-5 && scale <= s.scale[1] + 1e-5);
            // Upright plants stay within their lean of vertical.
            let up = m.y_axis.truncate() / scale;
            assert!(up.y > 0.8, "{up}");
            let sunk = p.ground - m.w_axis.truncate();
            assert!((sunk.length() - s.sink * scale).abs() < 1e-4);
        }
        assert!(plants.iter().any(|p| p.species == 1));
    }
}
