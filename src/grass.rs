//! Procedural grass (#298): blades generated on the GPU every frame from the consumer's tiles of
//! ground heights and coverage, in the way of Ghost of Tsushima's grass (Wohllaib, GDC 2021).
//!
//! The consumer owns the ground and the ecology: it gives the [`World`](crate::world::World) up to
//! [`MAX_GRASS_SPECIES`] [`GrassSpecies`] and square [`GrassTile`]s of heights and a coverage per
//! species (worldgen's `GrassCoverage`; species 4 to 7 in a second set a tile carries only where
//! they grow, [`GrassTile::coverage_1`]), and draws the terrain itself. The engine places, culls,
//! shapes, animates and shades the blades; a viewport's [`GrassView`] sets how far and how dense.
//!
//! ## Placement
//!
//! Each species has its own global lattice of square cells, `1 / √density` metres on a side,
//! addressed from world (0, 0): blades do not depend on tiles, so tiles never show seams. Cells
//! are nested in [`LEVELS`] levels: a cell whose indices are both multiples of 2^ℓ (but not of
//! 2^(ℓ+1)) is of level ℓ; its candidate blade is jittered over its whole 2^ℓ × 2^ℓ block, so
//! every level is a stratified sample of the ground on its own. Each candidate has a rank `g`:
//! level ℓ spreads its candidates evenly over (4^-(ℓ+1), 4^-ℓ], the top level over (0, 4^-ℓ].
//! A candidate is kept where `g ≤ t`, its threshold: the share the coverage keeps there (below)
//! times the view's [`distance_density`]. The kept share is exactly `t`, and the blades kept at a
//! lower threshold are a subset of those kept at a higher one; so far ground keeps fewer blades,
//! thinning continuously with distance (about constant blades per pixel beyond
//! [`GrassView::near`]) with no band where a level switches, and a tile only evaluates the levels
//! its nearest point can keep. Kept blades grow from the ground as their rank nears the threshold
//! (no pops) and widen as their neighbours thin out (the same coverage on screen).
//!
//! Blades gather in clumps (a Voronoi lattice per species, [`GrassSpecies::clump_size`]): a clump
//! shares height, brightness and lean, is taller and denser at its centre, and its blades fan out
//! from it. Coverage picks clumps, not blades (#340): each clump has its own rank, and low
//! coverage grows the few clumps of lowest rank from their centres, each at the species' full
//! density with bare ground between, higher coverage more and larger ones until they close up; the
//! share of the ground kept is the coverage still (`clump_cover`). A low-frequency field dries
//! patches of the field ([`GrassSpecies::dryness`]).
//!
//! [`place`] is the CPU reference of the placement (`grass_place.wgsl`), for tests and for
//! consumers that need the blades (e.g. to keep them out of a footprint).
//!
//! Small meshes grow through the grass on the same lattice (#368, [`scatter()`]): flowers, ferns,
//! stones, whatever the consumer's [`ScatterSpecies`] name, by the tiles' scatter coverage.

#[cfg(test)]
mod placement_work;
mod scatter;
mod trample;

pub use scatter::{
    MAX_SCATTER_LEVELS, MAX_SCATTER_PARTS, MAX_SCATTER_SPECIES, Plant, SCATTER_CHANNELS,
    ScatterLevel, ScatterSpecies, scatter,
};
pub(crate) use scatter::{ScatterList, ScatterStore, scatter_levels};
pub use trample::{
    GrassInteractor, MAX_GRASS_INTERACTORS, MAX_TRAMPLE_RECOVERY, TRAMPLE_AGE_STEP,
    TRAMPLE_MERGE_AGE, TRAMPLE_REST, TRAMPLE_REST_AGE, TRAMPLE_REST_CRUSH, TRAMPLE_TAKE_OVER,
    TrampleBend, TrampleContact, TrampleField, TrampleWindow, contacts as trample_contacts,
    round_f16, stamp_texel as trample_stamp_texel, trample_bend,
};
pub(crate) use trample::{TrampleClock, f16_to_f32};

use crate::material::sampling::hash3;
use crate::world::{Key, Slots};
use glam::{IVec2, UVec2, Vec2, Vec3, Vec4};
use std::collections::VecDeque;

/// How many species a world's grass has at most: one coverage channel each (#591: eight, in two
/// sets of four, [`GrassTile::coverage`] and [`GrassTile::coverage_1`]).
pub const MAX_GRASS_SPECIES: usize = 8;
/// The species a coverage set holds: a byte each of a sample's word.
pub const SPECIES_PER_SET: usize = 4;
/// Levels of the nested lattice (ℓ = 0 to `LEVELS − 1`). The top level keeps one blade in
/// 4^(`LEVELS` − 1) = 256 at its coarsest, enough for a twelfth of the full-density radius.
pub const LEVELS: u32 = 5;
const TOP: u32 = LEVELS - 1;

/// Hash salts of the placement's streams, shared with `grass_place.wgsl`.
pub(crate) mod salt {
    /// The species' own salt: the species index times this, plus a stream below.
    pub const SPECIES: u32 = 0x9e37_79b9;
    pub const CANDIDATE: u32 = 0x1b87_3593;
    pub const BLADE: u32 = 0x2c1b_3c6d;
    pub const CLUMP: u32 = 0x297a_2d39;
    pub const CLUMP_TRAITS: u32 = 0x6eed_0e9d;
    pub const EDGE: u32 = 0x5bd1_e995;
    pub const DRY: u32 = 0x68e3_1da4;
    pub const PATCH: u32 = 0x1656_67b1;
    pub const FIELD: u32 = 0x27d4_eb2f;
    /// Scatter species (#368): their own salt, the species index times this, plus a stream.
    pub const SCATTER: u32 = 0x85eb_ca6b;
    pub const DRIFT: u32 = 0xc2b2_ae35;
    pub const DRIFT_TRAITS: u32 = 0x7feb_352d;
    pub const PLANT: u32 = 0x846c_a68b;
    pub const TILT: u32 = 0x9e37_79b1;
}

/// One kind of grass: blade shape, clumping and colours. Every length is in metres, colours are
/// linear RGB. The presets are starting points; a consumer usually keeps its species in its own
/// declarative configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassSpecies {
    /// Blades per square metre at full coverage, near the camera.
    pub density: f32,
    /// The shortest and tallest blades: clumps and blades pick between them.
    pub height: [f32; 2],
    /// The blade's width at its root; it tapers to a point.
    pub width: f32,
    /// How much a blade arches over: 0 straight, 1 rising upright and bending over near the top.
    pub curvature: f32,
    /// The mean lean of a blade from vertical (radians), outwards from its clump.
    pub lean: f32,
    /// The size of a clump (the Voronoi cell); blades of a clump share height, colour and lean.
    pub clump_size: f32,
    /// How strongly blades follow their clump, 0 (independent) to 1: the height, colour, lean and
    /// facing its blades share, and how much denser and taller its centre is (the tuft). Where
    /// partial coverage grows is [`Self::cover_clumping`]'s.
    pub clumping: f32,
    /// How partial coverage is thinned, 0 to 1: 0 keeps the coverage's share of the blades
    /// evenly everywhere (a thinner sward, as before #340), 1 grows whole clumps at full density
    /// with bare ground between (#340), and values between pick that share of the coverage by
    /// clumps and the rest by single blades. Full and empty ground are the same either way.
    pub cover_clumping: f32,
    /// The colour at the root and at the tip.
    pub root_color: Vec3,
    pub tip_color: Vec3,
    /// The colour of dry blades, which [`Self::dryness`] mixes in by patches.
    pub dry_color: Vec3,
    /// The share of the field that is dry, in patches of about 9 m.
    pub dryness: f32,
    /// Brightness and hue variation between clumps and blades, 0 to 1.
    pub variation: f32,
    /// Bevy's perceptual roughness of the blades.
    pub perceptual_roughness: f32,
    /// The share of light passing through a blade (Bevy's diffuse transmission, #274): it glows
    /// against the sun.
    pub translucency: f32,
    /// How dark the depths of a dense canopy get, 0 to 1 (#341): the ambient light and the sun's
    /// through the sward above a blade vertex fall with its depth below its clump's top times the
    /// share of blades the ground keeps there, standing in for the occlusion and self-shadowing
    /// the shadow maps cannot resolve. Sparse grass and the tops of clumps stay lit.
    pub root_occlusion: f32,
    /// How stiff the blades are in the wind: 1 the default response, 2 bends half as far.
    pub stiffness: f32,
    /// How much noise breaks up the edges of the coverage (clearings and soil), 0 to 1.
    pub edge_noise: f32,
    /// The share of broad blades (#341), 0 to 1: a few blades per clump grow twice as wide and a
    /// little shorter and darker, like the broader leaves among a meadow's grasses.
    pub broad_blades: f32,
    /// How long (s) a blade flattened by an interactor takes to stand up again (#590, at most
    /// [`MAX_TRAMPLE_RECOVERY`]): stiff short grass springs back, dry stalks stay down.
    pub recovery: f32,
    /// The colour a flattened blade is multiplied by (#590), by how flat it lies: above 1 the
    /// lighter undersides and sheen of laid grass (a lawn's stripes), 1 none.
    pub trail_tint: Vec3,
}

impl GrassSpecies {
    /// A lush meadow grass, 25–60 cm.
    pub const MEADOW: Self = Self {
        density: 800.0,
        height: [0.25, 0.6],
        width: 0.016,
        curvature: 0.55,
        lean: 0.3,
        clump_size: 0.45,
        clumping: 0.6,
        cover_clumping: 1.0,
        root_color: Vec3::new(0.03, 0.065, 0.016),
        tip_color: Vec3::new(0.16, 0.32, 0.05),
        dry_color: Vec3::new(0.34, 0.28, 0.11),
        dryness: 0.3,
        variation: 0.65,
        perceptual_roughness: 0.55,
        translucency: 0.35,
        root_occlusion: 0.55,
        stiffness: 1.0,
        edge_noise: 0.6,
        broad_blades: 0.06,
        recovery: 4.0,
        trail_tint: Vec3::new(1.25, 1.2, 0.95),
    };

    /// Short grass of grazed ground and woodland floors, 8–20 cm.
    pub const SHORT: Self = Self {
        density: 1100.0,
        height: [0.07, 0.18],
        width: 0.011,
        curvature: 0.35,
        lean: 0.35,
        clump_size: 0.3,
        clumping: 0.4,
        cover_clumping: 0.8,
        root_color: Vec3::new(0.026, 0.058, 0.014),
        tip_color: Vec3::new(0.14, 0.28, 0.048),
        dry_color: Vec3::new(0.26, 0.22, 0.09),
        dryness: 0.15,
        variation: 0.4,
        perceptual_roughness: 0.6,
        translucency: 0.3,
        root_occlusion: 0.55,
        stiffness: 1.6,
        edge_noise: 0.7,
        broad_blades: 0.0,
        recovery: 1.5,
        trail_tint: Vec3::new(1.15, 1.12, 1.0),
    };

    /// Tall dry grass of sunny slopes, 50–110 cm.
    pub const TALL_DRY: Self = Self {
        density: 320.0,
        height: [0.5, 1.1],
        width: 0.01,
        curvature: 0.7,
        lean: 0.35,
        clump_size: 0.6,
        clumping: 0.75,
        cover_clumping: 1.0,
        root_color: Vec3::new(0.05, 0.06, 0.018),
        tip_color: Vec3::new(0.36, 0.33, 0.11),
        dry_color: Vec3::new(0.38, 0.30, 0.13),
        dryness: 0.55,
        variation: 0.55,
        perceptual_roughness: 0.5,
        translucency: 0.4,
        root_occlusion: 0.6,
        stiffness: 0.8,
        edge_noise: 0.5,
        broad_blades: 0.03,
        recovery: 9.0,
        trail_tint: Vec3::new(1.1, 1.05, 0.9),
    };

    /// A mown lawn of gardens and parks, 4–8 cm (#591): short, even and dense, thinning evenly
    /// where its coverage is partial (no tufts, `cover_clumping` 0), its blades barely clumped,
    /// a fresh, uniform green with no dry or broad blades, stiff in the wind. A parameter set
    /// over the same blades (Ghost of Tsushima's grass types, Wohllaib, GDC 2021).
    pub const LAWN: Self = Self {
        density: 1400.0,
        height: [0.04, 0.08],
        width: 0.008,
        curvature: 0.2,
        lean: 0.18,
        clump_size: 0.2,
        clumping: 0.1,
        cover_clumping: 0.0,
        root_color: Vec3::new(0.03, 0.075, 0.016),
        tip_color: Vec3::new(0.12, 0.3, 0.045),
        dry_color: Vec3::new(0.2, 0.22, 0.07),
        dryness: 0.0,
        variation: 0.15,
        perceptual_roughness: 0.6,
        translucency: 0.3,
        root_occlusion: 0.45,
        stiffness: 2.5,
        edge_noise: 0.15,
        broad_blades: 0.0,
        recovery: 2.0,
        trail_tint: Vec3::new(1.2, 1.18, 1.0),
    };

    /// The colour the ground under dense grass of this species should have, so that the grass
    /// hands over to the terrain beyond [`GrassView::distance`] without a line: the blades' mean
    /// colour seen from above (mostly their upper part, darkened at the root), with the dry share.
    pub fn ground_color(&self) -> Vec3 {
        let green = self.root_color.lerp(self.tip_color, 0.72) * (1.0 - 0.25 * self.root_occlusion);
        green.lerp(self.dry_color * 0.9, self.dryness * 0.5)
    }

    /// The side of a cell of the finest level: one candidate blade each.
    pub(crate) fn cell(&self) -> f32 {
        1.0 / self.density.max(1e-3).sqrt()
    }

    /// The tallest blade it can grow (m): its tallest in the tallest clump (#341) of the tallest
    /// patch, at full coverage (`place`'s `scale`). What bounds a tile's blades for culling.
    pub(crate) fn tallest(&self) -> f32 {
        self.height[1].max(self.height[0])
            * (1.0 + 0.4 * self.clumping.clamp(0.0, 1.0))
            * (1.0 + 0.5 * self.variation.clamp(0.0, 1.0))
    }
}

/// A square of ground the grass grows on, with heights and scatter on a lattice
/// of `samples × samples` points spanning `size` metres from `origin` along +x and +z, rows along
/// +z. Tiles of one world may have different `samples` (a chunk's level of detail, #308); they may
/// overlap or leave gaps (a blade belongs to the tile its root falls in, half-open:
/// `[origin, origin + size)`).
///
/// Heights are interpolated over each lattice cell's two triangles, split as `split` says: give
/// the split of the terrain mesh drawn under the grass, and every root lies on its surface.
/// Coverage (0 none, 255 full density) is interpolated bilinearly, the scatter's too.
#[derive(Clone, Debug, PartialEq)]
pub struct GrassTile {
    /// World x and z of the lattice's first sample (m).
    pub origin: Vec2,
    /// Side length (m).
    pub size: f32,
    /// Samples per side, at least 2.
    pub samples: u32,
    /// World y of every sample (m), `samples²`, row-major.
    pub heights: Vec<f32>,
    /// Row-major coverage of species 0 to 3 over the same square. Supply
    /// `(1 + subdivisions * (samples - 1))²` entries for any positive integer
    /// `subdivisions`. Use 1 for the terrain lattice or 4 for four times finer spacing.
    pub coverage: Vec<[u8; 4]>,
    /// Coverage of species 4 to 7 on the same grid as `coverage`, or empty where none grow.
    pub coverage_1: Vec<[u8; 4]>,
    /// The coverage of scatter channels 0 to 3 at every sample (#368,
    /// [`ScatterSpecies::channel`]), or empty where nothing is scattered.
    pub scatter: Vec<[u8; 4]>,
    /// Which diagonal splits each lattice cell into the triangles its heights lie on.
    pub split: TileSplit,
}

/// The diagonal a [`GrassTile`]'s lattice cells are split along (#308): the one the terrain mesh
/// under the grass is triangulated along, so blades root on the drawn ground.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TileSplit {
    /// From a cell's (x, z) corner to its (x + 1, z + 1) corner.
    #[default]
    MainDiagonal,
    /// From its (x + 1, z) corner to its (x, z + 1) corner (triangles `[a, c, b]`, `[b, c, d]` of
    /// a row-major lattice).
    AntiDiagonal,
}

/// The height at `f` in a lattice cell of corner heights `[h00, h10, h01, h11]`, on the triangle
/// `split` puts it in.
fn cell_height([h00, h10, h01, h11]: [f32; 4], f: Vec2, split: TileSplit) -> f32 {
    match split {
        TileSplit::MainDiagonal if f.x >= f.y => h00 + (h10 - h00) * f.x + (h11 - h10) * f.y,
        TileSplit::MainDiagonal => h00 + (h11 - h01) * f.x + (h01 - h00) * f.y,
        TileSplit::AntiDiagonal if f.x + f.y <= 1.0 => h00 + (h10 - h00) * f.x + (h01 - h00) * f.y,
        TileSplit::AntiDiagonal => h11 + (h01 - h11) * (1.0 - f.x) + (h10 - h11) * (1.0 - f.y),
    }
}

/// The smooth slope (dy/dx, dy/dz) at `f` in a lattice cell of `spacing` metres: the gradient of
/// its bilinear heights.
fn cell_slope([h00, h10, h01, h11]: [f32; 4], f: Vec2, spacing: f32) -> Vec2 {
    Vec2::new(
        ((h10 - h00) * (1.0 - f.y) + (h11 - h01) * f.y) / spacing,
        ((h01 - h00) * (1.0 - f.x) + (h11 - h10) * f.x) / spacing,
    )
}

/// The coverage grid inferred once per placement pass.
#[derive(Clone, Copy)]
struct CoverageGrid<'a> {
    tile: &'a GrassTile,
    samples: u32,
    subdivisions: u32,
}

/// A world point located on a lattice.
#[derive(Clone, Copy)]
struct TileCell<'a> {
    tile: &'a GrassTile,
    cell: UVec2,
    stride: u32,
    fraction: Vec2,
}

impl TileCell<'_> {
    fn corners<T: Copy>(&self, samples: &[T]) -> [T; 4] {
        let i = (self.cell.y * self.stride + self.cell.x) as usize;
        let j = i + self.stride as usize;
        [samples[i], samples[i + 1], samples[j], samples[j + 1]]
    }

    fn height(&self) -> f32 {
        #[cfg(test)]
        placement_work::HEIGHTS.set(placement_work::HEIGHTS.get() + 1);
        cell_height(
            self.corners(&self.tile.heights),
            self.fraction,
            self.tile.split,
        )
    }

    fn normal(&self) -> Vec3 {
        let g = cell_slope(
            self.corners(&self.tile.heights),
            self.fraction,
            self.tile.spacing(),
        );
        Vec3::new(-g.x, 1.0, -g.y).normalize()
    }

    /// Reuse the terrain location. At the far edge keep fraction 1 in the last subcell.
    fn on_coverage(self, grid: CoverageGrid<'_>) -> Self {
        let scale = grid.subdivisions;
        if scale == 1 {
            return self;
        }
        let offset = self.fraction * scale as f32;
        let sub = offset.as_uvec2().min(UVec2::splat(scale - 1));
        Self {
            cell: self.cell * scale + sub,
            stride: grid.samples,
            fraction: offset - sub.as_vec2(),
            ..self
        }
    }

    /// The coverage of `species` (0 none to 1 full; 0 where its set is empty).
    fn coverage(&self, species: u32) -> f32 {
        let set = if (species as usize) < SPECIES_PER_SET {
            &self.tile.coverage
        } else {
            &self.tile.coverage_1
        };
        if set.is_empty() {
            return 0.0;
        }
        self.bilinear(set)[species as usize % SPECIES_PER_SET]
    }

    fn bilinear(&self, channels: &[[u8; 4]]) -> Vec4 {
        let [a, b, c, d] = self
            .corners(channels)
            .map(|k| Vec4::from_array(k.map(f32::from)) / 255.0);
        let f = self.fraction;
        a.lerp(b, f.x).lerp(c.lerp(d, f.x), f.y)
    }
}

impl GrassTile {
    /// The lattice spacing (m).
    pub fn spacing(&self) -> f32 {
        self.size / (self.samples - 1) as f32
    }

    fn coverage_grid(&self) -> CoverageGrid<'_> {
        let samples = self.coverage.len().isqrt() as u32;
        assert!(
            samples >= self.samples
                && samples as usize * samples as usize == self.coverage.len()
                && (samples - 1).is_multiple_of(self.samples - 1),
            "coverage must be a square grid subdividing every terrain cell equally"
        );
        CoverageGrid {
            tile: self,
            samples,
            subdivisions: (samples - 1) / (self.samples - 1),
        }
    }

    pub(crate) fn validate(&self) {
        let n = self.samples as usize;
        assert!(
            self.samples >= 2,
            "a grass tile needs at least 2 samples per side"
        );
        assert!(self.size > 0.0, "a grass tile needs a positive size");
        assert_eq!(self.heights.len(), n * n, "one height per sample");
        self.coverage_grid();
        assert!(
            self.coverage_1.is_empty() || self.coverage_1.len() == self.coverage.len(),
            "species 4 to 7 must use the same coverage grid"
        );
        assert!(
            self.scatter.is_empty() || self.scatter.len() == n * n,
            "the scatter's coverage: none, or one per sample"
        );
    }

    /// The lattice cell `p` (world x, z) falls in, clamped to the tile, and where in it.
    fn locate(&self, p: Vec2) -> TileCell<'_> {
        #[cfg(test)]
        placement_work::LOCATIONS.set(placement_work::LOCATIONS.get() + 1);
        let last = (self.samples - 2) as f32;
        let local = (p - self.origin) / self.spacing();
        // A clamped coordinate is nonnegative, so truncation gives its cell directly.
        let cell = local.clamp(Vec2::ZERO, Vec2::splat(last)).as_uvec2();
        let f = (local - cell.as_vec2()).clamp(Vec2::ZERO, Vec2::ONE);
        TileCell {
            tile: self,
            cell,
            stride: self.samples,
            fraction: f,
        }
    }

    /// The ground height at `p` (world x, z), on the lattice's triangles.
    pub fn height_at(&self, p: Vec2) -> f32 {
        self.locate(p).height()
    }

    /// The smooth ground normal at `p`: the gradient of the bilinear heights.
    pub fn normal_at(&self, p: Vec2) -> Vec3 {
        self.locate(p).normal()
    }

    /// The coverage of every species at `p`, 0 to 1 (species 4 to 7 are 0 without
    /// [`coverage_1`](Self::coverage_1)).
    pub fn coverage_at(&self, p: Vec2) -> [f32; MAX_GRASS_SPECIES] {
        let at = self.locate(p).on_coverage(self.coverage_grid());
        std::array::from_fn(|s| at.coverage(s as u32))
    }

    /// The coverage of every scatter channel at `p`, 0 to 1 (#368; 0 without scatter).
    pub fn scatter_at(&self, p: Vec2) -> Vec4 {
        if self.scatter.is_empty() {
            return Vec4::ZERO;
        }
        self.locate(p).bilinear(&self.scatter)
    }

    /// The lowest and highest sample.
    pub(crate) fn height_range(&self) -> (f32, f32) {
        self.heights
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &h| {
                #[cfg(test)]
                placement_work::RANGE_SAMPLES.set(placement_work::RANGE_SAMPLES.get() + 1);
                (lo.min(h), hi.max(h))
            })
    }

    /// The tile in up to 4 × 4 squares of whole lattice cells, partitioning it exactly: their
    /// bounds are the tile's own edges and the same shared values between neighbours.
    pub(crate) fn parts(&self) -> Vec<TilePart> {
        let cells = self.samples - 1;
        let per_side = [4, 2, 1]
            .into_iter()
            .find(|s| cells.is_multiple_of(*s))
            .unwrap_or(1);
        let step = cells / per_side;
        let grid = self.coverage_grid();
        let fine_step = step * grid.subdivisions;
        let n = self.samples as usize;
        let edge = |k: u32| {
            if k == per_side {
                self.size
            } else {
                (k * step) as f32 * self.spacing()
            }
        };
        let mut parts = Vec::with_capacity((per_side * per_side) as usize);
        for j in 0..per_side {
            for i in 0..per_side {
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                let (mut cov, mut scatter) = ([0u8; MAX_GRASS_SPECIES], [0u8; 4]);
                for r in (j * step)..=((j + 1) * step) {
                    for c in (i * step)..=((i + 1) * step) {
                        let k = r as usize * n + c as usize;
                        lo = lo.min(self.heights[k]);
                        hi = hi.max(self.heights[k]);
                        if let Some(v) = self.scatter.get(k) {
                            for s in 0..4 {
                                scatter[s] = scatter[s].max(v[s]);
                            }
                        }
                    }
                }
                for r in (j * fine_step)..=((j + 1) * fine_step) {
                    for c in (i * fine_step)..=((i + 1) * fine_step) {
                        let k = (r * grid.samples + c) as usize;
                        for s in 0..4 {
                            cov[s] = cov[s].max(self.coverage[k][s]);
                            if let Some(v) = self.coverage_1.get(k) {
                                cov[SPECIES_PER_SET + s] = cov[SPECIES_PER_SET + s].max(v[s]);
                            }
                        }
                    }
                }
                parts.push(TilePart {
                    min: self.origin + Vec2::new(edge(i), edge(j)),
                    max: self.origin + Vec2::new(edge(i + 1), edge(j + 1)),
                    heights: (lo, hi),
                    max_coverage: cov,
                    max_scatter: scatter,
                });
            }
        }
        parts
    }
}

/// How a viewport draws a world's grass: how far, how dense and how many blades at most.
/// [`GrassView::HIGH`] by default; the quality profiles pick theirs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassView {
    /// Beyond this distance (m) no blade is drawn; blades shrink into the ground over its last
    /// quarter, so the terrain's colour ([`GrassSpecies::ground_color`]) takes over.
    pub distance: f32,
    /// Within this distance (m) every candidate blade grows; beyond it the density falls with the
    /// square of the distance (about the same blades per pixel), the blades widening to keep the
    /// coverage.
    pub near: f32,
    /// The share of the blades kept everywhere, 0 to 1 (a cheaper profile); the blades widen by
    /// its inverse square root.
    pub density: f32,
    /// Up to this distance (m) blades have 7 segments (15 vertices), beyond it 3 (7 vertices);
    /// the near blades fold into the far shape over the last quarter, so the switch does not show.
    pub lod_distance: f32,
    /// The most blades drawn per frame, near and far each: the size of the viewport's blade
    /// buffers (32 bytes a blade). A list that would hold more thins evenly (#365), as a lower
    /// [`density`](Self::density) would: it keeps the same share of its blades everywhere, those
    /// of lowest rank against their threshold (the distance's thinning's order), and widens them
    /// by the share's inverse square root, so the field covers the ground as before with fewer,
    /// wider blades, within about 1 to 4 % of the cap. The share is fit to the frame before's
    /// blades, and a list that still runs out of room is placed again at once at its own frame's
    /// share, so a still view keeps the same blades frame after frame and no frame drops blades
    /// in the order they happened to be placed. Within the cap nothing is thinned.
    /// [`Renderer::read_grass_counts`](crate::renderer::Renderer::read_grass_counts) reads the
    /// shares back.
    pub max_blades: u32,
    /// The share of the scattered plants kept everywhere (#368, [`ScatterSpecies`]), 0 to 1: a
    /// cheaper profile keeps fewer, as a lower [`ScatterSpecies::density`] would.
    pub scatter_density: f32,
    /// The most scattered plants' instances drawn per frame (#368): one per part of the level a
    /// plant is drawn at, twice that while it cross-fades between levels (128 bytes each, and 4
    /// per draw list). Over it the plants thin evenly, as the blades do over
    /// [`max_blades`](Self::max_blades): every species keeps the same share, those of lowest rank
    /// against their threshold, a share fit to the frame before's and placed again at once when
    /// it still runs out of room.
    pub max_scatter: u32,
    /// The side (m) of the square around the eye in which grass reacts to the world's
    /// interactors (#590, [`GrassInteractor`]): the trample map's window. Beyond it blades stand.
    pub trample_extent: f32,
    /// The trample map's texels per side (its resolution: `trample_extent / trample_texels`
    /// metres a texel; 8 bytes each). Allocated only while something tramples.
    pub trample_texels: u32,
}

impl GrassView {
    pub const HIGH: Self = Self {
        distance: 120.0,
        near: 12.0,
        density: 1.0,
        lod_distance: 24.0,
        max_blades: 400_000,
        scatter_density: 1.0,
        max_scatter: 32_768,
        trample_extent: 64.0,
        trample_texels: 256,
    };
    pub const MEDIUM: Self = Self {
        distance: 90.0,
        near: 9.0,
        density: 0.7,
        lod_distance: 16.0,
        max_blades: 250_000,
        scatter_density: 0.7,
        max_scatter: 16_384,
        trample_extent: 48.0,
        trample_texels: 160,
    };
    pub const LOW: Self = Self {
        distance: 60.0,
        near: 6.0,
        density: 0.45,
        lod_distance: 10.0,
        max_blades: 120_000,
        scatter_density: 0.45,
        max_scatter: 8_192,
        trample_extent: 32.0,
        trample_texels: 96,
    };
}

impl Default for GrassView {
    fn default() -> Self {
        Self::HIGH
    }
}

/// The share of candidate blades `view` keeps at `distance` metres from the eye (before
/// coverage): all within [`GrassView::near`], then falling with the distance squared, faded out
/// over the last quarter of [`GrassView::distance`], times [`GrassView::density`].
pub fn distance_density(view: &GrassView, distance: f32) -> f32 {
    let near = view.near.max(0.01);
    let falloff = if distance > near {
        (near / distance) * (near / distance)
    } else {
        1.0
    };
    let fade = 1.0 - smoothstep(0.75 * view.distance, view.distance, distance);
    falloff * fade * view.density.clamp(0.0, 1.0)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The finest lattice level a threshold of at most `t_max` can keep: levels below it reject
/// every candidate (their ranks exceed 4^-(ℓ+1) ≥ `t_max`). `None` when nothing is kept.
pub fn first_level(t_max: f32) -> Option<u32> {
    if t_max <= 0.0 {
        return None;
    }
    (0..TOP).find(|&l| level_floor(l) <= t_max).or(Some(TOP))
}

/// 4^-(ℓ+1): the lowest rank of level ℓ (0 for the top level).
fn level_floor(level: u32) -> f32 {
    if level >= TOP {
        0.0
    } else {
        1.0 / (1u32 << (2 * (level + 1))) as f32
    }
}

/// A candidate's rank from its level and a uniform number.
pub(crate) fn rank(level: u32, u: f32) -> f32 {
    let top = 1.0 / (1u32 << (2 * level.min(TOP))) as f32;
    if level >= TOP {
        top * u
    } else {
        // (4^-(ℓ+1), 4^-ℓ]: the floor plus three quarters of the level's top, times u.
        top * 0.25 * (1.0 + 3.0 * u)
    }
}

/// How much of a clump's keeping (#340) goes by where in the clump a blade stands rather than by
/// the clump's own rank: 0 keeps whole clumps, ½ grows them from their centres as evenly as it
/// picks them. At most ½ ([`clump_level`] assumes it).
const CLUMP_RADIAL: f32 = 0.45;
/// The width of a kept clump's soft edge, in the share of ground it spans, at half coverage.
const CLUMP_SOFT: f32 = 0.12;

/// Where a point lies in its clump, `d2` its squared distance from the clump's centre in clump
/// cells: the share of the clump's ground nearer its centre, about uniform over the Voronoi cells
/// of the jittered clump lattice (fitted to their nearest-centre distances: within 0.01).
pub(crate) fn clump_depth(d2: f32) -> f32 {
    1.0 - (-(3.18 + 3.73 * d2) * d2).exp()
}

/// The value of `v = (1 − b)·r + b·d` below which a share `cov` of the ground lies, for `r` (a
/// clump's rank) and `d` ([`clump_depth`]) both uniform: the inverse of their trapezoidal
/// distribution.
fn clump_level(cov: f32) -> f32 {
    let (a, b) = (1.0 - CLUMP_RADIAL, CLUMP_RADIAL);
    let corner = 0.5 * b / a;
    if cov <= corner {
        (2.0 * a * b * cov).sqrt()
    } else if cov < 1.0 - corner {
        a * cov + 0.5 * b
    } else {
        1.0 - (2.0 * a * b * (1.0 - cov).max(0.0)).sqrt()
    }
}

/// The share of candidate blades a point keeps for its coverage, before the tuft and the
/// distance (#340): coverage picks clumps, not blades. Each clump has its own rank (`clump_rank`,
/// uniform); a point is kept where its clump's rank and its own [`clump_depth`] fall under the
/// coverage's level, so low coverage grows a few clumps from their centres, at full density with
/// bare ground between, and higher coverage more clumps, grown larger, until they close up. The
/// edge is soft (a ramp `CLUMP_SOFT` wide), and the kept share of the ground stays `cov`.
/// `by_clumps` ([`GrassSpecies::cover_clumping`]) of the share goes by clumps, the rest by single
/// blades evenly: 0 keeps `cov` everywhere, as before #340.
pub(crate) fn clump_cover(cov: f32, clump_rank: f32, d2: f32, by_clumps: f32) -> f32 {
    if cov <= 0.0 || cov >= 1.0 {
        return cov.clamp(0.0, 1.0);
    }
    let v = (1.0 - CLUMP_RADIAL) * clump_rank + CLUMP_RADIAL * clump_depth(d2);
    let soft = CLUMP_SOFT * 4.0 * cov * (1.0 - cov);
    let kept = ((clump_level(cov) - v) / soft.max(1e-6) + 0.5).clamp(0.0, 1.0);
    cov + (kept - cov) * by_clumps
}

/// The level of the lattice cell `(i, j)`: how many times both indices halve, at most the top.
#[cfg(test)]
fn cell_level(cell: IVec2) -> u32 {
    let bits = (cell.x | cell.y) as u32;
    bits.trailing_zeros().min(TOP)
}

/// One kept blade as the placement decides it (the CPU reference of `grass_place.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blade {
    pub species: u32,
    /// The lattice cell of its candidate, on its species' finest level.
    pub cell: IVec2,
    /// Its root on the ground (m).
    pub root: Vec3,
    /// Its rank and the threshold that kept it (`rank ≤ threshold`).
    pub rank: f32,
    pub threshold: f32,
    /// Its full height (m), before it grows in or fades out with distance.
    pub height: f32,
    /// The height it is drawn at this frame (m): grown in as its rank nears the threshold and
    /// shrunk over the far fade.
    pub drawn_height: f32,
    /// The unit direction it faces and leans to, on the ground plane (x, z).
    pub facing: Vec2,
    /// Its lean from vertical (radians).
    pub lean: f32,
    /// Its tone (0 to 1): the brightness and hue its clump, its patch and the field give it;
    /// its own value (0 to 1, uniform: its brightness, and whether it grows broad or dry); the
    /// dryness there (0 to 1).
    pub tone: f32,
    pub blade_value: f32,
    pub dryness: f32,
    /// The canopy it stands in (#341): the share of blades the ground keeps there (the clumps'
    /// share of the coverage times the tuft, before the distance thins it), the height of its
    /// clump's top (m, before it fades out with distance), and how far out in its clump it stands
    /// (its squared distance from the centre in clump cells, at most 1).
    pub cover: f32,
    pub canopy_top: f32,
    pub clump_edge: f32,
}

/// The species' salt for `stream`.
pub(crate) fn species_salt(species: u32, stream: u32) -> u32 {
    species.wrapping_add(1).wrapping_mul(salt::SPECIES) ^ stream
}

use crate::wind::noise as value_noise;

/// The candidate of `cell` (a level-`level` cell of `species`) and whether it is kept on `tile`
/// for an eye `distance`-weighted by `view`; the reference of `grass_place.wgsl`'s `candidate`.
fn candidate(
    grid: CoverageGrid<'_>,
    s: &GrassSpecies,
    species: u32,
    cell: IVec2,
    level: u32,
    view: &GrassView,
    eye: Vec3,
) -> Option<Blade> {
    #[cfg(test)]
    placement_work::CANDIDATES.set(placement_work::CANDIDATES.get() + 1);
    let tile = grid.tile;
    let c = s.cell();
    let block = (1u32 << level) as f32;
    let u = hash3(cell, species_salt(species, salt::CANDIDATE));
    let p = Vec2::new(
        (cell.x as f32 + u.x * block) * c,
        (cell.y as f32 + u.y * block) * c,
    );
    let end = tile.origin + Vec2::splat(tile.size);
    if p.x < tile.origin.x || p.y < tile.origin.y || p.x >= end.x || p.y >= end.y {
        return None;
    }
    #[cfg(test)]
    placement_work::IN_TILE.set(placement_work::IN_TILE.get() + 1);
    let at = tile.locate(p);
    let cov = at.on_coverage(grid).coverage(species);
    if cov <= 0.0 {
        return None;
    }
    // Noise breaks up the coverage's transitions (clearings, soil) without moving full or
    // empty ground.
    let edge = value_noise(p / 1.3, species_salt(species, salt::EDGE));
    let cov = ((cov - 0.5) * (1.0 + 2.0 * s.edge_noise) + 0.5 + s.edge_noise * (edge - 0.5))
        .clamp(0.0, 1.0);
    // The clump: the nearest of the 3 × 3 jittered centres around the clump cell.
    let q = p / s.clump_size;
    let qc = IVec2::new(q.x.floor() as i32, q.y.floor() as i32);
    let mut best = (f32::MAX, IVec2::ZERO, Vec2::ZERO);
    for dz in -1..=1 {
        for dx in -1..=1 {
            let k = qc + IVec2::new(dx, dz);
            let h = hash3(k, species_salt(species, salt::CLUMP));
            let centre = Vec2::new(k.x as f32 + h.x, k.y as f32 + h.y);
            let d = (q - centre).length_squared();
            if d < best.0 {
                best = (d, k, centre);
            }
        }
    }
    let (d2, clump, centre) = best;
    // 0 at the clump's centre, about 1 at its edge.
    let edge_share = d2.min(1.0);
    let t = hash3(clump, species_salt(species, salt::CLUMP_TRAITS));
    let cover = clump_cover(cov, t.z, d2, s.cover_clumping.clamp(0.0, 1.0));
    let tuft = 1.0 - 0.5 * s.clumping * edge_share;
    let root = Vec3::new(p.x, at.height(), p.y);
    let eye_distance = (root - eye).length();
    let threshold = cover * tuft * distance_density(view, eye_distance);
    let g = rank(level, u.z);
    if g > threshold {
        return None;
    }
    let b = hash3(cell, species_salt(species, salt::BLADE));
    let height_share = b.x + (t.x - b.x) * s.clumping;
    let profile = 1.0 - 0.45 * s.clumping * edge_share;
    // Patches of taller and shorter grass a few metres across.
    let patch = value_noise(p / 5.5, species_salt(species, salt::PATCH));
    // Clumps differ in height (#341): a clump of high trait is taller as a whole.
    let scale = (1.0 + 0.8 * s.clumping * (t.x - 0.5))
        * (0.55 + 0.45 * cov)
        * (1.0 + s.variation * (patch - 0.5));
    let height = (s.height[0] + (s.height[1] - s.height[0]) * height_share) * profile * scale;
    // The top of its clump's canopy: the blades at the clump's centre, so blades further out
    // and shorter ones stand inside it.
    let canopy_top =
        (s.height[0] + (s.height[1] - s.height[0]) * (0.75 + (t.x - 0.75) * s.clumping)) * scale;
    // This frame's height: grown in as the rank nears the threshold, shrunk over the far fade;
    // blades still under 4 mm are not drawn.
    let fade = 1.0 - smoothstep(0.75 * view.distance, view.distance, eye_distance);
    let grow = smoothstep(0.0, 1.0, (threshold - g) / (0.25 * threshold).max(1e-12));
    let drawn_height = height * grow * (0.35 + 0.65 * fade);
    if drawn_height < 0.004 {
        return None;
    }
    // Facing: the blade's own direction, turned out of its clump.
    let angle = b.y * std::f32::consts::TAU;
    let own = Vec2::new(angle.cos(), angle.sin());
    let out = (q - centre).normalize_or(own);
    let facing = own.lerp(out, 0.7 * s.clumping).normalize_or(own);
    let lean = s.lean * (0.4 + 0.8 * b.z) * (1.0 + 0.6 * s.clumping * edge_share);
    let dryness = value_noise(p / 9.0, species_salt(species, salt::DRY));
    let dryness = smoothstep(0.85 - 0.6 * s.dryness, 1.15 - 0.6 * s.dryness, dryness);
    // Brightness and hue at three scales: the clump, the patch and the field (23 m).
    let field = value_noise(p / 23.0, species_salt(species, salt::FIELD));
    let tone =
        (0.5 + 0.8 * (t.y - 0.5) + 1.2 * (patch - 0.5) + 1.0 * (field - 0.5)).clamp(0.0, 1.0);
    Some(Blade {
        species,
        cell,
        root,
        rank: g,
        threshold,
        height,
        drawn_height,
        facing,
        lean,
        tone,
        blade_value: b.x,
        dryness,
        cover: cover * tuft,
        canopy_top,
        clump_edge: edge_share,
    })
}

/// The jobs a square `[min, max)` needs for `species`: per level from the first one its nearest
/// point (`nearest` metres from the eye) keeps, the blocks of that level that touch it.
pub(crate) fn tile_levels(
    min: Vec2,
    max: Vec2,
    s: &GrassSpecies,
    view: &GrassView,
    nearest: f32,
) -> Vec<LevelBlocks> {
    match first_level(distance_density(view, nearest)) {
        Some(first) => level_blocks(min, max, s.cell(), first),
        None => Vec::new(),
    }
}

/// The blocks of each level from `first` that touch a square `[min, max)` of a lattice of
/// `cell`-metre cells.
pub(crate) fn level_blocks(min: Vec2, max: Vec2, cell: f32, first: u32) -> Vec<LevelBlocks> {
    let c = f64::from(cell);
    let cells = |a: f32| (f64::from(a) / c).floor() as i64;
    let (cx0, cz0) = (cells(min.x), cells(min.y));
    let (cx1, cz1) = (cells(max.x), cells(max.y));
    (first..LEVELS)
        .map(|level| {
            let (bx0, bz0) = (cx0 >> level, cz0 >> level);
            LevelBlocks {
                level,
                start: IVec2::new(bx0 as i32, bz0 as i32),
                count: [
                    ((cx1 >> level) - bx0 + 1) as u32,
                    ((cz1 >> level) - bz0 + 1) as u32,
                ],
            }
        })
        .collect()
}

/// The blocks of one level that touch a tile: `count` blocks along x and z from block `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelBlocks {
    pub level: u32,
    pub start: IVec2,
    pub count: [u32; 2],
}

impl LevelBlocks {
    /// The cell of candidate `k` (x fastest), or `None` when that block's corner is of a higher
    /// level (its candidate belongs to the next level's blocks).
    pub fn cell(&self, k: u32) -> Option<IVec2> {
        let b = self.start + IVec2::new((k % self.count[0]) as i32, (k / self.count[0]) as i32);
        if self.level < TOP && b.x & 1 == 0 && b.y & 1 == 0 {
            return None;
        }
        Some(b << self.level)
    }

    pub fn candidates(&self) -> u32 {
        self.count[0] * self.count[1]
    }
}

/// The nearest point of a tile's box (its ground plus `above` metres) to `eye`.
pub(crate) fn nearest_distance(origin: Vec2, size: f32, y: (f32, f32), eye: Vec3) -> f32 {
    let min = Vec3::new(origin.x, y.0, origin.y);
    let max = Vec3::new(origin.x + size, y.1, origin.y + size);
    (eye.clamp(min, max) - eye).length()
}

/// Every blade of `tile` that `view` keeps with the eye at `eye`, ignoring the frustum: the CPU
/// reference of the GPU placement, in candidate order per species and level.
pub fn place(
    tile: &GrassTile,
    species: &[GrassSpecies],
    view: &GrassView,
    eye: Vec3,
) -> Vec<Blade> {
    tile.validate();
    if species.is_empty() {
        return Vec::new();
    }
    let (lo, hi) = tile.height_range();
    let grid = tile.coverage_grid();
    let mut blades = Vec::new();
    for (k, s) in species.iter().enumerate().take(MAX_GRASS_SPECIES) {
        let tall = s.height[1];
        let nearest = nearest_distance(tile.origin, tile.size, (lo, hi + tall), eye);
        let end = tile.origin + Vec2::splat(tile.size);
        for job in tile_levels(tile.origin, end, s, view, nearest) {
            for i in 0..job.candidates() {
                let Some(cell) = job.cell(i) else { continue };
                if let Some(blade) = candidate(grid, s, k as u32, cell, job.level, view, eye) {
                    blades.push(blade);
                }
            }
        }
    }
    blades
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(origin: Vec2, size: f32, spacing: f32) -> GrassTile {
        let samples = (size / spacing).round() as u32 + 1;
        let mut heights = Vec::new();
        let mut coverage = Vec::new();
        for r in 0..samples {
            for c in 0..samples {
                let p = origin + Vec2::new(c as f32, r as f32) * spacing;
                heights.push(0.3 * (p.x * 0.11).sin() + 0.2 * (p.y * 0.07).cos());
                // A clearing in the middle, full grass around it.
                let d = (p - Vec2::new(16.0, 16.0)).length();
                let cov = ((d - 4.0) / 6.0).clamp(0.0, 1.0);
                coverage.push([(cov * 255.0) as u8, ((1.0 - cov) * 255.0) as u8, 0, 0]);
            }
        }
        GrassTile {
            origin,
            size,
            samples,
            heights,
            coverage,
            coverage_1: Vec::new(),
            scatter: Vec::new(),
            split: TileSplit::MainDiagonal,
        }
    }

    #[test]
    fn interior_coverage_survives_culling_on_both_grids() {
        let mut ground = tile(Vec2::ZERO, 4.0, 2.0);
        ground.scatter = vec![[127; 4]; 9];
        let p = Vec2::new(1.0, 1.0);
        let height = ground.height_at(p);
        let normal = ground.normal_at(p);
        ground.coverage = vec![[0; 4]; 17 * 17];
        ground.coverage_1 = ground.coverage.clone();
        ground.coverage_1[4 * 17 + 4][0] = 255;
        ground.coverage[4 * 17 + 8][1] = 200;
        ground.validate();
        let parts = ground.parts();
        assert_eq!(
            parts.iter().map(|p| p.max_coverage[4]).collect::<Vec<_>>(),
            [255, 0, 0, 0]
        );
        assert_eq!(
            parts.iter().map(|p| p.max_coverage[1]).collect::<Vec<_>>(),
            [200, 200, 0, 0]
        );
        assert_eq!(ground.coverage_at(p)[4], 1.0);
        assert_eq!(ground.height_at(p), height);
        assert_eq!(ground.normal_at(p), normal);
        assert_eq!(ground.scatter_at(p), Vec4::splat(127.0 / 255.0));
    }

    #[test]
    fn reject_malformed_or_misaligned_coverage() {
        let mut ground = tile(Vec2::ZERO, 4.0, 2.0);
        for count in [0, 10, 16] {
            ground.coverage = vec![[0; 4]; count];
            assert!(std::panic::catch_unwind(|| ground.validate()).is_err());
        }
        ground.coverage = vec![[0; 4]; 25];
        ground.coverage_1 = vec![[0; 4]; 9];
        assert!(std::panic::catch_unwind(|| ground.validate()).is_err());
        ground.coverage_1.clear();
        ground.scatter = ground.coverage.clone();
        assert!(std::panic::catch_unwind(|| ground.validate()).is_err());
    }

    #[test]
    fn ranks_keep_exactly_the_threshold_share() {
        // Per level, the share of all candidates is 3/4 · 4^-ℓ (the top level 4^-ℓ); the share
        // with rank ≤ t is t for every t.
        let n = 200_000;
        for &t in &[1.0, 0.6, 0.25, 0.1, 0.03, 0.01, 0.002] {
            let mut kept = 0;
            for i in 0..n {
                let cell = IVec2::new(i % 1000, i / 1000);
                let u = hash3(cell, 7).z;
                if rank(cell_level(cell), u) <= t {
                    kept += 1;
                }
            }
            let share = kept as f32 / n as f32;
            assert!((share - t).abs() < 0.01 + 0.05 * t, "t {t}: kept {share}");
        }
    }

    #[test]
    fn skipped_levels_keep_nothing() {
        for &t in &[1.0, 0.3, 0.25, 0.2, 0.06, 0.0625, 0.01, 0.003, 0.0001] {
            let first = first_level(t).unwrap();
            for level in 0..first {
                // The lowest rank of a skipped level is above the threshold.
                assert!(rank(level, 0.0) > t, "t {t}: level {level} could keep");
            }
        }
        assert_eq!(first_level(0.0), None);
    }

    /// The culling bounds stand on `GrassSpecies::tallest`: no blade grows taller, and the tall
    /// clumps (#341) do grow past `height[1]`, which the bounds once stopped at.
    #[test]
    fn no_blade_outgrows_its_species_tallest() {
        let view = GrassView::HIGH;
        let eye = Vec3::new(16.0, 1.7, 16.0);
        for species in [
            GrassSpecies::MEADOW,
            GrassSpecies::SHORT,
            GrassSpecies::TALL_DRY,
        ] {
            let mut ground = tile(Vec2::ZERO, 32.0, 1.0);
            ground.coverage.fill([255, 0, 0, 0]);
            let blades = place(&ground, &[species], &view, eye);
            let highest = blades.iter().map(|b| b.height).fold(0.0, f32::max);
            assert!(highest <= species.tallest(), "{highest} m");
            assert!(highest > species.height[1], "{highest} m");
            assert!(highest > 0.85 * species.tallest(), "{highest} m");
        }
    }

    #[test]
    fn tiles_do_not_change_the_blades() {
        let view = GrassView::HIGH;
        let species = [GrassSpecies::MEADOW, GrassSpecies::SHORT];
        let eye = Vec3::new(3.0, 1.7, -2.0);
        let whole = place(&tile(Vec2::ZERO, 32.0, 1.0), &species, &view, eye);
        let mut parts = Vec::new();
        for (x, z) in [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0), (16.0, 16.0)] {
            parts.extend(place(
                &tile(Vec2::new(x, z), 16.0, 1.0),
                &species,
                &view,
                eye,
            ));
        }
        let key = |b: &Blade| (b.species, b.cell.x, b.cell.y);
        let mut a: Vec<_> = whole.iter().map(|b| (key(b), b.root.to_array())).collect();
        let mut b: Vec<_> = parts.iter().map(|b| (key(b), b.root.to_array())).collect();
        a.sort_by_key(|x| x.0);
        b.sort_by_key(|x| x.0);
        assert!(a.len() > 10_000, "{} blades", a.len());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.0, y.0);
            for k in 0..3 {
                assert!((x.1[k] - y.1[k]).abs() < 1e-4, "{x:?} {y:?}");
            }
        }
    }

    #[test]
    fn farther_ground_keeps_a_subset() {
        let view = GrassView::HIGH;
        let species = [GrassSpecies::MEADOW];
        let t = tile(Vec2::new(32.0, 0.0), 32.0, 1.0);
        let near = place(&t, &species, &view, Vec3::new(20.0, 1.7, 16.0));
        let far = place(&t, &species, &view, Vec3::new(-10.0, 1.7, 16.0));
        assert!(far.len() < near.len() / 2, "{} {}", far.len(), near.len());
        let near_cells: std::collections::HashSet<_> = near.iter().map(|b| b.cell).collect();
        assert!(far.iter().all(|b| near_cells.contains(&b.cell)));
    }

    /// A flat 24 m tile of one coverage everywhere.
    fn uniform(coverage: f32) -> GrassTile {
        let samples = 25;
        GrassTile {
            origin: Vec2::ZERO,
            size: 24.0,
            samples,
            heights: vec![0.0; (samples * samples) as usize],
            coverage: vec![
                [(coverage * 255.0).round() as u8, 0, 0, 0];
                (samples * samples) as usize
            ],
            coverage_1: Vec::new(),
            scatter: Vec::new(),
            split: TileSplit::MainDiagonal,
        }
    }

    #[test]
    fn low_coverage_grows_whole_clumps_at_the_same_share() {
        // Edge noise off, so the coverage is the share of the ground (#340); the whole tile
        // within the view's full density.
        let species = [GrassSpecies {
            edge_noise: 0.0,
            ..GrassSpecies::MEADOW
        }];
        let view = GrassView {
            near: 60.0,
            ..GrassView::HIGH
        };
        let eye = Vec3::new(12.0, 1.7, 12.0);
        let full = place(&uniform(1.0), &species, &view, eye);
        // Neighbours within 12 cm of each blade, on average: a measure of the density blades
        // stand at.
        let crowding = |blades: &[Blade]| {
            let mut cells: std::collections::HashMap<(i32, i32), Vec<Vec2>> = Default::default();
            let at = |b: &Blade| Vec2::new(b.root.x, b.root.z);
            for b in blades {
                let p = at(b);
                cells
                    .entry(((p.x / 0.12).floor() as i32, (p.y / 0.12).floor() as i32))
                    .or_default()
                    .push(p);
            }
            let mut sum = 0usize;
            for b in blades {
                let p = at(b);
                let (cx, cz) = ((p.x / 0.12).floor() as i32, (p.y / 0.12).floor() as i32);
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(c) = cells.get(&(cx + dx, cz + dz)) {
                            sum += c.iter().filter(|q| (**q - p).length() < 0.12).count();
                        }
                    }
                }
            }
            // Less the blade itself.
            sum as f32 / blades.len() as f32 - 1.0
        };
        let dense = crowding(&full);
        for coverage in [0.15, 0.3, 0.5, 0.7] {
            let blades = place(&uniform(coverage), &species, &view, eye);
            let share = blades.len() as f32 / full.len() as f32;
            // The same share of the blades as of the ground (kept clumps favour their centres,
            // where the tuft is densest: a few per cent more).
            assert!(
                share > 0.92 * coverage && share < 1.12 * coverage,
                "coverage {coverage}: {share} of the blades"
            );
            // Each blade stands as crowded as at full coverage, not thinned out with it.
            let crowded = crowding(&blades) / dense;
            assert!(crowded > 0.6, "coverage {coverage}: crowding {crowded}");
        }
    }

    #[test]
    fn no_cover_clumping_thins_evenly_however_much_blades_clump() {
        // `cover_clumping` 0 thins as before #340: every square metre keeps the coverage's share
        // of the blades it holds at full coverage, whatever `clumping` does to the blades; whole
        // clumps (1) keep the same share overall, gathered over bare ground.
        let view = GrassView {
            near: 60.0,
            ..GrassView::HIGH
        };
        let eye = Vec3::new(12.0, 1.7, 12.0);
        let coverage = 0.3;
        let per_metre = |blades: &[Blade]| {
            let mut n = vec![0u32; 24 * 24];
            for b in blades {
                let (x, z) = (b.root.x.floor() as usize, b.root.z.floor() as usize);
                n[z.min(23) * 24 + x.min(23)] += 1;
            }
            n
        };
        // The kept share over all squares, and its spread between them (the coefficient of
        // variation of the squares' shares).
        let thinning = |s: GrassSpecies| {
            let species = [GrassSpecies {
                edge_noise: 0.0,
                ..s
            }];
            let full = per_metre(&place(&uniform(1.0), &species, &view, eye));
            let kept = per_metre(&place(&uniform(coverage), &species, &view, eye));
            let shares: Vec<f32> = kept
                .iter()
                .zip(&full)
                .map(|(&k, &f)| k as f32 / f as f32)
                .collect();
            let mean = shares.iter().sum::<f32>() / shares.len() as f32;
            let variance =
                shares.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / shares.len() as f32;
            let share = kept.iter().sum::<u32>() as f32 / full.iter().sum::<u32>() as f32;
            (share, variance.sqrt() / mean)
        };
        let coverage = (coverage * 255.0f32).round() / 255.0;
        for clumping in [0.0, 0.6, 1.0] {
            let (share, spread) = thinning(GrassSpecies {
                clumping,
                cover_clumping: 0.0,
                ..GrassSpecies::MEADOW
            });
            assert!(
                (share - coverage).abs() < 0.015,
                "clumping {clumping}: share {share}"
            );
            assert!(spread < 0.1, "clumping {clumping}: spread {spread}");
        }
        let (share, spread) = thinning(GrassSpecies {
            cover_clumping: 1.0,
            ..GrassSpecies::MEADOW
        });
        assert!(
            (share - coverage).abs() < 0.03,
            "whole clumps: share {share}"
        );
        assert!(spread > 0.3, "whole clumps: spread {spread}");
    }

    #[test]
    fn clump_cover_keeps_the_coverage_share() {
        // Over clumps of uniform rank and points of uniform depth in them, the kept share is the
        // coverage, at every coverage and however much a species clumps.
        let n = 400;
        for by_clumps in [0.0, 0.3, 0.6, 1.0] {
            for coverage in [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 1.0] {
                let mut sum = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        let depth = (j as f32 + 0.5) / n as f32;
                        // The squared distance at which `clump_depth` is `depth`.
                        let (mut lo, mut hi) = (0.0f32, 4.0f32);
                        for _ in 0..40 {
                            let mid = 0.5 * (lo + hi);
                            if clump_depth(mid) < depth {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        sum += clump_cover(coverage, (i as f32 + 0.5) / n as f32, lo, by_clumps);
                    }
                }
                let share = sum / (n * n) as f32;
                assert!(
                    (share - coverage).abs() < 0.01,
                    "by clumps {by_clumps}, coverage {coverage}: {share}"
                );
            }
        }
        // Nothing grows without coverage, and full coverage keeps everything.
        assert_eq!(clump_cover(0.0, 0.0, 0.0, 1.0), 0.0);
        assert_eq!(clump_cover(1.0, 0.99, 0.9, 1.0), 1.0);
    }

    #[test]
    fn lawn_is_short_even_and_fresh() {
        // #591: a mown lawn's blades stand 4–8 cm and even, its ground colour is its green alone
        // (no dry share), and no blade is dry or broad.
        let lawn = GrassSpecies::LAWN;
        assert_eq!(lawn.cover_clumping, 0.0);
        assert_eq!((lawn.dryness, lawn.broad_blades), (0.0, 0.0));
        assert!(lawn.tallest() < 0.1, "{}", lawn.tallest());
        let green = lawn.root_color.lerp(lawn.tip_color, 0.72) * (1.0 - 0.25 * lawn.root_occlusion);
        assert!(lawn.ground_color().abs_diff_eq(green, 1e-6));
        assert!(lawn.ground_color().y > 2.0 * lawn.ground_color().x);
        let view = GrassView {
            near: 100.0,
            distance: 200.0,
            ..GrassView::HIGH
        };
        let eye = Vec3::new(12.0, 1.7, 12.0);
        let spread = |s: &GrassSpecies| {
            let blades = place(&uniform(1.0), &[*s], &view, eye);
            let h: Vec<f32> = blades.iter().map(|b| b.height).collect();
            let mean = h.iter().sum::<f32>() / h.len() as f32;
            let sd = (h.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / h.len() as f32).sqrt();
            (blades, mean, sd / mean)
        };
        let (blades, mean, lawn_spread) = spread(&lawn);
        assert!((0.04..0.08).contains(&mean), "{mean} m");
        assert!(blades.iter().all(|b| b.height < 0.1));
        // Evener than a meadow: about the spread of blades picked evenly from 4 to 8 cm (0.19),
        // little clump or patch variation on top.
        let (_, _, meadow_spread) = spread(&GrassSpecies::MEADOW);
        assert!(lawn_spread < 0.21, "{lawn_spread}");
        assert!(
            lawn_spread < 0.6 * meadow_spread,
            "{lawn_spread} {meadow_spread}"
        );
        // Partial coverage thins it evenly: no tufts with bare ground between.
        let half = place(&uniform(0.5), &[lawn], &view, eye);
        let per_metre = |b: &[Blade]| {
            let mut cells = [0u32; 24 * 24];
            for b in b {
                cells[(b.root.z as usize).min(23) * 24 + (b.root.x as usize).min(23)] += 1;
            }
            cells
        };
        let (full, kept) = (per_metre(&blades), per_metre(&half));
        let shares: Vec<f32> = (0..24 * 24)
            .filter(|&k| full[k] > 0)
            .map(|k| kept[k] as f32 / full[k] as f32)
            .collect();
        let bare = shares.iter().filter(|&&s| s < 0.2).count();
        assert!(
            bare * 50 < shares.len(),
            "{bare} of {} square metres bare",
            shares.len()
        );
    }

    #[test]
    fn species_four_to_seven_grow_from_the_second_set() {
        // #591: species 4 to 7 read `coverage_1`; without it they grow nowhere, and species 0 to
        // 3 keep exactly their blades either way.
        let view = GrassView::HIGH;
        let eye = Vec3::new(16.0, 1.7, 16.0);
        let species = [
            GrassSpecies::MEADOW,
            GrassSpecies::SHORT,
            GrassSpecies::TALL_DRY,
            GrassSpecies::SHORT,
            GrassSpecies::LAWN,
            GrassSpecies::MEADOW,
        ];
        let mut ground = tile(Vec2::ZERO, 32.0, 1.0);
        let before = place(&ground, &species, &view, eye);
        assert!(before.iter().all(|b| b.species < 4));
        let n = ground.samples as usize;
        ground.coverage_1 = (0..n * n)
            .map(|k| [if k % n < n / 2 { 255 } else { 0 }, 0, 0, 0])
            .collect();
        let after = place(&ground, &species, &view, eye);
        let (low, high): (Vec<&Blade>, Vec<&Blade>) = after.iter().partition(|b| b.species < 4);
        assert_eq!(low.len(), before.len());
        assert!(low.iter().zip(&before).all(|(a, b)| **a == *b));
        assert!(high.len() > 1_000);
        // Species 4 grows on the west half only; species 5 has no coverage.
        assert!(high.iter().all(|b| b.species == 4 && b.root.x < 16.5));
        let parts = ground.parts();
        assert!(parts.iter().any(|p| p.max_coverage[4] == 255));
        assert!(parts.iter().all(|p| p.max_coverage[5] == 0));
    }

    #[test]
    fn clearings_hold_no_grass_of_the_open_species() {
        let view = GrassView::HIGH;
        let blades = place(
            &tile(Vec2::ZERO, 32.0, 1.0),
            &[GrassSpecies::MEADOW],
            &view,
            Vec3::new(16.0, 1.7, 16.0),
        );
        assert!(
            blades
                .iter()
                .all(|b| (Vec2::new(b.root.x, b.root.z) - Vec2::splat(16.0)).length() > 3.5)
        );
    }

    #[test]
    fn tile_words_are_reused_first_fit_and_merged() {
        let mut store = GrassStore::new();
        let a = store.allocate(10);
        let b = store.allocate(20);
        let c = store.allocate(5);
        assert_eq!((a, b, c, store.data.len()), (0, 10, 30, 35));
        // A freed run takes smaller tiles first fit; its rest stays free.
        store.release((b, 20));
        assert_eq!(store.allocate(15), 10);
        assert_eq!(store.free_ranges, [(25, 5)]);
        // Neighbouring runs merge, and a run at the end shortens the data.
        store.release((a, 10));
        store.release((10, 15));
        assert_eq!(store.free_ranges, [(0, 30)]);
        store.release((c, 5));
        assert!(store.free_ranges.is_empty() && store.data.is_empty());
    }

    #[test]
    fn roots_lie_on_the_triangulated_ground() {
        let mut main = tile(Vec2::ZERO, 8.0, 1.0);
        // A cross term, so the cells twist and the two splits differ inside them.
        for (k, h) in main.heights.iter_mut().enumerate() {
            *h += 0.02 * (k % 9) as f32 * (k / 9) as f32;
        }
        // On a lattice point, and on the diagonal between two.
        assert!((main.height_at(Vec2::new(3.0, 5.0)) - main.heights[5 * 9 + 3]).abs() < 1e-6);
        let mid = 0.5 * (main.heights[2 * 9 + 2] + main.heights[3 * 9 + 3]);
        assert!((main.height_at(Vec2::new(2.5, 2.5)) - mid).abs() < 1e-5);
        // Either split (#308): every point lies on the plane through its triangle's corners.
        let anti = GrassTile {
            split: TileSplit::AntiDiagonal,
            ..main.clone()
        };
        let h = |c: usize, r: usize| Vec3::new(c as f32, main.heights[r * 9 + c], r as f32);
        let on_plane = |[a, b, c]: [Vec3; 3], p: Vec2| {
            let n = (b - a).cross(c - a);
            a.y - (n.x * (p.x - a.x) + n.z * (p.y - a.z)) / n.y
        };
        for k in 0..400 {
            let p = Vec2::new((k % 20) as f32 * 0.37 + 0.05, (k / 20) as f32 * 0.37 + 0.05);
            let (c, r) = (p.x.floor() as usize, p.y.floor() as usize);
            let f = p - p.floor();
            let [a, b, cc, d] = [h(c, r), h(c + 1, r), h(c, r + 1), h(c + 1, r + 1)];
            let main_triangle = if f.x >= f.y { [a, b, d] } else { [a, d, cc] };
            let anti_triangle = if f.x + f.y <= 1.0 {
                [a, b, cc]
            } else {
                [d, cc, b]
            };
            assert!(
                (main.height_at(p) - on_plane(main_triangle, p)).abs() < 1e-5,
                "{p}"
            );
            assert!(
                (anti.height_at(p) - on_plane(anti_triangle, p)).abs() < 1e-5,
                "{p}"
            );
        }
        // The two splits meet on the lattice and part in the cells' middles.
        assert_eq!(
            anti.height_at(Vec2::new(3.0, 5.0)),
            main.height_at(Vec2::new(3.0, 5.0))
        );
        let twisted = (0..64).any(|k| {
            let p = Vec2::new((k % 8) as f32 + 0.5, (k / 8) as f32 + 0.5);
            (anti.height_at(p) - main.height_at(p)).abs() > 1e-4
        });
        assert!(twisted);
    }
}

// ------------------------------------------------------------------------------ GPU storage

/// A [`GrassSpecies`] as `grass_place.wgsl` and `grass.wgsl` read it (`GrassSpecies` there).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SpeciesUniform {
    shape: Vec4,
    heights: Vec4,
    root_color: Vec4,
    tip_color: Vec4,
    dry_color: Vec4,
    surface: Vec4,
    tone: Vec4,
}

impl SpeciesUniform {
    fn new(s: &GrassSpecies) -> Self {
        Self {
            shape: Vec4::new(s.cell(), s.lean, s.curvature.clamp(0.0, 1.0), s.width),
            heights: Vec4::new(
                s.height[0],
                s.height[1].max(s.height[0]),
                s.clump_size.max(0.01),
                s.clumping.clamp(0.0, 1.0),
            ),
            root_color: s.root_color.extend(s.cover_clumping.clamp(0.0, 1.0)),
            tip_color: s.tip_color.extend(0.0),
            dry_color: s.dry_color.extend(0.0),
            surface: Vec4::new(
                s.translucency.clamp(0.0, 1.0),
                s.root_occlusion.clamp(0.0, 1.0),
                s.stiffness.max(0.05),
                s.edge_noise.clamp(0.0, 1.0),
            ),
            tone: Vec4::new(
                s.dryness.clamp(0.0, 1.0),
                s.variation.clamp(0.0, 1.0),
                s.perceptual_roughness.clamp(0.089, 1.0),
                s.broad_blades.clamp(0.0, 1.0),
            ),
        }
    }
}

/// A tile slot as `grass_place.wgsl` reads it (`GrassTile` there).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TileUniform {
    area: Vec4,
    data: [u32; 4],
    /// x: the first word of its scatter coverage (#368), y: of species 4 to 7's coverage (#591);
    /// `u32::MAX` without. z and w hold coverage samples per side and subdivisions.
    scatter: [u32; 4],
}

/// What the CPU keeps of a tile: enough to cull it and to schedule its jobs.
#[derive(Clone, Debug)]
pub(crate) struct TileMeta {
    pub slot: u32,
    pub origin: Vec2,
    pub size: f32,
    /// Its lowest and highest ground (m).
    pub heights: (f32, f32),
    /// Its squares of up to 4 × 4 (a whole number of lattice cells each), so the placement culls
    /// and thins at that grain.
    pub parts: Vec<TilePart>,
}

/// A square of a tile: `[min, max)` on x and z (m), the ground it spans and its coverage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TilePart {
    pub min: Vec2,
    pub max: Vec2,
    pub heights: (f32, f32),
    pub max_coverage: [u8; MAX_GRASS_SPECIES],
    /// Its highest scatter coverage per channel (#368).
    pub max_scatter: [u8; 4],
}

/// Location of a live tile in the CPU culling rows and in the GPU data buffer.
struct TileAllocation {
    row: usize,
    words: (usize, usize),
}

/// A world's grass species, packed CPU tile rows and GPU tile storage. Each GPU header
/// addresses a height word and optional scatter word per terrain point, plus one word
/// per coverage point for each grass set.
pub(crate) struct GrassStore {
    pub species: Vec<GrassSpecies>,
    pub species_buffer: Option<wgpu::Buffer>,
    /// The scatter species (#368).
    pub scatter: ScatterStore,
    /// Packed CPU culling rows. The GPU tile header stays at its handle's slot.
    tiles: Vec<TileMeta>,
    slots: Slots<TileAllocation>,
    free_ranges: VecDeque<(usize, usize)>,
    headers: Vec<TileUniform>,
    data: Vec<u32>,
    pub header_buffer: Option<wgpu::Buffer>,
    pub data_buffer: Option<wgpu::Buffer>,
    /// Bumped whenever a buffer is replaced, so viewports rebuild their bind groups.
    pub serial: u64,
    /// This frame's interactors (#590, `World::set_grass_interactors`).
    pub interactors: Vec<GrassInteractor>,
}

impl GrassStore {
    pub fn new() -> Self {
        Self {
            species: Vec::new(),
            species_buffer: None,
            scatter: ScatterStore::default(),
            tiles: Vec::new(),
            slots: Slots::new(),
            free_ranges: VecDeque::new(),
            headers: Vec::new(),
            data: Vec::new(),
            header_buffer: None,
            data_buffer: None,
            serial: 0,
            interactors: Vec::new(),
        }
    }

    /// Whether there is anything to draw.
    pub fn is_empty(&self) -> bool {
        (self.species.is_empty() && self.scatter.is_empty()) || self.tiles.is_empty()
    }

    /// The live tiles to cull this frame.
    pub fn tiles(&self) -> &[TileMeta] {
        &self.tiles
    }

    pub fn set_species(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, s: &[GrassSpecies]) {
        assert!(
            s.len() <= MAX_GRASS_SPECIES,
            "a world's grass has at most {MAX_GRASS_SPECIES} species"
        );
        self.species = s.to_vec();
        let mut rows = [SpeciesUniform::default(); MAX_GRASS_SPECIES];
        for (row, species) in rows.iter_mut().zip(s) {
            *row = SpeciesUniform::new(species);
        }
        let buffer = self.species_buffer.get_or_insert_with(|| {
            self.serial += 1;
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass species"),
                size: std::mem::size_of_val(&rows) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&rows));
    }

    pub fn add_tile(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile: &GrassTile,
    ) -> Key {
        tile.validate();
        let n = tile.samples;
        let scattered = !tile.scatter.is_empty();
        let more = !tile.coverage_1.is_empty();
        let grid = tile.coverage_grid();
        let scatter_first = tile.heights.len() + tile.coverage.len();
        let more_first = scatter_first + tile.scatter.len();
        let words = more_first + tile.coverage_1.len();
        let first = self.allocate(words);
        let key = self.slots.insert(TileAllocation {
            row: self.tiles.len(),
            words: (first, words),
        });
        let slot = key.index;
        for (k, h) in tile.heights.iter().enumerate() {
            self.data[first + k] = h.to_bits();
        }
        for (k, c) in tile.coverage.iter().enumerate() {
            self.data[first + tile.heights.len() + k] = u32::from_le_bytes(*c);
        }
        for (k, c) in tile.scatter.iter().enumerate() {
            self.data[first + scatter_first + k] = u32::from_le_bytes(*c);
        }
        for (k, c) in tile.coverage_1.iter().enumerate() {
            self.data[first + more_first + k] = u32::from_le_bytes(*c);
        }
        if self.headers.len() <= slot as usize {
            self.headers
                .resize(slot as usize + 1, TileUniform::default());
        }
        self.headers[slot as usize] = TileUniform {
            area: Vec4::new(tile.origin.x, tile.origin.y, tile.size, tile.spacing()),
            data: [
                n,
                first as u32,
                (first + tile.heights.len()) as u32,
                u32::from(tile.split == TileSplit::AntiDiagonal),
            ],
            scatter: [
                if scattered {
                    (first + scatter_first) as u32
                } else {
                    u32::MAX
                },
                if more {
                    (first + more_first) as u32
                } else {
                    u32::MAX
                },
                grid.samples,
                grid.subdivisions,
            ],
        };
        self.tiles.push(TileMeta {
            slot,
            origin: tile.origin,
            size: tile.size,
            heights: tile.height_range(),
            parts: tile.parts(),
        });
        self.upload(device, queue, slot, first, words);
        key
    }

    /// Remove the CPU row and return its GPU storage if the handle is still live.
    pub fn remove_tile(&mut self, key: Key) {
        if let Some(tile) = self.slots.remove(key) {
            self.tiles.swap_remove(tile.row);
            if let Some(moved) = self.tiles.get(tile.row) {
                self.slots.at_mut(moved.slot).expect("live tile").row = tile.row;
            }
            self.release(tile.words);
        }
    }

    /// The first of `words` free words in `data`: the first free run long enough (first fit),
    /// else past the end. Tiles of a world may have any samples per side (#308).
    fn allocate(&mut self, words: usize) -> usize {
        if let Some(i) = self.free_ranges.iter().position(|&(_, len)| len >= words) {
            let (first, len) = self.free_ranges[i];
            if len == words {
                self.free_ranges.remove(i);
            } else {
                self.free_ranges[i] = (first + words, len - words);
            }
            return first;
        }
        let first = self.data.len();
        self.data.resize(first + words, 0);
        first
    }

    /// Returns a tile's words to the free runs, merged with its neighbours; a run at the end
    /// shortens `data` instead.
    fn release(&mut self, (first, words): (usize, usize)) {
        if words == 0 {
            return;
        }
        let end = first + words;
        if end == self.data.len() {
            let mut keep = first;
            if let Some(&(start, len)) = self.free_ranges.back()
                && start + len == first
            {
                keep = start;
                self.free_ranges.pop_back();
            }
            self.data.truncate(keep);
            return;
        }

        // Streaming out in address order keeps extending the first free run.
        let i = if self
            .free_ranges
            .front()
            .is_some_and(|&(start, len)| start + len == first)
        {
            1
        } else {
            self.free_ranges.partition_point(|&(start, _)| {
                #[cfg(test)]
                storage_work::SEARCH_PROBES.set(storage_work::SEARCH_PROBES.get() + 1);
                start < first
            })
        };
        let right = self
            .free_ranges
            .get(i)
            .copied()
            .filter(|&(start, _)| start == end);
        if i > 0 && self.free_ranges[i - 1].0 + self.free_ranges[i - 1].1 == first {
            self.free_ranges[i - 1].1 += words;
            if let Some((_, len)) = right {
                self.free_ranges[i - 1].1 += len;
                self.free_ranges.remove(i);
            }
        } else if let Some((_, len)) = right {
            self.free_ranges[i] = (first, words + len);
        } else {
            self.free_ranges.insert(i, (first, words));
        }
    }

    /// Writes slot `slot` (its header and `words` data words from `first`), growing the buffers
    /// (and writing them whole) when they are too small.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        first: usize,
        words: usize,
    ) {
        let header_bytes = std::mem::size_of::<TileUniform>() as u64;
        let need_headers = self.headers.len() as u64 * header_bytes;
        let need_data = self.data.len() as u64 * 4;
        let grow = |buffer: &mut Option<wgpu::Buffer>, need: u64, label| {
            if buffer.as_ref().is_some_and(|b| b.size() >= need) {
                return false;
            }
            *buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: need.next_power_of_two().max(256),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            true
        };
        let headers_grown = grow(&mut self.header_buffer, need_headers, "grass tiles");
        let data_grown = grow(&mut self.data_buffer, need_data, "grass tile data");
        let (headers, data) = (
            self.header_buffer.as_ref().expect("grown"),
            self.data_buffer.as_ref().expect("grown"),
        );
        if headers_grown {
            queue.write_buffer(headers, 0, bytemuck::cast_slice(&self.headers));
        } else {
            queue.write_buffer(
                headers,
                u64::from(slot) * header_bytes,
                bytemuck::bytes_of(&self.headers[slot as usize]),
            );
        }
        if data_grown {
            queue.write_buffer(data, 0, bytemuck::cast_slice(&self.data));
        } else {
            queue.write_buffer(
                data,
                first as u64 * 4,
                bytemuck::cast_slice(&self.data[first..first + words]),
            );
        }
        if headers_grown || data_grown {
            self.serial += 1;
        }
    }

    /// GPU bytes held.
    pub fn memory(&self) -> u64 {
        [&self.species_buffer, &self.header_buffer, &self.data_buffer]
            .iter()
            .filter_map(|b| b.as_ref().map(wgpu::Buffer::size))
            .sum::<u64>()
            + self.scatter.memory()
    }

    /// The tallest blade any species can grow (m), for culling bounds.
    pub fn tallest(&self) -> f32 {
        self.species
            .iter()
            .map(GrassSpecies::tallest)
            .fold(0.0, f32::max)
    }

    /// The ground at `p` (x, z) of the first tile holding it (half-open, as blades belong to
    /// tiles): its height on the drawn triangulation and its smooth slope (dy/dx, dy/dz); `None`
    /// where no tile is. What an interactor's crush is measured from (#590).
    pub fn ground_at(&self, p: Vec2) -> Option<(f32, Vec2)> {
        let tile = self
            .tiles
            .iter()
            .find(|t| p.cmpge(t.origin).all() && p.cmplt(t.origin + Vec2::splat(t.size)).all())?;
        let header = &self.headers[tile.slot as usize];
        let n = header.data[0] as usize;
        let spacing = header.area.w;
        let last = (n - 2) as f32;
        let local = (p - tile.origin) / spacing;
        let cell = local.clamp(Vec2::ZERO, Vec2::splat(last)).as_uvec2();
        let f = (local - cell.as_vec2()).clamp(Vec2::ZERO, Vec2::ONE);
        let i = header.data[1] as usize + cell.y as usize * n + cell.x as usize;
        let h = |k: usize| f32::from_bits(self.data[k]);
        let corners = [h(i), h(i + 1), h(i + n), h(i + n + 1)];
        let split = if header.data[3] == 1 {
            TileSplit::AntiDiagonal
        } else {
            TileSplit::MainDiagonal
        };
        Some((
            cell_height(corners, f, split),
            cell_slope(corners, f, spacing),
        ))
    }
}

#[cfg(test)]
#[path = "grass/storage_work.rs"]
mod storage_work;
