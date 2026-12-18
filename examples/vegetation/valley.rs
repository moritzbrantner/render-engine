//! The benchmark's ground and ecology (#298): worldgen's synthetic valley (a river between
//! rough hillsides, a forest guide on the western slope, a lake, a road, a rockfield and a cliff
//! band) run through worldgen's own chain (amplify → erode → scatter, worldgen#137) with sun,
//! soil and canopy competition. Generation stays in worldgen (D7); this module only reads its
//! results into engine tiles and meshes.

use glam::{Vec2, Vec3};
use render_engine::{grass::*, mesh::MeshData};
use worldgen_core::{
    AmplifiedTerrain, AmplifySettings, AuthoredConstraints, Band, CanopySettings, ErosionSettings,
    ErosionWorkbench, GrassSpeciesSettings, InputSurface, Placement, ScatterGround,
    ScatterGuideSource, ScatterGuides, ScatterSettings, ScatterWorkbench,
    synthetic::{self, Synthetic},
};

/// Grass tiles are this many metres on a side (the ground lattice's 1 m samples, 33 a side).
pub const TILE: f32 = 32.0;

/// The engine's grass species, in worldgen's `grass.species` order.
pub const SPECIES: [GrassSpecies; 3] = [
    GrassSpecies::MEADOW,
    GrassSpecies::SHORT,
    GrassSpecies::TALL_DRY,
];

/// The benchmark's ecology: worldgen's Greyhaven defaults with a denser forest, broadleaves on
/// deeper soil and conifers on thinner, shrubs in the sun, crowns shading the grass, and the
/// grass split into a sun-loving meadow, a shade-tolerant woodland floor and tall dry grass on
/// sunny thin-soiled slopes.
pub fn settings() -> ScatterSettings {
    let mut s = ScatterSettings {
        // The year's sun from the west and high: the eastern hillside, which faces west, is the
        // sunny dry slope; the western one is the cooler, wooded side.
        sun: [-0.55, 0.8, -0.15],
        ..ScatterSettings::default()
    };
    s.grass.contrast = 0.35;
    s.grass.moisture = Band::new(Some([0.0, 0.08]), None);
    // Grass holds on up to about 40° slopes.
    s.grass.slope = Band::new(None, Some([0.85, 1.3]));
    for layer in &mut s.layers {
        if layer.id == "tree" {
            layer.spacing = 3.0;
        }
        for species in &mut layer.species {
            match (layer.id.as_str(), species.id.as_str()) {
                ("tree", "broadleaf") => {
                    species.density *= 8.0;
                    species.soil = Band::new(Some([0.3, 0.55]), None);
                }
                ("tree", "conifer") => {
                    species.density *= 8.0;
                    species.soil = Band::new(None, Some([0.65, 0.9]));
                }
                ("shrub", _) => species.sun = Band::new(Some([0.3, 0.7]), None),
                _ => {}
            }
        }
    }
    s.grass.canopy = Some(CanopySettings {
        layers: vec!["tree".into()],
        radius: 3.4,
        shade: 0.7,
        edge: 0.6,
    });
    s.grass.species = vec![
        GrassSpeciesSettings {
            sun: Band::new(Some([0.4, 0.8]), None),
            moisture: Band::new(Some([0.05, 0.3]), None),
            ..GrassSpeciesSettings::new("meadow")
        },
        GrassSpeciesSettings {
            weight: 1.2,
            sun: Band::new(None, Some([0.35, 0.9])),
            ..GrassSpeciesSettings::new("woodland")
        },
        GrassSpeciesSettings {
            weight: 0.9,
            sun: Band::new(Some([0.95, 1.25]), None),
            soil: Band::new(None, Some([0.3, 0.6])),
            moisture: Band::new(None, Some([0.25, 0.5])),
            ..GrassSpeciesSettings::new("dry")
        },
    ];
    s
}

/// The valley on a lattice of `columns × rows` samples `step` metres apart from `origin`.
pub struct Valley {
    pub origin: Vec2,
    pub step: f32,
    pub columns: usize,
    pub rows: usize,
    /// Metres.
    pub heights: Vec<f32>,
    pub water: Vec<bool>,
    pub soil: Vec<f32>,
    pub canopy: Vec<f32>,
    /// Coverage of each engine species, `SPECIES` order.
    pub grass: Vec<[u8; 4]>,
    /// The scatter's channels (#368): meadow flowers, the woodland floor, stony ground.
    pub scatter: Vec<[u8; 4]>,
    /// Trees and shrubs (and worldgen's rocks), metres converted at use.
    pub placements: Vec<Placement>,
    /// Wall time of worldgen's chain (ms).
    pub generation_ms: f64,
}

impl Valley {
    pub fn build() -> Self {
        let start = std::time::Instant::now();
        let fixture = synthetic::fixture(Synthetic::Valley);
        let geography = synthetic::import(fixture.clone());
        let source: ScatterGuideSource = serde_json::from_value(fixture).expect("guides");
        let guides = ScatterGuides::from_fixture(source).expect("guides");
        let terrain = AmplifiedTerrain::new(
            geography,
            AmplifySettings::default(),
            AuthoredConstraints::default(),
        )
        .expect("amplified");
        let grid = terrain.generate(terrain.full_rect());
        let eroded = ErosionWorkbench::new(&terrain, &grid, ErosionSettings::default())
            .expect("erosion")
            .bake(InputSurface::Amplified)
            .expect("eroded");
        let ground = ScatterGround::from_eroded(&eroded);
        let scatter = ScatterWorkbench::new(&terrain, ground, guides, settings(), Vec::new())
            .expect("scatter");
        let placements = scatter.generate(scatter.window_rect(), u8::MAX);
        let species = scatter.grass_species();
        let canopy = scatter.canopy_field();
        let ground = scatter.ground();
        let l = ground.lattice;
        let n = l.len();
        let grass: Vec<[u8; 4]> = (0..n)
            .map(|i| {
                let mut c = [0u8; 4];
                for (k, s) in species.iter().enumerate().take(4) {
                    c[k] = s.coverage.coverage[i];
                }
                c
            })
            .collect();
        let soil = scatter.soil_field().to_vec();
        let scatter_cover = scatter_channels(
            l.columns as usize,
            l.rows as usize,
            &grass,
            &canopy,
            &soil,
            &ground.water,
        );
        Self {
            origin: Vec2::new(l.x(0) as f32, l.z(0) as f32) / 100.0,
            step: l.step as f32 / 100.0,
            columns: l.columns as usize,
            rows: l.rows as usize,
            heights: ground.heights.iter().map(|&h| h as f32 / 1000.0).collect(),
            water: ground.water.clone(),
            soil,
            canopy,
            grass,
            scatter: scatter_cover,
            placements,
            generation_ms: start.elapsed().as_secs_f64() * 1e3,
        }
    }

    pub fn size(&self) -> Vec2 {
        Vec2::new((self.columns - 1) as f32, (self.rows - 1) as f32) * self.step
    }

    fn sample(&self, c: i64, r: i64) -> usize {
        let c = c.clamp(0, self.columns as i64 - 1) as usize;
        let r = r.clamp(0, self.rows as i64 - 1) as usize;
        r * self.columns + c
    }

    /// The ground height at `p` (world x, z), on the lattice's triangles (as the grass and the
    /// ground meshes split them).
    pub fn height_at(&self, p: Vec2) -> f32 {
        let local = (p - self.origin) / self.step;
        let (c, r) = (local.x.floor() as i64, local.y.floor() as i64);
        let (fx, fz) = (local.x - c as f32, local.y - r as f32);
        let h = |dc, dr| self.heights[self.sample(c + dc, r + dr)];
        if fx >= fz {
            h(0, 0) + (h(1, 0) - h(0, 0)) * fx + (h(1, 1) - h(1, 0)) * fz
        } else {
            h(0, 0) + (h(1, 1) - h(0, 1)) * fx + (h(0, 1) - h(0, 0)) * fz
        }
    }

    /// Each species' coverage at `p` (0 to 1), bilinear.
    pub fn coverage_at(&self, p: Vec2) -> [f32; 3] {
        let local = (p - self.origin) / self.step;
        let (c, r) = (local.x.floor() as i64, local.y.floor() as i64);
        let (fx, fz) = (local.x - c as f32, local.y - r as f32);
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let v = |dc, dr| f32::from(self.grass[self.sample(c + dc, r + dr)][k]) / 255.0;
            let bottom = v(0, 0) + (v(1, 0) - v(0, 0)) * fx;
            let top = v(0, 1) + (v(1, 1) - v(0, 1)) * fx;
            *o = bottom + (top - bottom) * fz;
        }
        out
    }

    /// The tile whose first sample is lattice sample `(c0, r0)`: heights and coverage, samples
    /// past the window clamped (and bare).
    pub fn tile(&self, c0: usize, r0: usize) -> GrassTile {
        let n = (TILE / self.step).round() as usize + 1;
        let mut heights = Vec::with_capacity(n * n);
        let mut coverage = Vec::with_capacity(n * n);
        let mut scatter = Vec::with_capacity(n * n);
        for r in r0..r0 + n {
            for c in c0..c0 + n {
                let i = self.sample(c as i64, r as i64);
                heights.push(self.heights[i]);
                let inside = c < self.columns && r < self.rows;
                coverage.push(if inside { self.grass[i] } else { [0; 4] });
                scatter.push(if inside { self.scatter[i] } else { [0; 4] });
            }
        }
        GrassTile {
            origin: self.origin + Vec2::new(c0 as f32, r0 as f32) * self.step,
            size: TILE,
            samples: n as u32,
            heights,
            coverage,
            coverage_1: Vec::new(),
            scatter,
            // As `terrain_mesh` triangulates.
            split: TileSplit::MainDiagonal,
        }
    }

    /// The first samples of every tile covering the window.
    pub fn tile_corners(&self) -> Vec<(usize, usize)> {
        let per = (TILE / self.step).round() as usize;
        let mut out = Vec::new();
        for r in (0..self.rows - 1).step_by(per) {
            for c in (0..self.columns - 1).step_by(per) {
                out.push((c, r));
            }
        }
        out
    }

    /// A tile's ground, split as the grass expects, coloured by its soil and what grows on it:
    /// rock grey on thin soil, dark humus on deep, leaf litter under crowns, the grass species'
    /// ground colours by coverage, wet stone under water.
    pub fn ground_mesh(&self, c0: usize, r0: usize) -> MeshData {
        let tile = self.tile(c0, r0);
        let n = tile.samples as usize;
        let ground_colors = SPECIES.map(|species| species.ground_color() * 0.85);
        let mut m = MeshData::default();
        for r in 0..n {
            for c in 0..n {
                let k = r * n + c;
                let i = self.sample((c0 + c) as i64, (r0 + r) as i64);
                let p = tile.origin + Vec2::new(c as f32, r as f32) * self.step;
                m.positions.push(Vec3::new(p.x, tile.heights[k], p.y));
                m.normals.push(tile.normal_at(p));
                let rock = Vec3::new(0.1, 0.092, 0.08);
                let humus = Vec3::new(0.045, 0.034, 0.024);
                let litter = Vec3::new(0.075, 0.05, 0.028);
                let soil = self.soil.get(i).copied().unwrap_or(0.5);
                let mut color = rock.lerp(humus, (soil * 1.6 - 0.3).clamp(0.0, 1.0));
                color = color.lerp(litter, self.canopy.get(i).copied().unwrap_or(0.0));
                for (s, &ground_color) in ground_colors.iter().enumerate() {
                    let w = tile.coverage[k][s] as f32 / 255.0;
                    color = color.lerp(ground_color, w);
                }
                if self.water[i] {
                    color = Vec3::new(0.03, 0.035, 0.03);
                }
                m.colors.push(color.extend(1.0));
            }
        }
        let n = n as u32;
        for r in 0..n - 1 {
            for c in 0..n - 1 {
                let i = r * n + c;
                m.indices.extend([i, i + n + 1, i + 1, i, i + n, i + n + 1]);
            }
        }
        m
    }
}

/// The scatter's coverage (#368), from worldgen's fields on the consumer's side (worldgen's
/// `grass_species` has no scatter species yet, worldgen#173): channel 0 meadow flowers, where the
/// sun-loving meadow grows in the open; channel 1 the woodland floor (ferns, bracken, woodland
/// flowers, mushrooms and litter), under the crowns' shade; channel 2 stony ground, on thin soil
/// and along the water's edge. None in water.
fn scatter_channels(
    columns: usize,
    rows: usize,
    grass: &[[u8; 4]],
    canopy: &[f32],
    soil: &[f32],
    water: &[bool],
) -> Vec<[u8; 4]> {
    let smooth = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // The water's edge: within 3 samples of water.
    let bank = |c: usize, r: usize| {
        let mut nearest = f32::MAX;
        for dr in -3i64..=3 {
            for dc in -3i64..=3 {
                let (cc, rr) = (c as i64 + dc, r as i64 + dr);
                if cc < 0 || rr < 0 || cc >= columns as i64 || rr >= rows as i64 {
                    continue;
                }
                if water[rr as usize * columns + cc as usize] {
                    nearest = nearest.min(((dc * dc + dr * dr) as f32).sqrt());
                }
            }
        }
        (1.0 - nearest / 3.5).clamp(0.0, 1.0)
    };
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    (0..columns * rows)
        .map(|i| {
            if water[i] {
                return [0; 4];
            }
            let shade = canopy.get(i).copied().unwrap_or(0.0);
            let meadow = f32::from(grass[i][0]) / 255.0;
            let flowers = meadow * (1.0 - shade);
            let floor = smooth(0.1, 0.6, shade);
            let thin = smooth(0.3, 0.12, soil.get(i).copied().unwrap_or(0.5));
            let stones = thin.max(bank(i % columns, i / columns));
            [byte(flowers), byte(floor), byte(stones), 0]
        })
        .collect()
}
