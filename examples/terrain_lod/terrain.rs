//! The terrain samples every path of the benchmark draws (#216): a square grid of heights,
//! centred on the origin, `spacing` metres apart. The consumer side owns them (D7); the
//! engine only receives the meshes each path builds from them.

use glam::Vec3;
use std::path::Path;

pub struct Terrain {
    pub name: &'static str,
    /// Cells along a side; the grid has `cells + 1` samples a side.
    pub cells: u32,
    /// Metres between samples.
    pub spacing: f32,
    /// Heights in metres, row-major, `(cells + 1)²`.
    pub heights: Vec<f32>,
    /// Where the samples came from, for the report.
    pub source: String,
}

/// The committed Greyhaven crop (`tests/fixtures/terrain_lod/`): heights in centimetres plus
/// this offset, as 16-bit grey.
const FIXTURE_OFFSET_CM: i32 = 8192;
/// The crop's samples a side: 352 cells of 4 m, 1 408 m (`11 · 2^5` cells, so the cluster
/// hierarchy's quadtree divides it).
const FIXTURE_SAMPLES: u32 = 353;
/// The crop's first column and row in the fixture's window: centred across, one row in.
const FIXTURE_CROP: (u32, u32) = (36, 1);

impl Terrain {
    pub fn side(&self) -> u32 {
        self.cells + 1
    }

    /// World x (or z) of sample 0.
    pub fn origin(&self) -> f32 {
        -0.5 * self.cells as f32 * self.spacing
    }

    pub fn h(&self, x: u32, z: u32) -> f32 {
        self.heights[(z * self.side() + x) as usize]
    }

    pub fn position(&self, x: u32, z: u32) -> Vec3 {
        Vec3::new(
            self.origin() + x as f32 * self.spacing,
            self.h(x, z),
            self.origin() + z as f32 * self.spacing,
        )
    }

    /// The source normal at a sample (central differences, as the cluster builder's): every
    /// path shades a sample alike, so their images differ by geometry alone.
    pub fn normal(&self, x: u32, z: u32) -> Vec3 {
        let n = self.cells;
        let dx = self.h((x + 1).min(n), z) - self.h(x.saturating_sub(1), z);
        let dz = self.h(x, (z + 1).min(n)) - self.h(x, z.saturating_sub(1));
        Vec3::new(-dx, 2.0 * self.spacing, -dz).normalize()
    }

    /// Sample coordinates (fractional) of a world point.
    pub fn to_samples(&self, x: f32, z: f32) -> (f32, f32) {
        (
            (x - self.origin()) / self.spacing,
            (z - self.origin()) / self.spacing,
        )
    }

    /// The highest sample within `radius` metres (a square) of a world point; the cameras keep
    /// above it.
    pub fn ground_below(&self, x: f32, z: f32, radius: f32) -> f32 {
        let (sx, sz) = self.to_samples(x, z);
        let r = radius / self.spacing;
        let clamp = |v: f32| v.clamp(0.0, self.cells as f32) as u32;
        let mut top = f32::NEG_INFINITY;
        for gz in clamp(sz - r)..=clamp(sz + r) {
            for gx in clamp(sx - r)..=clamp(sx + r) {
                top = top.max(self.h(gx, gz));
            }
        }
        top
    }

    /// The synthetic terrain of the virtual geometry example (`virtual_geometry/heightfield.rs`):
    /// 1 024 × 1 024 cells of 0.5 m (512 m, 2.1 M source triangles), its heights five times the
    /// function's (0 to 60 m) as that example scales its instance. Here the scale is in the
    /// samples, so all paths share one identity transform.
    pub fn synthetic() -> Self {
        let (cells, spacing) = (1024u32, 0.5f32);
        let side = cells + 1;
        let heights = (0..side * side)
            .map(|i| {
                5.0 * super::heightfield::height(
                    (i % side) as f32 * spacing,
                    (i / side) as f32 * spacing,
                )
            })
            .collect();
        Self {
            name: "synthetic",
            cells,
            spacing,
            heights,
            source: "examples/virtual_geometry/heightfield.rs, heights × 5".into(),
        }
    }

    /// worldgen's geological valley (worldgen#84, `TerrainSurface::geological_valley`, its
    /// benchmark seed): the final surface's heights over 960 m square across the valley (axis
    /// near x = −120 m, running along z) at 1 024 cells of 0.9375 m, about its `10m` tier's
    /// detail density. The heightfield only: the visual detail mesh's ledges and overhangs
    /// (`generate_valley_detail`) are no heightfield, so no path here can draw them.
    pub fn valley() -> Self {
        use worldgen_core::{TerrainSurface, WorldConfig};
        let surface = TerrainSurface::new(WorldConfig::from_seed_text("geological valley"))
            .geological_valley();
        let (cells, spacing) = (1024u32, 0.9375f32);
        let side = cells + 1;
        let origin = -0.5 * cells as f32 * spacing;
        let heights = (0..side * side)
            .map(|i| {
                surface.height(
                    origin + (i % side) as f32 * spacing,
                    origin + (i / side) as f32 * spacing,
                )
            })
            .collect();
        Self {
            name: "valley",
            cells,
            spacing,
            heights,
            source: "worldgen-core TerrainSurface::geological_valley, seed \"geological valley\" (worldgen 07807c8, #84)".into(),
        }
    }

    /// The committed Greyhaven crop: 353 × 353 samples of the zone's 4 m terrain around Delving
    /// Heights (mmorpg#1393's fixture), heights relative to Greyhaven's reference elevation.
    pub fn greyhaven(dir: &Path) -> Self {
        let image = image::open(dir.join("delving-heights.png"))
            .expect("tests/fixtures/terrain_lod/delving-heights.png")
            .into_luma16();
        assert_eq!(image.dimensions(), (FIXTURE_SAMPLES, FIXTURE_SAMPLES));
        let heights = image
            .pixels()
            .map(|p| (i32::from(p.0[0]) - FIXTURE_OFFSET_CM) as f32 / 100.0)
            .collect();
        Self {
            name: "greyhaven",
            cells: FIXTURE_SAMPLES - 1,
            spacing: 4.0,
            heights,
            source: "tests/fixtures/terrain_lod/delving-heights.png (mmorpg#1393 fixture)".into(),
        }
    }
}

/// Writes the committed Greyhaven crop from mmorpg's geography fixture
/// (`content/greyhaven/authoring/geography_fixture.py --area 'Delving Heights'`, its
/// `fixture.json`): `--import-fixture <fixture.json> <out dir>`.
pub fn import_fixture(fixture: &Path, out: &Path) {
    let text = std::fs::read_to_string(fixture).expect("fixture.json");
    let json: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    let window = &json["window"];
    let columns = window["columns"].as_u64().expect("window.columns") as u32;
    let rows = window["rows"].as_u64().expect("window.rows") as u32;
    assert_eq!(window["step"].as_u64(), Some(400), "4 m samples");
    let heights = json["layers"]["height"].as_array().expect("layers.height");
    let (c0, r0) = FIXTURE_CROP;
    assert!(c0 + FIXTURE_SAMPLES <= columns && r0 + FIXTURE_SAMPLES <= rows);
    let mut pixels = Vec::with_capacity((FIXTURE_SAMPLES * FIXTURE_SAMPLES) as usize);
    for r in 0..FIXTURE_SAMPLES {
        for c in 0..FIXTURE_SAMPLES {
            let cm = heights[((r0 + r) * columns + c0 + c) as usize]
                .as_i64()
                .expect("heights in cm") as i32;
            pixels.push(u16::try_from(cm + FIXTURE_OFFSET_CM).expect("height in range"));
        }
    }
    std::fs::create_dir_all(out).expect("output directory");
    image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
        FIXTURE_SAMPLES,
        FIXTURE_SAMPLES,
        pixels,
    )
    .expect("image size")
    .save(out.join("delving-heights.png"))
    .expect("png");
    let origin = window["origin"].as_array().expect("window.origin");
    let at = |i: usize| origin[i].as_i64().expect("origin cm");
    let meta = serde_json::json!({
        "what": "Greyhaven terrain heights round Delving Heights, cropped from mmorpg's geography fixture (mmorpg#1393) for render-engine#216",
        "encoding": format!("16-bit grey PNG, value = height in cm + {FIXTURE_OFFSET_CM}, relative to Greyhaven's reference elevation (mmorpg content/world/anchors.json)"),
        "samples": [FIXTURE_SAMPLES, FIXTURE_SAMPLES],
        "stepCm": 400,
        "frame": "+x east, +z south (row index), cm; the first sample's zone position below",
        "firstSampleCm": [at(0) + i64::from(c0) * 400, at(1) + i64::from(r0) * 400],
        "cropOfWindow": {"column": c0, "row": r0, "windowColumns": columns, "windowRows": rows},
        "fixtureFingerprint": json["fingerprint"],
        "contentRevision": json["contentRevision"],
        "fixtureCommand": json["provenance"]["command"],
    });
    std::fs::write(
        out.join("delving-heights.json"),
        serde_json::to_string_pretty(&meta).expect("json") + "\n",
    )
    .expect("json file");
}
