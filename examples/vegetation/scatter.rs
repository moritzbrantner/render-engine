//! The after mode's small plants and stones through the grass (#368): asset-tooling's meadow-kit
//! flower patches, its forest-floor kit (ferns, bracken, bluebells, wood anemones, mushrooms,
//! leaf litter) and its river-stones kit (pebble beds and bars, small boulders), scattered by the
//! grass field's compute pass on the valley's three scatter channels (`valley::scatter_channels`:
//! meadow flowers, the woodland floor, stony ground). Each kit level's cut-out cards take the
//! engine's foliage card treatment (translucency, card fade) in a grass-like wind with the kit's
//! own cut-out; stones stay as their kit declares them.

use render_engine::{
    glam::Vec3,
    grass::{ScatterLevel, ScatterSpecies},
    material::{AlphaMode, StandardMaterial},
    wind::FoliageWind,
    world::World,
};
use render_engine_kits::{Dir, Kit, Loader, Model};
use std::path::Path;

/// What a piece is drawn as.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Flowers,
    Floor,
    Stones,
}

/// One scattered piece: its kit and key, what it is, plants per m² at full coverage, the share
/// of its channel it takes, its levels' switch distances.
struct Piece {
    kit: &'static str,
    key: &'static str,
    kind: Kind,
    density: f32,
    coverage: f32,
    switch: [f32; 2],
}

const PIECES: &[Piece] = &[
    // Meadow flowers in drifts, each colour its own: a sixth of the meadow each.
    Piece {
        kit: "greyhaven-meadow",
        key: "greyhaven-meadow.kit.flowers-yellow",
        kind: Kind::Flowers,
        density: 1.6,
        coverage: 0.3,
        switch: [22.0, 60.0],
    },
    Piece {
        kit: "greyhaven-meadow",
        key: "greyhaven-meadow.kit.flowers-white",
        kind: Kind::Flowers,
        density: 1.6,
        coverage: 0.3,
        switch: [22.0, 60.0],
    },
    Piece {
        kit: "greyhaven-meadow",
        key: "greyhaven-meadow.kit.flowers-red",
        kind: Kind::Flowers,
        density: 1.3,
        coverage: 0.2,
        switch: [22.0, 60.0],
    },
    Piece {
        kit: "greyhaven-meadow",
        key: "greyhaven-meadow.kit.flowers-mixed",
        kind: Kind::Flowers,
        density: 1.6,
        coverage: 0.3,
        switch: [22.0, 60.0],
    },
    // The woodland floor.
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.fern",
        kind: Kind::Floor,
        density: 0.6,
        coverage: 0.6,
        switch: [22.0, 55.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.fern-large",
        kind: Kind::Floor,
        density: 0.3,
        coverage: 0.4,
        switch: [22.0, 55.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.bracken",
        kind: Kind::Floor,
        density: 0.25,
        coverage: 0.35,
        switch: [24.0, 55.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.bluebells",
        kind: Kind::Floor,
        density: 0.8,
        coverage: 0.3,
        switch: [20.0, 50.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.wood-anemone",
        kind: Kind::Floor,
        density: 0.8,
        coverage: 0.3,
        switch: [18.0, 45.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.mushrooms",
        kind: Kind::Floor,
        density: 0.5,
        coverage: 0.3,
        switch: [10.0, 25.0],
    },
    Piece {
        kit: "greyhaven-forest-floor",
        key: "greyhaven-forest-floor.kit.leaf-litter",
        kind: Kind::Floor,
        density: 0.5,
        coverage: 0.9,
        switch: [20.0, 45.0],
    },
    // Stony ground.
    Piece {
        kit: "river-stones",
        key: "river-stones.kit.bed-1",
        kind: Kind::Stones,
        density: 0.06,
        coverage: 0.5,
        switch: [25.0, 70.0],
    },
    Piece {
        kit: "river-stones",
        key: "river-stones.kit.bed-2",
        kind: Kind::Stones,
        density: 0.06,
        coverage: 0.5,
        switch: [25.0, 70.0],
    },
    Piece {
        kit: "river-stones",
        key: "river-stones.kit.bar-2",
        kind: Kind::Stones,
        density: 0.05,
        coverage: 0.4,
        switch: [25.0, 70.0],
    },
    Piece {
        kit: "river-stones",
        key: "river-stones.kit.boulder-3",
        kind: Kind::Stones,
        density: 0.03,
        coverage: 0.6,
        switch: [30.0, 80.0],
    },
];

/// A kit piece's material as the scatter draws it: cut-out cards take the engine's foliage card
/// treatment (translucency, card fade, back faces lit alike) in a grass-like wind `height` tall,
/// but keep the cut-out the kit declares (`MASK`): alpha-to-coverage cost the forest-edge pose
/// 0.15 ms more for edges a few pixels long. `None` for stones, drawn as the kit declares.
fn material(m: &StandardMaterial, height: f32) -> Option<StandardMaterial> {
    matches!(
        m.alpha_mode,
        AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage
    )
    .then(|| StandardMaterial {
        alpha_mode: m.alpha_mode,
        ..m.foliage_card(Some(FoliageWind::grass(height)))
    })
}

/// The scatter's species from the kits in `root` (`target/kits`).
pub fn species(world: &mut World, loader: &mut Loader, root: &Path) -> Vec<ScatterSpecies> {
    let mut kits: std::collections::HashMap<&str, Kit<Dir>> = Default::default();
    let mut out = Vec::new();
    for piece in PIECES {
        let kit = kits.entry(piece.kit).or_insert_with(|| {
            Kit::open(Dir(root.join(piece.kit)))
                .unwrap_or_else(|e| panic!("{e} (run `bash scripts/fetch-kits.sh` first)"))
        });
        let models: Vec<Model> = kit
            .lod_variants(piece.key)
            .into_iter()
            .filter(|&v| v != "impostor")
            .take(2)
            .map(|v| {
                loader
                    .model(world, kit, piece.key, v)
                    .unwrap_or_else(|e| panic!("{e}"))
            })
            .collect();
        let height = models[0].max.y.max(0.1);
        let levels = models
            .iter()
            .zip(piece.switch)
            .map(|(model, distance)| ScatterLevel {
                parts: model
                    .parts
                    .iter()
                    .map(|part| {
                        let material = material(&part.standard, height)
                            .map_or(part.material, |m| world.add_material(&m));
                        (part.mesh, material)
                    })
                    .collect(),
                distance,
            })
            .collect();
        let last = *piece.switch.last().expect("two switches");
        let s = match piece.kind {
            Kind::Flowers => ScatterSpecies {
                // Among the meadow's lush clumps (grass species 0), standing out of the grass.
                distance: last,
                near: 30.0,
                scale: [1.0, 1.35],
                ..ScatterSpecies::flowers(levels, piece.density)
            },
            Kind::Floor => ScatterSpecies {
                channel: 1,
                distance: last,
                ..ScatterSpecies::ferns(levels, piece.density)
            },
            Kind::Stones => ScatterSpecies {
                channel: 2,
                distance: last,
                // The kit's pieces bury their own foot.
                sink: 0.0,
                tint: Vec3::splat(0.9),
                ..ScatterSpecies::stones(levels, piece.density)
            },
        };
        out.push(ScatterSpecies {
            coverage: piece.coverage,
            ..s
        });
    }
    out
}
