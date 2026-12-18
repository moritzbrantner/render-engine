//! Work performed by the two public CPU placement references.
use super::*;
use std::cell::Cell;

thread_local! {
    pub(super) static CANDIDATES: Cell<usize> = const { Cell::new(0) };
    pub(super) static IN_TILE: Cell<usize> = const { Cell::new(0) };
    pub(super) static LOCATIONS: Cell<usize> = const { Cell::new(0) };
    pub(super) static HEIGHTS: Cell<usize> = const { Cell::new(0) };
    pub(super) static RANGE_SAMPLES: Cell<usize> = const { Cell::new(0) };
}

#[derive(Debug, Default, PartialEq)]
struct Work {
    kept: usize,
    candidates: usize,
    in_tile: usize,
    locations: usize,
    heights: usize,
    range_samples: usize,
}

fn placement_work(run: impl FnOnce() -> usize) -> Work {
    for counter in [&CANDIDATES, &IN_TILE, &LOCATIONS, &HEIGHTS, &RANGE_SAMPLES] {
        counter.set(0);
    }
    Work {
        kept: run(),
        candidates: CANDIDATES.get(),
        in_tile: IN_TILE.get(),
        locations: LOCATIONS.get(),
        heights: HEIGHTS.get(),
        range_samples: RANGE_SAMPLES.get(),
    }
}

#[test]
fn native_placement_work() {
    let grass = [GrassSpecies {
        density: 4.0,
        ..GrassSpecies::MEADOW
    }];
    let plants = [ScatterSpecies::flowers(
        vec![ScatterLevel {
            parts: vec![],
            distance: 80.0,
        }],
        4.0,
    )];
    let view = GrassView::HIGH;
    for side in [8, 16, 32] {
        let samples = side + 1;
        let n = (samples * samples) as usize;
        let mut tile = GrassTile {
            origin: Vec2::ZERO,
            size: side as f32,
            samples,
            heights: (0..n).map(|i| (i % 7) as f32 * 0.1).collect(),
            coverage: vec![[255; 4]; n],
            coverage_1: Vec::new(),
            scatter: vec![[255; 4]; n],
            split: TileSplit::AntiDiagonal,
        };
        let eye = Vec3::new(tile.size * 0.5, 1.7, tile.size * 0.5);
        let blades = placement_work(|| place(&tile, &grass, &view, eye).len());
        let flowers = placement_work(|| scatter(&tile, &grass, &plants, &view, eye).len());
        let no_blades = placement_work(|| place(&tile, &[], &view, eye).len());
        let no_species = placement_work(|| scatter(&tile, &grass, &[], &view, eye).len());
        tile.scatter.clear();
        let no_channel = placement_work(|| scatter(&tile, &grass, &plants, &view, eye).len());
        let empty = [no_blades, no_species, no_channel];
        let populated = [blades, flowers];
        crate::work_evidence::record(
            "native-grass-placement",
            serde_json::json!({"square_metres": side * side}),
            serde_json::json!({
                "blade_candidates": populated[0].candidates,
                "plant_candidates": populated[1].candidates,
                "excess_locations": populated.iter().map(|w| w.locations.saturating_sub(w.in_tile)).sum::<usize>(),
                "excess_heights": populated.iter().map(|w| w.heights.saturating_sub(w.in_tile)).sum::<usize>(),
                "empty_candidates": empty.iter().map(|w| w.candidates).sum::<usize>(),
                "empty_range_samples": empty.iter().map(|w| w.range_samples).sum::<usize>(),
            }),
        );
        // On this fully covered ground every in-bounds candidate needs exactly one
        // location and one height, including the ones subsequently rejected by rank.
        for work in populated {
            assert!(work.kept > 0 && work.kept <= work.in_tile && work.in_tile <= work.candidates);
            assert_eq!(work.locations, work.in_tile);
            assert_eq!(work.heights, work.in_tile);
            assert_eq!(work.range_samples, n);
        }
        for work in empty {
            assert_eq!(work, Work::default());
        }
    }
}
