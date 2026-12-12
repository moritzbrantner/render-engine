//! Fragmented streaming work. Each free tile has one occupied tile between it and its neighbour.
use super::*;
use std::cell::Cell;

thread_local! {
    pub(super) static SEARCH_PROBES: Cell<usize> = const { Cell::new(0) };
}

fn fragmented(holes: usize) -> GrassStore {
    let mut store = GrassStore::new();
    for _ in 0..holes * 2 {
        store.allocate(8);
    }
    for i in 0..holes {
        store.release((16 * i, 8));
    }
    store
}

#[test]
fn streaming_storage_work() {
    let mut measurements = Vec::new();
    for holes in [8, 64, 512] {
        let mut store = fragmented(holes);
        // Keep the addresses (never dereferenced) of the runs outside the first merge.
        // Moving all of those records on each streamed removal makes draining a tile band quadratic.
        let addresses: Vec<_> = store
            .free_ranges
            .iter()
            .skip(2)
            .map(std::ptr::from_ref)
            .collect();
        SEARCH_PROBES.set(0);
        let allocations = allocation_counter::measure(|| store.release((8, 8))).count_total;
        let front_probes = SEARCH_PROBES.get();
        let moved = store
            .free_ranges
            .iter()
            .skip(1)
            .zip(addresses)
            .filter(|(range, address)| !std::ptr::eq(*range, *address))
            .count();
        assert_eq!(store.free_ranges.len(), holes - 1);
        assert_eq!(store.free_ranges[0], (0, 24));
        // Releasing the last live tile also trims the hole immediately before it.
        SEARCH_PROBES.set(0);
        store.release((holes * 16 - 8, 8));
        let tail_probes = SEARCH_PROBES.get();
        assert_eq!(store.data.len(), (holes - 1) * 16);
        assert_eq!(store.allocate(24), 0);
        SEARCH_PROBES.set(0);
        store.release((holes / 2 * 16 + 8, 8));
        let middle_probes = SEARCH_PROBES.get();
        assert!(middle_probes <= holes.ilog2() as usize + 1);
        crate::work_evidence::record(
            "grass-tile-release",
            serde_json::json!({"free_runs": holes}),
            serde_json::json!({
                "middle_search_probes": middle_probes, "front_search_probes": front_probes, "tail_search_probes": tail_probes,
                "displaced_runs": moved, "merge_allocations": allocations
            }),
        );
        measurements.push((front_probes, tail_probes, moved, allocations));
    }
    for work in measurements {
        assert_eq!(work, (0, 0, 0, 0));
    }
}

/// Compare first fit, interior coalescing and tail truncation to an occupied-word bitmap.
#[test]
fn mixed_size_tile_words_follow_first_fit() {
    let mut store = GrassStore::new();
    let mut occupied: Vec<bool> = Vec::new();
    let mut live: Vec<(usize, usize)> = Vec::new();
    let mut seed = 41_u32;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if live.is_empty() || seed >> 31 == 0 {
            let words = [8, 12, 18, 27, 32, 48][seed as usize % 6];
            let first = occupied
                .windows(words)
                .position(|window| window.iter().all(|&used| !used))
                .unwrap_or(occupied.len());
            assert_eq!(store.allocate(words), first);
            occupied.resize(occupied.len().max(first + words), false);
            occupied[first..first + words].fill(true);
            live.push((first, words));
        } else {
            let (first, words) = live.swap_remove(seed as usize % live.len());
            store.release((first, words));
            occupied[first..first + words].fill(false);
            while occupied.last() == Some(&false) {
                occupied.pop();
            }
        }
        assert_eq!(store.data.len(), occupied.len());
    }
    for range in live {
        store.release(range);
    }
    assert!(store.free_ranges.is_empty() && store.data.is_empty());
}
