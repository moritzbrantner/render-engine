use super::*;
use std::cell::Cell;

#[path = "../../tests/support/lod_piece.rs"]
mod lod_piece;

thread_local! {
    pub(super) static BAKED_ROWS: Cell<usize> = const { Cell::new(0) };
    pub(super) static TIER_VISITS: Cell<usize> = const { Cell::new(0) };
    pub(super) static PROJECTIONS: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn lod_chain_work_follows_levels() {
    for count in [4, 32, 256] {
        let piece = lod_piece::piece(count);
        BAKED_ROWS.set(0);
        let chain = LodChain::from_piece(&piece, LodPolicy::default(), |_| true).unwrap();
        let baked_rows = BAKED_ROWS.get();
        let view = LodView::reference(&chain.policy, Tier::Mid);
        TIER_VISITS.set(0);
        assert_eq!(chain.select(0.0, view), Some(0));
        let near_visits = TIER_VISITS.get();
        TIER_VISITS.set(0);
        assert_eq!(chain.select(f32::INFINITY, view), Some(count - 2));
        let far_visits = TIER_VISITS.get();
        PROJECTIONS.set(0);
        let switches = chain.switches(view);
        let switch_projections = PROJECTIONS.get();
        let expected: Vec<_> = (0..count)
            .step_by(2)
            .map(|i| (i, chain.end(i, view)))
            .collect();
        assert_eq!(switches, expected);
        crate::evidence::record(
            "kit-lod-chain",
            serde_json::json!({"levels":count}),
            serde_json::json!({ "baked_rows":baked_rows, "near_visits":near_visits,
                                "far_visits":far_visits, "switch_projections":switch_projections }),
        );
    }
}

#[test]
fn first_listed_bake_controls_fallback() {
    use serde_json::json;
    let mut piece = lod_piece::piece(4);
    piece["lodBake"]["levels"] = json!([
        {"level":"lod0","variant":"custom"}, {"level":"lod0","variant":"later"},
        {"level":"lod1"}, {"level":"lod1","variant":"later"},
        {"level":"lod2","variant":"missing"}, {"level":"lod2","variant":"later"},
        {"level":false,"variant":"unused"}
    ]);
    let chain = LodChain::from_piece(&piece, LodPolicy::default(), |v| {
        matches!(v, "custom" | "later" | "v1.baked" | "v2.baked")
    })
    .unwrap();
    let baked: Vec<_> = chain.levels.iter().map(|l| l.baked.as_deref()).collect();
    assert_eq!(
        baked,
        [Some("custom"), Some("v1.baked"), Some("v2.baked"), None]
    );
}
