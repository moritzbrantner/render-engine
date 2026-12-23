use super::*;
use crate::{Dir, Kit};
use render_engine::headless::Headless;
use std::{cell::Cell, hint::black_box};

thread_local! {
    pub(crate) static BOUNDS_POSITIONS: Cell<usize> = const { Cell::new(0) };
    pub(super) static INSTANCES: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn model_assembly_work_follows_parts_and_placements() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let kit = Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kit"
    )
    .into()))
    .unwrap();
    let template = kit
        .scene("fixture.kit.tree", "default")
        .unwrap()
        .parts
        .remove(0);
    assert_eq!(template.mesh.positions.len(), 4);
    let mut loader = Loader::default();
    for parts in [1, 8, 32] {
        let scene = Scene {
            parts: vec![template.clone(); parts],
            skins: Vec::new(),
        };
        BOUNDS_POSITIONS.set(0);
        let model = loader.add_scene(&mut world, &kit, &scene).unwrap();
        let bounds_positions = BOUNDS_POSITIONS.get();
        assert!(bounds_positions <= parts * template.mesh.positions.len());
        for placements in [1, 4, 16] {
            INSTANCES.set(0);
            for _ in 0..placements {
                let _iterator = black_box(model.instances(Mat4::IDENTITY));
            }
            let unconsumed = INSTANCES.get();
            INSTANCES.set(0);
            for _ in 0..placements {
                black_box(model.instances(Mat4::IDENTITY).next());
            }
            let first = INSTANCES.get();
            INSTANCES.set(0);
            for _ in 0..placements {
                for instance in model.instances(Mat4::IDENTITY) {
                    black_box(instance);
                }
            }
            crate::evidence::record(
                "kit-model-assembly",
                serde_json::json!({"parts":parts,"placements":placements}),
                serde_json::json!({"bounds_positions":bounds_positions,"unconsumed":unconsumed,"first":first,"emitted":INSTANCES.get()}),
            );
            assert_eq!(
                (unconsumed, first, INSTANCES.get()),
                (0, placements, parts * placements)
            );
        }
    }
}
