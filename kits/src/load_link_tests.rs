use super::*;
use crate::{Dir, Kit};
use render_engine::headless::Headless;
use std::cell::Cell;

thread_local! { pub(super) static NAME_READS: Cell<usize> = const { Cell::new(0) }; }

#[path = "../../tests/work/evidence.rs"]
mod evidence;

#[test]
fn lod_links_match_the_first_name_and_skip_the_impostor() {
    let kit = Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kit"
    )
    .into()))
    .unwrap();
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut lod = Loader::default()
        .lods(&mut world, &kit, "fixture.kit.tree", false)
        .unwrap();
    let template = lod.levels[0].parts[0].clone();
    let geometry = kit
        .scene("fixture.kit.tree", "default")
        .unwrap()
        .parts
        .remove(0)
        .mesh;
    let mut parts = |names: Vec<String>| {
        names
            .into_iter()
            .map(|name| ModelPart {
                name,
                mesh: world.add_mesh(&geometry),
                ..template.clone()
            })
            .collect()
    };
    for n in [0, 1, 4, 16, 32, 128, 512] {
        // A quarter have no match. The others are in reverse order, with a second
        // mesh of the same name at the end. Include an empty material name in both.
        let name = |i| {
            if i == 1 {
                String::new()
            } else {
                format!("bark-{i}")
            }
        };
        lod.levels[0].parts = parts(
            (0..n)
                .map(|i| {
                    if i % 4 == 0 {
                        format!("leaf-{i}")
                    } else {
                        name(i)
                    }
                })
                .collect(),
        );
        lod.levels[1].parts = parts(
            (0..n)
                .rev()
                .map(name)
                .chain((n > 1).then(String::new))
                .collect(),
        );
        // Keep the fixture's real mesh hull and impostor as the last two levels.
        let mut expected = Vec::new();
        for pair in lod.levels[..3].windows(2) {
            for fine in &pair[0].parts {
                let first = pair[1].parts.iter().find(|coarse| coarse.name == fine.name);
                expected.push((
                    fine.mesh,
                    first.map_or(CoarserLevel::Dropped, |part| CoarserLevel::Mesh(part.mesh)),
                ));
            }
        }

        let mut links = Vec::new();
        NAME_READS.set(0);
        lod.for_each_link(|mesh, target| links.push((mesh, target)));
        let visits = NAME_READS.get();
        assert_eq!(links, expected);
        if n >= 32 {
            evidence::record(
                "kit-lod-links",
                serde_json::json!({"parts":n}),
                serde_json::json!({"name_reads":visits, "links":links.len()}),
            );
            assert!(visits <= 5 * n + 4, "{visits} names read for {n} parts");
        }
    }
}
