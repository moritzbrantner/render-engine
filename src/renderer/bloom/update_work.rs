//! Count replacements by comparing live wgpu handles across public viewport updates.
use super::*;
use crate::headless::Headless;

#[test]
fn bloom_update_work() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut measurements = Vec::new();
    for updates in [4, 16, 64] {
        let mut viewport = Viewport::new(renderer, 64, 36);
        let mut settings = Bloom {
            max_mip_dimension: 64,
            ..Bloom::EMISSIVE
        };
        viewport.set_bloom(renderer, Some(settings));
        let mut memory_allocations = 0;
        let mut textures = 0;
        let mut groups = 0;
        let mut threshold_groups = 0;
        for i in 0..updates {
            let previous = viewport.bloom.as_ref().unwrap();
            let texture = previous.texture.clone();
            let mip_groups = previous.mip_groups.clone();
            let first = previous.first_group.clone();
            match i % 4 {
                0 => settings.intensity += 0.01,
                1 => settings.threshold += 0.1,
                2 => settings.low_frequency_boost -= 0.01,
                _ => {} // Same settings.
            }
            viewport.set_bloom(renderer, Some(settings));
            let next = viewport.bloom.as_ref().unwrap();
            memory_allocations += allocation_counter::measure(|| {
                std::hint::black_box(next.memory());
            })
            .count_total;
            textures += usize::from(next.texture != texture);
            groups += next
                .mip_groups
                .iter()
                .zip(mip_groups)
                .filter(|(a, b)| *a != b)
                .count();
            threshold_groups += usize::from(next.first_group != first);
        }
        crate::work_evidence::record(
            "viewport-bloom-updates",
            serde_json::json!({"updates": updates}),
            serde_json::json!({
                "texture_replacements": textures,
                "mip_group_replacements": groups,
                "first_group_replacements": threshold_groups,
                "memory_query_allocations": memory_allocations
            }),
        );
        measurements.push((
            textures,
            groups,
            memory_allocations,
            threshold_groups,
            updates / 4,
        ));
    }
    for (textures, groups, memory_allocations, threshold_groups, threshold_edits) in measurements {
        assert_eq!((textures, groups, memory_allocations), (0, 0, 0));
        assert!(threshold_groups <= threshold_edits);
    }
}
