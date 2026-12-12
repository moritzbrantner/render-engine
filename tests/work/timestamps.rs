use super::*;
use render_engine::render_scale::GpuFrameTimer;
use std::hint::black_box;

#[test]
fn frame_timer_counts_prepared_passes_without_allocations() {
    let f = Fixture::new();
    let mut viewport = f.viewport();
    let mut timer = GpuFrameTimer::new(f.gpu.renderer());
    let mut scene = scene(Lights::PointShadows);
    scene.shadow_maps.point = 32;
    let light = scene.point_lights[0];
    for lights in [1, 4, 8] {
        scene.point_lights.resize(lights, light);
        f.prepare(&mut viewport, &scene, &[]);
        let mut expected = vec!["shadow"; 6 * lights];
        expected.extend(["lit", "tonemap", "blit"]);
        let count = allocation_counter::measure(|| {
            assert_eq!(
                black_box(&viewport).timestamp_queries() as usize,
                2 * expected.len()
            );
        });
        assert_eq!(count.count_total, 0, "{lights} lights");

        let labels = allocation_counter::measure(|| assert_eq!(viewport.pass_labels(), expected));
        assert_eq!(
            labels.count_total, 1,
            "one allocation for the requested labels"
        );

        if let Some(timer) = timer.as_mut() {
            let begin = allocation_counter::measure(|| {
                assert_eq!(timer.begin(&viewport).is_some(), expected.len() <= 32);
            });
            assert_eq!(begin.count_total, 0, "{lights} lights");
        }
        record(
            "frame-timestamp-count",
            json!({"shadow_passes": lights * 6}),
            json!({"allocations": count.count_total, "named_allocations": labels.count_total}),
        );
    }
}
