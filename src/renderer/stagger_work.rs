//! CPU work of the sun-shadow update used by Renderer::prepare.
use super::*;
use std::hint::black_box;

#[path = "../../tests/work/evidence.rs"]
mod evidence;

const SUN: Vec3 = Vec3::new(0.3, -1.0, -0.4);

#[test]
fn cascade_work() {
    // Change the count, far distance and overlap on the same viewport's cascade state.
    let mut state = StaggeredCascades::default();
    let view = Mat4::from_translation(Vec3::new(3.0, 4.0, 5.0));
    for n in [1, 2, 4, 3] {
        let cfg = SunShadows {
            num_cascades: n,
            max_distance: 32.0 * n as f32,
            overlap_proportion: 0.1 * n as f32,
            cascade_update_intervals: [u32::MAX; MAX_CASCADES],
            ..SunShadows::default()
        };
        let expected = cfg.cascade_ranges();
        let reference = |margin| {
            expected
                .iter()
                .map(|&(near, far)| {
                    Cascade::fit_with_margin(near, far, 2048, SUN, 0.9, 1.5, view, margin)
                })
                .collect::<Vec<_>>()
        };
        let staggered = reference(STAGGER_MARGIN);
        let scheduled = reference(0.0);
        let mut observe = |cfg: &SunShadows, redraw, reference: &[Cascade]| {
            let bounds = &crate::scene::CASCADE_BOUNDS_EVALUATED;
            let before = bounds.get();
            let allocations = allocation_counter::measure(|| {
                let rows = state.update(black_box(cfg), 2048, SUN, 0.9, 1.5, view, 1);
                assert_eq!(rows.len(), n);
                for ((row, &(_, far)), fit) in rows.iter().zip(&expected).zip(reference) {
                    assert_eq!((row.far, row.redraw), (far, redraw));
                    assert_eq!(row.cascade.clip_from_world, fit.clip_from_world);
                    assert_eq!(row.cascade.texel_size, fit.texel_size);
                    assert_eq!(row.cascade.depth_range, fit.depth_range);
                }
            })
            .count_total;
            (allocations, bounds.get() - before)
        };
        let (cold, cold_bounds) = observe(&cfg, true, &staggered);
        let (kept, kept_bounds) = observe(&cfg, false, &staggered);
        let every_frame = SunShadows {
            cascade_update_intervals: [1; MAX_CASCADES],
            ..cfg
        };
        observe(&every_frame, true, &scheduled);
        let (redraw, redraw_bounds) = observe(&every_frame, true, &scheduled);
        evidence::record(
            "sun-cascade-update",
            serde_json::json!({"cascades":n}),
            serde_json::json!({"cold_allocations":cold,"kept_allocations":kept,"redraw_allocations":redraw, "cold_bounds":cold_bounds, "steady_bounds":kept_bounds + redraw_bounds}),
        );
        assert_eq!((cold_bounds, kept_bounds, redraw_bounds), (n, 0, 0));
        assert_eq!((cold, kept, redraw), (0, 0, 0), "{n} cascades");
    }
}

/// Median time for the production update alone, after the first fit. Each batch exercises
/// either all scheduled refits or all retained-slice containment checks.
#[test]
#[ignore = "release CPU benchmark"]
fn time_cascade_update() {
    use std::time::Instant;
    let view = Mat4::from_translation(Vec3::new(3.0, 4.0, 5.0));
    for n in [1, 2, 4] {
        for interval in [1, u32::MAX] {
            let cfg = SunShadows {
                num_cascades: n,
                cascade_update_intervals: [interval; MAX_CASCADES],
                ..SunShadows::default()
            };
            let mut state = StaggeredCascades::default();
            let mut update =
                || state.update(black_box(&cfg), 2048, SUN, 0.9, 1.5, black_box(view), 1);
            let first = update();
            assert!(first.iter().all(|c| c.redraw));
            assert!(update().iter().all(|c| c.redraw == (interval == 1)));
            let mut times = [0.0; 11];
            for time in &mut times {
                let start = Instant::now();
                for _ in 0..8192 {
                    black_box(update());
                }
                *time = start.elapsed().as_secs_f64() * 1e9 / 8192.0;
            }
            times.sort_by(f64::total_cmp);
            println!("cascades={n} redraw={} ns={:.2}", interval == 1, times[5]);
        }
    }
}
