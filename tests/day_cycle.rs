use render_engine::{glam::Vec3, scene::DayCycle};
use serde_json::{Value, json};
use std::{hint::black_box, time::Instant};

#[path = "work/evidence.rs"]
mod evidence;

// The midnight direction rotates towards east at dawn, then towards south at noon.
fn reference(hour: f64, noon: f64) -> Vec3 {
    let (east, meridian) = (hour * std::f64::consts::TAU / 24.0).sin_cos();
    Vec3::new(
        east as f32,
        (-meridian * noon.sin()) as f32,
        (-meridian * noon.cos()) as f32,
    )
}

#[test]
fn sun_and_moon_follow_the_same_periodic_orbit() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/day_cycle/hours.json")).unwrap();
    let mut cycle = DayCycle::default();
    assert_eq!(cycle.moon_lag_hours, 12.0);
    for noon in [60.0_f32.to_radians(), 0.41] {
        cycle.noon_elevation = noon;
        for case in &cases {
            let value = |key: &str| case[key].as_f64().unwrap();
            let hour = value("hour") as f32;
            cycle.moon_lag_hours = value("lag") as f32;
            for (direction, expected_hour) in [
                (cycle.to_sun(hour), value("sunHour")),
                (cycle.to_moon(hour), value("moonHour")),
            ] {
                assert!(
                    direction.distance(reference(expected_hour, f64::from(noon))) < 2e-6,
                    "hour {hour}, expected phase {expected_hour}, got {direction}"
                );
                assert!((direction.length() - 1.0).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn inverse_selects_the_afternoon_and_clamps_out_of_range_elevations() {
    let cycle = DayCycle::default();
    assert!((cycle.noon_elevation.to_degrees() - 60.0).abs() < 1e-5);
    for hour in [12.0, 15.0, 18.0, 21.0, 24.0] {
        let elevation = reference(hour, f64::from(cycle.noon_elevation)).y.asin();
        assert!((f64::from(cycle.afternoon_hour(elevation)) - hour).abs() < 0.003);
    }
    assert_eq!(cycle.afternoon_hour(1.5), 12.0);
    assert_eq!(cycle.afternoon_hour(-1.5), 24.0);
}

#[test]
fn day_queries_allocate_no_heap_storage() {
    for days in [1, 1024, 1048576] {
        for frames in [1, 8, 64] {
            let allocation = allocation_counter::measure(|| {
                let cycle = black_box(DayCycle::default());
                for i in 0..frames {
                    let hour = black_box((days * 24 + i) as f32);
                    black_box((
                        cycle.to_sun(hour),
                        cycle.to_moon(hour),
                        cycle.afternoon_hour(black_box(0.3)),
                    ));
                }
            });
            assert_eq!(allocation.count_total, 0);
            evidence::record(
                "day-cycle-native",
                json!({"days":days,"frames":frames}),
                json!({"allocations":allocation.count_total}),
            );
        }
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_day_queries() {
    for days in [0, 1024, 1048576] {
        let mut times = Vec::new();
        for trial in 0..18 {
            let cycle = black_box(DayCycle::default());
            let start = Instant::now();
            let mut checksum = 0.0;
            for i in 0..65536 {
                let hour = black_box((days * 24) as f32 + (i % 96) as f32 * 0.25);
                let elevation = black_box((i % 61) as f32 * 0.01);
                checksum +=
                    cycle.to_sun(hour).y + cycle.to_moon(hour).x + cycle.afternoon_hour(elevation);
            }
            let ns = start.elapsed().as_secs_f64() * 1e9 / 65536.0;
            assert!(black_box(checksum).is_finite());
            if trial >= 7 {
                times.push(ns);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("days={days} ns={:.2}", times[5]);
    }
}
