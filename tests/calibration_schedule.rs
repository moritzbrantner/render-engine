//! CPU work before and between the renderer measurements in a calibration plan.
use render_engine::calibration::{
    Calibrator, Choice, FrameSample, Path, Plan, Step, Support, Workload,
};
use std::{hint::black_box, time::Instant};

#[path = "work/evidence.rs"]
mod evidence;

const SUPPORT: Support = Support {
    gpu_culling: true,
    gpu_cut: false,
    timestamps: true,
};

fn workload(i: u32) -> Workload {
    Workload {
        choice: if i.is_multiple_of(2) {
            Choice::Culling
        } else {
            Choice::Cut
        },
        size: i + 1,
        views: 5,
    }
}

fn plan(count: u32, rounds: u32) -> Plan {
    Plan {
        workloads: (0..count).rev().map(workload).collect(),
        rounds,
        frames: 40,
    }
}

#[test]
fn public_schedule_preserves_plan_order_and_interleaves_eligible_measurements() {
    let a = workload(0);
    let b = workload(1);
    let c = Workload { views: 8, ..a };
    for rounds in [0, 1, 3] {
        let plan = Plan {
            workloads: vec![b, c, a, b],
            rounds,
            frames: 7,
        };
        for mask in 0..8 {
            let support = Support {
                gpu_culling: mask & 1 != 0,
                gpu_cut: mask & 2 != 0,
                timestamps: mask & 4 != 0,
            };
            let mut expected = Vec::new();
            for round in 0..rounds {
                for workload in [a, c, b] {
                    let both = support.timestamps
                        && match workload.choice {
                            Choice::Culling => support.gpu_culling,
                            Choice::Cut => support.gpu_cut,
                        };
                    let paths: &[Path] = match (both, round % 2) {
                        (false, _) => &[Path::Cpu],
                        (true, 0) => &[Path::Cpu, Path::Gpu],
                        _ => &[Path::Gpu, Path::Cpu],
                    };
                    expected.extend(paths.iter().map(|&path| Step {
                        workload,
                        round,
                        path,
                    }));
                }
            }
            let mut run = Calibrator::new(plan.clone(), support);
            assert_eq!(run.plan(), &plan);
            for (i, &step) in expected.iter().enumerate() {
                assert_eq!(run.progress(), (i, expected.len()));
                assert!(!run.complete());
                assert_eq!(run.next_step(), Some(step));
                if i == expected.len() / 2 {
                    let mut cancelled = run.clone();
                    cancelled.cancel();
                    assert_eq!(cancelled.next_step(), None);
                    assert_eq!(cancelled.progress(), run.progress());
                    assert!(!cancelled.complete());
                }
                run.record(step, &[], 0);
            }
            assert_eq!(run.progress(), (expected.len(), expected.len()));
            assert!(run.complete() && run.next_step().is_none());
        }
    }
    let zero_rounds = plan(32, 0);
    let allocation = allocation_counter::measure(|| {
        let run = Calibrator::new(zero_rounds, SUPPORT);
        assert_eq!(run.progress(), (0, 0));
        assert_eq!(run.plan().workloads.len(), 32);
    });
    assert_eq!(allocation.bytes_total, 0);
    let empty = Calibrator::new(plan(0, 3), SUPPORT);
    assert_eq!(empty.progress(), (0, 0));
    assert!(empty.complete() && empty.next_step().is_none());
}

#[test]
fn schedule_setup_allocation_is_independent_of_rounds() {
    let mut measurements = Vec::new();
    for workloads in [4, 32, 256] {
        let mut bytes = Vec::new();
        for rounds in [1, 8, 64] {
            let plan = plan(workloads, rounds);
            let mut run = None;
            let info = allocation_counter::measure(|| {
                run = Some(Calibrator::new(plan, SUPPORT));
            });
            let mut run = run.unwrap();
            let step = run.next_step().unwrap();
            run.record(step, &[], 0);
            run.cancel();
            assert_eq!(run.progress(), (1, (workloads * 3 / 2 * rounds) as usize));
            assert_eq!(run.next_step(), None);
            bytes.push(info.bytes_total);
            evidence::record(
                "calibration-schedule",
                serde_json::json!({"workloads":workloads,"rounds":rounds}),
                serde_json::json!({"allocated_bytes":info.bytes_total}),
            );
        }
        measurements.push(bytes);
    }
    assert!(
        measurements
            .iter()
            .all(|sizes| sizes.iter().all(|n| *n == sizes[0])),
        "{measurements:?}"
    );
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_calibration_schedule() {
    let frame = FrameSample {
        cpu_ms: 2.0,
        gpu_ms: Some(1.0),
    };
    for (count, rounds) in [(7, 3), (32, 8), (256, 64)] {
        let plan = plan(count, rounds);
        for full in [false, true] {
            let mut times = Vec::new();
            let calls = if count == 256 { 4 } else { 96 };
            for _ in 0..11 {
                let start = Instant::now();
                for _ in 0..calls {
                    let mut run = Calibrator::new(black_box(plan.clone()), SUPPORT);
                    black_box(run.plan());
                    while let Some(step) = run.next_step() {
                        run.record(black_box(step), &[frame], 1024);
                        if !full {
                            run.cancel();
                        }
                    }
                    black_box(run.progress());
                }
                times.push(start.elapsed().as_nanos() / calls);
            }
            times.sort_unstable();
            println!(
                "workloads={count} rounds={rounds} full={full} ns={}",
                times[5]
            );
        }
    }
}
