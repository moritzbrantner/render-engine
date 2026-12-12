use super::*;
use crate::{headless::Headless, renderer::Viewport};
use std::sync::atomic::Ordering;

std::thread_local! {
    pub(super) static SPANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn timer_readback_work() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let Some(mut timer) = GpuFrameTimer::new(gpu.renderer()) else {
        return;
    };
    let viewport = Viewport::new(gpu.renderer(), 16, 16);
    timer.period = 1_000_000.0; // Each test tick is one millisecond.
    let mut samples = Vec::new();
    for ready in [1, 2, TIMER_SLOTS] {
        for passes in [1, 8, TIMER_QUERIES as usize / 2] {
            for newest in 0..ready {
                for i in 0..ready {
                    let slot = &mut timer.slots[i];
                    let duration = (i + 1) as u64;
                    let ticks: Vec<u64> = (0..passes)
                        .flat_map(|p| {
                            let begin = 100 * p as u64;
                            [begin, begin + duration]
                        })
                        .collect();
                    gpu.queue
                        .write_buffer(&slot.readback, 0, bytemuck::cast_slice(&ticks));
                    gpu.queue.submit([]);
                    slot.queries = ticks.len() as u32;
                    slot.frame = if i == newest { 100 } else { i as u64 };
                    slot.state.store(ENCODED, Ordering::Release);
                    timer.current = Some(i);
                    timer.submitted();
                }
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if ready == TIMER_SLOTS {
                    assert!(timer.begin(&viewport).is_none(), "full until polled");
                }
                if ready < TIMER_SLOTS {
                    // A more recent mapping callback reported an error. It still needs
                    // recycling and must not hide an earlier successful measurement.
                    timer.slots[ready].frame = 101;
                    timer.slots[ready].state.store(FAILED, Ordering::Release);
                }
                SPANS.set(0);
                assert_eq!(
                    timer.poll(&gpu.device),
                    Some((passes * (newest + 1)) as f32)
                );
                let summed = SPANS.get();
                assert!(
                    timer
                        .slots
                        .iter()
                        .all(|s| s.state.load(Ordering::Acquire) == FREE)
                );
                assert_eq!(timer.poll(&gpu.device), None);
                if newest == 0 {
                    crate::work_evidence::record(
                        "gpu-frame-timer-readback",
                        serde_json::json!({"ready": ready, "passes": passes}),
                        serde_json::json!({"summed_spans": summed}),
                    );
                }
                samples.push((passes, summed));
            }
        }
    }
    for (passes, summed) in samples {
        assert_eq!(
            summed, passes,
            "only the returned frame needs its pass spans summed"
        );
    }
}
