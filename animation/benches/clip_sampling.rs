//! What it costs to pose a figure and a crowd of them, from 3d-lab's `clip_sampling` benchmark:
//! 64 joints, two channels each at 30 keys a second over a 2 s loop. Prints JSON; evidence, not a
//! gate.
//!
//! `cargo bench -p render-engine-animation`

use glam::{EulerRot, Mat4, Quat, Vec3};
use render_engine_animation::*;
use std::hint::black_box;
use std::time::Instant;

const JOINTS: usize = 64;
const KEYS: usize = 61;
const FRAME: f32 = 1.0 / 60.0;
const SAMPLES: usize = 100_000;
const FIGURES: usize = 256;
const FRAMES: usize = 400;

fn clip(name: &str, swing: f32) -> Clip {
    let times: Vec<f32> = (0..KEYS).map(|key| key as f32 / 30.0).collect();
    let mut channels = Vec::new();
    for joint in 0..JOINTS {
        let phase = joint as f32 * 0.37;
        let places = times.iter().map(|t| {
            Vec3::new(
                0.2 * swing * (t * 3.1 + phase).sin(),
                0.05 * (t * 6.2 + phase).cos(),
                0.0,
            )
        });
        let turns = times.iter().map(|t| {
            Quat::from_euler(
                EulerRot::XYZ,
                0.4 * swing * (t * 3.1 + phase).sin(),
                0.2 * (t * 1.7 + phase).cos(),
                0.1 * (t * 2.3).sin(),
            )
        });
        channels.push(Channel::Translation {
            joint,
            track: Track::new(times.clone(), places.collect(), Interpolation::Linear).unwrap(),
        });
        channels.push(Channel::Rotation {
            joint,
            track: Track::new(times.clone(), turns.collect(), Interpolation::Linear).unwrap(),
        });
    }
    Clip::new(name, channels).unwrap()
}

/// Nanoseconds to one of `count` runs of `body`.
fn time(count: usize, body: impl FnOnce()) -> f64 {
    let start = Instant::now();
    body();
    start.elapsed().as_nanos() as f64 / count as f64
}

fn main() {
    let clips = [clip("walk", 1.0), clip("run", 1.8)];
    let joints = (0..JOINTS).map(|i| Joint {
        name: String::new(),
        parent: (i > 0).then(|| (i - 1) / 2),
        base: Mat4::IDENTITY,
        rest: Transform::IDENTITY,
        inverse_bind: Mat4::IDENTITY,
    });
    let skeleton = Skeleton::new(joints.collect()).unwrap();
    let base = skeleton.rest_pose();
    let mut pose = base.clone();
    let clock = |clip: &Clip| PlaybackClock::new(clip.duration(), PlaybackMode::Loop).unwrap();

    // One figure that plays on.
    let mut playing = clock(&clips[0]);
    let search = time(SAMPLES, || {
        for _ in 0..SAMPLES {
            let at = playing.advance(f64::from(FRAME) * 0.7).unwrap();
            clips[0].sample(at, black_box(&mut pose)).unwrap();
        }
    });
    let mut cursor = clips[0].cursor();
    let follow = time(SAMPLES, || {
        for _ in 0..SAMPLES {
            let at = playing.advance(f64::from(FRAME) * 0.7).unwrap();
            clips[0]
                .sample_with_cursor(at, &mut cursor, black_box(&mut pose))
                .unwrap();
        }
    });
    let mut matrices = Vec::new();
    let palette = time(SAMPLES, || {
        for _ in 0..SAMPLES {
            skeleton.palette_into(black_box(&pose), &mut matrices);
            black_box(&matrices);
        }
    });
    // Half way through a cross-fade, which samples both clips.
    let transition = TransitionClock::new(1.0e6, TransitionCurve::SmoothStep).unwrap();
    let mut fade = CrossFade::new(clock(&clips[0]), clock(&clips[1]), transition);
    fade.advance(5.0e5).unwrap();
    let mut workspace = BlendWorkspace::default();
    let crossfade = time(SAMPLES, || {
        for _ in 0..SAMPLES {
            fade.advance(f64::from(FRAME) * 0.7).unwrap();
            fade.sample(
                &clips[0],
                &clips[1],
                &mut workspace,
                &base,
                black_box(&mut pose),
            )
            .unwrap();
        }
    });

    // A crowd on shared clips, each figure at its own phase and speed, into its palette.
    let mut crowd: Vec<_> = (0..FIGURES)
        .map(|i| {
            let clip = &clips[i % 2];
            let mut clock = clock(clip).with_speed(0.8 + (i % 7) as f64 * 0.07).unwrap();
            clock.advance(i as f64 * 0.173).unwrap();
            (clip, clock, clip.cursor(), base.clone(), Vec::new())
        })
        .collect();
    let crowd = time(FIGURES * FRAMES, || {
        for _ in 0..FRAMES {
            for (clip, clock, cursor, pose, palette) in &mut crowd {
                let at = clock.advance(FRAME.into()).unwrap();
                clip.sample_with_cursor(at, cursor, pose).unwrap();
                skeleton.palette_into(pose, palette);
            }
            black_box(&crowd);
        }
    });

    println!(
        "{{\"joints\":{JOINTS},\"channels\":{},\"keys\":{KEYS},\"nsPerPose\":{{\
         \"sample\":{search:.0},\"sampleWithCursor\":{follow:.0},\"crossFade\":{crossfade:.0},\
         \"palette\":{palette:.0}}},\"crowd\":{{\"figures\":{FIGURES},\"nsPerFigure\":{crowd:.0}}}}}",
        clips[0].channels().len(),
    );
}
