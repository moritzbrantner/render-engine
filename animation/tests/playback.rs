//! Clocks and cross-fades: the same seconds in any frames show the same pose. Ported from 3d-lab's
//! `three-d-playback`.

use glam::{Quat, Vec3};
use render_engine_animation::*;

const TOLERANCE: f32 = 1.0e-6;

/// Steady frames at `rate` a second; a shorter last one takes what remains.
fn uniform(total: f64, rate: u32) -> Vec<f64> {
    let step = 1. / f64::from(rate);
    let whole = (total * f64::from(rate) + 1.0e-9).floor() as usize;
    let mut deltas = vec![step; whole];
    let remainder = total - whole as f64 * step;
    if remainder > 1.0e-9 {
        deltas.push(remainder);
    }
    deltas
}

/// Uneven frames (4 to 50 ms and one hitch of 180 ms) that add up to `total`.
fn uneven(total: f64, mut seed: u64) -> Vec<f64> {
    let mut deltas = Vec::new();
    let mut sum = 0.;
    loop {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (seed >> 11) as f64 / (1_u64 << 53) as f64;
        let delta = if deltas.len() == 7 {
            0.18
        } else {
            0.004 + 0.046 * unit
        };
        if sum + delta >= total {
            deltas.push(total - sum);
            return deltas;
        }
        sum += delta;
        deltas.push(delta);
    }
}

fn partitions(total: f64) -> Vec<Vec<f64>> {
    vec![
        vec![total],
        uniform(total, 30),
        uniform(total, 60),
        uniform(total, 144),
        uneven(total, 7),
        uneven(total, 1234),
    ]
}

fn clip(name: &str, times: &[f32], places: &[Vec3], turns: [Quat; 2]) -> Clip {
    let ends = vec![times[0], times[times.len() - 1]];
    let places = Track::new(times.into(), places.into(), Interpolation::Linear).unwrap();
    let turns = Track::new(ends, turns.into(), Interpolation::Linear).unwrap();
    Clip::new(
        name,
        vec![
            Channel::Translation {
                joint: 0,
                track: places,
            },
            Channel::Rotation {
                joint: 0,
                track: turns,
            },
        ],
    )
    .unwrap()
}

fn sweep() -> Clip {
    clip(
        "sweep",
        &[0., 0.5, 1.2],
        &[Vec3::NEG_X, Vec3::Y * 0.8, Vec3::new(1., 0., 0.3)],
        [Quat::IDENTITY, Quat::from_rotation_z(2.5)],
    )
}

fn bob() -> Clip {
    clip(
        "bob",
        &[0., 0.8],
        &[Vec3::Y * -0.5, Vec3::new(0., 0.5, -0.5)],
        [Quat::from_rotation_y(1.), Quat::from_rotation_x(-1.4)],
    )
}

fn assert_close(left: Transform, right: Transform) {
    let same = left.translation.abs_diff_eq(right.translation, TOLERANCE)
        && left.rotation.abs_diff_eq(right.rotation, TOLERANCE);
    assert!(same, "{left:?} is not {right:?}");
}

fn clock(duration: f32, mode: PlaybackMode, direction: PlaybackDirection) -> PlaybackClock {
    PlaybackClock::new(duration, mode)
        .unwrap()
        .with_direction(direction)
}

fn run(mut clock: PlaybackClock, deltas: &[f64]) -> PlaybackClock {
    for delta in deltas {
        clock.advance(*delta).unwrap();
    }
    clock
}

fn shown(clock: &PlaybackClock, clip: &Clip) -> Transform {
    let mut pose = [Transform::IDENTITY];
    clock.sample(clip, &mut pose).unwrap();
    pose[0]
}

use PlaybackDirection::{Forward, Reverse};

#[test]
fn a_clamped_clock_holds_the_end() {
    let mut clock = clock(1., PlaybackMode::Clamp, Forward);
    assert_eq!(clock.advance(0.5), Ok(0.5));
    assert!(!clock.is_finished());
    assert_eq!(clock.advance(1.), Ok(1.));
    assert!(clock.is_finished());
    assert_eq!(clock.completed_cycles(), 1);
}

#[test]
fn a_looping_clock_starts_again() {
    let mut clock = clock(1., PlaybackMode::Loop, Forward);
    assert!((clock.advance(2.25).unwrap() - 0.25).abs() <= TOLERANCE);
    assert_eq!(clock.completed_cycles(), 2);
    assert!(!clock.is_finished());
}

#[test]
fn a_reversed_clock_runs_from_the_end_to_the_start() {
    let clamped = clock(1., PlaybackMode::Clamp, Reverse);
    assert_eq!(clamped.clip_time(), 1.);
    let clamped = run(clamped, &[0.25]);
    assert!((clamped.clip_time() - 0.75).abs() <= TOLERANCE);
    let clamped = run(clamped, &[5.]);
    assert_eq!(clamped.clip_time(), 0.);
    assert!(clamped.is_finished());

    let looped = run(clock(1., PlaybackMode::Loop, Reverse), &[1.25]);
    assert!((looped.clip_time() - 0.75).abs() <= TOLERANCE);
}

#[test]
fn speed_changes_what_comes_not_what_was() {
    let clock = clock(2., PlaybackMode::Clamp, Forward);
    let mut clock = clock.with_speed(1.5).unwrap();
    assert!((clock.advance(0.4).unwrap() - 0.6).abs() <= TOLERANCE);
    clock.set_speed(0.).unwrap();
    assert!((clock.advance(10.).unwrap() - 0.6).abs() <= TOLERANCE);
    clock.reset();
    assert_eq!(clock.clip_time(), 0.);
}

#[test]
fn how_seconds_fall_into_frames_does_not_matter() {
    let clip = sweep();
    for total in [0.37, 1.2, 1.75, 2.4, 3.05] {
        for mode in [PlaybackMode::Clamp, PlaybackMode::Loop] {
            for direction in [Forward, Reverse] {
                let start = clock(clip.duration(), mode, direction);
                let reference = run(start, &[total]);
                for deltas in partitions(total) {
                    let clock = run(start, &deltas);
                    let (time, expected) = (clock.clip_time(), reference.clip_time());
                    assert!(
                        (time - expected).abs() <= TOLERANCE,
                        "{mode:?} {direction:?} {total} s in {} frames: {time}, not {expected}",
                        deltas.len(),
                    );
                    assert_eq!(clock.completed_cycles(), reference.completed_cycles());
                    assert_eq!(clock.is_finished(), reference.is_finished());
                    assert_close(shown(&clock, &clip), shown(&reference, &clip));
                }
            }
        }
    }
}

/// Uneven frames counted in whole ticks, which cannot round.
#[test]
fn a_clock_is_at_the_tick_that_was_counted() {
    let mut seed = 1_u64;
    let mut below = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    let seconds = |ticks: u64| ticks as f64 / 960.;
    for case in 0..500 {
        // Fifteen ticks are 1/64 s, which `f32` has exactly.
        let (duration, speed) = ((1 + below(200)) * 15, below(5));
        let (repeat, reverse) = (case % 2 == 0, case % 4 < 2);
        let mode = if repeat {
            PlaybackMode::Loop
        } else {
            PlaybackMode::Clamp
        };
        let direction = if reverse { Reverse } else { Forward };
        let mut clock = clock(seconds(duration) as f32, mode, direction);
        clock.set_speed(speed as f64).unwrap();
        let mut total = 0;
        for _ in 0..below(200) {
            let frame = below(200);
            let time = clock.advance(seconds(frame)).unwrap();
            total += frame * speed;
            let at = if repeat {
                total % duration
            } else {
                total.min(duration)
            };
            let at = if reverse { duration - at } else { at };
            assert!((f64::from(time) - seconds(at)).abs() < 1e-5);
            let cycles = total / duration;
            let cycles = if repeat { cycles } else { cycles.min(1) };
            assert_eq!(clock.completed_cycles(), cycles);
            assert_eq!(clock.is_finished(), !repeat && total >= duration);
        }
    }
}

#[test]
fn a_loops_end_does_not_depend_on_rounding() {
    // 72 frames of 1/60 s add up to slightly less than 1.2 s.
    let start = clock(1.2, PlaybackMode::Loop, Forward);
    let sixty = run(start, &uniform(1.2, 60));
    assert_eq!((sixty.clip_time(), sixty.completed_cycles()), (0., 1));
    assert_eq!(run(start, &[1.2]).clip_time(), 0.);
}

#[test]
fn a_transition_takes_its_seconds_in_any_frames() {
    for duration in [0.3_f32, 0.5, 0.9] {
        for curve in [TransitionCurve::Linear, TransitionCurve::SmoothStep] {
            let start = TransitionClock::new(duration, curve).unwrap();
            for total in [0.1, f64::from(duration), 2.] {
                let mut reference = start;
                reference.advance(total).unwrap();
                for deltas in partitions(total) {
                    let mut clock = start;
                    let mut previous = 0.;
                    for delta in &deltas {
                        let weight = clock.advance(*delta).unwrap();
                        assert!(weight >= previous, "a weight never falls");
                        previous = weight;
                    }
                    assert!((clock.progress() - reference.progress()).abs() <= TOLERANCE);
                    assert!((clock.weight() - reference.weight()).abs() <= TOLERANCE);
                    assert_eq!(clock.is_complete(), reference.is_complete());
                }
            }
            let mut exact = start;
            for delta in uniform(f64::from(duration), 60) {
                exact.advance(delta).unwrap();
            }
            assert!(exact.is_complete(), "complete at its duration");
            assert_eq!(exact.weight(), 1.);
        }
    }
}

#[test]
fn a_curve_changes_the_weight_not_the_progress() {
    let mut linear = TransitionClock::new(1., TransitionCurve::Linear).unwrap();
    let mut smooth = TransitionClock::new(1., TransitionCurve::SmoothStep).unwrap();
    linear.advance(0.25).unwrap();
    smooth.advance(0.25).unwrap();
    assert_eq!(linear.progress(), smooth.progress());
    assert!((linear.weight() - 0.25).abs() <= TOLERANCE);
    assert!((smooth.weight() - 0.15625).abs() <= TOLERANCE);
    smooth.advance(0.7).unwrap();
    assert!(!smooth.is_complete());
    smooth.reset();
    assert_eq!(smooth.weight(), 0.);
}

fn fade(target_speed: f64, duration: f32) -> CrossFade {
    let to = clock(bob().duration(), PlaybackMode::Loop, Forward);
    CrossFade::new(
        clock(1.2, PlaybackMode::Loop, Forward),
        to.with_speed(target_speed).unwrap(),
        TransitionClock::new(duration, TransitionCurve::SmoothStep).unwrap(),
    )
}

fn faded(fade: &CrossFade) -> Transform {
    let mut pose = [Transform::IDENTITY];
    let mut workspace = BlendWorkspace::default();
    fade.sample(
        &sweep(),
        &bob(),
        &mut workspace,
        &[Transform::IDENTITY],
        &mut pose,
    )
    .unwrap();
    pose[0]
}

fn run_fade(mut fade: CrossFade, deltas: &[f64]) -> CrossFade {
    for delta in deltas {
        fade.advance(*delta).unwrap();
    }
    fade
}

#[test]
fn a_cross_fade_shows_the_same_in_any_frames() {
    for total in [0.2, 0.45, 0.6, 1.3] {
        let start = fade(1.5, 0.6);
        let reference = run_fade(start, &[total]);
        for deltas in partitions(total) {
            let fade = run_fade(start, &deltas);
            let (frame, expected) = (fade.frame(), reference.frame());
            assert!((frame.weight - expected.weight).abs() <= TOLERANCE);
            assert!((frame.from_time - expected.from_time).abs() <= TOLERANCE);
            assert!((frame.to_time - expected.to_time).abs() <= TOLERANCE);
            assert_eq!(frame.complete, expected.complete);
            let pose = faded(&fade);
            assert_close(pose, faded(&reference));
            assert!((pose.rotation.length() - 1.).abs() <= TOLERANCE);
        }
    }
}

#[test]
fn a_cross_fade_is_its_clips_blended_by_its_weight() {
    let fade = run_fade(fade(1., 0.5), &[0.2]);
    let weight = fade.transition().weight();
    assert!((weight - 0.352).abs() <= TOLERANCE, "{weight}");
    let from = shown(fade.from_clock(), &sweep());
    let to = shown(fade.to_clock(), &bob());
    let mut expected = [Transform::IDENTITY];
    blend_poses(&[from], &[to], weight, &mut expected).unwrap();
    assert_close(faded(&fade), expected[0]);
}

#[test]
fn a_cross_fade_starts_with_one_clip_and_ends_with_the_other() {
    let start = fade(1., 0.5);
    assert_eq!(faded(&start), shown(start.from_clock(), &sweep()));
    let done = run_fade(start, &[0.2, 0.31]);
    assert!(done.transition().is_complete());
    assert_eq!(faded(&done), shown(done.to_clock(), &bob()));
    assert_eq!(done.into_target(), *done.to_clock());
}

#[test]
fn a_transition_takes_as_long_at_any_clip_speed() {
    let fast = run_fade(fade(3., 0.6), &uniform(0.6, 60));
    let slow = run_fade(fade(0.5, 0.6), &uniform(0.6, 60));
    assert!(fast.transition().is_complete() && slow.transition().is_complete());
    assert_eq!(fast.frame().weight, slow.frame().weight);
    assert!((fast.to_clock().travelled_seconds() - 1.8).abs() < 1.0e-9);
    assert!((slow.to_clock().travelled_seconds() - 0.3).abs() < 1.0e-9);
    assert!((fast.transition().elapsed_seconds() - 0.6).abs() < 1.0e-9);
    assert_eq!(fast.into_target().speed(), 3.);
}

/// At a loop's end a reversed clock shows the last pose, not the first it would wrap to.
#[test]
fn a_reversed_loop_starts_at_the_last_pose() {
    let clip = bob();
    let (mut first, mut last) = ([Transform::IDENTITY], [Transform::IDENTITY]);
    clip.sample(0., &mut first).unwrap();
    clip.sample(clip.duration(), &mut last).unwrap();
    let mut clock = clock(clip.duration(), PlaybackMode::Loop, Reverse);
    for _ in 0..3 {
        assert_eq!(clock.clip_time(), clip.duration());
        assert_close(shown(&clock, &clip), last[0]);
        let later = shown(&run(clock, &[0.001]), &clip).translation;
        assert!(later.distance(last[0].translation) < later.distance(first[0].translation));
        clock.advance(clip.duration().into()).unwrap();
    }
}

#[test]
fn a_refused_number_leaves_the_clocks_as_they_were() {
    use PlaybackError::*;
    assert_eq!(
        PlaybackClock::new(0., PlaybackMode::Loop),
        Err(InvalidDuration)
    );
    assert_eq!(
        TransitionClock::new(f32::NAN, TransitionCurve::Linear),
        Err(InvalidDuration)
    );
    let mut looped = clock(1., PlaybackMode::Loop, Forward);
    let before = looped;
    assert_eq!(looped.advance(f64::NAN), Err(InvalidDelta));
    assert_eq!(looped.advance(-0.01), Err(InvalidDelta));
    assert_eq!(looped.set_speed(-1.), Err(InvalidSpeed));
    assert_eq!(looped.set_speed(f64::INFINITY), Err(InvalidSpeed));
    assert_eq!(looped, before);

    looped.set_speed(f64::MAX).unwrap();
    let before = looped;
    assert_eq!(looped.advance(2.), Err(TimeOverflow));
    assert_eq!(looped, before);
    // Over frames as well, and in cycles of a tiny duration.
    looped.advance(1.).unwrap();
    assert_eq!(looped.advance(1.), Err(TimeOverflow));
    assert!(looped.clip_time().is_finite());
    let mut tiny = clock(f32::from_bits(1), PlaybackMode::Loop, Forward);
    assert_eq!(tiny.advance(1.0e300), Err(TimeOverflow));
    assert_eq!(tiny.travelled_seconds(), 0.);

    // One clock of a cross-fade refuses for all three.
    for (mut fade, delta, error) in [
        (fade(1., 0.5), f64::NAN, InvalidDelta),
        (fade(f64::MAX, 0.5), 2., TimeOverflow),
    ] {
        let before = fade;
        assert_eq!(fade.advance(delta), Err(error));
        assert_eq!(fade, before);
    }
}
