//! Clips at and between their keys, and blends of them. Ported from 3d-lab's `three-d-animation`
//! (its unit tests, `sampling.rs`' and its properties), with cubic splines in place of its smooth
//! steps.

use glam::{DVec3, DVec4, EulerRot, Mat4, Quat, Vec3, Vec3Swizzles};
use render_engine_animation::*;
use std::array::from_fn;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

const JOINTS: usize = 6;

fn euler(x: f32, y: f32, z: f32) -> Quat {
    Quat::from_euler(EulerRot::XYZ, x, y, z)
}

fn vectors(joint: usize, times: &[f32], values: &[Vec3], mode: Interpolation) -> Channel {
    let track = Track::new(times.into(), values.into(), mode).unwrap();
    Channel::Translation { joint, track }
}

fn rotations(joint: usize, times: &[f32], values: &[Quat], mode: Interpolation) -> Channel {
    let track = Track::new(times.into(), values.into(), mode).unwrap();
    Channel::Rotation { joint, track }
}

fn at(channel: &Channel, time: f32) -> Transform {
    let clip = Clip::new("", vec![channel.clone()]).unwrap();
    let mut pose = vec![Transform::IDENTITY; channel.joint() + 1];
    clip.sample(time, &mut pose).unwrap();
    pose[channel.joint()]
}

/// A straight walk along +X, `x` metres in a second.
fn walk(x: f32) -> Clip {
    let channel = vectors(
        0,
        &[0., 1.],
        &[Vec3::ZERO, Vec3::X * x],
        Interpolation::Linear,
    );
    Clip::new("walk", vec![channel]).unwrap()
}

/// Every channel, interpolation and number of keys, uneven spacing, a rotation that is not of unit
/// length and one that changes sign.
fn fixture() -> Clip {
    let turned = euler(0.7, -0.2, 0.1);
    let wild: Vec<Quat> = (0..40).map(|i| euler(i as f32 * 0.21, 0.4, -0.1)).collect();
    let wild_times: Vec<f32> = (0..40)
        .map(|i| i as f32 * 0.05 + (i % 3) as f32 * 0.01)
        .collect();
    let spline = |keys: &[Vec3]| -> Vec<Vec3> {
        keys.iter()
            .flat_map(|&key| [key.zxy() * 0.7, key, key.yzx() - Vec3::X])
            .collect()
    };
    Clip::new(
        "fixture",
        vec![
            vectors(
                0,
                &[0., 0.13, 0.4, 1.1, 2.],
                &[
                    Vec3::ZERO,
                    Vec3::new(1.5, -0.25, 3.),
                    Vec3::new(-2., 0.75, 0.5),
                    Vec3::new(0.3, 4., -1.),
                    Vec3::ZERO,
                ],
                Interpolation::Linear,
            ),
            rotations(
                1,
                &[0., 0.5, 0.9, 1.6, 1.8],
                &[
                    Quat::IDENTITY,
                    turned,
                    -turned,
                    euler(-1.2, 2.1, 0.4),
                    Quat::from_xyzw(0., 0., 0.5, 0.5),
                ],
                Interpolation::Linear,
            ),
            Channel::Scale {
                joint: 2,
                track: Track::new(
                    vec![0.25, 1.],
                    spline(&[Vec3::ONE, Vec3::new(2., 0.5, 1.25)]),
                    Interpolation::CubicSpline,
                )
                .unwrap(),
            },
            vectors(
                3,
                &[0., 0.3, 0.6],
                &[Vec3::Y, Vec3::Y * 2., Vec3::Y * 3.],
                Interpolation::Step,
            ),
            rotations(3, &[0.7], &[euler(0., 0.3, 0.)], Interpolation::Linear),
            rotations(4, &wild_times, &wild, Interpolation::Linear),
        ],
    )
    .unwrap()
}

fn base_pose() -> Vec<Transform> {
    (0..JOINTS)
        .map(|joint| Transform {
            translation: Vec3::new(joint as f32, 0.5, -1.),
            rotation: euler(0.1 * joint as f32, 0., 0.),
            scale: Vec3::new(1., 2., 3.),
        })
        .collect()
}

/// `count` numbers in `0..1`.
fn random(count: usize) -> impl Iterator<Item = f32> {
    let mut state = 0x2545_f491_u32;
    (0..count).map(move |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32
    })
}

fn close(a: Vec3, b: Vec3) {
    assert!(a.abs_diff_eq(b, 1e-4), "{a} is not {b}");
}

#[test]
fn a_step_holds_until_the_next_key() {
    let channel = vectors(0, &[0., 1.], &[Vec3::X, Vec3::Y], Interpolation::Step);
    let x = |time| at(&channel, time).translation;
    assert_eq!((x(0.), x(0.999), x(1.)), (Vec3::X, Vec3::X, Vec3::Y));
}

#[test]
fn a_line_runs_through_its_keys_and_holds_the_outer_ones() {
    let keys = [Vec3::ZERO, Vec3::X * 2., Vec3::Y];
    let channel = vectors(0, &[0., 2., 3.], &keys, Interpolation::Linear);
    let x = |time| at(&channel, time).translation;
    assert_eq!([0., 2., 3.].map(x), keys);
    assert_eq!((x(-1.), x(9.)), (keys[0], keys[2]));
    close(x(1.), Vec3::X);
    close(x(2.25), Vec3::new(1.5, 0.25, 0.));
}

#[test]
fn a_rotation_turns_on_the_shorter_arc_at_constant_speed() {
    let quarter = Quat::from_rotation_z(FRAC_PI_2);
    for end in [quarter, -quarter] {
        let channel = rotations(0, &[0., 1.], &[Quat::IDENTITY, end], Interpolation::Linear);
        let turned = |time| at(&channel, time).rotation * Vec3::X;
        close(turned(0.5), Vec3::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.));
        close(turned(1. / 3.), Vec3::new(3f32.sqrt() / 2., 0.5, 0.));
        close(turned(1.), Vec3::Y);
    }
}

#[test]
fn a_spline_is_gltfs_hermite_spline() {
    // Through (0, 0) and (2, 1) in two seconds; the tangents are per second.
    let keys = [
        Vec3::ONE * 9., // Into the first key, and out of the last: unused.
        Vec3::ZERO,
        Vec3::Y * 3.,
        Vec3::Y * -1.,
        Vec3::new(2., 1., 0.),
        Vec3::ONE * 9.,
    ];
    let channel = vectors(0, &[1., 3.], &keys, Interpolation::CubicSpline);
    let x = |time| at(&channel, time).translation;
    assert_eq!((x(1.), x(3.)), (keys[1], keys[4]));
    assert_eq!((x(0.), x(4.)), (keys[1], keys[4]));
    // Half way: the mean of the keys, and an eighth of the interval of the tangents' difference.
    close(x(2.), Vec3::new(1., 0.5 + 2. / 8. * (3. - -1.), 0.));
    // The slope at a key is its tangent.
    let slope = (x(1.01) - x(1.)) / 0.01;
    assert!(slope.abs_diff_eq(Vec3::Y * 3., 0.03), "{slope}");

    // A rotation's spline is brought back to unit length.
    let still = Quat::from_xyzw(0., 0., 0., 0.);
    let quarter = Quat::from_rotation_z(FRAC_PI_2);
    let keys = [still, Quat::IDENTITY, still, still, quarter, still];
    let channel = rotations(0, &[0., 1.], &keys, Interpolation::CubicSpline);
    let half = at(&channel, 0.5).rotation;
    assert!((half.length() - 1.).abs() < 1e-6);
    close(half * Vec3::X, Vec3::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.));
}

/// Between random keys at random times, against the formulas in `f64`.
#[test]
fn values_between_keys_follow_their_curve() {
    let mut numbers = random(100_000);
    let mut next = |range: f32| (numbers.next().unwrap() * 2. - 1.) * range;
    for _ in 0..200 {
        let mut time = 0.;
        let times: Vec<f32> = (0..5)
            .map(|_| {
                time += 0.02 + next(1.).abs();
                time
            })
            .collect();
        let mut vector = |_| Vec3::from_array(from_fn(|_| next(5.)));
        let line: Vec<Vec3> = (0..5).map(&mut vector).collect();
        let spline: Vec<Vec3> = (0..15).map(&mut vector).collect();
        let turns: Vec<Quat> = (0..5)
            .map(|_| Quat::from_array(from_fn(|_| next(1.))))
            .collect();
        let lines = vectors(0, &times, &line, Interpolation::Linear);
        let splines = vectors(0, &times, &spline, Interpolation::CubicSpline);
        let arcs = rotations(0, &times, &turns, Interpolation::Linear);
        for _ in 0..20 {
            let segment = (next(1.).abs() * 4.) as usize;
            let (start, end) = (times[segment], times[segment + 1]);
            let time = start + (end - start) * next(1.).abs();
            let span = f64::from(end) - f64::from(start);
            let t = (f64::from(time) - f64::from(start)) / span;

            let [a, b] = [line[segment], line[segment + 1]].map(DVec3::from);
            close(at(&lines, time).translation, a.lerp(b, t).as_vec3());

            let [p, out, into, q] = [1, 2, 3, 4].map(|i| DVec3::from(spline[segment * 3 + i]));
            let (t2, t3) = (t * t, t * t * t);
            let expected = p * (2. * t3 - 3. * t2 + 1.)
                + out * span * (t3 - 2. * t2 + t)
                + q * (3. * t2 - 2. * t3)
                + into * span * (t3 - t2);
            close(at(&splines, time).translation, expected.as_vec3());

            let [a, b] = [turns[segment], turns[segment + 1]].map(|q| {
                let [x, y, z, w] = q.to_array().map(f64::from);
                DVec4::new(x, y, z, w).normalize()
            });
            let b = if a.dot(b) < 0. { -b } else { b };
            let angle = a.dot(b).min(1.).acos();
            if angle < 1e-3 || angle > FRAC_PI_2 as f64 - 1e-3 {
                continue; // Half a turn apart, both ways round are equally short.
            }
            let expected = (a * ((1. - t) * angle).sin() + b * (t * angle).sin()) / angle.sin();
            let [x, y, z, w] = at(&arcs, time).rotation.to_array().map(f64::from);
            let apart = 1. - expected.dot(DVec4::new(x, y, z, w)).abs();
            assert!(apart < 1e-7, "{apart:e} from the arc");
        }
    }
}

#[test]
fn a_clip_moves_what_it_has_channels_for() {
    let turn = Quat::from_rotation_y(PI);
    let clip = Clip::new(
        "move-and-turn",
        vec![
            vectors(
                1,
                &[0., 2.],
                &[Vec3::ZERO, Vec3::X * 2.],
                Interpolation::Linear,
            ),
            rotations(1, &[0., 1.5], &[turn, turn], Interpolation::Linear),
        ],
    )
    .unwrap();
    assert_eq!((clip.name(), clip.duration()), ("move-and-turn", 2.));
    let base = base_pose();
    let mut pose = base.clone();
    clip.sample(1., &mut pose).unwrap();
    close(pose[1].translation, Vec3::X);
    close(pose[1].rotation * Vec3::X, Vec3::NEG_X);
    assert_eq!(pose[1].scale, base[1].scale);
    assert_eq!((pose[0], &pose[2..]), (base[0], &base[2..]));
}

/// Forwards, backwards and at random, through every key.
#[test]
fn a_cursor_changes_no_bit() {
    let clip = fixture();
    let mut cursor = clip.cursor();
    let mut forward: Vec<f32> = (-50..=500).map(|step| step as f32 * 0.0071).collect();
    forward.extend([
        0., 0.13, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1., 1.1, 1.6, 1.8, 2., 37.25, -13.9,
    ]);
    let backward: Vec<f32> = forward.iter().rev().copied().collect();
    let anywhere: Vec<f32> = random(2000).map(|x| x * 5. - 1.5).collect();
    let bits = |pose: &[Transform]| -> Vec<[u32; 10]> {
        pose.iter()
            .map(|t| {
                let [a, b, c] = t.translation.to_array();
                let [d, e, f, g] = t.rotation.to_array();
                let [h, i, j] = t.scale.to_array();
                [a, b, c, d, e, f, g, h, i, j].map(f32::to_bits)
            })
            .collect()
    };
    for time in [forward, backward, anywhere].concat() {
        let (mut plain, mut followed) = (base_pose(), base_pose());
        clip.sample(time, &mut plain).unwrap();
        clip.sample_with_cursor(time, &mut cursor, &mut followed)
            .unwrap();
        assert_eq!(bits(&plain), bits(&followed), "at {time}");
        for transform in &plain {
            assert!((transform.rotation.length() - 1.).abs() < 1e-5, "at {time}");
        }
    }
}

#[test]
fn what_makes_no_track_or_sample_is_refused() {
    let track = |times: &[f32], values: &[Vec3], mode| {
        Track::new(times.into(), values.into(), mode).unwrap_err()
    };
    use Interpolation::{CubicSpline, Linear};
    assert_eq!(track(&[], &[], Linear), TrackError::Empty);
    assert_eq!(
        track(&[1., 1.], &[Vec3::ZERO; 2], Linear),
        TrackError::TimesNotIncreasing { key: 1 }
    );
    assert_eq!(
        track(&[f32::NAN], &[Vec3::ZERO], Linear),
        TrackError::NonFiniteTime { key: 0 }
    );
    assert_eq!(
        track(&[0., 1.], &[Vec3::ZERO; 2], CubicSpline),
        TrackError::ValueCount {
            expected: 6,
            values: 2
        }
    );
    assert_eq!(
        track(&[0., 1.], &[Vec3::ZERO, Vec3::NAN], Linear),
        TrackError::InvalidValue { key: 1 }
    );
    assert_eq!(
        Track::new(vec![0.], vec![Quat::from_xyzw(0., 0., 0., 0.)], Linear),
        Err(TrackError::InvalidValue { key: 0 })
    );
    assert_eq!(Clip::new("", Vec::new()), Err(ClipError::NoChannels));

    let clip = fixture();
    let mut pose = base_pose();
    assert_eq!(
        clip.sample(f32::NAN, &mut pose),
        Err(ClipError::NonFiniteTime)
    );
    assert_eq!(
        clip.sample(0., &mut pose[..4]),
        Err(ClipError::JointOutOfBounds {
            joint: 4,
            joints: 4
        })
    );
    assert_eq!(
        clip.sample_with_cursor(0., &mut walk(1.).cursor(), &mut pose),
        Err(ClipError::CursorMismatch)
    );
    assert_eq!(pose, base_pose());
}

#[test]
fn clips_count_by_their_weight() {
    let (idle, walk) = (walk(0.), walk(4.));
    let mut workspace = BlendWorkspace::default();
    let mut blend = |weights: &[(&Clip, f32, f32)]| {
        let samples: Vec<_> = weights
            .iter()
            .map(|&(clip, time, weight)| ClipSample { clip, time, weight })
            .collect();
        let mut output = [Transform::IDENTITY];
        workspace
            .sample(&samples, &[Transform::IDENTITY], &mut output)
            .map(|()| output[0])
    };
    // 3d-lab's numbers.
    let x = |t: Result<Transform, BlendError>| t.unwrap().translation;
    close(
        x(blend(&[(&idle, 0.5, 0.75), (&walk, 0.5, 0.25)])),
        Vec3::X * 0.5,
    );
    close(
        x(blend(&[(&idle, 0.8, 0.25), (&walk, 0.8, 0.75)])),
        Vec3::X * 2.4,
    );
    // Weights count relative to their sum, and three average as two do.
    close(
        x(blend(&[(&idle, 0.8, 1.), (&walk, 0.8, 3.)])),
        Vec3::X * 2.4,
    );
    let three = [(&walk, 0., 1.), (&walk, 0.5, 1.), (&walk, 1., 2.)];
    close(x(blend(&three)), Vec3::X * 2.5);
    // One alone, or beside clips that count nothing, is itself.
    for weights in [
        &[(&walk, 0.3, 0.2)][..],
        &[(&idle, 0.9, 0.), (&walk, 0.3, 0.2), (&idle, 0.4, 0.)],
    ] {
        let mut alone = [Transform::IDENTITY];
        walk.sample(0.3, &mut alone).unwrap();
        assert_eq!(blend(weights), Ok(alone[0]));
    }
    for weights in [
        &[][..],
        &[(&walk, 0., 0.)],
        &[(&walk, 0., -1.), (&idle, 0., 2.)],
        &[(&walk, 0., f32::NAN)],
        &[(&walk, 0., f32::MAX), (&idle, 0., f32::MAX)],
    ] {
        assert_eq!(blend(weights), Err(BlendError::InvalidWeight));
    }
    assert_eq!(
        blend(&[(&walk, 0., 1.), (&walk, f32::NAN, 1.)]),
        Err(BlendError::Clip(ClipError::NonFiniteTime))
    );
}

/// Also where only one of the clips turns the joint: the other counts as the base pose.
#[test]
fn blended_rotations_take_the_shorter_arc() {
    let quarter = Quat::from_rotation_z(FRAC_PI_2);
    let turn = Clip::new(
        "turn",
        vec![rotations(0, &[0.], &[-quarter], Interpolation::Step)],
    )
    .unwrap();
    let sample = |clip, weight| ClipSample {
        clip,
        time: 0.,
        weight,
    };
    let still = walk(0.);
    let mut output = [Transform::IDENTITY];
    BlendWorkspace::default()
        .sample(
            &[sample(&still, 1.), sample(&turn, 1.)],
            &[Transform::IDENTITY],
            &mut output,
        )
        .unwrap();
    let half = Vec3::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.);
    close(output[0].rotation * Vec3::X, half);

    let turned = [Transform {
        rotation: -quarter,
        ..Transform::IDENTITY
    }];
    blend_poses(&[Transform::IDENTITY], &turned, 0.5, &mut output).unwrap();
    close(output[0].rotation * Vec3::X, half);
}

#[test]
fn poses_blend_within_their_weight_and_length_alone() {
    let (one, two) = ([Transform::IDENTITY], [Transform::IDENTITY; 2]);
    let mut output = [Transform::IDENTITY];
    for weight in [-0.1, 1.1, f32::NAN] {
        let refused = blend_poses(&one, &one, weight, &mut output);
        assert_eq!(refused, Err(BlendError::InvalidWeight));
    }
    assert_eq!(
        blend_poses(&one, &two, 0.5, &mut output),
        Err(BlendError::PoseLengthMismatch {
            expected: 1,
            actual: 2
        })
    );
}

/// `World::set_skin`'s palette: parents, the nodes between joints and the bind pose.
#[test]
fn a_pose_becomes_a_palette() {
    let joint = |name: &str, parent, base, at: Vec3, bound: Vec3| Joint {
        name: name.into(),
        parent,
        base,
        rest: Transform {
            translation: at,
            ..Transform::IDENTITY
        },
        inverse_bind: Mat4::from_translation(-bound),
    };
    // The hand before the arm it hangs from, through a helper a metre on.
    let helper = Mat4::from_translation(Vec3::X);
    let skeleton = Skeleton::new(vec![
        joint("hand", Some(1), helper, Vec3::X, Vec3::new(2., 1., 0.)),
        joint("arm", None, Mat4::IDENTITY, Vec3::Y, Vec3::Y),
    ])
    .unwrap();
    for matrix in skeleton.rest_palette() {
        assert!(matrix.abs_diff_eq(Mat4::IDENTITY, 1e-6), "{matrix}");
    }
    let mut pose = skeleton.rest_pose();
    pose[1].rotation = Quat::from_rotation_z(FRAC_PI_2);
    let mut palette = vec![Mat4::ZERO; 9];
    skeleton.palette_into(&pose, &mut palette);
    assert_eq!(palette, skeleton.palette(&pose));
    // The hand's vertices, bound at (2, 1), go up with the arm.
    let hand = palette[0].transform_point3(Vec3::new(2., 1., 0.));
    close(hand, Vec3::new(0., 3., 0.));
}

/// A figure's frame, once the buffers are there.
#[test]
fn a_frame_allocates_nothing() {
    let joints = (0..JOINTS)
        .map(|i| Joint {
            name: String::new(),
            parent: i.checked_sub(1),
            base: Mat4::IDENTITY,
            rest: Transform::IDENTITY,
            inverse_bind: Mat4::IDENTITY,
        })
        .collect();
    let skeleton = Skeleton::new(joints).unwrap();
    let (from, to) = (fixture(), walk(1.));
    let clock = |clip: &Clip| PlaybackClock::new(clip.duration(), PlaybackMode::Loop).unwrap();
    let transition = TransitionClock::new(0.25, TransitionCurve::SmoothStep).unwrap();
    let mut fade = CrossFade::new(clock(&from), clock(&to), transition);
    let base = skeleton.rest_pose();
    let (mut pose, mut palette) = (base.clone(), Vec::new());
    let mut workspace = BlendWorkspace::default();
    let mut frame = || {
        fade.advance(0.05).unwrap();
        fade.sample(&from, &to, &mut workspace, &base, &mut pose)
            .unwrap();
        skeleton.palette_into(&pose, &mut palette);
    };
    frame();
    let work = allocation_counter::measure(|| (0..10).for_each(|_| frame()));
    assert_eq!(work.count_total, 0);
}
