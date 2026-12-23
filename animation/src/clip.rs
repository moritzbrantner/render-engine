//! Keyframed clips and how one is sampled into a pose.

use crate::Transform;
use glam::{Quat, Vec3};
use std::fmt;

/// How a track goes from one key to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    /// Holds a key until the next one.
    Step,
    /// A straight line; for rotations the shorter arc at constant speed (slerp).
    Linear,
    /// glTF's cubic Hermite spline, through tangents the track has at each key.
    CubicSpline,
}

/// What a [`Track`] animates: a [`Vec3`] or a rotation.
pub trait Value: Copy {
    /// Whether every component is finite.
    fn is_finite(self) -> bool;
    /// It as a key: a rotation at unit length. `None` where it is none.
    fn key(self) -> Option<Self>;
    /// Between two keys, `t` in `0..=1`.
    fn between(self, end: Self, t: f32) -> Self;
    /// The sum of `(value, weight)` terms of a spline segment that begins at key `self`.
    fn spline(self, terms: [(Self, f32); 4]) -> Self;
}

impl Value for Vec3 {
    fn is_finite(self) -> bool {
        Vec3::is_finite(self)
    }

    fn key(self) -> Option<Self> {
        self.is_finite().then_some(self)
    }

    fn between(self, end: Self, t: f32) -> Self {
        self.lerp(end, t)
    }

    fn spline(self, terms: [(Self, f32); 4]) -> Self {
        terms
            .into_iter()
            .map(|(value, weight)| value * weight)
            .sum()
    }
}

impl Value for Quat {
    fn is_finite(self) -> bool {
        Quat::is_finite(self)
    }

    fn key(self) -> Option<Self> {
        unit(self)
    }

    fn between(self, end: Self, t: f32) -> Self {
        self.slerp(end, t).normalize()
    }

    fn spline(self, terms: [(Self, f32); 4]) -> Self {
        let sum = terms
            .into_iter()
            .fold(Quat::from_xyzw(0., 0., 0., 0.), |sum, (value, weight)| {
                sum + value * weight
            });
        // Half way between opposite keys the spline can pass through zero, which is no rotation.
        unit(sum).unwrap_or(self)
    }
}

fn unit(q: Quat) -> Option<Quat> {
    let length = q.length();
    (length.is_finite() && length > 1e-6).then(|| q / length)
}

/// The keys of one animated value.
#[derive(Clone, Debug, PartialEq)]
pub struct Track<T> {
    times: Vec<f32>,
    values: Vec<T>,
    interpolation: Interpolation,
}

/// Why [`Track::new`] refused its keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackError {
    Empty,
    /// `values` for a track that needs `expected`.
    ValueCount {
        expected: usize,
        values: usize,
    },
    NonFiniteTime {
        key: usize,
    },
    TimesNotIncreasing {
        key: usize,
    },
    /// A key or a tangent that is not finite, or a rotation of no length.
    InvalidValue {
        key: usize,
    },
}

impl fmt::Display for TrackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "a track without keys"),
            Self::ValueCount { expected, values } => {
                write!(f, "{values} values where the keys need {expected}")
            }
            Self::NonFiniteTime { key } => write!(f, "key {key} has no finite time"),
            Self::TimesNotIncreasing { key } => {
                write!(f, "key {key} is not after the one before it")
            }
            Self::InvalidValue { key } => write!(f, "key {key} has an invalid value"),
        }
    }
}

impl std::error::Error for TrackError {}

impl<T: Value> Track<T> {
    /// Keys at `times` in seconds, each after the one before. `values` has one per key; with
    /// [`Interpolation::CubicSpline`] three, as glTF orders them: the tangent into the key, the
    /// key, the tangent out of it. Rotations need not be of unit length.
    pub fn new(
        times: Vec<f32>,
        mut values: Vec<T>,
        interpolation: Interpolation,
    ) -> Result<Self, TrackError> {
        if times.is_empty() {
            return Err(TrackError::Empty);
        }
        for (key, time) in times.iter().enumerate() {
            if !time.is_finite() {
                return Err(TrackError::NonFiniteTime { key });
            }
            if key > 0 && *time <= times[key - 1] {
                return Err(TrackError::TimesNotIncreasing { key });
            }
        }
        let (stride, at) = match interpolation {
            Interpolation::Step | Interpolation::Linear => (1, 0),
            Interpolation::CubicSpline => (3, 1),
        };
        let expected = times.len() * stride;
        if values.len() != expected {
            return Err(TrackError::ValueCount {
                expected,
                values: values.len(),
            });
        }
        for (key, values) in values.chunks_exact_mut(stride).enumerate() {
            match values[at].key() {
                Some(value) if values.iter().all(|v| v.is_finite()) => values[at] = value,
                _ => return Err(TrackError::InvalidValue { key }),
            }
        }
        Ok(Self {
            times,
            values,
            interpolation,
        })
    }

    fn end(&self) -> f32 {
        self.times[self.times.len() - 1]
    }

    fn key(&self, key: usize) -> T {
        match self.interpolation {
            Interpolation::Step | Interpolation::Linear => self.values[key],
            Interpolation::CubicSpline => self.values[key * 3 + 1],
        }
    }

    /// The value at `time`: the first key's before it, the last key's after. `segment` is where
    /// the last sample was found, tried first together with the one after it; it changes nothing
    /// but the cost.
    fn sample(&self, time: f32, segment: &mut usize) -> T {
        let times = &self.times;
        let last = times.len() - 1;
        if time <= times[0] {
            return self.key(0);
        }
        if time >= times[last] {
            return self.key(last);
        }
        let holds = |s: usize| s < last && times[s] <= time && time < times[s + 1];
        if !holds(*segment) {
            *segment = if holds(*segment + 1) {
                *segment + 1
            } else {
                times.partition_point(|&key| key <= time) - 1
            };
        }
        let at = *segment;
        let span = times[at + 1] - times[at];
        let t = (time - times[at]) / span;
        match self.interpolation {
            Interpolation::Step => self.values[at],
            Interpolation::Linear => self.values[at].between(self.values[at + 1], t),
            Interpolation::CubicSpline => {
                let [start, out, into, end] = [1, 2, 3, 4].map(|i| self.values[at * 3 + i]);
                let (t2, t3) = (t * t, t * t * t);
                start.spline([
                    (start, 2. * t3 - 3. * t2 + 1.),
                    (out, span * (t3 - 2. * t2 + t)),
                    (end, 3. * t2 - 2. * t3),
                    (into, span * (t3 - t2)),
                ])
            }
        }
    }
}

/// One animated part of one joint's [`Transform`].
#[derive(Clone, Debug, PartialEq)]
pub enum Channel {
    Translation { joint: usize, track: Track<Vec3> },
    Rotation { joint: usize, track: Track<Quat> },
    Scale { joint: usize, track: Track<Vec3> },
}

impl Channel {
    /// The joint it moves: an index into the pose.
    pub fn joint(&self) -> usize {
        match self {
            Self::Translation { joint, .. }
            | Self::Rotation { joint, .. }
            | Self::Scale { joint, .. } => *joint,
        }
    }

    fn end(&self) -> f32 {
        match self {
            Self::Translation { track, .. } | Self::Scale { track, .. } => track.end(),
            Self::Rotation { track, .. } => track.end(),
        }
    }

    fn sample(&self, time: f32, segment: &mut usize, pose: &mut [Transform]) {
        match self {
            Self::Translation { joint, track } => {
                pose[*joint].translation = track.sample(time, segment);
            }
            Self::Rotation { joint, track } => pose[*joint].rotation = track.sample(time, segment),
            Self::Scale { joint, track } => pose[*joint].scale = track.sample(time, segment),
        }
    }
}

/// Why a [`Clip`] could not be made or sampled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipError {
    NoChannels,
    NonFiniteTime,
    /// The pose has `joints`, of which the clip moves number `joint`.
    JointOutOfBounds {
        joint: usize,
        joints: usize,
    },
    /// The cursor is another clip's.
    CursorMismatch,
}

impl fmt::Display for ClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoChannels => write!(f, "a clip without channels"),
            Self::NonFiniteTime => write!(f, "a clip sampled at no finite time"),
            Self::JointOutOfBounds { joint, joints } => {
                write!(f, "the clip moves joint {joint} of a pose of {joints}")
            }
            Self::CursorMismatch => write!(f, "the cursor is another clip's"),
        }
    }
}

impl std::error::Error for ClipError {}

/// An animation of a skeleton's joints.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    name: String,
    duration: f32,
    last_joint: usize,
    channels: Vec<Channel>,
}

impl Clip {
    pub fn new(name: impl Into<String>, channels: Vec<Channel>) -> Result<Self, ClipError> {
        Ok(Self {
            name: name.into(),
            duration: channels.iter().map(Channel::end).fold(0., f32::max),
            last_joint: channels
                .iter()
                .map(Channel::joint)
                .max()
                .ok_or(ClipError::NoChannels)?,
            channels,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// When its last key is, in seconds; zero for a single pose.
    pub fn duration(&self) -> f32 {
        self.duration
    }

    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }

    /// Writes the pose at `time` over the parts of `pose` it has channels for. Before the first
    /// and after the last key it holds that key: a [`PlaybackClock`](crate::PlaybackClock) loops.
    pub fn sample(&self, time: f32, pose: &mut [Transform]) -> Result<(), ClipError> {
        self.check(time, pose)?;
        for channel in &self.channels {
            channel.sample(time, &mut 0, pose);
        }
        Ok(())
    }

    /// [`Clip::sample`] for one figure that plays on: `cursor` ([`Clip::cursor`]) remembers where
    /// in each channel it was, which finds the next keys without a search.
    pub fn sample_with_cursor(
        &self,
        time: f32,
        cursor: &mut SampleCursor,
        pose: &mut [Transform],
    ) -> Result<(), ClipError> {
        self.check(time, pose)?;
        if cursor.segments.len() != self.channels.len() {
            return Err(ClipError::CursorMismatch);
        }
        for (channel, segment) in self.channels.iter().zip(&mut cursor.segments) {
            channel.sample(time, segment, pose);
        }
        Ok(())
    }

    pub fn cursor(&self) -> SampleCursor {
        SampleCursor {
            segments: vec![0; self.channels.len()],
        }
    }

    pub(crate) fn check(&self, time: f32, pose: &[Transform]) -> Result<(), ClipError> {
        if !time.is_finite() {
            return Err(ClipError::NonFiniteTime);
        }
        if self.last_joint >= pose.len() {
            return Err(ClipError::JointOutOfBounds {
                joint: self.last_joint,
                joints: pose.len(),
            });
        }
        Ok(())
    }
}

/// Where one figure is in a clip's channels ([`Clip::sample_with_cursor`]). It never changes what
/// is sampled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleCursor {
    segments: Vec<usize>,
}
