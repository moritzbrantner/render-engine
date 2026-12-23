//! Frame times into clip times and cross-fade weights.
//!
//! Every clock adds up the seconds it was given in `f64` and derives its time from the total,
//! where stepping a wrapped `f32` would drift. So the same seconds in other frames come to the
//! same clip time, weight and pose.

use crate::{BlendError, BlendWorkspace, Clip, ClipError, ClipSample, Transform};
use std::fmt;

/// Within this many cycles of a cycle's end, a clock is at it. Durations are `f32`, so 36 frames
/// of 1/60 s must complete a transition of `0.6_f32`, which is a little above 0.6; and frames that
/// add up to a loop's end must not land on either side of it by rounding.
const BOUNDARY_EPSILON_CYCLES: f64 = 1.0e-6;

/// What a [`PlaybackClock`] does past the clip's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackMode {
    /// Holds the last pose (the first when reversed).
    Clamp,
    /// Starts again.
    Loop,
}

/// Which way clip time runs. Frame times are never negative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackDirection {
    Forward,
    Reverse,
}

/// Why a clock refused a number. It is then as it was before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackError {
    /// A clip's or a transition's duration that is not finite and positive.
    InvalidDuration,
    /// A speed that is not finite, or negative.
    InvalidSpeed,
    /// A frame time that is not finite, or negative.
    InvalidDelta,
    /// The seconds added up would no longer be finite.
    TimeOverflow,
}

impl fmt::Display for PlaybackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidDuration => "a duration must be finite and positive",
            Self::InvalidSpeed => "a playback speed must be finite and not negative",
            Self::InvalidDelta => "a frame time must be finite and not negative",
            Self::TimeOverflow => "the playback time is no longer finite",
        })
    }
}

impl std::error::Error for PlaybackError {}

fn positive(duration: f32) -> Result<f64, PlaybackError> {
    if duration.is_finite() && duration > 0. {
        Ok(duration.into())
    } else {
        Err(PlaybackError::InvalidDuration)
    }
}

/// `total` seconds after another `delta` at `speed`.
fn accumulate(total: f64, delta: f64, speed: f64, duration: f64) -> Result<f64, PlaybackError> {
    if !delta.is_finite() || delta < 0. {
        return Err(PlaybackError::InvalidDelta);
    }
    let next = total + speed * delta;
    if next.is_finite() && (next / duration).is_finite() {
        Ok(next)
    } else {
        Err(PlaybackError::TimeOverflow)
    }
}

fn snap(cycles: f64) -> f64 {
    let nearest = cycles.round();
    if (cycles - nearest).abs() <= BOUNDARY_EPSILON_CYCLES {
        nearest
    } else {
        cycles
    }
}

/// Where one figure is in one clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaybackClock {
    duration: f64,
    mode: PlaybackMode,
    direction: PlaybackDirection,
    speed: f64,
    /// Clip seconds since the start, before clamping or wrapping.
    travelled: f64,
}

impl PlaybackClock {
    /// At the start of a clip of `duration` seconds ([`Clip::duration`]), forward at its own
    /// speed. A clip of a single pose has no duration and needs no clock: sample it at zero.
    pub fn new(duration: f32, mode: PlaybackMode) -> Result<Self, PlaybackError> {
        Ok(Self {
            duration: positive(duration)?,
            mode,
            direction: PlaybackDirection::Forward,
            speed: 1.,
            travelled: 0.,
        })
    }

    pub fn with_direction(mut self, direction: PlaybackDirection) -> Self {
        self.direction = direction;
        self
    }

    pub fn with_speed(mut self, speed: f64) -> Result<Self, PlaybackError> {
        self.set_speed(speed)?;
        Ok(self)
    }

    /// Clip seconds to a second from now on; the clock stays where it is.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), PlaybackError> {
        if !speed.is_finite() || speed < 0. {
            return Err(PlaybackError::InvalidSpeed);
        }
        self.speed = speed;
        Ok(())
    }

    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// Clip seconds since the start, before clamping or wrapping.
    pub fn travelled_seconds(&self) -> f64 {
        self.travelled
    }

    /// Moves on by a frame of `delta` seconds; the clip time it comes to.
    pub fn advance(&mut self, delta: f64) -> Result<f32, PlaybackError> {
        self.travelled = accumulate(self.travelled, delta, self.speed, self.duration)?;
        Ok(self.clip_time())
    }

    fn cycles(&self) -> f64 {
        snap(self.travelled / self.duration)
    }

    /// How often the clip has played through; at most once when clamping.
    pub fn completed_cycles(&self) -> u64 {
        let cycles = self.cycles().floor();
        match self.mode {
            PlaybackMode::Clamp => cycles.min(1.) as u64,
            PlaybackMode::Loop => cycles as u64,
        }
    }

    /// Whether a clamped clock has reached the pose it holds.
    pub fn is_finished(&self) -> bool {
        self.mode == PlaybackMode::Clamp && self.cycles() >= 1.
    }

    /// The time to sample the clip at, in `0..=duration`.
    pub fn clip_time(&self) -> f32 {
        let cycles = self.cycles();
        let fraction = match self.mode {
            PlaybackMode::Clamp => cycles.min(1.),
            PlaybackMode::Loop => cycles - cycles.floor(),
        };
        let fraction = match self.direction {
            PlaybackDirection::Forward => fraction,
            PlaybackDirection::Reverse => 1. - fraction,
        };
        (fraction * self.duration) as f32
    }

    /// Back to the start.
    pub fn reset(&mut self) {
        self.travelled = 0.;
    }

    /// [`Clip::sample`] at [`PlaybackClock::clip_time`].
    pub fn sample(&self, clip: &Clip, pose: &mut [Transform]) -> Result<(), ClipError> {
        clip.sample(self.clip_time(), pose)
    }
}

/// A transition's progress into the weight of what comes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionCurve {
    Linear,
    /// Eases in and out.
    SmoothStep,
}

impl TransitionCurve {
    pub fn weight(self, progress: f32) -> f32 {
        let progress = progress.clamp(0., 1.);
        match self {
            Self::Linear => progress,
            Self::SmoothStep => progress * progress * (3. - 2. * progress),
        }
    }
}

/// How far a transition is. It runs in real seconds, whatever the speed of the clips in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionClock {
    duration: f64,
    elapsed: f64,
    curve: TransitionCurve,
}

impl TransitionClock {
    pub fn new(duration: f32, curve: TransitionCurve) -> Result<Self, PlaybackError> {
        Ok(Self {
            duration: positive(duration)?,
            elapsed: 0.,
            curve,
        })
    }

    /// Moves on by a frame of `delta` seconds; the weight it comes to.
    pub fn advance(&mut self, delta: f64) -> Result<f32, PlaybackError> {
        self.elapsed = accumulate(self.elapsed, delta, 1., self.duration)?;
        Ok(self.weight())
    }

    pub fn elapsed_seconds(&self) -> f64 {
        self.elapsed
    }

    /// The share of its duration that has passed, in `0..=1`.
    pub fn progress(&self) -> f32 {
        snap(self.elapsed / self.duration).min(1.) as f32
    }

    /// [`TransitionClock::progress`] through its curve.
    pub fn weight(&self) -> f32 {
        self.curve.weight(self.progress())
    }

    pub fn is_complete(&self) -> bool {
        self.progress() >= 1.
    }

    /// Back to the start.
    pub fn reset(&mut self) {
        self.elapsed = 0.;
    }
}

/// A [`CrossFade`] at one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossFadeFrame {
    pub from_time: f32,
    pub to_time: f32,
    pub progress: f32,
    /// How much the incoming clip counts; the outgoing one counts the rest.
    pub weight: f32,
    pub complete: bool,
}

/// One clip taking over from another, both playing on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossFade {
    from: PlaybackClock,
    to: PlaybackClock,
    transition: TransitionClock,
}

impl CrossFade {
    /// `from` is the outgoing clip's clock, as far as it has come.
    pub fn new(from: PlaybackClock, to: PlaybackClock, transition: TransitionClock) -> Self {
        Self {
            from,
            to,
            transition,
        }
    }

    pub fn from_clock(&self) -> &PlaybackClock {
        &self.from
    }

    pub fn to_clock(&self) -> &PlaybackClock {
        &self.to
    }

    pub fn transition(&self) -> &TransitionClock {
        &self.transition
    }

    pub fn frame(&self) -> CrossFadeFrame {
        CrossFadeFrame {
            from_time: self.from.clip_time(),
            to_time: self.to.clip_time(),
            progress: self.transition.progress(),
            weight: self.transition.weight(),
            complete: self.transition.is_complete(),
        }
    }

    /// Moves all three clocks on by a frame of `delta` seconds, or none of them on an error.
    pub fn advance(&mut self, delta: f64) -> Result<CrossFadeFrame, PlaybackError> {
        let mut next = *self;
        next.from.advance(delta)?;
        next.to.advance(delta)?;
        next.transition.advance(delta)?;
        *self = next;
        Ok(self.frame())
    }

    /// Both clips over `base`, blended by the transition's weight into `output`.
    pub fn sample(
        &self,
        from: &Clip,
        to: &Clip,
        workspace: &mut BlendWorkspace,
        base: &[Transform],
        output: &mut [Transform],
    ) -> Result<(), BlendError> {
        let frame = self.frame();
        let samples = [
            ClipSample {
                clip: from,
                time: frame.from_time,
                weight: 1. - frame.weight,
            },
            ClipSample {
                clip: to,
                time: frame.to_time,
                weight: frame.weight,
            },
        ];
        workspace.sample(&samples, base, output)
    }

    /// The incoming clip's clock, to play on alone once the transition is complete.
    pub fn into_target(self) -> PlaybackClock {
        self.to
    }
}
