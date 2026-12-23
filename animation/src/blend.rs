//! Poses mixed by weight: several clips at once, or two poses at hand.

use crate::{Clip, ClipError, Transform};
use std::fmt;

/// Why poses could not be blended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlendError {
    /// A weight of [`blend_poses`] outside `0..=1`; one of [`BlendWorkspace::sample`] that is
    /// negative or not finite, or all of them zero.
    InvalidWeight,
    PoseLengthMismatch {
        expected: usize,
        actual: usize,
    },
    Clip(ClipError),
}

impl fmt::Display for BlendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWeight => write!(f, "invalid blend weights"),
            Self::PoseLengthMismatch { expected, actual } => {
                write!(f, "a pose of {actual} joints where {expected} are blended")
            }
            Self::Clip(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BlendError {}

impl From<ClipError> for BlendError {
    fn from(error: ClipError) -> Self {
        Self::Clip(error)
    }
}

/// `left` towards `right` by `weight` in `0..=1`: positions and scales on a line, rotations on
/// the shorter arc.
pub fn blend_poses(
    left: &[Transform],
    right: &[Transform],
    weight: f32,
    output: &mut [Transform],
) -> Result<(), BlendError> {
    if !(0.0..=1.0).contains(&weight) {
        return Err(BlendError::InvalidWeight);
    }
    same_length(left.len(), right.len())?;
    same_length(left.len(), output.len())?;
    for ((output, left), right) in output.iter_mut().zip(left).zip(right) {
        *output = left.blended(right, weight);
    }
    Ok(())
}

fn same_length(expected: usize, actual: usize) -> Result<(), BlendError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BlendError::PoseLengthMismatch { expected, actual })
    }
}

/// A clip at a time ([`PlaybackClock::clip_time`](crate::PlaybackClock::clip_time)), and how much
/// it counts in a blend.
#[derive(Clone, Copy, Debug)]
pub struct ClipSample<'a> {
    pub clip: &'a Clip,
    pub time: f32,
    pub weight: f32,
}

/// Blends clips, keeping the pose it samples them into from frame to frame. One serves any
/// number of figures.
#[derive(Clone, Debug, Default)]
pub struct BlendWorkspace {
    pose: Vec<Transform>,
}

impl BlendWorkspace {
    /// Each clip sampled over `base`, averaged by weight into `output`. The weights need not add
    /// up to one: they count relative to their sum, and a clip of weight zero is not sampled.
    ///
    /// Rotations are joined one clip after another on the shorter arc, which for two clips is a
    /// slerp. With three or more far apart, their order in `samples` changes the result a little.
    ///
    /// `output` stays as it was after an error.
    pub fn sample(
        &mut self,
        samples: &[ClipSample],
        base: &[Transform],
        output: &mut [Transform],
    ) -> Result<(), BlendError> {
        same_length(base.len(), output.len())?;
        let mut total = 0.;
        for sample in samples {
            if !sample.weight.is_finite() || sample.weight < 0. {
                return Err(BlendError::InvalidWeight);
            }
            total += sample.weight;
            sample.clip.check(sample.time, base)?;
        }
        if total <= 0. || !total.is_finite() {
            return Err(BlendError::InvalidWeight);
        }
        let mut blended = 0.;
        for sample in samples.iter().filter(|s| s.weight > 0.) {
            if blended == 0. {
                output.copy_from_slice(base);
                sample.clip.sample(sample.time, output)?;
            } else {
                self.pose.clear();
                self.pose.extend_from_slice(base);
                sample.clip.sample(sample.time, &mut self.pose)?;
                let share = sample.weight / (blended + sample.weight);
                for (output, pose) in output.iter_mut().zip(&self.pose) {
                    *output = output.blended(pose, share);
                }
            }
            blended += sample.weight;
        }
        Ok(())
    }
}
