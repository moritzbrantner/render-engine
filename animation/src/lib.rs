//! Poses skinned figures for render-engine (#668), so a game writes no playback of its own.
//!
//! - [`Skeleton`]: a skin's joints, and the palette of a pose of them: what the engine's
//!   `World::set_skin` takes. A pose is a slice with one [`Transform`] per joint.
//! - [`Clip`]: keyframed joint [`Channel`]s (step, linear or cubic spline), sampled at a time into
//!   a pose.
//! - [`BlendWorkspace`]: several clips by weight; [`blend_poses`] for two poses at hand.
//! - [`PlaybackClock`] turns frame times into clip time (loop or clamp, forward or back, at a
//!   speed), and [`CrossFade`] runs two of them while one clip takes over from the other.
//!
//! A clip writes only the channels it has. Whoever samples starts from a base pose, usually
//! [`Skeleton::rest_pose`], so a joint no clip moves rests.
//!
//! ```
//! use render_engine_animation::*;
//! # use glam::{Mat4, Quat, Vec3};
//! # let joint = Joint { name: "arm".into(), parent: None, base: Mat4::IDENTITY,
//! #     rest: Transform::IDENTITY, inverse_bind: Mat4::IDENTITY };
//! # let skeleton = Skeleton::new(vec![joint])?;
//! # let track = Track::new(vec![0., 1.], vec![Vec3::ZERO, Vec3::X], Interpolation::Linear)?;
//! # let idle = Clip::new("idle", vec![Channel::Translation { joint: 0, track }])?;
//! # let walk = idle.clone();
//! // A figure starts to walk, over a quarter of a second.
//! let mut fade = CrossFade::new(
//!     PlaybackClock::new(idle.duration(), PlaybackMode::Loop)?,
//!     PlaybackClock::new(walk.duration(), PlaybackMode::Loop)?,
//!     TransitionClock::new(0.25, TransitionCurve::SmoothStep)?,
//! );
//! let rest = skeleton.rest_pose();
//! let (mut pose, mut palette) = (rest.clone(), Vec::new());
//! let mut workspace = BlendWorkspace::default();
//! // Every frame:
//! # let frame_seconds = 1. / 60.;
//! fade.advance(frame_seconds)?;
//! fade.sample(&idle, &walk, &mut workspace, &rest, &mut pose)?;
//! skeleton.palette_into(&pose, &mut palette);
//! // world.set_skin(skin, &palette);
//! // Once `fade.transition().is_complete()`, `fade.into_target()` plays on alone.
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! What runs when (state machines, layers, root motion) stays in the consumer. Nothing here
//! allocates once its buffers have grown to the skeleton.

mod blend;
mod clip;
mod playback;
mod skeleton;

pub use blend::{BlendError, BlendWorkspace, ClipSample, blend_poses};
pub use clip::{Channel, Clip, ClipError, Interpolation, SampleCursor, Track, TrackError, Value};
pub use playback::{
    CrossFade, CrossFadeFrame, PlaybackClock, PlaybackDirection, PlaybackError, PlaybackMode,
    TransitionClock, TransitionCurve,
};
pub use skeleton::{Joint, Skeleton, SkeletonError, Transform};
