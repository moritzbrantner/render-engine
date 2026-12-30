//! Moving liquid and gas from a simulation, drawn: [`LiquidSurface`] wraps droplets in one
//! smooth surface for a [`WaterMaterial`](crate::material::WaterMaterial), [`Steam`] turns gas
//! parcels into soft lit particles. Both take plain positions, radii and depths in metres each
//! frame, so any simulation can feed them; physics-engine's `fluid` is the one they are made
//! for (`docs/fluids.md`).

mod field;
mod steam;
mod surface;

pub use steam::{Puff, Steam};
pub use surface::{LiquidSurface, LiquidSurfaceConfig, SurfaceWork};

use glam::Vec3;

/// A droplet of a [`LiquidSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blob {
    pub position: Vec3,
    /// Of the ball holding the droplet's volume, metres.
    pub radius: f32,
    /// m/s; draws a droplet in the air out along its way.
    pub velocity: Vec3,
    /// The surface it lies on; `None` in the air.
    pub lying: Option<Lying>,
    /// How much of the material's foam it wears, 0 to 1.
    pub foam: f32,
}

/// What a droplet lies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lying {
    /// A point of the surface under the droplet.
    pub point: Vec3,
    /// Out of the surface, unit.
    pub normal: Vec3,
    /// How deep the liquid stands there, metres.
    pub depth: f32,
}
