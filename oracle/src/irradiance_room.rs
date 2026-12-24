//! The rooms of the `irradiance_room` scenario (#669), shared by the scenario, which draws them, and
//! `bin/bake_irradiance.rs`, which bakes their irradiance volumes: a stone hall with one window
//! the sun falls through, and behind an archway a chamber without any light of its own.

use render_engine::glam::{UVec3, Vec3};

/// An axis-aligned block of one colour.
#[derive(Clone, Copy)]
pub struct Block {
    pub min: Vec3,
    pub max: Vec3,
    /// Linear RGB.
    pub albedo: Vec3,
}

/// A ball: centre, radius, albedo.
pub const BALL: (Vec3, f32, Vec3) = (Vec3::new(1.2, 0.6, -0.6), 0.6, Vec3::new(0.75, 0.73, 0.70));

/// The sun: the direction its light travels (not normalised), its colour and illuminance (lux).
pub const SUN_DIRECTION: Vec3 = Vec3::new(0.80, -0.62, -0.22);
pub const SUN_COLOR: Vec3 = Vec3::new(1.0, 0.92, 0.80);
pub const SUN_ILLUMINANCE: f32 = 60_000.0;

const STONE: Vec3 = Vec3::new(0.52, 0.48, 0.42);
const FLOOR: Vec3 = Vec3::new(0.42, 0.36, 0.30);
const RED: Vec3 = Vec3::new(0.60, 0.13, 0.08);
const BLUE: Vec3 = Vec3::new(0.10, 0.22, 0.52);
const WOOD: Vec3 = Vec3::new(0.45, 0.29, 0.15);

/// Every block: floor and ceiling, the hall's walls (x ±4, z ±5, 4 m high, 0.3 m thick) around
/// the window and the archway, the chamber's (x ±2, z −10.3 to −5.3, 3 m high), then what
/// stands in them.
pub fn blocks() -> Vec<Block> {
    let block = |min: [f32; 3], max: [f32; 3], albedo| Block {
        min: Vec3::from(min),
        max: Vec3::from(max),
        albedo,
    };
    vec![
        // The hall.
        block([-4.3, -0.3, -10.6], [4.3, 0.0, 5.3], FLOOR),
        block([-4.3, 4.0, -5.3], [4.3, 4.3, 5.3], STONE),
        block([4.0, 0.0, -5.3], [4.3, 4.0, 5.3], RED),
        block([-4.0, 0.0, 5.0], [4.0, 4.0, 5.3], STONE),
        // The window wall: z −2.6 to 0.2, y 1 to 3 is open.
        block([-4.3, 0.0, -5.3], [-4.0, 4.0, -2.6], STONE),
        block([-4.3, 0.0, 0.2], [-4.0, 4.0, 5.3], STONE),
        block([-4.3, 0.0, -2.6], [-4.0, 1.0, 0.2], STONE),
        block([-4.3, 3.0, -2.6], [-4.0, 4.0, 0.2], STONE),
        // The archway wall: x −1.1 to 1.1 is open to 2.4 m.
        block([-4.0, 0.0, -5.3], [-1.1, 4.0, -5.0], STONE),
        block([1.1, 0.0, -5.3], [4.0, 4.0, -5.0], STONE),
        block([-1.1, 2.4, -5.3], [1.1, 4.0, -5.0], STONE),
        // The chamber.
        block([-2.3, 3.0, -10.6], [2.3, 3.3, -5.3], STONE),
        block([-2.3, 0.0, -10.6], [-2.0, 3.0, -5.3], BLUE),
        block([2.0, 0.0, -10.6], [2.3, 3.0, -5.3], STONE),
        block([-2.0, 0.0, -10.6], [2.0, 3.0, -10.3], STONE),
        // A pillar and two crates in the hall, a plinth in the chamber.
        block([-2.6, 0.0, -3.9], [-2.0, 4.0, -3.3], STONE),
        block([2.3, 0.0, -3.4], [3.4, 1.1, -2.3], WOOD),
        block([2.5, 1.1, -3.2], [3.2, 1.8, -2.5], WOOD),
        block([-0.4, 0.0, -8.6], [0.4, 0.9, -7.8], STONE),
    ]
}

/// A volume's box and grid.
pub struct VolumeBox {
    pub name: &'static str,
    pub min: Vec3,
    pub max: Vec3,
    pub voxels: UVec3,
    /// `IrradianceVolume::falloff`.
    pub falloff: Vec3,
}

/// Where the hall's volume gives way to the chamber's: the hall's weight falls from 1 to 0 from
/// z −5.0 to −5.6, the chamber's rises to 1 over the same 0.6 m, so they always add up to 1.
/// Both volumes' far ends in z lie past the walls by their falloff, and every face lies outside
/// the masonry, so nothing the camera sees is without full weight.
const HANDOVER: f32 = 0.6;

pub fn volumes() -> [VolumeBox; 2] {
    let volume = |name, min: [f32; 3], max: [f32; 3], voxels: [u32; 3]| {
        let (min, max) = (Vec3::from(min), Vec3::from(max));
        VolumeBox {
            name,
            min,
            max,
            voxels: UVec3::from(voxels),
            falloff: Vec3::new(0.0, 0.0, HANDOVER / (max.z - min.z)),
        }
    };
    [
        volume("hall", [-4.4, -0.35, -5.6], [4.4, 4.35, 6.0], [18, 10, 24]),
        volume(
            "chamber",
            [-2.4, -0.35, -11.2],
            [2.4, 3.35, -5.0],
            [10, 8, 13],
        ),
    ]
}
