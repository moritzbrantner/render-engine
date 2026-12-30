//! [`Steam`]: gas parcels as soft, lit particles.

use crate::{
    material::{Sampler, TextureData},
    particles::{
        Emitter, Flipbook, InitModifier, Orient, ParticleBlend, ParticleLighting, ParticleState,
        ParticleTexture, Spawner, TextureMapping, Value,
    },
    world::{EmitterId, TextureId, World},
};
use glam::{UVec2, Vec3};

/// A parcel of gas to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Puff {
    /// The same number for the same parcel in every frame, so it keeps its shape.
    pub id: u32,
    pub position: Vec3,
    /// m/s.
    pub velocity: Vec3,
    /// Metres; the gas thins out towards it.
    pub radius: f32,
    /// How much light it takes away, 1/m: light crossing `x` metres of it keeps
    /// `exp(−extinction · x)`.
    pub extinction: f32,
    /// Seconds since it appeared.
    pub age: f32,
}

/// Different shapes on the sheet, along each side.
const SHAPES: u32 = 4;
/// Texels of one shape.
const SHAPE: u32 = 64;
/// Sprites a parcel is drawn with, so that it is no flat disc and its inside moves.
const SPRITES: u32 = 3;
/// Long enough that a sprite never ages from one shape on the sheet to the next.
const FOREVER: f32 = 1e6;
/// Seconds a new parcel takes to come into view.
const RISE: f32 = 0.12;

/// Steam or smoke of one colour: an emitter whose particles are the parcels of a simulation.
///
/// ```ignore
/// steam.update(&mut world, &mut encoder, &puffs); // after World::step_particles, each frame
/// ```
pub struct Steam {
    emitter: EmitterId,
    texture: TextureId,
    capacity: u32,
    albedo: Vec3,
    states: Vec<ParticleState>,
}

impl Steam {
    /// Room for `parcels` at once, reflecting `albedo` of the light that falls on it: near white
    /// for steam, dark for soot.
    pub fn new(world: &mut World, parcels: u32, albedo: Vec3) -> Self {
        let texture = world.add_texture(&sheet());
        let capacity = (parcels * SPRITES).max(1);
        let emitter = world.add_emitter(&Emitter {
            capacity,
            spawner: Spawner::burst(1.0, 1.0),
            seed: 1,
            init: vec![InitModifier::Lifetime(Value::Const(FOREVER))],
            accel: Vec3::ZERO,
            size_over_life: None,
            color_over_life: None,
            orient: Orient::CameraPlane,
            texture: Some(ParticleTexture {
                texture,
                mapping: TextureMapping::ModulateOpacityFromR,
                flipbook: Some(Flipbook {
                    grid: UVec2::splat(SHAPES),
                    frames: SHAPES * SHAPES,
                }),
            }),
            roundness: 0.0,
            depth_fade: 0.25,
            lighting: Some(ParticleLighting::diffuse()),
            fog: true,
            blend: ParticleBlend::Alpha,
            active: false,
            cosmetic: false,
        });
        Self {
            emitter,
            texture,
            capacity,
            albedo,
            states: Vec::new(),
        }
    }

    pub fn emitter(&self) -> EmitterId {
        self.emitter
    }

    /// Draws `puffs` in the frame encoded next, in place of those before; past the capacity the
    /// rest is left out. Call it every frame, after [`World::step_particles`].
    pub fn update(
        &mut self,
        world: &mut World,
        encoder: &mut wgpu::CommandEncoder,
        puffs: &[Puff],
    ) {
        self.states.clear();
        for p in puffs {
            sprites(p, self.albedo, &mut self.states);
        }
        self.states.truncate(self.capacity as usize);
        world.set_particles(encoder, self.emitter, &self.states);
    }

    /// Takes it out of the world.
    pub fn remove(self, world: &mut World) {
        world.remove_emitter(self.emitter);
        world.remove_texture(self.texture);
    }
}

/// A parcel's sprites: billows inside it, each turning about its middle.
fn sprites(p: &Puff, albedo: Vec3, out: &mut Vec<ParticleState>) {
    let sound = p.position.is_finite() && p.radius.is_finite() && p.extinction.is_finite();
    if !sound || p.radius <= 0.0 || p.extinction <= 0.0 {
        return;
    }
    // Through the middle of a ball a ray crosses 4/3 of the radius on average; the sprites
    // together take away as much light as that.
    let through = p.extinction * 4.0 / 3.0 * p.radius;
    let shown = (p.age / RISE).clamp(0.0, 1.0);
    let alpha = (1.0 - (-through / SPRITES as f32).exp()) * shown;
    if alpha < 1e-3 {
        return;
    }
    for k in 0..SPRITES {
        let h = hash(p.id.wrapping_mul(SPRITES).wrapping_add(k));
        let part = |shift: u32| (h >> shift & 0xff) as f32 / 255.0;
        // Slow rolls, one way or the other.
        let turn = std::f32::consts::TAU * part(0) + p.age * (part(8) - 0.5) * 1.6;
        let tilt = 2.0 * part(16) - 1.0;
        let level = (1.0 - tilt * tilt).max(0.0).sqrt();
        let way = Vec3::new(level * turn.cos(), tilt, level * turn.sin());
        let shape = h >> 24 & (SHAPES * SHAPES - 1);
        out.push(ParticleState {
            position: p.position + way * (0.45 * p.radius),
            velocity: p.velocity,
            age: (shape as f32 + 0.5) / (SHAPES * SHAPES) as f32 * FOREVER,
            lifetime: FOREVER,
            size: p.radius * (1.9 + 0.5 * part(4)),
            color: albedo.extend(alpha),
        });
    }
}

fn hash(n: u32) -> u32 {
    let mut n = n.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
    n = (n ^ (n >> 16)).wrapping_mul(0x85eb_ca6b);
    n = (n ^ (n >> 13)).wrapping_mul(0xc2b2_ae35);
    n ^ (n >> 16)
}

/// The sheet of billows: soft balls eaten into by noise, white with the opacity in red.
fn sheet() -> TextureData {
    let side = SHAPES * SHAPE;
    let mut level = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let shape = y / SHAPE * SHAPES + x / SHAPE;
            let at = |v: u32| (v % SHAPE) as f32 / (SHAPE - 1) as f32 * 2.0 - 1.0;
            let v = (255.0 * billow(at(x), at(y), shape)).round() as u8;
            let i = ((y * side + x) * 4) as usize;
            level[i..i + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let mut levels = vec![level];
    // Down to four texels a shape: further, shapes would run into each other.
    let mut size = side;
    while size > 4 * SHAPES {
        let last = levels.last().expect("the first level");
        let half = size / 2;
        let mut next = Vec::with_capacity((half * half * 4) as usize);
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let texel = |dx, dy| {
                        u32::from(last[(((2 * y + dy) * size + 2 * x + dx) * 4 + c) as usize])
                    };
                    next.push(((texel(0, 0) + texel(1, 0) + texel(0, 1) + texel(1, 1)) / 4) as u8);
                }
            }
        }
        levels.push(next);
        size = half;
    }
    TextureData {
        width: side,
        height: side,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels,
        sampler: Sampler {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Sampler::default()
        },
    }
}

/// Opacity of a billow at `x`, `y` in −1..=1, 0 at the edge.
fn billow(x: f32, y: f32, shape: u32) -> f32 {
    let r = (x * x + y * y).sqrt();
    let mut noise = 0.0;
    let mut share = 0.5;
    let mut scale = 2.2;
    for octave in 0..4 {
        noise += share * value_noise(x * scale + 7.3, y * scale + 3.1, shape * 8 + octave);
        share *= 0.5;
        scale *= 2.1;
    }
    // Thick in the middle, torn towards the rim, nothing at it.
    let body = (1.0 - r * r).max(0.0);
    let torn = (body * 1.3 + (noise - 0.5) * 1.2 - 0.12).clamp(0.0, 1.0);
    torn * torn * (3.0 - 2.0 * torn) * (body * 3.0).min(1.0)
}

fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let at = |dx: i32, dy: i32| {
        let n = (i as i32 + dx) as u32 ^ ((j as i32 + dy) as u32).rotate_left(11);
        (hash(n ^ seed.wrapping_mul(0x27d4_eb2f)) >> 8) as f32 / 16_777_215.0
    };
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (ease(x - i), ease(y - j));
    let low = at(0, 0) + (at(1, 0) - at(0, 0)) * u;
    let high = at(0, 1) + (at(1, 1) - at(0, 1)) * u;
    low + (high - low) * v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parcel_takes_away_the_light_its_extinction_says() {
        let puff = Puff {
            id: 7,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            radius: 0.5,
            extinction: 3.0,
            age: 1.0,
        };
        let mut out = Vec::new();
        sprites(&puff, Vec3::ONE, &mut out);
        let kept: f32 = out.iter().map(|s| 1.0 - s.color.w).product();
        assert!((kept - (-2.0f32).exp()).abs() < 1e-4, "{kept}");
        // Its shapes stay the same as it ages.
        let mut later = Vec::new();
        sprites(&Puff { age: 9.0, ..puff }, Vec3::ONE, &mut later);
        for (a, b) in out.iter().zip(&later) {
            assert_eq!(a.age, b.age);
        }
        out.clear();
        sprites(
            &Puff {
                extinction: 0.0,
                ..puff
            },
            Vec3::ONE,
            &mut out,
        );
        assert!(out.is_empty());
    }

    #[test]
    fn a_billow_ends_inside_its_cell() {
        for shape in 0..SHAPES * SHAPES {
            for t in 0..SHAPE {
                let t = t as f32 / (SHAPE - 1) as f32 * 2.0 - 1.0;
                assert_eq!(billow(t, 1.0, shape), 0.0);
                assert_eq!(billow(-1.0, t, shape), 0.0);
            }
            assert!(billow(0.0, 0.0, shape) > 0.2, "shape {shape} is empty");
        }
    }
}
