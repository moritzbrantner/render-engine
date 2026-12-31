//! A particle emitter as three-lighting's `ParticleEmitter` takes it (`EmitterDescription`).

use super::json::{J, obj};
use crate::{
    particles::{
        ColorBlend, Emitter, Gradient, InitModifier, Orient, ParticleBlend, ShapeDimension,
        TextureMapping, Value,
    },
    world::TextureId,
};
use glam::Mat4;

fn value<T: Copy + Into<J>>(v: &Value<T>) -> J {
    match *v {
        Value::Const(v) => v.into(),
        Value::Uniform { min, max } => {
            let (min, max): (J, J) = (min.into(), max.into());
            obj! { "min" => min, "max" => max }
        }
    }
}

fn gradient<T: Copy + Into<J>>(g: &Gradient<T>) -> J {
    let key = |&(t, v): &(f32, T)| J::Arr(vec![t.into(), v.into()]);
    J::Arr(g.keys.iter().map(key).collect())
}

fn init(m: &InitModifier) -> J {
    match m {
        InitModifier::PositionSphere {
            center,
            radius,
            dimension,
        } => obj! {
            "kind" => "positionSphere", "center" => *center, "radius" => *radius,
            "dimension" => match dimension {
                ShapeDimension::Volume => "volume",
                ShapeDimension::Surface => "surface",
            },
        },
        InitModifier::Position(v) => obj! { "kind" => "position", "value" => value(v) },
        InitModifier::VelocitySphere { center, speed } => obj! {
            "kind" => "velocitySphere", "center" => *center, "speed" => value(speed),
        },
        InitModifier::Velocity(v) => obj! { "kind" => "velocity", "value" => value(v) },
        InitModifier::VelocityCone {
            direction,
            spread,
            speed,
        } => obj! {
            "kind" => "velocityCone", "direction" => *direction, "spread" => *spread,
            "speed" => value(speed),
        },
        InitModifier::Lifetime(v) => obj! { "kind" => "lifetime", "value" => value(v) },
        InitModifier::Age(v) => obj! { "kind" => "age", "value" => value(v) },
        InitModifier::Size(v) => obj! { "kind" => "size", "value" => value(v) },
        InitModifier::Color(v) => obj! { "kind" => "color", "value" => value(v) },
    }
}

/// A column-major matrix, as three.js's `Matrix4.fromArray` reads it.
pub(crate) fn matrix(m: &Mat4) -> J {
    J::Arr(m.to_cols_array().map(J::F32).to_vec())
}

/// `EmitterDescription`, its texture as `{"$texture": id}` for the page to resolve.
pub(crate) fn emitter(e: &Emitter, ids: &dyn Fn(TextureId) -> u32) -> J {
    obj! {
        "capacity" => e.capacity,
        "spawner" => obj! {
            "count" => e.spawner.count, "spawnDuration" => e.spawner.spawn_duration,
            "period" => e.spawner.period, "cycles" => e.spawner.cycles,
        },
        "seed" => e.seed,
        "init" => J::Arr(e.init.iter().map(init).collect()),
        "accel" => e.accel,
        "sizeOverLife" => e.size_over_life.as_ref().map(gradient),
        "colorOverLife" => e.color_over_life.as_ref().map(|c| obj! {
            "gradient" => gradient(&c.gradient),
            "blend" => match c.blend {
                ColorBlend::Overwrite => "overwrite",
                ColorBlend::Multiply => "multiply",
                ColorBlend::Add => "add",
            },
        }),
        "orient" => match e.orient {
            Orient::CameraPlane => "cameraPlane",
            Orient::AlongVelocity => "alongVelocity",
        },
        "texture" => e.texture.as_ref().map(|t| obj! {
            "texture" => obj! { "$texture" => ids(t.texture) },
            "mapping" => match t.mapping {
                TextureMapping::Modulate => "modulate",
                TextureMapping::ModulateRgb => "modulateRgb",
                TextureMapping::ModulateOpacityFromR => "modulateOpacityFromR",
            },
            "flipbook" => t.flipbook.map(|f| obj! {
                "grid" => vec![f.grid.x, f.grid.y], "frames" => f.frames,
            }),
        }),
        "roundness" => e.roundness,
        "depthFade" => e.depth_fade,
        "lighting" => e.lighting.map(|l| obj! {
            "perceptualRoughness" => l.perceptual_roughness, "metallic" => l.metallic,
            "reflectance" => l.reflectance,
        }),
        "fog" => e.fog,
        "blend" => match e.blend {
            ParticleBlend::Add => "add",
            ParticleBlend::Alpha => "alpha",
        },
        "active" => e.active,
        "cosmetic" => e.cosmetic,
    }
}
