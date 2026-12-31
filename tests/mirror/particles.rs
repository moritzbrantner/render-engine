//! Particle emitters on a mirrored world: what `WorldMirror` replays as `ParticleEmitter`s
//! (`packages/three-lighting/world-mirror.test.js`, the fixture `emitters.json`).

use super::{ops, take};
use glam::{Mat4, UVec2, Vec2, Vec3, Vec4};
use render_engine::{
    material::{Sampler, TextureData},
    particles::*,
    world::World,
};

fn splash(texture: Option<ParticleTexture>) -> Emitter {
    Emitter {
        capacity: 64,
        spawner: Spawner::rate(30.0),
        seed: 7,
        init: vec![
            InitModifier::PositionSphere {
                center: Vec3::Y,
                radius: 0.5,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::VelocityCone {
                direction: Vec3::Y,
                spread: 0.5,
                speed: Value::Uniform { min: 1.0, max: 3.0 },
            },
            InitModifier::Lifetime(Value::Const(0.25)),
            InitModifier::Color(Value::Const(Vec4::new(1.0, 0.5, 0.25, 1.0))),
        ],
        accel: Vec3::NEG_Y * 9.81,
        size_over_life: Some(Gradient::new(vec![
            (0.0, Vec2::splat(0.1)),
            (1.0, Vec2::new(0.3, 0.2)),
        ])),
        color_over_life: Some(ColorOverLife {
            gradient: Gradient::new(vec![(0.0, Vec4::ONE), (1.0, Vec4::ZERO)]),
            blend: ColorBlend::Multiply,
        }),
        orient: Orient::AlongVelocity,
        texture,
        roundness: 1.0,
        depth_fade: 0.2,
        lighting: Some(ParticleLighting::diffuse()),
        fog: true,
        blend: ParticleBlend::Alpha,
        active: true,
        cosmetic: true,
    }
}

#[test]
fn emitters_cross_with_their_steps_and_bursts_in_order() {
    let mut world = World::mirrored();
    world.mirror_step_particles(0.1);
    assert!(take(&mut world, &[]).0.is_empty(), "no emitter to step");
    let texture = world.add_texture(&TextureData {
        width: 1,
        height: 1,
        format: render_engine::wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![vec![255; 4]],
        sampler: Sampler::default(),
    });
    let id = world.add_emitter(&splash(Some(ParticleTexture {
        texture,
        mapping: TextureMapping::ModulateOpacityFromR,
        flipbook: Some(Flipbook {
            grid: UVec2::new(4, 2),
            frames: 8,
        }),
    })));
    let at = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
    world.set_emitter_transform(id, at);
    world.burst(id, 5, Mat4::IDENTITY);
    world.burst(id, 0, Mat4::IDENTITY);
    world.set_cosmetic_particle_scale(0.5);
    world.mirror_step_particles(0.1);
    let changes = world.mirror_changes(&[]);
    let commands: Vec<serde_json::Value> = serde_json::from_str(&changes.commands).unwrap();
    assert_eq!(
        ops(&commands),
        [
            "texture",
            "emitter",
            "emitterTransform",
            "burst",
            "stepParticles"
        ]
    );
    let emitter = &commands[1]["emitter"];
    assert_eq!(emitter["texture"]["texture"]["$texture"], commands[0]["id"]);
    assert_eq!(emitter["init"][1]["speed"]["max"], 3.0);
    assert_eq!(commands[2]["transform"][13], 2.0);
    assert_eq!(commands[4]["cosmeticScale"], 0.5);
    super::committed(&[
        ("emitters.json", changes.commands.into_bytes()),
        ("emitters.bin", changes.data.contiguous().into_owned()),
    ]);

    // Its description again under the same id; the texture goes after the emitter that drew it.
    world.set_emitter(id, &splash(None));
    world.remove_emitter(id);
    world.remove_texture(texture);
    world.mirror_step_particles(0.1);
    let (again, _) = take(&mut world, &[]);
    assert_eq!(ops(&again), ["emitter", "dropEmitter", "dropTexture"]);
    assert_eq!(again[0]["id"], commands[1]["id"]);
    assert!(again[0]["emitter"]["texture"].is_null());
}

#[test]
#[should_panic(expected = "emitter is removed")]
fn a_removed_emitter_bursts_no_more() {
    let mut world = World::mirrored();
    let id = world.add_emitter(&splash(None));
    world.remove_emitter(id);
    world.burst(id, 1, Mat4::IDENTITY);
}
