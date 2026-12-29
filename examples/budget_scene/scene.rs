//! The scene of the quality-budget bench (#204): what the profiles' shadowed-light and cosmetic
//! particle budgets act on. A 60 m ground with 81 boxes, a low sun with four cascades, four
//! shadowed point and four shadowed spot lights (the most the WebGL 2 port shadows), eight
//! unshadowed point lights, and eight cosmetic emitters of 500 particles a second living 2 s
//! (8 000 alive at full budget). `web/budget/webgl2.js` builds the same scene on three-lighting;
//! keep the two equal. Shared by the native `budget_frame` example and the browser's
//! `budget_bench`.

use glam::{Mat4, Vec3, Vec4};
use render_engine::{
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    particles::*,
    scene::*,
    world::{Instance, World},
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
/// The simulation step: a 60 Hz game.
pub const DT: f32 = 1.0 / 60.0;
/// Seconds of simulation before timing, past the particles' 2 s lifetime: their steady state.
pub const WARM_SECONDS: f32 = 2.5;
pub const EMITTERS: u32 = 8;

/// The emitters' description: a slow-rising, round, alpha-blended mote, marked cosmetic.
pub fn mote(seed: u32) -> Emitter {
    Emitter {
        capacity: 1200,
        spawner: Spawner::rate(500.0),
        seed,
        init: vec![
            InitModifier::PositionSphere {
                center: Vec3::ZERO,
                radius: 1.5,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::Velocity(Value::Uniform {
                min: Vec3::new(-0.3, 0.2, -0.3),
                max: Vec3::new(0.3, 0.8, 0.3),
            }),
            InitModifier::Lifetime(Value::Const(2.0)),
            InitModifier::Size(Value::Const(0.08)),
            InitModifier::Color(Value::Const(Vec4::new(4.0, 3.0, 1.5, 0.6))),
        ],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: None,
        roundness: 1.0,
        depth_fade: 0.0,
        lighting: None,
        fog: false,
        blend: ParticleBlend::Alpha,
        active: true,
        cosmetic: true,
    }
}

/// Where emitter `i` sits: a ring of 6 m at 1 m height.
pub fn emitter_position(i: u32) -> Vec3 {
    let a = i as f32 / EMITTERS as f32 * std::f32::consts::TAU;
    Vec3::new(a.cos() * 6.0, 1.0, a.sin() * 6.0)
}

/// Adds the ground, the boxes (retained) and the emitters to `world`; returns the scene.
pub fn build(world: &mut World) -> Scene {
    let material = world.add_material(&StandardMaterial::default());
    let ground = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(60.0, 0.1, 60.0))));
    world.add_instance(Instance {
        mesh: ground,
        material,
        world_from_local: Mat4::from_translation(Vec3::new(0.0, -0.05, 0.0)),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    });
    let boxes: Vec<_> = (1..=3)
        .map(|h| {
            world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(
                1.0, h as f32, 1.0,
            ))))
        })
        .collect();
    for i in 0..81u32 {
        let (x, z) = ((i % 9) as f32 * 3.0 - 12.0, (i / 9) as f32 * 3.0 - 12.0);
        let h = (i % 3) as f32 + 1.0;
        world.add_instance(Instance {
            mesh: boxes[(i % 3) as usize],
            material,
            world_from_local: Mat4::from_translation(Vec3::new(x, h / 2.0, z)),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    }
    for i in 0..EMITTERS {
        let id = world.add_emitter(&mote(i));
        world.set_emitter_transform(id, Mat4::from_translation(emitter_position(i)));
    }

    let shadowed_point = |i: usize| PointLight {
        position: Vec3::new(
            i as f32 * 4.0 - 6.0,
            2.5,
            if i.is_multiple_of(2) { 2.0 } else { -2.0 },
        ),
        color: Vec3::new(1.0, 0.7, 0.4),
        intensity: 200_000.0,
        range: 12.0,
        shadows: Some(LightShadows::POINT),
        ..PointLight::default()
    };
    let unshadowed_point = |i: usize| {
        let a = i as f32 / 8.0 * std::f32::consts::TAU;
        PointLight {
            position: Vec3::new(a.cos() * 10.0, 1.5, a.sin() * 10.0),
            color: Vec3::new(0.4, 0.6, 1.0),
            intensity: 100_000.0,
            range: 8.0,
            ..PointLight::default()
        }
    };
    let spot = |i: usize| SpotLight {
        position: Vec3::new(i as f32 * 4.0 - 6.0, 6.0, -6.0 - i as f32),
        direction: Vec3::new(0.0, -1.0, 0.3).normalize(),
        color: Vec3::ONE,
        intensity: 400_000.0,
        range: 15.0,
        inner_angle: 0.3,
        outer_angle: 0.6,
        shadows: Some(LightShadows::SPOT),
        ..SpotLight::default()
    };
    let to_sun = Vec3::new(-0.5, 0.35, 0.4).normalize();
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 6.0, 16.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 10.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.02, 0.03, 0.05),
        sun: Some(Sun {
            direction: -to_sun,
            color: Vec3::new(1.0, 0.85, 0.7),
            illuminance: 2_000.0,
            shadows: Some(SunShadows {
                max_distance: 60.0,
                ..SunShadows::default()
            }),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 80.0,
        },
        point_lights: (0..4)
            .map(shadowed_point)
            .chain((0..8).map(unshadowed_point))
            .collect(),
        spot_lights: (0..4).map(spot).collect(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}
