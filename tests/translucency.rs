//! Foliage translucency (#274): without it, or at zero transmission, a material shades exactly as
//! before; a backlit leaf card glows with it, more so with forward scatter towards the sun; the
//! transmitted light of local lights is the same through the clustered and the per-fragment light
//! assignment. Bevy parity is the oracle's `foliage_translucency`.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{LightAssignment, Viewport},
    scene::*,
    world::*,
};

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 11.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        // Behind the card, towards the camera.
        sun: Some(Sun {
            direction: Vec3::new(0.0, -0.2, 1.0).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(10.0)),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 200.0,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(0.3, 0.2, -1.0),
            color: Vec3::new(1.0, 0.6, 0.3),
            intensity: 20_000.0,
            range: 5.0,
            radius: 0.0,
            shadows: Some(LightShadows::POINT),
        }],
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

fn mean(rgba: &[u8]) -> f64 {
    rgba.chunks(4)
        .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
        .sum::<f64>()
        / rgba.len() as f64
}

#[test]
fn backlit_leaves_glow_and_none_changes_nothing() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // A 2 m card facing the camera (+z), lit from behind.
    let mut card = MeshData::shape(Shape::Plane(Vec2::splat(2.0)));
    for p in &mut card.positions {
        *p = Vec3::new(p.x, -p.z, 0.0);
    }
    card.normals.fill(Vec3::Z);
    let card = world.add_mesh(&card);
    let leaf = |world: &mut World, translucency| {
        world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.2, 0.45, 0.1, 1.0),
            double_sided: true,
            translucency,
            ..StandardMaterial::default()
        })
    };
    let plain = leaf(&mut world, None);
    let zero = leaf(
        &mut world,
        Some(Translucency {
            diffuse_transmission: 0.0,
            ..Translucency::default()
        }),
    );
    let translucent = leaf(&mut world, Some(Translucency::default()));
    let scattering = leaf(&mut world, Some(Translucency::FOLIAGE));
    let frame = |viewport: &mut Viewport, material| {
        let instance = Instance {
            mesh: card,
            material,
            world_from_local: Mat4::from_quat(Quat::IDENTITY),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(viewport, &world, &scene(), &[instance])
            .unwrap()
            .rgba
    };
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let base = frame(&mut viewport, plain);
    assert_eq!(frame(&mut viewport, zero), base);
    let glow = frame(&mut viewport, translucent);
    let scatter = frame(&mut viewport, scattering);
    assert!(
        mean(&glow) > mean(&base) * 1.5,
        "{} {}",
        mean(&glow),
        mean(&base)
    );
    assert!(
        mean(&scatter) > mean(&glow) * 1.1,
        "{} {}",
        mean(&scatter),
        mean(&glow)
    );
    // The point light's transmitted light is the same however lights are assigned.
    let mut reference = Viewport::new(gpu.renderer(), 64, 64);
    reference
        .set_light_assignment(gpu.renderer(), LightAssignment::PerFragment)
        .unwrap();
    assert_eq!(frame(&mut reference, translucent), glow);
}
