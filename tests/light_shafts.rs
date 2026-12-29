//! Volumetric light shafts (#279): unshadowed, the marched glow adds up to the analytic glow it
//! replaces over the ray's first `shaft_distance` metres, at full and half resolution; a roof
//! out of view shadows the air below it and so darkens the shafts there, which the analytic glow
//! cannot; a still view draws the same frame twice.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    height_fog::{HeightFog, LightShafts, MistShape, MistVolume},
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const SIZE: u32 = 96;

fn scene(sun_direction: Vec3, shadows: bool) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.5, 0.0),
            target: Vec3::new(0.0, 1.5, -10.0),
            up: Vec3::Y,
            fov_y: 30f32.to_radians(),
            near: 0.1,
            ev100: 10.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: sun_direction.normalize(),
            color: Vec3::ONE,
            illuminance: 10_000.0,
            shadows: shadows.then(|| SunShadows::single_cascade(80.0)),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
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

fn fog() -> HeightFog {
    HeightFog {
        shaft_distance: 40.0,
        ..HeightFog::new(Vec3::splat(0.02), 0.03, 0.0, 0.0)
            .with_sun_glow(Vec4::new(1.0, 0.9, 0.7, 0.2), 2.0)
    }
}

/// A frame of `planes` (unlit black, double-sided, each a `transform`ed 400 m square) in the
/// fog with `shafts`.
fn frame(
    gpu: &Headless,
    scene: &Scene,
    planes: &[Mat4],
    shafts: LightShafts,
    fog: HeightFog,
) -> Vec<u8> {
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(1.0))));
    let material = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
        unlit: true,
        double_sided: true,
        ..StandardMaterial::default()
    });
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    viewport.set_height_fog(Some(fog));
    viewport.set_light_shafts(shafts);
    let instances: Vec<Instance> = planes
        .iter()
        .map(|&world_from_local| Instance {
            mesh: plane,
            material,
            world_from_local,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        })
        .collect();
    gpu.render(&mut viewport, &world, scene, &instances)
        .unwrap()
        .rgba
}

/// Mean red, green and blue over the frame's central quarter.
fn mean(rgba: &[u8]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut n = 0.0;
    for y in SIZE / 4..3 * SIZE / 4 {
        for x in SIZE / 4..3 * SIZE / 4 {
            let i = ((y * SIZE + x) * 4) as usize;
            for c in 0..3 {
                sum[c] += f32::from(rgba[i + c]);
            }
            n += 1.0;
        }
    }
    sum.map(|s| s / n)
}

#[test]
fn unshadowed_shafts_add_up_to_the_analytic_glow() {
    let gpu = Headless::new().expect("a wgpu adapter");
    // The sun ahead and a little above; a wall 80 m away fills the view, so half of each ray is
    // marched and half stays analytic.
    let s = scene(Vec3::new(0.0, -0.3, 1.0), false);
    let wall = Mat4::from_translation(Vec3::new(0.0, 1.5, -80.0))
        * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
        * Mat4::from_scale(Vec3::splat(400.0));
    let off = mean(&frame(&gpu, &s, &[wall], LightShafts::Off, fog()));
    assert!(off[0] > 60.0, "a telling glow: {off:?}");
    for shafts in [LightShafts::Full, LightShafts::Half] {
        let on = mean(&frame(&gpu, &s, &[wall], shafts, fog()));
        for c in 0..3 {
            assert!(
                (on[c] - off[c]).abs() < 2.0,
                "{shafts:?}: {on:?} vs {off:?}"
            );
        }
    }
}

#[test]
fn a_box_far_above_the_shaft_march_leaves_the_glow_unchanged() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let s = scene(Vec3::new(0.0, -0.3, 1.0), false);
    let far = fog().with_volume(MistVolume {
        density: 0.5,
        shape: MistShape::Box {
            min: Vec3::new(-100.0, 1000.0, -100.0),
            max: Vec3::new(100.0, 1010.0, 100.0),
            edge: 4.0,
            falloff: 1.0,
        },
    });
    let clear = frame(&gpu, &s, &[], LightShafts::Full, fog());
    assert!(mean(&clear)[0] > 40.0);
    let actual = frame(&gpu, &s, &[], LightShafts::Full, far);
    let largest = actual
        .iter()
        .zip(clear)
        .map(|(a, b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(largest <= 1, "largest channel difference: {largest}");
}

#[test]
fn a_roof_out_of_view_shadows_the_shafts_and_a_still_view_stays_still() {
    let gpu = Headless::new().expect("a wgpu adapter");
    // The sun high ahead; nothing in view, so only the shafts draw. The roof, 15 m up over the
    // first 45 m ahead, is above the view, and shadows the air within about 31 m.
    let s = scene(Vec3::new(0.0, -1.0, 1.0), true);
    let roof = Mat4::from_translation(Vec3::new(0.0, 15.0, -12.5))
        * Mat4::from_scale(Vec3::new(200.0, 1.0, 65.0));
    let open = mean(&frame(&gpu, &s, &[], LightShafts::Full, fog()));
    let roofed = frame(&gpu, &s, &[roof], LightShafts::Full, fog());
    assert_eq!(roofed, frame(&gpu, &s, &[roof], LightShafts::Full, fog()));
    let roofed = mean(&roofed);
    assert!(open[0] > 40.0, "a telling glow: {open:?}");
    assert!(roofed[0] < 0.6 * open[0], "{roofed:?} vs {open:?}");
    // Without shafts nothing in view takes the glow.
    assert_eq!(
        mean(&frame(&gpu, &s, &[], LightShafts::Off, fog())),
        [0.0; 3]
    );
}
