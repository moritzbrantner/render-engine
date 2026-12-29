//! The water volume (#230) on whatever adapter is available: a volume the camera is not in
//! changes nothing, the view from inside matches Beer–Lambert and drops the fog over the water,
//! deep water hides what is far, the surface seen from below transmits by Fresnel and reflects
//! totally past the critical angle, blended draws under the surface are attenuated from above,
//! and the camera crossing the surface changes the frame a little at a time.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::*,
    mesh::*,
    particles::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;
const NEAR: f32 = 0.1;

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: NEAR,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn placed(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 4].try_into().unwrap()
}

fn assert_close(got: [u8; 4], want: [u8; 4], what: &str) {
    for k in 0..3 {
        assert!(
            got[k].abs_diff(want[k]) <= 2,
            "{what}: channel {k}: got {got:?}, want {want:?}"
        );
    }
}

fn unlit(color: Vec4) -> StandardMaterial {
    StandardMaterial {
        unlit: true,
        base_color: color,
        ..StandardMaterial::default()
    }
}

/// A still, mirror-flat, non-scattering, non-refracting water material.
fn clear_water(absorption: Vec3) -> WaterMaterial {
    WaterMaterial {
        absorption,
        scattering: Vec3::ZERO,
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        refraction: 0.0,
        ..WaterMaterial::default()
    }
}

const ABSORPTION: Vec3 = Vec3::new(0.8, 0.3, 0.1);

/// A lake 20 m deep under y = 0.
fn lake(water: &WaterMaterial) -> WaterVolume {
    WaterVolume::new(
        Vec3::new(-50.0, -20.0, -50.0),
        Vec3::new(50.0, 0.0, 50.0),
        water,
    )
}

/// A vertical wall facing +z (a plane turned up) at `z`.
fn wall(z: f32) -> Mat4 {
    Mat4::from_rotation_translation(
        Quat::from_rotation_x(90f32.to_radians()),
        Vec3::new(0.0, 0.0, z),
    )
}

#[test]
fn a_volume_the_camera_is_outside_changes_nothing() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let small = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(1.0))));
    let bed = world.add_material(&StandardMaterial::color(Vec3::new(0.5, 0.45, 0.3)));
    let glass = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        ..StandardMaterial {
            base_color: Vec4::new(0.9, 0.3, 0.2, 0.5),
            ..StandardMaterial::default()
        }
    });
    let material = WaterMaterial::default();
    let water = world.add_water_material(&material);
    let mut lit = scene(Vec3::new(0.0, 3.0, 4.0), Vec3::ZERO);
    lit.sun = Some(Sun {
        direction: Vec3::new(0.3, -1.0, 0.4).normalize(),
        color: Vec3::ONE,
        illuminance: 20_000.0,
        shadows: Some(SunShadows::default()),
    });
    lit.ambient.brightness = 2000.0;
    lit.fog = Some(Fog {
        color: Vec4::new(0.5, 0.6, 0.7, 1.0),
        directional_light_color: Vec4::ZERO,
        directional_light_exponent: 8.0,
        falloff: FogFalloff::Exponential { density: 0.05 },
    });
    let instances = [
        placed(
            plane,
            bed,
            Mat4::from_translation(Vec3::new(0.0, -0.6, 0.0)),
        ),
        placed(plane, water, Mat4::IDENTITY),
        // A blended pane above the water.
        placed(small, glass, Mat4::from_translation(Vec3::Y) * wall(-1.0)),
    ];
    let mut without = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let a = gpu.render(&mut without, &world, &lit, &instances).unwrap();
    let mut with = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    with.set_water_volume(Some(WaterVolume::new(
        Vec3::new(-20.0, -0.6, -20.0),
        Vec3::new(20.0, 0.0, 20.0),
        &material,
    )));
    let volume = with.water_volume().unwrap();
    assert!(volume.contains(volume.min) && volume.contains(volume.max));
    assert!(!volume.contains(lit.camera.eye));
    let b = gpu.render(&mut with, &world, &lit, &instances).unwrap();
    assert!(!with.pass_labels().contains(&"underwater"));
    assert_eq!(
        a.rgba, b.rgba,
        "the frame from above is the frame without a volume"
    );
}

#[test]
fn the_view_from_inside_is_beer_lambert_and_unfogged() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let color = Vec3::new(0.7, 0.6, 0.5);
    let painted = world.add_material(&unlit(color.extend(1.0)));
    let water = clear_water(ABSORPTION);
    // Under water, looking along -z at a wall 4 m away: the centre pixel's ray runs from the
    // near plane to the wall, 4 - near metres of water.
    let eye = Vec3::new(0.0, -1.0, 0.0);
    let mut look = scene(eye, eye - Vec3::Z);
    let distance = 4.0;
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&water)));
    let wall_at = |m| {
        [placed(
            plane,
            m,
            Mat4::from_translation(Vec3::Y * eye.y) * wall(-distance),
        )]
    };
    let seen = gpu
        .render(&mut viewport, &world, &look, &wall_at(painted))
        .unwrap();
    assert!(viewport.pass_labels().contains(&"underwater"));
    let expected = color * (-ABSORPTION * (distance - NEAR)).exp();
    let reference = world.add_material(&unlit(expected.extend(1.0)));
    let mut plain = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let analytic = gpu
        .render(&mut plain, &world, &look, &wall_at(reference))
        .unwrap();
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    assert_close(
        pixel(&seen, cx, cy),
        pixel(&analytic, cx, cy),
        "through 3.9 m of water",
    );

    // Distance fog covers only the way through air: none of this ray.
    look.fog = Some(Fog {
        color: Vec4::new(0.9, 0.9, 0.9, 1.0),
        directional_light_color: Vec4::ZERO,
        directional_light_exponent: 8.0,
        falloff: FogFalloff::Exponential { density: 0.5 },
    });
    let fogged = gpu
        .render(&mut viewport, &world, &look, &wall_at(painted))
        .unwrap();
    assert_close(
        pixel(&fogged, cx, cy),
        pixel(&seen, cx, cy),
        "no fog under water",
    );
}

#[test]
fn deep_water_hides_what_is_far() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(200.0))));
    let white = world.add_material(&unlit(Vec4::ONE));
    let water = WaterMaterial {
        scattering: Vec3::new(0.05, 0.12, 0.12),
        // Murky enough that 45 m of it leaves nothing of the wall in any channel.
        ..clear_water(Vec3::new(0.8, 0.5, 0.4))
    };
    let eye = Vec3::new(0.0, -2.0, 0.0);
    let mut look = scene(eye, eye - Vec3::Z);
    look.ambient.brightness = 4000.0;
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&water)));
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    let mut frame_at = |z: Option<f32>| {
        let instances: Vec<Instance> = z
            .map(|z| {
                placed(
                    plane,
                    white,
                    Mat4::from_translation(Vec3::Y * eye.y) * wall(z),
                )
            })
            .into_iter()
            .collect();
        pixel(
            &gpu.render(&mut viewport, &world, &look, &instances)
                .unwrap(),
            cx,
            cy,
        )
    };
    let open = frame_at(None);
    let far = frame_at(Some(-45.0));
    let near = frame_at(Some(-0.5));
    // The water's own colour: lit, blue-green, not black.
    assert!(open[1] > open[0] && open[1] > 5, "open water {open:?}");
    assert_close(far, open, "a wall 45 m away");
    assert!(
        near[0] > open[0] + 40,
        "a wall 0.5 m away {near:?} shows through"
    );
}

#[test]
fn the_surface_from_below_transmits_by_fresnel_and_reflects_past_the_critical_angle() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(200.0))));
    let white = Vec3::splat(0.8);
    let ceiling = world.add_material(&StandardMaterial {
        double_sided: true,
        ..unlit(white.extend(1.0))
    });
    let material = clear_water(ABSORPTION);
    let water = world.add_water_material(&material);
    let eye = Vec3::new(0.0, -1.0, 0.0);
    let above = |m| {
        [
            placed(plane, m, Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))),
            placed(plane, water, Mat4::IDENTITY),
        ]
    };
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&material)));
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);

    // Steeply up, inside Snell's window: the ceiling through 0.94 m of water and the surface.
    let up = Vec3::new(0.0, 1.0, -0.3).normalize();
    let steep = scene(eye, eye + up);
    let seen = gpu
        .render(&mut viewport, &world, &steep, &above(ceiling))
        .unwrap();
    assert!(viewport.pass_labels().contains(&"underwater"));
    assert!(viewport.pass_labels().contains(&"water"));
    let origin = eye + up * NEAR;
    let length = -origin.y / up.y;
    let sin2_air = 1.333f32.powi(2) * (1.0 - up.y * up.y);
    let fresnel = 0.02 + 0.98 * (1.0 - (1.0 - sin2_air).sqrt()).powi(5);
    let expected = white * (1.0 - fresnel) * (-ABSORPTION * length).exp();
    let reference = world.add_material(&unlit(expected.extend(1.0)));
    let mut plain = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let analytic = gpu
        .render(
            &mut plain,
            &world,
            &steep,
            &[placed(
                plane,
                reference,
                Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))
                    * Mat4::from_rotation_x(std::f32::consts::PI),
            )],
        )
        .unwrap();
    assert_close(
        pixel(&seen, cx, cy),
        pixel(&analytic, cx, cy),
        "inside Snell's window",
    );

    // At 60° from the vertical, past the critical angle (48.6°): the surface mirrors the water
    // body, which has no light here, so nothing of the bright ceiling comes through.
    let grazing = Vec3::new(0.0, 0.5, -(0.75f32).sqrt());
    let low = gpu
        .render(
            &mut viewport,
            &world,
            &scene(eye, eye + grazing),
            &above(ceiling),
        )
        .unwrap();
    let mirrored = pixel(&low, cx, cy);
    assert!(
        mirrored[..3].iter().all(|&c| c <= 2),
        "total internal reflection: {mirrored:?}"
    );
}

/// Some way below the surface, the far surface overhead and the far water below the horizon are
/// the one colour of the water before them: no line across the view.
#[test]
fn the_far_surface_from_below_fades_into_the_water() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(200.0))));
    let material = WaterMaterial {
        scattering: Vec3::new(0.1, 0.4, 0.5),
        ..clear_water(Vec3::new(0.8, 0.4, 0.3))
    };
    let water = world.add_water_material(&material);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&material)));
    let eye = Vec3::new(0.0, -4.0, 0.0);
    let mut lit = scene(eye, eye - Vec3::Z);
    lit.ambient.brightness = 20_000.0;
    let seen = gpu
        .render(
            &mut viewport,
            &world,
            &lit,
            &[placed(plane, water, Mat4::IDENTITY)],
        )
        .unwrap();
    // 5° over the horizon the surface is 46 m off.
    let (over, under) = (
        pixel(&seen, WIDTH / 2, HEIGHT / 2 - 8),
        pixel(&seen, WIDTH / 2, HEIGHT / 2 + 8),
    );
    assert!(under[2] > 20, "the water is lit: {under:?}");
    assert!(
        (0..3).all(|k| over[k].abs_diff(under[k]) <= 6),
        "over the horizon {over:?}, under it {under:?}"
    );
}

#[test]
fn blended_draws_under_the_surface_are_attenuated_from_above() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let color = Vec3::new(0.9, 0.8, 0.7);
    let pane = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        ..unlit(color.extend(1.0))
    });
    let material = clear_water(ABSORPTION);
    let water = world.add_water_material(&material);
    let eye = Vec3::new(0.0, 4.0, 3.0);
    let look = scene(eye, Vec3::ZERO);
    let depth = 0.5;
    let instances = [
        placed(plane, water, Mat4::IDENTITY),
        placed(
            plane,
            pane,
            Mat4::from_translation(Vec3::new(0.0, -depth, 0.0)),
        ),
    ];
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&material)));
    let seen = gpu
        .render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert!(!viewport.pass_labels().contains(&"underwater"));
    // The centre pixel's ray meets the surface at cos 0.8 and the pane depth / 0.8 further on;
    // the water behind the pane is black (no light, nothing under it), so the pixel is the pane's
    // share that crosses the surface.
    let n_dot_v = eye.y / eye.length();
    let fresnel = 0.02 + 0.98 * (1.0 - n_dot_v).powi(5);
    let expected = color * (1.0 - fresnel) * (-ABSORPTION * depth / n_dot_v).exp();
    let reference = world.add_material(&unlit(expected.extend(1.0)));
    let mut plain = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let analytic = gpu
        .render(
            &mut plain,
            &world,
            &look,
            &[placed(
                plane,
                reference,
                Mat4::from_translation(Vec3::new(0.0, -depth, 0.0)),
            )],
        )
        .unwrap();
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    assert_close(
        pixel(&seen, cx, cy),
        pixel(&analytic, cx, cy),
        "a pane under 0.5 m of water",
    );
}

#[test]
fn crossing_the_surface_changes_the_frame_a_little_at_a_time() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(200.0))));
    let painted = world.add_material(&unlit(Vec4::new(0.8, 0.7, 0.5, 1.0)));
    let material = WaterMaterial {
        scattering: Vec3::new(0.02, 0.05, 0.05),
        ..clear_water(ABSORPTION)
    };
    let water = world.add_water_material(&material);
    let instances = [
        placed(plane, painted, wall(-6.0)),
        placed(
            plane,
            painted,
            Mat4::from_translation(Vec3::new(0.0, -3.0, 0.0)),
        ),
        placed(plane, water, Mat4::IDENTITY),
    ];
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_volume(Some(lake(&material)));
    // The near plane reaches 0.036 m above and below the eye (tan 20° × 0.1 m): the eye goes
    // from 6 cm above the surface to 6 cm under it in 5 mm steps.
    let frames: Vec<Frame> = (0..=24)
        .map(|i| {
            let y = 0.06 - 0.005 * i as f32;
            let mut look = scene(Vec3::new(0.0, y, 0.0), Vec3::new(0.0, y - 0.3, -4.0));
            look.ambient.brightness = 3000.0;
            gpu.render(&mut viewport, &world, &look, &instances)
                .unwrap()
        })
        .collect();
    let pixels = (WIDTH * HEIGHT) as usize;
    let changed = |a: &Frame, b: &Frame| {
        a.rgba
            .chunks(4)
            .zip(b.rgba.chunks(4))
            .filter(|(a, b)| a.iter().zip(b.iter()).any(|(a, b)| a.abs_diff(*b) > 8))
            .count()
    };
    let total = changed(&frames[0], &frames[24]);
    assert!(
        total > pixels / 3,
        "above and under water differ: {total} of {pixels}"
    );
    let steps: Vec<usize> = frames.windows(2).map(|w| changed(&w[0], &w[1])).collect();
    let largest = *steps.iter().max().unwrap();
    assert!(
        largest < pixels / 5,
        "no step changes most of the frame: {steps:?} of {pixels}"
    );
}

#[test]
fn particles_under_the_surface_are_attenuated_from_above() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let material = clear_water(ABSORPTION);
    let water = world.add_water_material(&material);
    let emitter = |blend| Emitter {
        capacity: 1,
        spawner: Spawner::rate(64.0),
        seed: 1,
        init: vec![],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: None,
        roundness: 0.0,
        depth_fade: 0.0,
        blend,
        lighting: None,
        fog: false,
        active: false,
        cosmetic: false,
    };
    let eye = Vec3::new(0.0, 4.0, 3.0);
    let look = scene(eye, Vec3::ZERO);
    // On the centre pixel's ray, 0.5 m under the surface (as the pane above).
    let depth = 0.5;
    let at = Vec3::new(0.0, -depth, -depth * 0.75);
    let n_dot_v = eye.y / eye.length();
    let fresnel = 0.02 + 0.98 * (1.0 - n_dot_v).powi(5);
    let factor = (1.0 - fresnel) * (-ABSORPTION * depth / n_dot_v).exp();
    let color = Vec3::new(0.9, 0.8, 0.7);
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    for blend in [ParticleBlend::Add, ParticleBlend::Alpha] {
        let id = world.add_emitter(&emitter(blend));
        let frame = |world: &mut World, color: Vec3, volume: bool| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.set_particles(
                &mut encoder,
                id,
                &[ParticleState {
                    position: at,
                    age: 0.0,
                    lifetime: 10.0,
                    size: 0.6,
                    color: color.extend(1.0),
                    ..Default::default()
                }],
            );
            gpu.queue.submit([encoder.finish()]);
            let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
            if volume {
                viewport.set_water_volume(Some(lake(&material)));
            }
            let instances = [placed(plane, water, Mat4::IDENTITY)];
            pixel(
                &gpu.render(&mut viewport, world, &look, &instances).unwrap(),
                cx,
                cy,
            )
        };
        let seen = frame(&mut world, color, true);
        // Over black water: additive, the transmitted light; alpha-blended, the mean
        // transmittance fades it (its tint kept) and the Fresnel transmission takes its alpha.
        let want = frame(&mut world, color * factor, false);
        assert_close(
            seen,
            want,
            &format!("{blend:?} particle under 0.5 m of water"),
        );
        assert!(frame(&mut world, color, false)[0] > seen[0] + 20);
        world.remove_emitter(id);
    }
}

#[test]
fn the_two_draw_fallback_matches_the_dual_source_draw() {
    // Under water, looking at a lit wall through 3 m of scattering water, with and without
    // dual-source blending (one draw per sample, or the transmittance per sample and the
    // in-scattered light per pixel).
    let frame = |gpu: Headless| {
        let mut world = World::new(gpu.renderer());
        let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(200.0))));
        let wall_material = world.add_material(&StandardMaterial::color(Vec3::new(0.6, 0.5, 0.4)));
        let water = WaterMaterial {
            scattering: Vec3::new(0.05, 0.12, 0.12),
            ..clear_water(ABSORPTION)
        };
        let eye = Vec3::new(0.0, -1.0, 0.0);
        let mut look = scene(eye, eye - Vec3::Z);
        look.ambient.brightness = 4000.0;
        look.sun = Some(Sun {
            direction: Vec3::new(0.3, -1.0, 0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        });
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_volume(Some(lake(&water)));
        gpu.render(
            &mut viewport,
            &world,
            &look,
            &[placed(
                plane,
                wall_material,
                Mat4::from_translation(Vec3::Y * eye.y) * wall(-3.0),
            )],
        )
        .unwrap()
    };
    let dual = frame(Headless::new().expect("an adapter"));
    let split = frame(
        Headless::without(render_engine::wgpu::Features::DUAL_SOURCE_BLENDING).expect("an adapter"),
    );
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    assert_close(
        pixel(&split, cx, cy),
        pixel(&dual, cx, cy),
        "two draws against one",
    );
}
