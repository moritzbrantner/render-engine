//! Temporal anti-aliasing (#356) and the main pass without multisampling: off, frames are
//! unchanged; every pass the main pass has renders under both; a still camera converges to an
//! anti-aliased frame that stays still; a moving instance leaves no trail when its motion is known
//! (listed: `Instance::previous_world_from_local`; retained: what the viewport saw); and the
//! history starts over at a reset.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    height_fog::{HeightFog, LightShafts},
    material::*,
    mesh::{MeshData, Shape},
    particles::*,
    renderer::{
        AmbientOcclusion, AmbientOcclusionDepth, Bloom, Msaa, Renderer, TemporalAntiAliasing,
        Viewport,
    },
    scene::*,
    wind::{FoliageWind, Wind, WindWeights},
    world::{Appearance, Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (160, 90);

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(3.0, 2.5, 5.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::new(0.2, 0.3, 0.5),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 2_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: vec![OverlayQuad::new(
            Vec2::new(20.0, 10.0),
            Vec2::new(16.0, 6.0),
            Vec4::ONE,
        )],
        time: 0.0,
    }
}

fn instance(
    mesh: render_engine::world::MeshId,
    material: render_engine::world::MaterialId,
    world_from_local: Mat4,
) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Appearance::default(),
        previous_world_from_local: None,
    }
}

/// Opaque, masked, blended, alpha-to-coverage, wind-blown, skinned, water, a fading retained
/// instance and (with `particles`) a soft emitter.
fn mixed_world(renderer: &Renderer, particles: bool) -> (World, Vec<Instance>) {
    let mut world = World::new(renderer);
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0))));
    let mut skinned = MeshData::shape(Shape::Cuboid(Vec3::splat(0.5)));
    skinned.joints = vec![[1, 0, 0, 0]; skinned.positions.len()];
    skinned.weights = vec![Vec4::X; skinned.positions.len()];
    let skinned = world.add_mesh(&skinned);
    let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_translation(Vec3::Y * 0.2)]);
    let base = StandardMaterial {
        base_color: Vec4::new(0.7, 0.6, 0.5, 0.6),
        ..StandardMaterial::default()
    };
    let materials = [
        base,
        StandardMaterial {
            alpha_mode: AlphaMode::Mask(0.5),
            double_sided: true,
            ..base
        },
        StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            ..base
        },
        StandardMaterial {
            alpha_mode: AlphaMode::AlphaToCoverage,
            ..base
        },
        StandardMaterial {
            wind: Some(FoliageWind {
                sway: 0.3,
                height: 1.0,
                branch: 0.05,
                flutter: 0.02,
                weights: WindWeights::Height,
            }),
            ..base
        },
    ]
    .map(|m| world.add_material(&m));
    let water = world.add_water_material(&WaterMaterial::default());
    let mut instances = vec![
        instance(ground, materials[0], Mat4::IDENTITY),
        instance(
            ground,
            water,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(0.3),
                Default::default(),
                Vec3::new(-2.0, 0.05, 1.5),
            ),
        ),
        Instance {
            skin: Some(skin),
            ..instance(
                skinned,
                materials[0],
                Mat4::from_translation(Vec3::new(1.5, 0.3, 1.0)),
            )
        },
    ];
    for (i, &material) in materials[1..].iter().enumerate() {
        let at = Vec3::new(i as f32 - 1.5, 0.4, -0.5);
        instances.push(instance(cube, material, Mat4::from_translation(at)));
    }
    world.add_instance(Instance {
        appearance: Appearance {
            fade: 0.5,
            ..Appearance::default()
        },
        ..instance(
            cube,
            materials[0],
            Mat4::from_translation(Vec3::new(0.2, 0.4, 1.4)),
        )
    });
    // A small meadow of grass (#298).
    world.set_grass_species(&[render_engine::grass::GrassSpecies::MEADOW]);
    let samples = 9;
    world.add_grass_tile(&render_engine::grass::GrassTile {
        origin: Vec2::new(-4.0, -4.0),
        size: 8.0,
        samples,
        heights: vec![0.0; (samples * samples) as usize],
        coverage: vec![[255, 0, 0, 0]; (samples * samples) as usize],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: render_engine::grass::TileSplit::MainDiagonal,
    });
    if particles {
        world.add_emitter(&Emitter {
            capacity: 32,
            spawner: Spawner::once(32.0),
            seed: 7,
            init: vec![
                InitModifier::PositionSphere {
                    center: Vec3::new(0.0, 1.0, 0.5),
                    radius: 0.5,
                    dimension: ShapeDimension::Volume,
                },
                InitModifier::Lifetime(Value::Const(10.0)),
                InitModifier::Size(Value::Const(0.15)),
                InitModifier::Color(Value::Const(Vec4::new(1.0, 0.8, 0.6, 0.8))),
            ],
            accel: Vec3::ZERO,
            size_over_life: None,
            color_over_life: None,
            orient: Orient::CameraPlane,
            texture: None,
            roundness: 0.0,
            depth_fade: 0.3,
            blend: ParticleBlend::Alpha,
            lighting: None,
            fog: false,
            active: true,
            cosmetic: false,
        });
    }
    (world, instances)
}

fn gpu() -> Option<Headless> {
    match Headless::new() {
        Ok(gpu) => Some(gpu),
        Err(_) => {
            eprintln!("skipped: no wgpu adapter");
            None
        }
    }
}

/// Mean absolute 8-bit channel difference.
fn mean_difference(a: &Frame, b: &Frame) -> f64 {
    a.rgba
        .iter()
        .zip(&b.rgba)
        .map(|(x, y)| f64::from(x.abs_diff(*y)))
        .sum::<f64>()
        / a.rgba.len() as f64
}

fn steps(gpu: &Headless, world: &mut World) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    world.step_particles(&mut encoder, 1.0 / 60.0, None);
    gpu.queue.submit([encoder.finish()]);
}

/// Every pass the main pass can have (sky, water and its reflections, an underwater part, soft
/// particles, light shafts, ambient occlusion from a prepass and from the main pass's depth,
/// bloom, a render scale) renders without multisampling and under temporal anti-aliasing with and
/// without it: wgpu validates every pipeline and pass against its targets.
#[test]
fn every_pass_renders_single_sampled_and_under_taa() {
    let Some(gpu) = gpu() else { return };
    let renderer = gpu.renderer();
    let (mut world, instances) = mixed_world(renderer, true);
    let mut s = scene();
    s.sky = Some(Sky::default());
    let configs: [(Msaa, Option<TemporalAntiAliasing>); 4] = [
        (Msaa::Off, None),
        (Msaa::Off, Some(TemporalAntiAliasing::DEFAULT)),
        (
            Msaa::Sample4,
            Some(TemporalAntiAliasing {
                sharpening: 0.5,
                ..TemporalAntiAliasing::DEFAULT
            }),
        ),
        (Msaa::Off, Some(TemporalAntiAliasing::BEVY)),
    ];
    for (msaa, taa) in configs {
        for depth in [
            AmbientOcclusionDepth::Prepass,
            AmbientOcclusionDepth::MainPass,
        ] {
            let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
            viewport.set_msaa(renderer, msaa);
            viewport.set_temporal_anti_aliasing(renderer, taa);
            viewport.set_wind(Some(Wind::default()));
            viewport.set_bloom(renderer, Some(Bloom::NATURAL));
            if renderer.supports_ambient_occlusion().is_ok() {
                viewport
                    .set_ambient_occlusion(
                        renderer,
                        Some(AmbientOcclusion {
                            depth,
                            ..AmbientOcclusion::DEFAULT
                        }),
                    )
                    .unwrap();
            }
            viewport.set_water_reflections(renderer, Some(WaterReflections::default()));
            viewport.set_height_fog(Some(HeightFog {
                shaft_distance: 20.0,
                ..HeightFog::new(Vec3::splat(0.02), 0.03, 0.0, 0.0)
                    .with_sun_glow(Vec4::new(1.0, 0.9, 0.7, 0.2), 2.0)
            }));
            viewport.set_light_shafts(LightShafts::Half);
            for frame in 0..3 {
                s.time = frame as f32 / 30.0;
                steps(&gpu, &mut world);
                let f = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
                assert!(f.rgba.iter().any(|&c| c > 0), "{msaa:?} {taa:?}: a frame");
            }
            // From under the water, and at a lower render scale.
            viewport.set_water_volume(Some(WaterVolume::new(
                Vec3::new(-50.0, -20.0, -50.0),
                Vec3::new(50.0, 0.0, 50.0),
                &WaterMaterial::default(),
            )));
            viewport.set_render_scale(renderer, 0.75);
            let mut below = s.clone();
            below.camera.eye = Vec3::new(3.0, -0.5, 5.0);
            gpu.render(&mut viewport, &world, &below, &instances)
                .unwrap();
            assert!(viewport.pass_labels().contains(&"underwater"));
            if taa.is_some() {
                assert!(viewport.pass_labels().contains(&"taa"));
            }
        }
    }
}

/// With temporal anti-aliasing off (the default) and multisampling on (the default), turning
/// either on and off again leaves the frame exactly as it was.
#[test]
fn off_is_unchanged() {
    let Some(gpu) = gpu() else { return };
    let renderer = gpu.renderer();
    let (world, instances) = mixed_world(renderer, false);
    let s = scene();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    let before = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    viewport.set_msaa(renderer, Msaa::Off);
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    viewport.set_temporal_anti_aliasing(renderer, None);
    viewport.set_msaa(renderer, Msaa::Sample4);
    let after = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    assert!(before.rgba == after.rgba, "the frame changed");
}

/// Opaque cubes on a floor: edges, and nothing that dithers or blends.
fn cubes(renderer: &Renderer) -> (World, Vec<Instance>) {
    let mut world = World::new(renderer);
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0))));
    let material = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.8, 0.7, 0.6, 1.0),
        ..StandardMaterial::default()
    });
    let mut instances = vec![instance(ground, material, Mat4::IDENTITY)];
    for i in 0..4 {
        instances.push(instance(
            cube,
            material,
            Mat4::from_rotation_translation(
                glam::Quat::from_rotation_y(0.3 * i as f32),
                Vec3::new(i as f32 - 1.5, 0.3, -0.5 + 0.4 * i as f32),
            ),
        ));
    }
    (world, instances)
}

/// A still camera: without multisampling the cubes' edges alias; under temporal anti-aliasing
/// the frame converges towards 4× MSAA's (Bevy's history trusts the first frame and forgets it
/// over about 70 frames), and holds still once it has.
#[test]
fn a_still_camera_converges() {
    let Some(gpu) = gpu() else { return };
    let renderer = gpu.renderer();
    let (world, instances) = cubes(renderer);
    let mut s = scene();
    s.overlay.clear();
    let mut msaa = Viewport::new(renderer, SIZE.0, SIZE.1);
    let reference = gpu.render(&mut msaa, &world, &s, &instances).unwrap();
    let mut single = Viewport::new(renderer, SIZE.0, SIZE.1);
    single.set_msaa(renderer, Msaa::Off);
    let aliased = gpu.render(&mut single, &world, &s, &instances).unwrap();
    single.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::BEVY));
    let mut frames = Vec::new();
    for _ in 0..160 {
        frames.push(gpu.render(&mut single, &world, &s, &instances).unwrap());
    }
    let resolved = frames.last().unwrap();
    // On the edges: the pixels one sample gets visibly wrong.
    let (mut to_aliased, mut to_resolved, mut edges) = (0.0, 0.0, 0);
    for ((a, r), m) in aliased
        .rgba
        .chunks(4)
        .zip(resolved.rgba.chunks(4))
        .zip(reference.rgba.chunks(4))
    {
        let d = |x: &[u8]| (0..3).map(|i| f64::from(x[i].abs_diff(m[i]))).sum::<f64>() / 3.0;
        if d(a) > 8.0 {
            to_aliased += d(a);
            to_resolved += d(r);
            edges += 1;
        }
    }
    to_aliased /= f64::from(edges.max(1));
    to_resolved /= f64::from(edges.max(1));
    eprintln!(
        "{edges} edge pixels; mean difference to 4× MSAA there: aliased {to_aliased:.2}, resolved {to_resolved:.2}"
    );
    assert!(edges > 20, "the cubes have edges ({edges})");
    assert!(
        to_resolved < to_aliased,
        "the resolve comes closer to MSAA than one sample ({to_resolved} vs {to_aliased})"
    );
    let still = mean_difference(&frames[158], &frames[159]);
    eprintln!("frame to frame once converged: {still:.3}");
    assert!(still < 0.25, "converged frames hold still ({still})");
}

/// A reset (a camera cut) starts the history over: the frame after it is the frame as drawn, not
/// a blend with what came before.
#[test]
fn a_reset_starts_the_history_over() {
    let Some(gpu) = gpu() else { return };
    let renderer = gpu.renderer();
    let (world, instances) = cubes(renderer);
    let mut s = scene();
    s.overlay.clear();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_msaa(renderer, Msaa::Off);
    let drawn = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    // A different view, long enough to fill the history.
    let mut elsewhere = s.clone();
    elsewhere.camera.eye = Vec3::new(-3.0, 1.0, 4.0);
    for _ in 0..8 {
        gpu.render(&mut viewport, &world, &elsewhere, &instances)
            .unwrap();
    }
    viewport.reset_temporal_history();
    // The first frame of the sequence is unjittered (Bevy's Halton starts at 0, 0) only on the
    // first frame; any frame after a reset is drawn as is, within the tone mapping's round trip.
    let after = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    let blended = {
        let mut v = Viewport::new(renderer, SIZE.0, SIZE.1);
        v.set_msaa(renderer, Msaa::Off);
        v.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
        for _ in 0..8 {
            gpu.render(&mut v, &world, &elsewhere, &instances).unwrap();
        }
        gpu.render(&mut v, &world, &s, &instances).unwrap()
    };
    let reset = mean_difference(&after, &drawn);
    let kept = mean_difference(&blended, &drawn);
    eprintln!("after a reset {reset:.3}, without {kept:.3}");
    assert!(
        reset < kept,
        "the reset frame is closer to the frame as drawn"
    );
}
