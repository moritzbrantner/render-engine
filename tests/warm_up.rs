//! Pipelines compile on first use (#245): `Renderer::new` and `Viewport::new` compile none of
//! the main-pass, water, shadow or tone-mapping variants, a frame compiles only the ones it
//! draws with, and `Renderer::warm_up` compiles the ones a consumer names ahead, without
//! changing the frame.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    headless::Headless,
    material::*,
    mesh::{MeshData, Shape},
    particles::*,
    renderer::{
        AmbientOcclusion, Bloom, EncodeWork, LightAssignment, Msaa, ParticleWarmup, Renderer,
        TemporalAntiAliasing, Viewport, Warmup,
    },
    scene::*,
    wgpu,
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
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// The variants these tests warm up: several kinds of draw crossed with each other (masked,
/// double-sided, blended, skinned, the local lights' shadows, the sky), not `Warmup::ALL`: every
/// variant crossed with every other (vertex kinds, faces, alpha modes, depth offsets, water,
/// particles, grass) took lavapipe past 5 GB a test (#388).
fn some_variants() -> Warmup {
    Warmup {
        skinned: true,
        double_sided: true,
        masked: true,
        blended: true,
        local_shadows: true,
        sky: true,
        ..Warmup::default()
    }
}

#[test]
fn pipelines_compile_on_first_use_and_warm_up_ahead() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    assert_eq!(
        renderer.compiled_pipelines(),
        0,
        "Renderer::new and Viewport::new compile no variant"
    );

    let mut world = World::new(renderer);
    let material = world.add_material(&StandardMaterial::default());
    let instance = |mesh, at| Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let instances = vec![
        instance(
            world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE))),
            Vec3::new(0.0, 0.5, 0.0),
        ),
        instance(
            world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0)))),
            Vec3::ZERO,
        ),
    ];
    let scene = scene();
    let lazy = gpu
        .render(&mut viewport, &world, &scene, &instances)
        .expect("frame");
    // Rigid, single-sided and opaque: one lit, one sun shadow and one tone-mapping variant.
    assert_eq!(renderer.compiled_pipelines(), 3);

    // The variants of several kinds of draw this viewport can draw with, then none again.
    let compiled = renderer.warm_up(&viewport, &some_variants());
    assert!(compiled > 15, "warm-up compiled {compiled}");
    assert_eq!(renderer.warm_up(&viewport, &some_variants()), 0);
    let warmed = gpu
        .render(&mut viewport, &world, &scene, &instances)
        .expect("frame");
    assert_eq!(
        lazy.rgba, warmed.rgba,
        "the frame is the same after a warm-up"
    );

    // `Warmup::of` reads the world: a water material adds the water variants.
    assert_eq!(
        Warmup::of(&world),
        Warmup::default().material(&StandardMaterial::default()),
        "an opaque, rigid world needs only the base variants"
    );
    world.add_water_material(&WaterMaterial::default());
    assert!(Warmup::of(&world).water);

    // The other light assignment has variants of its own.
    let before = renderer.compiled_pipelines();
    viewport
        .set_light_assignment(renderer, LightAssignment::PerFragment)
        .expect("per-fragment is always available");
    assert_eq!(renderer.compiled_pipelines(), before);
    assert!(renderer.warm_up(&viewport, &Warmup::default()) > 0);
}

/// #322: a game declares the materials it will add later (`Warmup::materials`), with surface
/// features that are branches of the lit shader (detail normals, moss, wetness) and alpha and
/// face variants that are pipelines of their own; after the warm-up the frame that first draws
/// them compiles nothing, and the frame is the one a lazy renderer draws.
#[test]
fn declared_materials_compile_before_their_first_draw() {
    use render_engine::material::{AlphaMode, DetailNormal, Moss, TextureData, Wetness};
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let declared = |world: &mut World| {
        let bumps = world.add_texture(&TextureData {
            width: 1,
            height: 1,
            format: render_engine::wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![vec![128, 140, 255, 255]],
            sampler: Default::default(),
        });
        [
            StandardMaterial {
                detail_normal: Some(DetailNormal::new(bumps, 4.0)),
                moss: Some(Moss::FOREST),
                wetness: Some(Wetness::SOAKED),
                ..StandardMaterial::default()
            },
            StandardMaterial {
                alpha_mode: AlphaMode::Mask(0.5),
                double_sided: true,
                moss: Some(Moss::FOREST),
                ..StandardMaterial::default()
            },
            StandardMaterial {
                base_color: glam::Vec4::new(0.5, 0.6, 0.7, 0.5),
                alpha_mode: AlphaMode::Blend,
                ..StandardMaterial::default()
            },
        ]
    };
    let warmup = Warmup::default().materials(&declared(&mut World::new(gpu.renderer())));
    assert_eq!(
        warmup,
        Warmup {
            masked: true,
            double_sided: true,
            blended: true,
            named: warmup.named.clone(),
            ..Warmup::default()
        },
        "surface features add no variant; alpha modes and faces do"
    );
    let frame = |warm: bool| {
        let gpu = Headless::new().expect("a wgpu adapter");
        let renderer = gpu.renderer();
        let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
        let mut world = World::new(renderer);
        let materials = declared(&mut world);
        if warm {
            renderer.warm_up(&viewport, &Warmup::default().materials(&materials));
        }
        let before = renderer.compiled_pipelines();
        let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let instances: Vec<Instance> = materials
            .iter()
            .enumerate()
            .map(|(i, m)| Instance {
                mesh: cube,
                material: world.add_material(m),
                world_from_local: Mat4::from_translation(Vec3::new(i as f32 * 1.5 - 1.5, 0.5, 0.0)),
                skin: None,
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
                previous_world_from_local: None,
            })
            .collect();
        let rgba = gpu
            .render(&mut viewport, &world, &scene(), &instances)
            .expect("frame")
            .rgba;
        // The frame compiled what it drew: nothing is left to compile in the background.
        renderer.set_async_pipelines(true);
        assert_eq!(renderer.pipelines_compiling(), 0);
        (rgba, renderer.compiled_pipelines() - before)
    };
    let (lazy, compiled_lazily) = frame(false);
    let (warmed, compiled_on_the_frame) = frame(true);
    assert!(compiled_lazily > 3, "the frame compiled {compiled_lazily}");
    assert_eq!(compiled_on_the_frame, 0, "the warm-up covered the frame");
    assert_eq!(lazy, warmed, "the frame is the same after the warm-up");
}

/// A world with a draw of every kind (#322): opaque, masked, blended, alpha-to-coverage,
/// double-sided and wind materials, one with a detail normal, moss and wetness, a skinned mesh,
/// water, a mirrored and a fading retained instance and, with `particles`, an emitter. Returns
/// the world and the listed instances.
fn mixed_world(renderer: &Renderer, particles: bool) -> (World, Vec<Instance>) {
    let mut world = World::new(renderer);
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0))));
    let mut skinned = MeshData::shape(Shape::Cuboid(Vec3::splat(0.5)));
    skinned.joints = vec![[1, 0, 0, 0]; skinned.positions.len()];
    skinned.weights = vec![Vec4::X; skinned.positions.len()];
    let skinned = world.add_mesh(&skinned);
    let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_translation(Vec3::Y * 0.2)]);
    let detail = world.add_texture(&TextureData {
        width: 2,
        height: 2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![
            [[96, 128, 255, 255], [160, 128, 255, 255]]
                .concat()
                .repeat(2),
        ],
        sampler: Sampler::default(),
    });
    let base = StandardMaterial {
        base_color: Vec4::new(0.7, 0.6, 0.5, 0.6),
        ..StandardMaterial::default()
    };
    let materials = [
        StandardMaterial {
            detail_normal: Some(DetailNormal::new(detail, 4.0)),
            moss: Some(Moss::FOREST),
            wetness: Some(Wetness::SOAKED),
            ..base
        },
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
                branch: 0.0,
                flutter: 0.0,
                weights: WindWeights::Height,
            }),
            ..base
        },
    ]
    .map(|m| world.add_material(&m));
    let water = world.add_water_material(&WaterMaterial::default());
    let instance = |mesh, material, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Appearance::default(),
        previous_world_from_local: None,
    };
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
    // A mirrored and a fading opaque one, retained.
    world.add_instance(instance(
        cube,
        materials[0],
        Mat4::from_scale_rotation_translation(
            Vec3::new(-1.0, 1.0, 1.0),
            Default::default(),
            Vec3::new(-1.0, 0.4, 1.2),
        ),
    ));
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
    if particles {
        world.add_emitter(&emitter());
    }
    (world, instances)
}

fn emitter() -> Emitter {
    Emitter {
        capacity: 32,
        spawner: Spawner::once(32.0),
        seed: 7,
        init: vec![
            InitModifier::PositionSphere {
                center: Vec3::new(0.0, 1.5, 0.0),
                radius: 0.5,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::Lifetime(Value::Const(10.0)),
            InitModifier::Size(Value::Const(0.1)),
            InitModifier::Color(Value::Const(Vec4::new(1.0, 0.8, 0.6, 0.8))),
        ],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: None,
        roundness: 0.0,
        depth_fade: 0.0,
        blend: ParticleBlend::Alpha,
        lighting: None,
        fog: false,
        active: true,
        cosmetic: false,
    }
}

#[test]
fn particle_warmup_selects_only_the_drawn_variants() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    for (msaa, background) in [(Msaa::Sample4, false), (Msaa::Off, true)] {
        viewport.set_msaa(renderer, msaa);
        let mut world = World::new(renderer);
        renderer.warm_up(&viewport, &Warmup::default());
        let initial = renderer.compiled_pipelines();
        renderer.set_async_pipelines(background);
        let warm = |world: &World, expected| {
            let count = renderer.warm_up(&viewport, &Warmup::of(world));
            assert_eq!(count, expected);
            let start = std::time::Instant::now();
            while renderer.pipelines_compiling() != 0 {
                assert!(start.elapsed().as_secs() < 60, "particle warm-up stalled");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        warm(&world, 0);
        world.add_emitter(&emitter());
        let burst = world.add_emitter(&Emitter {
            active: false,
            ..emitter()
        });
        warm(&world, 1);
        // An inactive burst still needs its variant before the first shot.
        let soft = Emitter {
            depth_fade: 0.3,
            blend: ParticleBlend::Add,
            ..emitter()
        };
        world.set_emitter(
            burst,
            &Emitter {
                active: false,
                ..soft.clone()
            },
        );
        warm(&world, 1);
        world.set_emitter(burst, &soft);
        // Fog and lighting share the shaded module and the same draw variant.
        world.add_emitter(&Emitter {
            fog: true,
            ..soft.clone()
        });
        world.add_emitter(&Emitter {
            lighting: Some(ParticleLighting::default()),
            ..soft
        });
        warm(&world, 1);
        warm(&world, 0);
        assert_eq!(renderer.compiled_pipelines(), initial + 3);
        let work = encode(&gpu, &mut viewport, &mut world, &scene(), &[]);
        assert_eq!(work.compiling, 0);
        assert_eq!(renderer.compiled_pipelines(), initial + 3);

        // A later effect remains available on demand. Preparing all variants
        // explicitly still covers the other four for this viewport.
        renderer.set_async_pipelines(false);
        world.add_emitter(&Emitter {
            depth_fade: 0.2,
            ..emitter()
        });
        encode(&gpu, &mut viewport, &mut world, &scene(), &[]);
        assert_eq!(renderer.compiled_pipelines(), initial + 4);
        let all = Warmup {
            particles: ParticleWarmup::ALL,
            ..Warmup::default()
        };
        assert_eq!(renderer.warm_up(&viewport, &all), 4);
        assert_eq!(renderer.compiled_pipelines(), initial + 8);
    }
}

/// The mixed world's scene: the sun and a point light, both casting shadows.
fn mixed_scene() -> Scene {
    Scene {
        point_lights: vec![PointLight {
            position: Vec3::new(1.0, 2.0, 1.0),
            intensity: 200_000.0,
            range: 8.0,
            shadows: Some(LightShadows::POINT),
            ..PointLight::default()
        }],
        ..scene()
    }
}

/// Prepares and encodes one frame of `instances` into a target of its own, stepping the
/// particles first, and returns what `encode` recorded.
fn encode(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &mut World,
    scene: &Scene,
    instances: &[Instance],
) -> EncodeWork {
    let renderer = gpu.renderer();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    world.step_particles(&mut encoder, 1.0 / 60.0, None);
    gpu.queue.submit([encoder.finish()]);
    renderer.prepare(viewport, world, scene, instances);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE.0,
            height: SIZE.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: render_engine::headless::COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let work = renderer.encode(
        &mut encoder,
        viewport,
        world,
        &target.create_view(&Default::default()),
        None,
    );
    gpu.queue.submit([encoder.finish()]);
    work
}

/// `Warmup::of` (plus what only the scene decides) names every variant the mixed world draws
/// with, under ambient occlusion, bloom and water reflections: after the warm-up its frames
/// compile nothing more.
#[test]
fn warm_up_of_the_world_covers_its_draws() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    // Where the device has what it needs (#232).
    let _ = viewport.set_ambient_occlusion(renderer, Some(AmbientOcclusion::default()));
    viewport.set_bloom(renderer, Some(Bloom::EMISSIVE));
    viewport.set_water_reflections(renderer, Some(WaterReflections::default()));
    viewport.set_wind(Some(Wind::default()));
    let (mut world, instances) = mixed_world(renderer, true);
    let of = Warmup::of(&world);
    assert_eq!(
        of,
        Warmup {
            skinned: true,
            mirrored: true,
            double_sided: true,
            masked: true,
            blended: true,
            water: true,
            particles: ParticleWarmup::default().with(&emitter()),
            wind: true,
            alpha_to_coverage: true,
            named: of.named.clone(),
            ..Warmup::default()
        }
    );
    // What the viewport's settings compiled when they were set.
    let before = renderer.compiled_pipelines();
    let compiled = before
        + renderer.warm_up(
            &viewport,
            &Warmup {
                local_shadows: true,
                ..of
            },
        );
    assert_eq!(renderer.compiled_pipelines(), compiled);
    let scene = mixed_scene();
    for _ in 0..3 {
        let work = encode(&gpu, &mut viewport, &mut world, &scene, &instances);
        assert!(work.draws > 0);
    }
    assert_eq!(
        renderer.compiled_pipelines(),
        compiled,
        "the frames compiled no variant the warm-up left out"
    );
}

/// With `Renderer::set_async_pipelines` natively (#335) the first frame leaves out the draws
/// whose variants are compiling on the pipeline workers, `warm_up` returns without waiting, and
/// once nothing is compiling the frame is the one that compiled every variant on its first draw.
#[test]
fn background_compilation_leaves_out_draws_until_their_variants_are_ready() {
    let (Ok(waits), Ok(background)) = (Headless::new(), Headless::new()) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let scene = mixed_scene();
    let (mut reference_world, instances) = mixed_world(waits.renderer(), true);
    let (mut world, _) = mixed_world(background.renderer(), true);
    let mut reference = Viewport::new(waits.renderer(), SIZE.0, SIZE.1);
    let mut viewport = Viewport::new(background.renderer(), SIZE.0, SIZE.1);
    background.renderer().set_async_pipelines(true);

    let first = encode(&background, &mut viewport, &mut world, &scene, &instances);
    assert!(first.compiling > 0, "{first:?}");
    let full = encode(
        &waits,
        &mut reference,
        &mut reference_world,
        &scene,
        &instances,
    );
    assert_eq!(full.compiling, 0);
    assert!(first.draws < full.draws);

    // The frames go on, in step with the reference, until every variant they need is ready.
    let start = std::time::Instant::now();
    loop {
        let work = encode(&background, &mut viewport, &mut world, &scene, &instances);
        encode(
            &waits,
            &mut reference,
            &mut reference_world,
            &scene,
            &instances,
        );
        if work.compiling == 0 && background.renderer().pipelines_compiling() == 0 {
            break;
        }
        assert!(
            start.elapsed().as_secs() < 300,
            "variants still compiling: {work:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let frame = background
        .render(&mut viewport, &world, &scene, &instances)
        .expect("frame");
    let expected = waits
        .render(&mut reference, &reference_world, &scene, &instances)
        .expect("frame");
    assert!(
        frame.rgba == expected.rgba,
        "the frame is the reference's once its variants are ready"
    );
    assert_eq!(
        background.renderer().compiled_pipelines(),
        waits.renderer().compiled_pipelines()
    );

    // A warm-up starts the rest and returns; they finish in the background.
    let started = background.renderer().warm_up(&viewport, &some_variants());
    assert!(started > 0);
    let start = std::time::Instant::now();
    while background.renderer().pipelines_compiling() > 0 {
        assert!(start.elapsed().as_secs() < 300, "warm-up still compiling");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        background.renderer().warm_up(&viewport, &some_variants()),
        0
    );
}

/// Materials with every optional feature whose pipelines compile without the others: plain,
/// layered, foliage (opaque and cut out), sampled without repetition, and two of them at once.
fn materials_of_every_kind(world: &mut World) -> Vec<StandardMaterial> {
    use render_engine::layered::{LayerLibrary, LayeredSurface, SurfaceLayer};
    let checker = |a: [u8; 4], b: [u8; 4]| TextureData {
        width: 2,
        height: 2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![[a, b, b, a].concat()],
        sampler: Sampler::default(),
    };
    let tiles = checker([200, 90, 40, 255], [60, 140, 220, 255]);
    let colors = world.add_texture_array(std::slice::from_ref(&tiles));
    let texture = world.add_texture(&tiles);
    let library = LayerLibrary {
        colors,
        normals: None,
    };
    let base = StandardMaterial {
        base_color: Vec4::new(0.7, 0.8, 0.6, 1.0),
        ..StandardMaterial::default()
    };
    let foliage = StandardMaterial {
        translucency: Some(Translucency::FOLIAGE),
        foliage_volume: Some(FoliageVolume {
            centre: Vec3::ZERO,
            radii: Vec3::splat(0.8),
            near_share: 0.5,
            far_share: 1.0,
            far: 20.0,
            interior_shade: 0.6,
            density: 1.0,
            self_shadow: 0.4,
            sheen: Vec3::splat(0.04),
            sheen_roughness: 0.5,
        }),
        card_fade: Some(CardFade::FOLIAGE),
        ..base
    };
    let sampled = StandardMaterial {
        base_color_texture: Some(texture),
        sampling: Some(Sampling {
            mapping: Mapping::Triplanar {
                metres_per_tile: 0.5,
                sharpness: 4.0,
                skip_below: 0.05,
            },
            ..Sampling::default()
        }),
        ..base
    };
    vec![
        StandardMaterial {
            moss: Some(Moss::FOREST),
            ..base
        },
        StandardMaterial {
            layered: Some(LayeredSurface::new(library, SurfaceLayer::new(0, 0.5))),
            ..base
        },
        foliage,
        StandardMaterial {
            alpha_mode: AlphaMode::Mask(0.5),
            ..foliage
        },
        sampled,
        StandardMaterial {
            translucency: Some(Translucency::FOLIAGE),
            ..sampled
        },
    ]
}

/// A row of cubes, one per material.
fn row_of(world: &mut World, materials: &[StandardMaterial]) -> Vec<Instance> {
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    (materials.iter().enumerate())
        .map(|(i, m)| Instance {
            mesh: cube,
            material: world.add_material(m),
            world_from_local: Mat4::from_translation(Vec3::new(i as f32 * 0.8 - 2.0, 0.4, 0.0)),
            skin: None,
            shadow: ShadowCasting::ALL,
            appearance: Appearance::default(),
            previous_world_from_local: None,
        })
        .collect()
}

/// A material drawn with the pipelines that compile only its own features looks as it does with
/// every feature compiled in: what a warm-up of flags alone, naming no material, compiles, and
/// the frame then draws with, compiling nothing.
#[test]
fn a_material_looks_the_same_with_only_its_own_features_compiled() {
    let frame = |every_feature: bool| {
        let gpu = Headless::new().ok()?;
        let renderer = gpu.renderer();
        let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
        let mut world = World::new(renderer);
        let materials = materials_of_every_kind(&mut world);
        let instances = row_of(&mut world, &materials);
        let warmup = if every_feature {
            Warmup {
                masked: true,
                ..Warmup::default()
            }
        } else {
            Warmup::of(&world)
        };
        renderer.warm_up(&viewport, &warmup);
        let warmed = renderer.compiled_pipelines();
        let frame = gpu
            .render(&mut viewport, &world, &scene(), &instances)
            .expect("frame");
        assert_eq!(renderer.compiled_pipelines(), warmed, "{every_feature}");
        Some((frame.rgba, warmed))
    };
    let (Some((own, own_count)), Some((every, every_count))) = (frame(false), frame(true)) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    assert!(own_count > every_count, "{own_count} {every_count}");
    let worst = own.iter().zip(&every).map(|(a, b)| a.abs_diff(*b)).max();
    // A driver may round a folded constant differently.
    assert!(worst <= Some(1), "{worst:?}");
}

/// A shown surface whose material takes on a feature (a ground's layers arriving) stays drawn
/// while the feature's pipelines compile in the background, plainer until they are ready.
#[test]
fn a_surface_stays_drawn_while_its_new_features_compile() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    let mut world = World::new(renderer);
    let materials = materials_of_every_kind(&mut world);
    let instances = row_of(&mut world, &materials[..1]);
    renderer.warm_up(&viewport, &Warmup::of(&world));
    renderer.set_async_pipelines(true);
    let plain = encode(&gpu, &mut viewport, &mut world, &scene(), &instances);
    assert_eq!((plain.compiling, renderer.pipelines_compiling()), (0, 0));

    let warmed = renderer.compiled_pipelines();
    world.set_material(instances[0].material, &materials[1]);
    let start = std::time::Instant::now();
    loop {
        let work = encode(&gpu, &mut viewport, &mut world, &scene(), &instances);
        assert_eq!((work.compiling, work.draws), (0, plain.draws));
        if renderer.compiled_pipelines() > warmed {
            break;
        }
        assert_eq!(renderer.pipelines_compiling(), 1, "the layered variant");
        assert!(start.elapsed().as_secs() < 300, "still compiling");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A patch of meadow under the mixed world (#298): its blades draw with the grass's own
/// pipelines, into the main pass's targets.
fn add_grass(world: &mut World) {
    world.set_grass_species(&[GrassSpecies::MEADOW]);
    let samples = 9;
    let n = (samples * samples) as usize;
    world.add_grass_tile(&GrassTile {
        origin: Vec2::splat(-4.0),
        size: 8.0,
        samples,
        heights: vec![0.0; n],
        coverage: vec![[200, 0, 0, 0]; n],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    });
}

/// A viewport of the mixed world in the wind with grass, under temporal anti-aliasing over a
/// single-sampled main pass (#356) when `taa`.
fn taa_viewport(renderer: &Renderer, taa: bool) -> Viewport {
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_wind(Some(Wind::default()));
    viewport.set_grass(Some(GrassView::MEDIUM));
    if taa {
        viewport.set_msaa(renderer, Msaa::Off);
        viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    }
    viewport
}

/// #371: under temporal anti-aliasing the warm-up names what the viewport draws with, its main
/// pass single-sampled with motion vectors, the grass blades' draws and the resolve, none of
/// which a warm-up for 4× MSAA compiled; after it the frames compile nothing more.
#[test]
fn warm_up_covers_temporal_anti_aliasing() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let mut viewport = taa_viewport(renderer, false);
    let (mut world, instances) = mixed_world(renderer, true);
    add_grass(&mut world);
    let warmup = Warmup {
        local_shadows: true,
        ..Warmup::of(&world)
    };
    assert!(warmup.grass);
    // A game that warms up before it applies its anti-aliasing setting.
    assert!(renderer.warm_up(&viewport, &warmup) > 0);
    viewport.set_msaa(renderer, Msaa::Off);
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    let before = renderer.compiled_pipelines();
    let compiled = renderer.warm_up(&viewport, &warmup);
    assert!(compiled > 20, "the TAA warm-up compiled {compiled}");
    assert_eq!(renderer.compiled_pipelines(), before + compiled);
    let scene = mixed_scene();
    for _ in 0..3 {
        let work = encode(&gpu, &mut viewport, &mut world, &scene, &instances);
        assert!(work.draws > 0);
        assert_eq!(work.compiling, 0);
    }
    assert_eq!(
        renderer.compiled_pipelines(),
        before + compiled,
        "the frames compiled no variant the warm-up left out"
    );
}

/// #371: with background compiles under temporal anti-aliasing the first frames leave out the
/// resolve (the frame unresolved) and the grass and other draws whose variants are compiling;
/// once they are ready, from a reset of both histories on, the frames are those of a renderer
/// that compiled everything on its first draw.
#[test]
fn background_compilation_under_temporal_anti_aliasing() {
    let (Ok(waits), Ok(background)) = (Headless::new(), Headless::new()) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let scene = mixed_scene();
    let (mut reference_world, instances) = mixed_world(waits.renderer(), true);
    let (mut world, _) = mixed_world(background.renderer(), true);
    add_grass(&mut reference_world);
    add_grass(&mut world);
    let mut reference = taa_viewport(waits.renderer(), true);
    let mut viewport = taa_viewport(background.renderer(), true);
    background.renderer().set_async_pipelines(true);

    let first = encode(&background, &mut viewport, &mut world, &scene, &instances);
    assert!(first.compiling > 0, "{first:?}");
    let full = encode(
        &waits,
        &mut reference,
        &mut reference_world,
        &scene,
        &instances,
    );
    assert_eq!(full.compiling, 0);

    // In step with the reference (the same jitter), until every variant is ready.
    let start = std::time::Instant::now();
    loop {
        let work = encode(&background, &mut viewport, &mut world, &scene, &instances);
        encode(
            &waits,
            &mut reference,
            &mut reference_world,
            &scene,
            &instances,
        );
        if work.compiling == 0 && background.renderer().pipelines_compiling() == 0 {
            break;
        }
        assert!(
            start.elapsed().as_secs() < 300,
            "variants still compiling: {work:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    viewport.reset_temporal_history();
    reference.reset_temporal_history();
    for _ in 0..2 {
        let frame = background
            .render(&mut viewport, &world, &scene, &instances)
            .expect("frame");
        let expected = waits
            .render(&mut reference, &reference_world, &scene, &instances)
            .expect("frame");
        assert!(
            frame.rgba == expected.rgba,
            "the frame is the reference's once its variants are ready"
        );
    }
    assert_eq!(
        background.renderer().compiled_pipelines(),
        waits.renderer().compiled_pipelines()
    );
}
