//! A persistent pipeline cache (#391): the renderer passes the consumer's cache to every
//! pipeline it creates, the warm-up's on the pipeline workers included; frames are the same with
//! or without one, from an empty cache, from stored bytes and from bytes wgpu rejects, and a
//! device without `Features::PIPELINE_CACHE` has none.

// `create_pipeline_cache` and `Headless::with_pipeline_cache` are unsafe: the bytes must come
// from `get_data`. The garbage below never reaches the driver: wgpu's header check rejects it.
#![allow(unsafe_code)]

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::{MeshData, Shape},
    renderer::{Viewport, Warmup, create_pipeline_cache},
    scene::*,
    wgpu,
    world::{Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (96, 64);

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

/// Warms up a few kinds of draw (on the pipeline workers natively), then renders a lit cube and
/// a masked plane under a shadowing sun: the frame's RGBA bytes.
fn frame(gpu: &Headless) -> Vec<u8> {
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0))));
    let lit = world.add_material(&StandardMaterial {
        base_color: glam::Vec4::new(0.8, 0.3, 0.2, 1.0),
        ..StandardMaterial::default()
    });
    let masked = world.add_material(&StandardMaterial {
        base_color: glam::Vec4::new(0.4, 0.6, 0.3, 0.8),
        alpha_mode: AlphaMode::Mask(0.5),
        ..StandardMaterial::default()
    });
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    renderer.warm_up(
        &viewport,
        &Warmup {
            masked: true,
            double_sided: true,
            ..Warmup::default()
        },
    );
    let instance = |mesh, material, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let instances = [
        instance(cube, lit, Mat4::from_translation(Vec3::Y * 0.6)),
        instance(ground, masked, Mat4::IDENTITY),
    ];
    gpu.render(&mut viewport, &world, &scene(), &instances)
        .expect("a frame")
        .rgba
}

#[test]
fn a_device_without_the_feature_has_no_cache_and_renders_as_today() {
    let (Ok(reference), Ok(without)) = (
        Headless::new(),
        Headless::without(wgpu::Features::PIPELINE_CACHE),
    ) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    assert!(
        !without
            .device
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
    );
    assert!(unsafe { create_pipeline_cache(&without.device, None) }.is_none());
    assert!(unsafe { create_pipeline_cache(&without.device, Some(b"bytes")) }.is_none());
    assert!(without.renderer().pipeline_cache().is_none());
    assert!(reference.renderer().pipeline_cache().is_none());
    assert!(frame(&reference) == frame(&without));
}

#[test]
fn stored_and_rejected_bytes_render_the_same_frame() {
    let Ok(reference) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    if !reference
        .adapter_features
        .contains(wgpu::Features::PIPELINE_CACHE)
    {
        eprintln!(
            "skipped: {:?} has no pipeline cache",
            reference.adapter.backend
        );
        return;
    }
    let expected = frame(&reference);

    // A first run: an empty cache, filled by the warm-up on the pipeline workers and the frame.
    let first = unsafe { Headless::with_pipeline_cache(None) }.expect("a wgpu adapter");
    let cache = first.renderer().pipeline_cache().expect("a pipeline cache");
    let empty = cache.get_data().map_or(0, |d| d.len());
    first.renderer().warm_up(
        &Viewport::new(first.renderer(), SIZE.0, SIZE.1),
        &Warmup {
            masked: true,
            ..Warmup::default()
        },
    );
    let warmed = cache.get_data().map_or(0, |d| d.len());
    assert!(
        frame(&first) == expected,
        "an empty cache changes the frame"
    );
    let stored = cache.get_data().expect("the cache's bytes");
    // Where the driver keeps pipelines in the cache at all (lavapipe keeps none), the
    // warm-up's, compiled on the pipeline workers, are among them.
    if stored.len() > empty {
        assert!(
            warmed > empty,
            "the warm-up's pipelines enter the cache: {empty} bytes before, {warmed} after"
        );
    } else {
        eprintln!("{} keeps no pipelines in the cache", first.adapter.name);
    }
    assert!(wgpu::util::pipeline_cache_key(&first.adapter).is_some());

    // A second run from the stored bytes, then from bytes wgpu rejects: a truncated file and
    // garbage fall back to an empty cache.
    let truncated = &stored[..stored.len() / 2];
    for (what, data) in [
        ("stored bytes", &stored[..]),
        ("truncated bytes", truncated),
        ("garbage", b"not a pipeline cache".as_slice()),
    ] {
        let gpu = unsafe { Headless::with_pipeline_cache(Some(data)) }.expect("a wgpu adapter");
        assert!(gpu.renderer().pipeline_cache().is_some(), "{what}");
        assert!(frame(&gpu) == expected, "{what} change the frame");
    }
}
