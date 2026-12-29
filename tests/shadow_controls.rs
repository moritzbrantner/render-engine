//! The sun shadows' opt-in cost controls (#184), which are not Bevy's and off by default:
//! `SunShadows::min_caster_texels` (projected-size caster culling per cascade) and
//! `SunShadows::cascade_update_intervals` (staggered cascade updates). What each removes is
//! read from `Viewport::work`; frames are compared byte for byte where they must not change.

use glam::{Mat4, Vec3};
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{Culling, Viewport},
    scene::*,
    world::{Instance, World},
};

const SIZE: u32 = 256;

fn scene(shadows: Option<SunShadows>, eye: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target: eye + Vec3::new(0.0, -6.0, -20.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(0.5, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows,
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

/// A ground slab, 0.6 m rocks that cast in every cascade and 3 cm pebbles that are worth a
/// shadow only near the camera, both on a grid out to 120 m.
fn world(gpu: &Headless) -> World {
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let mut cuboid = |size: Vec3, at: Vec3| {
        let mesh = world.add_mesh(&MeshData::shape(Shape::Cuboid(size)));
        world.add_instance(Instance {
            mesh,
            material,
            world_from_local: Mat4::from_translation(at),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    };
    cuboid(Vec3::new(400.0, 0.2, 400.0), Vec3::new(0.0, -0.1, 0.0));
    let rock = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.6))));
    let pebble = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.03))));
    for x in -20..=20 {
        for z in -40..=4 {
            let at = Vec3::new(x as f32 * 3.0, 0.0, z as f32 * 3.0);
            for (mesh, offset, height) in [(rock, 0.0, 0.3), (pebble, 1.5, 0.015)] {
                world.add_instance(Instance {
                    mesh,
                    material,
                    world_from_local: Mat4::from_translation(
                        at + Vec3::new(offset, height, offset),
                    ),
                    skin: None,
                    shadow: Default::default(),
                    appearance: Default::default(),
                    previous_world_from_local: None,
                });
            }
        }
    }
    world
}

const EYE: Vec3 = Vec3::new(0.0, 6.0, 12.0);

fn differing(a: &Frame, b: &Frame) -> usize {
    let (a, b) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// The summed difference of two frames' colour channels.
fn distance(a: &Frame, b: &Frame) -> u64 {
    a.rgba
        .iter()
        .zip(&b.rgba)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum()
}

#[test]
fn small_casters_stay_out_of_the_cascades_they_would_not_show_in() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let world = world(&gpu);
    let sized = SunShadows {
        min_caster_texels: 2.0,
        ..SunShadows::default()
    };
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let unshadowed = gpu
        .render(&mut viewport, &world, &scene(None, EYE), &[])
        .unwrap();
    let all = gpu
        .render(
            &mut viewport,
            &world,
            &scene(Some(SunShadows::default()), EYE),
            &[],
        )
        .unwrap();
    let every = viewport.work();
    let culled = gpu
        .render(&mut viewport, &world, &scene(Some(sized), EYE), &[])
        .unwrap();
    let kept = viewport.work();

    // The default keeps every caster.
    assert_eq!((every.shadow_size_culled, every.cascades_kept), (0, 0));
    // With the limit, what a cascade drops for its size is exactly what it no longer draws,
    // and the tests are the same ones.
    assert!(kept.shadow_size_culled > 1_000, "{kept:?}");
    assert_eq!(
        every.shadow_visible - kept.shadow_visible,
        kept.shadow_size_culled
    );
    assert_eq!(every.bounds_tests, kept.bounds_tests);
    assert!(kept.cpu_shadow_triangles < every.cpu_shadow_triangles);
    assert!(kept.shadow_draws <= every.shadow_draws);
    assert_eq!((every.visible, every.draws), (kept.visible, kept.draws));

    // The rocks' shadows are all still there: the frame differs from the full one only where a
    // far pebble's shadow of a texel or two was, far less than the shadows cover.
    let total = (SIZE * SIZE) as usize;
    let shadows = differing(&unshadowed, &all);
    let lost = differing(&all, &culled);
    assert!(shadows > total / 50, "shadows cover {shadows} pixels");
    assert!(
        lost * 20 < shadows,
        "{lost} of {shadows} shadowed pixels changed"
    );

    // The GPU culling path applies the same limit.
    let mut indirect = Viewport::new(gpu.renderer(), SIZE, SIZE);
    if indirect
        .set_culling(gpu.renderer(), Culling::GpuIndirect)
        .is_ok()
    {
        let gpu_culled = gpu
            .render(&mut indirect, &world, &scene(Some(sized), EYE), &[])
            .unwrap();
        assert_eq!(differing(&culled, &gpu_culled), 0);
    } else {
        eprintln!("GPU culling not compared: the adapter lacks what it needs");
    }
}

/// A posed figure's size is known only once it is posed; until then it counted as a caster of no
/// size, and any limit left its shadow out.
#[test]
fn a_skinned_figure_large_enough_keeps_its_shadow() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let mut figure = MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 1.8, 0.4)));
    figure.joints = vec![[0; 4]; figure.positions.len()];
    figure.weights = vec![glam::Vec4::X; figure.positions.len()];
    let mesh = world.add_mesh(&figure);
    let skin = world.add_skin(&[Mat4::IDENTITY]);
    world.add_instance(Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(Vec3::new(0.0, 0.9, 0.0)),
        skin: Some(skin),
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    });
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut casters = |min_caster_texels: f32| {
        let shadows = SunShadows {
            min_caster_texels,
            ..SunShadows::default()
        };
        gpu.render(&mut viewport, &world, &scene(Some(shadows), EYE), &[])
            .unwrap();
        let work = viewport.work();
        (work.shadow_visible, work.shadow_size_culled)
    };
    let every = casters(0.0);
    assert!(every.0 > 0);
    assert_eq!(casters(2.0), every);
}

#[test]
fn calibration_can_start_between_cascade_updates() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let world = World::new(r);
    let s = scene(
        Some(SunShadows {
            cascade_update_intervals: [1, 2, 2, 2],
            ..Default::default()
        }),
        EYE,
    );
    let mut v = Viewport::new(r, SIZE, SIZE);
    for _ in 0..2 {
        gpu.render(&mut v, &world, &s, &[]).unwrap();
    }
    assert_eq!(v.work().cascades_kept, 1);
    for frames in [1, 65] {
        let samples = gpu
            .calibration_frames(&mut v, &world, &s, &[], frames)
            .unwrap();
        assert_eq!(samples.len(), frames);
        assert!(
            samples
                .iter()
                .all(|sample| sample.gpu_ms.is_none_or(|ms| ms.is_finite() && ms >= 0.0))
        );
    }
}

#[test]
fn staggered_cascades_keep_their_maps_between_their_turns() {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let world = world(&gpu);
    let staggered = SunShadows {
        cascade_update_intervals: [1, 2, 2, 2],
        ..SunShadows::default()
    };
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut frame = |eye: Vec3| {
        let image = gpu
            .render(&mut viewport, &world, &scene(Some(staggered), eye), &[])
            .unwrap();
        (image, viewport.work())
    };

    // The first frame draws every cascade; then cascades 1 and 3 share a turn and cascade 2
    // has the other.
    let (first, all) = frame(EYE);
    assert_eq!((all.cascades_kept, all.views), (0, 5));
    let (second, one) = frame(EYE);
    assert_eq!((one.cascades_kept, one.views), (1, 4));
    let (third, two) = frame(EYE);
    assert_eq!((two.cascades_kept, two.views), (2, 3));
    // A kept cascade is neither culled for nor drawn.
    assert!(one.shadow_draws < all.shadow_draws && two.shadow_draws < all.shadow_draws);
    // (Whole grid cells, so its cells' tests; which instances straddle depends on the cascade.)
    assert!(two.cell_tests < one.cell_tests && one.cell_tests < all.cell_tests);
    assert!(two.cpu_shadow_triangles < all.cpu_shadow_triangles);
    // Nothing moved, so a kept map is the map a redraw gives: the frames are the same.
    assert_eq!(differing(&first, &second), 0);
    assert_eq!(differing(&first, &third), 0);

    // The view leaves the kept cascades: all are drawn again, at once.
    let (_, moved) = frame(EYE + Vec3::new(300.0, 0.0, 200.0));
    assert_eq!(moved.cascades_kept, 0);
    // Back on the grid of turns afterwards.
    let (_, after) = frame(EYE + Vec3::new(300.0, 0.0, 200.0));
    assert!(after.cascades_kept > 0);

    // A staggered frame draws the shadows an unstaggered one draws; only the staggered
    // cascades' texel grids differ (they are fitted with a margin), which moves the filtered
    // edges a little: a small share of what the shadows change in the frame.
    let mut plain = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let unstaggered = gpu
        .render(
            &mut plain,
            &world,
            &scene(Some(SunShadows::default()), EYE),
            &[],
        )
        .unwrap();
    let unshadowed = gpu
        .render(&mut plain, &world, &scene(None, EYE), &[])
        .unwrap();
    let shadows = distance(&unshadowed, &unstaggered);
    let edges = distance(&unstaggered, &first);
    assert!(
        edges * 10 < shadows,
        "{edges} against the shadows' {shadows}"
    );

    // A frame prepared but never encoded drew no map: the cascades it was to redraw are redrawn
    // by the next frame, which shows what a viewport that encoded every frame shows.
    let there = scene(Some(staggered), EYE);
    let mut dropped = Viewport::new(gpu.renderer(), SIZE, SIZE);
    gpu.renderer().prepare(&mut dropped, &world, &there, &[]);
    let shown = gpu.render(&mut dropped, &world, &there, &[]).unwrap();
    assert_eq!(dropped.work().cascades_kept, 0);
    let mut fresh = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let expected = gpu.render(&mut fresh, &world, &there, &[]).unwrap();
    assert_eq!(differing(&shown, &expected), 0);
}

/// Per-instance shadow controls (#185): `ShadowCasting` on an instance, off by default.
mod per_instance {
    use super::*;
    use render_engine::{
        renderer::PrepareWork,
        world::{MaterialId, MeshId, ShadowCasting},
    };

    struct Fixture {
        gpu: Headless,
        world: World,
        cube: MeshId,
        sphere: MeshId,
        material: MaterialId,
    }

    const AT: Vec3 = Vec3::new(1.0, 0.5, 0.0);

    fn fixture() -> Option<Fixture> {
        let Ok(gpu) = Headless::new() else {
            eprintln!("skipped: no wgpu adapter");
            return None;
        };
        let mut world = World::new(gpu.renderer());
        let material = world.add_material(&StandardMaterial::default());
        let ground = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(80.0, 0.2, 80.0))));
        world.add_instance(Instance {
            mesh: ground,
            material,
            world_from_local: Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0)),
            skin: None,
            shadow: ShadowCasting::ALL,
            appearance: Default::default(),
            previous_world_from_local: None,
        });
        let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let sphere = world.add_mesh(&MeshData::shape(Shape::Sphere {
            radius: 0.3,
            sectors: 12,
            stacks: 8,
        }));
        Some(Fixture {
            gpu,
            world,
            cube,
            sphere,
            material,
        })
    }

    /// The sun's cascades and a shadowed point light beside the cube.
    fn lit() -> Scene {
        let mut s = scene(Some(SunShadows::default()), EYE);
        s.point_lights.push(PointLight {
            position: AT + Vec3::new(-2.0, 2.0, 1.0),
            range: 12.0,
            intensity: 200_000.0,
            shadows: Some(LightShadows::POINT),
            ..PointLight::default()
        });
        s
    }

    fn cube(f: &Fixture, shadow: ShadowCasting) -> Instance {
        Instance {
            mesh: f.cube,
            material: f.material,
            world_from_local: Mat4::from_translation(AT),
            skin: None,
            shadow,
            appearance: Default::default(),
            previous_world_from_local: None,
        }
    }

    /// The frame and its work with the cube listed (`retained` false) or retained.
    fn frame(
        f: &mut Fixture,
        shadow: Option<ShadowCasting>,
        retained: bool,
        gpu: bool,
    ) -> (Frame, PrepareWork) {
        let cube = shadow.map(|s| cube(f, s));
        let renderer = f.gpu.renderer();
        let mut viewport = Viewport::new(renderer, SIZE, SIZE);
        if gpu {
            viewport
                .set_culling(renderer, Culling::GpuIndirect)
                .expect("checked by the caller");
        }
        let id = cube.filter(|_| retained).map(|c| f.world.add_instance(c));
        let listed: Vec<Instance> = cube.filter(|_| !retained).into_iter().collect();
        let image = f
            .gpu
            .render(&mut viewport, &f.world, &lit(), &listed)
            .unwrap();
        if let Some(id) = id {
            f.world.remove_instance(id);
        }
        (image, viewport.work())
    }

    #[test]
    fn each_control_removes_the_shadows_it_says_and_nothing_else() {
        let Some(mut f) = fixture() else { return };
        let triangles = |shape| MeshData::shape(shape).indices.len() as u64 / 3;
        let cube_triangles = triangles(Shape::Cuboid(Vec3::ONE));
        let sphere_triangles = triangles(Shape::Sphere {
            radius: 0.3,
            sectors: 12,
            stacks: 8,
        });
        for retained in [false, true] {
            let at = if retained { "retained" } else { "listed" };
            let (unlit, without) = frame(&mut f, None, retained, false);
            let (all, every) = frame(&mut f, Some(ShadowCasting::ALL), retained, false);
            // The cube casts into some of the four cascades and the six point faces.
            assert_eq!(every.views, 11, "{at}");
            let casts = u64::from(every.shadow_visible - without.shadow_visible);
            assert!(casts > 1, "{at}");
            assert_eq!(every.visible, without.visible + 1, "{at}");
            assert!(differing(&unlit, &all) > 0);

            // Casts nothing: drawn, and in no shadow view.
            let (none, w) = frame(&mut f, Some(ShadowCasting::NONE), retained, false);
            assert_eq!(
                (w.visible, w.shadow_visible),
                (every.visible, without.shadow_visible),
                "{at}"
            );
            assert!(differing(&none, &all) > 0, "{at}: its shadows are gone");

            // No cascade, then the nearest only: the point faces, then one cascade more.
            let faces = ShadowCasting {
                sun_cascades: 0,
                ..ShadowCasting::ALL
            };
            let (_, point) = frame(&mut f, Some(faces), retained, false);
            let faces = point.shadow_visible - without.shadow_visible;
            assert!(faces > 0 && u64::from(faces) < casts, "{at}");
            let near = ShadowCasting {
                sun_cascades: 1,
                ..ShadowCasting::ALL
            };
            let (_, w) = frame(&mut f, Some(near), retained, false);
            assert_eq!(w.shadow_visible - point.shadow_visible, 1, "{at}");
            assert_eq!(w.visible, every.visible, "{at}");

            // A sphere proxy: the same views, the proxy's triangles, another shadow.
            let proxy = ShadowCasting::proxy(f.sphere);
            let (proxied, w) = frame(&mut f, Some(proxy), retained, false);
            assert_eq!(
                (w.visible, w.shadow_visible),
                (every.visible, every.shadow_visible),
                "{at}"
            );
            assert_eq!(
                w.cpu_triangles, every.cpu_triangles,
                "{at}: the cube is drawn"
            );
            assert_eq!(
                w.cpu_shadow_triangles + casts * cube_triangles,
                every.cpu_shadow_triangles + casts * sphere_triangles,
                "{at}: the sphere casts"
            );
            assert!(differing(&proxied, &all) > 0, "{at}");
            assert!(differing(&proxied, &none) > 0, "{at}");

            // Under GPU culling, the same frames (those instances stay on the CPU).
            if f.gpu.renderer().supports_gpu_culling() {
                for (shadow, cpu) in [
                    (ShadowCasting::ALL, &all),
                    (ShadowCasting::NONE, &none),
                    (proxy, &proxied),
                ] {
                    let (gpu, _) = frame(&mut f, Some(shadow), retained, true);
                    assert_eq!(differing(cpu, &gpu), 0, "{at}: {shadow:?} with GPU culling");
                }
            }
        }
    }

    /// Instances of one group with different proxies, in any order, each cast with their own:
    /// together they cost the shadow triangles they cost one by one.
    #[test]
    fn a_groups_instances_cast_through_their_own_proxies() {
        let Some(f) = fixture() else { return };
        let everywhere = ShadowCasting::proxy(f.sphere);
        let mut far = everywhere;
        far.proxies[0] = None;
        let mut own = everywhere;
        own.proxies = [Some(f.cube); MAX_CASCADES];
        let triangles = |shadows: &[ShadowCasting]| {
            let cubes: Vec<_> = shadows.iter().map(|&s| cube(&f, s)).collect();
            let mut viewport = Viewport::new(f.gpu.renderer(), SIZE, SIZE);
            f.gpu
                .render(&mut viewport, &f.world, &lit(), &cubes)
                .unwrap();
            viewport.work().cpu_shadow_triangles
        };
        let none = triangles(&[]);
        let order = [everywhere, everywhere, far, own, everywhere, far, far];
        let alone: u64 = order.iter().map(|&s| triangles(&[s]) - none).sum();
        assert_ne!(triangles(&[far]), triangles(&[everywhere]));
        assert_ne!(triangles(&[own]), triangles(&[far]));
        assert_eq!(triangles(&order) - none, alone);
    }
}

/// CPU cost of the public fit and retained-slice checks without a GPU or a counting allocator.
#[test]
#[ignore = "release CPU benchmark"]
fn time_cascade_projection() {
    use render_engine::renderer::{Cascade, look_at};
    use std::{hint::black_box, time::Instant};

    let view = look_at(EYE, EYE + Vec3::new(0.0, -6.0, -20.0), Vec3::Y).inverse();
    let sun = Vec3::new(0.5, -1.0, -0.3);
    let far = 50.0;
    let fov = 0.9;
    let aspect = 1.5;
    let kept = Cascade::fit_with_margin(0.1, far, 2048, sun, fov, aspect, view, STAGGER_MARGIN);
    assert!(kept.holds_slice(0.1, far, 2048, fov, aspect, view, 8.0));
    for fitting in [true, false] {
        let mut times = [0.0; 11];
        for time in &mut times {
            let start = Instant::now();
            for _ in 0..8192 {
                if fitting {
                    black_box(Cascade::fit(
                        0.1,
                        far,
                        2048,
                        black_box(sun),
                        fov,
                        aspect,
                        black_box(view),
                    ));
                } else {
                    black_box(kept.holds_slice(0.1, far, 2048, fov, aspect, black_box(view), 8.0));
                }
            }
            *time = start.elapsed().as_secs_f64() * 1e9 / 8192.0;
        }
        times.sort_by(f64::total_cmp);
        println!("fit={fitting} ns={:.2}", times[5]);
    }
}

#[path = "shadow_controls/depth_clamp.rs"]
mod depth_clamp;

#[path = "work/evidence.rs"]
mod evidence;
