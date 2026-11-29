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
}
