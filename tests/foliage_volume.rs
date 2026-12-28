//! Crown volume (#342): the CPU reference of the ellipsoid (its normal, depth, share and the
//! light's path through it), and on the GPU each of its terms on small cards placed in a crown:
//! crown normals give it a lit and a shaded side, the interior is darker under indirect light,
//! against the sun the rim glows and the core does not, the sheen brightens the sunlit side, and
//! the crown moves with the instance's frame.

use glam::{Mat4, Quat, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

/// A sphere crown of radius 2 at the mesh's origin, every term off.
fn crown() -> FoliageVolume {
    FoliageVolume {
        near_share: 0.0,
        far_share: 0.0,
        interior_shade: 0.0,
        density: 0.0,
        self_shadow: 0.0,
        sheen: Vec3::ZERO,
        ..FoliageVolume::crown(Vec3::ZERO, Vec3::splat(2.0))
    }
}

#[test]
fn reference_geometry() {
    let v = FoliageVolume::crown(Vec3::new(0.0, 5.0, 0.0), Vec3::new(4.0, 2.0, 4.0));
    // The gradient points out of the ellipsoid, steeper along its short axis.
    let g = v.gradient(Vec3::new(2.0, 6.0, 0.0));
    assert!(g.x > 0.0 && g.y > 0.0 && g.y > g.x, "{g}");
    assert_eq!(v.depth(Vec3::new(0.0, 5.0, 0.0)), 1.0);
    assert!((v.depth(Vec3::new(2.0, 5.0, 0.0)) - 0.5).abs() < 1e-6);
    assert_eq!(v.depth(Vec3::new(0.0, 8.0, 0.0)), 0.0);
    assert_eq!(v.interior(v.centre), v.interior_shade);
    assert_eq!(v.interior(Vec3::new(0.0, 8.0, 0.0)), 0.0);
    // From the centre straight up: one radius; from the bottom of the shell, two.
    let up = Vec3::Y;
    assert!((v.light_path(Vec3::new(0.0, 5.0, 0.0), up) - 1.0).abs() < 1e-5);
    assert!((v.light_path(Vec3::new(0.0, 3.0, 0.0), up) - 2.0).abs() < 1e-4);
    // A point above the crown sees the sun unhindered; one below and outside, through it all.
    assert_eq!(v.light_path(Vec3::new(0.0, 8.0, 0.0), up), 0.0);
    assert!((v.light_path(Vec3::new(0.0, 1.0, 0.0), up) - 2.0).abs() < 1e-4);
    // Beside it, the ray misses.
    assert_eq!(v.light_path(Vec3::new(5.0, 5.0, 0.0), up), 0.0);
    // The share grows with distance and fades out beyond the shell.
    let near = v.share(0.0, Vec3::new(0.0, 6.0, 0.0));
    let far = v.share(100.0, Vec3::new(0.0, 6.0, 0.0));
    assert!((near - v.near_share).abs() < 1e-6 && (far - v.far_share).abs() < 1e-6);
    assert_eq!(v.share(100.0, Vec3::new(0.0, -1.0, 0.0)), 0.0);
    // Fitted from a box: inscribed.
    let fit = FoliageVolume::from_bounds(Vec3::new(-1.0, 2.0, -3.0), Vec3::new(1.0, 6.0, 3.0));
    assert_eq!(fit.centre, Vec3::new(0.0, 4.0, 0.0));
    assert_eq!(fit.radii, Vec3::new(1.0, 2.0, 3.0));
}

#[test]
fn diagonal_light_and_flat_axes_follow_the_unit_sphere() {
    let v = FoliageVolume::crown(Vec3::ZERO, Vec3::new(2.0, 4.0, 0.5));
    let local = Vec3::new(1.2, 3.2, 0.0);
    assert!(
        v.gradient(local)
            .abs_diff_eq(Vec3::new(0.3, 0.2, 0.0), 1e-6)
    );
    assert!(v.depth(local) < 1e-6);
    assert!((v.light_path(local, -local) - 2.0).abs() < 1e-6);
    assert_eq!(v.light_path(local, Vec3::ZERO), 0.0);

    let flat = FoliageVolume::crown(Vec3::ZERO, Vec3::new(0.0, -2.0, 2.0));
    let point = Vec3::new(0.0005, -0.0005, 0.0);
    let half_chord = std::f32::consts::FRAC_1_SQRT_2;
    assert!(
        flat.gradient(point)
            .abs_diff_eq(Vec3::new(500.0, -500.0, 0.0), 1e-4)
    );
    assert!((flat.depth(point) - (1.0 - half_chord)).abs() < 1e-6);
    assert!((flat.light_path(point, Vec3::Z * 3.0) - half_chord).abs() < 1e-6);
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_crown_queries() {
    use std::{hint::black_box, time::Instant};

    let crown = FoliageVolume::from_bounds(Vec3::new(-3.5, 3.5, -3.55), Vec3::new(3.5, 9.5, 3.95));
    let points: Vec<_> = (0..256)
        .map(|i| {
            crown.centre
                + Vec3::new(
                    ((i % 16) as f32 - 8.0) * 0.6,
                    ((i / 16) as f32 - 8.0) * 0.55,
                    ((i % 5) as f32 - 2.0) * 0.8,
                )
        })
        .collect();
    let mut samples = Vec::new();
    for trial in 0..18 {
        let start = Instant::now();
        let mut sum = 0.0;
        for i in 0..32768 {
            let p = black_box(points[i % points.len()]);
            sum += crown.gradient(p).element_sum()
                + crown.depth(p)
                + crown.interior(p)
                + crown.share((i % 64) as f32, p)
                + crown.light_path(p, Vec3::new(1.0, 2.0, -1.0));
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / 32768.0;
        assert!(black_box(sum).is_finite() && sum > 0.0);
        if trial >= 7 {
            samples.push(ns);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!("Crown geometry: {:.2} ns per query set", samples[5]);
}

/// A card `2 h` m wide facing +z at `at` (mesh frame), its normals towards the camera.
fn card_of(at: Vec3, h: f32) -> MeshData {
    MeshData {
        positions: vec![
            at + Vec3::new(-h, -h, 0.0),
            at + Vec3::new(h, -h, 0.0),
            at + Vec3::new(h, h, 0.0),
            at + Vec3::new(-h, h, 0.0),
        ],
        normals: vec![Vec3::Z; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..MeshData::default()
    }
}

/// Looking along −z at the crown from 10 m; the sun's light travelling along `sun` (or none),
/// unshadowed, and a uniform ambient light.
fn scene(sun: Option<Vec3>) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: sun.map(|direction| Sun {
            direction: direction.normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        }),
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
        moon: None,
        sky: None,
    }
}

struct Bench {
    gpu: Headless,
    world: World,
    viewport: Viewport,
}

impl Bench {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let world = World::new(gpu.renderer());
        let viewport = Viewport::new(gpu.renderer(), 96, 96);
        Self {
            gpu,
            world,
            viewport,
        }
    }

    /// The mean channel sum of the pixels a card at `at` covers (the background is black), with
    /// `volume` on a leaf-green, double-sided material (translucent when `translucent`), placed
    /// by `world_from_local`.
    fn card(
        &mut self,
        at: Vec3,
        volume: Option<FoliageVolume>,
        translucent: bool,
        world_from_local: Mat4,
        scene: &Scene,
    ) -> f64 {
        let mesh = self
            .world
            .add_mesh(&card_of(at, 0.25 / world_from_local.x_axis.length()));
        let material = self.world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.2, 0.45, 0.1, 1.0),
            perceptual_roughness: 0.8,
            double_sided: true,
            translucency: translucent.then_some(Translucency::FOLIAGE),
            foliage_volume: volume,
            ..StandardMaterial::default()
        });
        let instance = Instance {
            mesh,
            material,
            world_from_local,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        let rgba = self
            .gpu
            .render(&mut self.viewport, &self.world, scene, &[instance])
            .unwrap()
            .rgba;
        let lit: Vec<u32> = rgba
            .chunks(4)
            .map(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]))
            .filter(|&s| s > 3)
            .collect();
        assert!(
            lit.len() > 20,
            "the card at {at} shows ({} pixels)",
            lit.len()
        );
        lit.iter().map(|&s| f64::from(s)).sum::<f64>() / lit.len() as f64
    }
}

#[test]
fn crown_normals_give_a_lit_and_a_shaded_side() {
    let mut b = Bench::new();
    // The sun from +x: the cards face the camera, edge-on to it.
    let s = scene(Some(Vec3::new(-1.0, 0.0, 0.0)));
    let (east, west) = (Vec3::new(1.2, 0.0, 0.0), Vec3::new(-1.2, 0.0, 0.0));
    let flat = (
        b.card(east, None, false, Mat4::IDENTITY, &s),
        b.card(west, None, false, Mat4::IDENTITY, &s),
    );
    assert!(
        (flat.0 - flat.1).abs() < 2.0,
        "without, both sides alike: {flat:?}"
    );
    let volume = Some(FoliageVolume {
        near_share: 1.0,
        far_share: 1.0,
        ..crown()
    });
    let (lit, shaded) = (
        b.card(east, volume, false, Mat4::IDENTITY, &s),
        b.card(west, volume, false, Mat4::IDENTITY, &s),
    );
    assert!(
        lit > flat.0 + 40.0,
        "the sunward side lights up: {lit} against {flat:?}"
    );
    // The far side keeps the ambient light alone (its normal turned edge-on to the camera).
    assert!(
        shaded < lit - 40.0,
        "the far side does not: {shaded} against {lit}"
    );
    // A half share leans half way: in between.
    let half = b.card(
        east,
        Some(FoliageVolume {
            near_share: 0.5,
            far_share: 0.5,
            ..crown()
        }),
        false,
        Mat4::IDENTITY,
        &s,
    );
    assert!(
        half > flat.0 + 10.0 && half < lit - 10.0,
        "{half} between {flat:?} and {lit}"
    );
}

#[test]
fn the_interior_is_darker_under_indirect_light() {
    let mut b = Bench::new();
    let s = scene(None);
    let volume = Some(FoliageVolume {
        interior_shade: 0.8,
        ..crown()
    });
    let (core, shell) = (Vec3::new(0.0, 0.0, 0.3), Vec3::new(0.0, 0.0, 1.98));
    let open = b.card(core, None, false, Mat4::IDENTITY, &s);
    let deep = b.card(core, volume, false, Mat4::IDENTITY, &s);
    let edge = b.card(shell, volume, false, Mat4::IDENTITY, &s);
    let edge_open = b.card(shell, None, false, Mat4::IDENTITY, &s);
    assert!(deep < 0.6 * open, "the core darkens: {deep} of {open}");
    assert!(
        (edge - edge_open).abs() < 3.0,
        "the shell keeps its light: {edge} of {edge_open}"
    );
}

#[test]
fn against_the_sun_the_rim_glows_and_the_core_does_not() {
    let mut b = Bench::new();
    // The sun behind the crown, shining towards the camera; translucent cards on its front.
    let s = scene(Some(Vec3::new(0.0, 0.0, 1.0)));
    let (core, rim) = (Vec3::new(0.0, 0.0, 1.5), Vec3::new(1.75, 0.0, 0.6));
    let plain = (
        b.card(core, None, true, Mat4::IDENTITY, &s),
        b.card(rim, None, true, Mat4::IDENTITY, &s),
    );
    let volume = Some(FoliageVolume {
        density: 1.6,
        ..crown()
    });
    let through = (
        b.card(core, volume, true, Mat4::IDENTITY, &s),
        b.card(rim, volume, true, Mat4::IDENTITY, &s),
    );
    // Without, the core glows about as much as the rim (the forward scatter differs a little
    // with the view); through the crown the core loses most of its glow, the rim less.
    assert!(
        (plain.0 - plain.1).abs() < 0.2 * plain.0,
        "without, the core glows like the rim: {plain:?}"
    );
    assert!(
        through.0 < 0.5 * plain.0,
        "the core goes dark: {through:?} of {plain:?}"
    );
    assert!(
        through.1 > 0.45 * plain.1,
        "the rim keeps more of its glow: {through:?} of {plain:?}"
    );
    assert!(
        through.1 > 1.5 * through.0,
        "the rim glows brighter than the core: {through:?}"
    );
}

#[test]
fn the_sheen_brightens_the_sunlit_side() {
    let mut b = Bench::new();
    // The sun behind the camera, on the crown's front.
    let s = scene(Some(Vec3::new(0.0, -0.3, -1.0)));
    let front = Vec3::new(0.0, 0.3, 1.95);
    let without = b.card(front, Some(crown()), false, Mat4::IDENTITY, &s);
    let with = b.card(
        front,
        Some(FoliageVolume {
            sheen: Vec3::splat(0.05),
            ..crown()
        }),
        false,
        Mat4::IDENTITY,
        &s,
    );
    assert!(with > without + 10.0, "{with} against {without}");
}

#[test]
fn the_crown_turns_with_the_instance() {
    let mut b = Bench::new();
    // The sun from −x. A card at local +x turned half way round z lies at −x, where the
    // crown's normal, turned with it, faces the sun: it shades like the card placed at −x.
    let s = scene(Some(Vec3::new(1.0, 0.0, 0.0)));
    let volume = FoliageVolume {
        near_share: 1.0,
        far_share: 1.0,
        interior_shade: 0.5,
        density: 1.0,
        self_shadow: 1.0,
        ..crown()
    };
    let turned = b.card(
        Vec3::new(1.2, 0.0, 0.0),
        Some(volume),
        true,
        Mat4::from_quat(Quat::from_rotation_z(std::f32::consts::PI)),
        &s,
    );
    let placed = b.card(
        Vec3::new(-1.2, 0.0, 0.0),
        Some(volume),
        true,
        Mat4::IDENTITY,
        &s,
    );
    assert!((turned - placed).abs() < 1.0, "{turned} against {placed}");
    // Moved and scaled along with its crown, the same.
    let moved = b.card(
        Vec3::new(-0.6, 0.0, 0.0),
        Some(FoliageVolume {
            radii: Vec3::splat(1.0),
            ..volume
        }),
        true,
        Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::ZERO),
        &s,
    );
    assert!((moved - placed).abs() < 1.0, "{moved} against {placed}");
}
