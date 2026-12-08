//! Foliage wind (#273): the reference keeps still plants still and bends without stretching, and
//! on the GPU a material in the wind moves in the lit pass, its shadow and the SSAO prepass,
//! while without wind it draws exactly as a material without a `FoliageWind`.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Viewport},
    scene::*,
    wind::*,
    world::*,
};

#[test]
fn the_reference_keeps_still_plants_still_and_bends_without_stretching() {
    let plant = FoliageWind {
        sway: 0.5,
        height: 2.0,
        branch: 0.0,
        flutter: 0.0,
        weights: WindWeights::Height,
    };
    let origin = Vec3::new(3.0, 1.0, -2.0);
    let calm = Wind {
        strength: 0.0,
        ..Wind::default()
    };
    let wind = Wind {
        direction: Vec2::new(0.0, 2.0),
        strength: 1.0,
        ..Wind::default()
    };
    for k in 0..40 {
        let t = k as f32 * 0.37;
        let p = origin + Vec3::new(0.3, 0.05 * k as f32, 0.1);
        let n = Vec3::X;
        assert_eq!(displace(&calm, &plant, t, p, origin, n, Vec4::ONE), p);
        // The origin and what is below it stay; above, the distance from the origin is kept
        // and the plant leans downwind (+z).
        assert_eq!(
            displace(&wind, &plant, t, origin, origin, n, Vec4::ONE),
            origin
        );
        let below = origin - Vec3::Y * 0.5;
        assert_eq!(
            displace(&wind, &plant, t, below, origin, n, Vec4::ONE),
            below
        );
        let q = displace(&wind, &plant, t, p, origin, n, Vec4::ONE);
        assert!(((q - origin).length() - (p - origin).length()).abs() < 1e-5);
        if k > 0 {
            assert!(q.z > p.z, "{k}: {q} from {p}");
        }
    }
    // Branch and flutter weights from the vertex colour: black stays on the main bend alone.
    let tree = FoliageWind {
        branch: 0.3,
        flutter: 0.1,
        weights: WindWeights::VertexColor,
        ..plant
    };
    let p = origin + Vec3::new(0.0, 1.5, 0.0);
    assert_eq!(
        displace(
            &wind,
            &tree,
            1.0,
            p,
            origin,
            Vec3::X,
            Vec4::new(0.0, 0.0, 0.7, 1.0)
        ),
        displace(&wind, &plant, 1.0, p, origin, Vec3::X, Vec4::ONE)
    );
}

/// The same vectors three-lighting's `wind.test.js` checks `windDisplace` against.
#[test]
fn the_reference_matches_three_lightings() {
    let wind = Wind {
        direction: Vec2::new(0.6, 0.8),
        strength: 0.9,
        gust_strength: 0.6,
        gust_spacing: 25.0,
        gust_speed: 6.0,
    };
    let tree = FoliageWind {
        sway: 0.5,
        height: 2.0,
        branch: 0.1,
        flutter: 0.04,
        weights: WindWeights::VertexColor,
    };
    let cases = [
        (
            tree,
            3.25,
            Vec3::new(3.3, 2.2, -1.4),
            Vec3::new(3.0, 1.0, -2.0),
            Vec3::Z,
            Vec4::new(0.5, 0.8, 0.25, 1.0),
            Vec3::new(3.373_83, 2.189_593, -1.351_014),
        ),
        (
            FoliageWind {
                weights: WindWeights::Height,
                ..tree
            },
            11.5,
            Vec3::new(-4.1, 0.7, 6.2),
            Vec3::new(-4.0, 0.0, 6.0),
            Vec3::X,
            Vec4::ONE,
            Vec3::new(-4.061_428, 0.729_732, 6.238_954),
        ),
    ];
    for (plant, t, p, origin, n, c, expected) in cases {
        let q = displace(&wind, &plant, t, p, origin, n, c);
        assert!((q - expected).length() < 1e-4, "{q} != {expected}");
    }
    // The gust field (#298) on its own, as `windGust` computes it.
    for (p, t, expected) in [
        (Vec2::new(3.0, -2.0), 3.25, 1.0),
        (Vec2::new(-4.0, 6.0), 11.5, 0.171_641),
        (Vec2::new(12.5, 40.25), 7.0, 0.910_411),
        (Vec2::new(-80.0, 3.0), 100.0, 0.0),
    ] {
        let g = gust(&wind, p, t);
        assert!((g - expected).abs() < 1e-4, "{p} at {t}: {g} != {expected}");
    }
}

fn scene(time: f32) -> Scene {
    Scene {
        camera: Camera {
            // Straight down at the ground around the origin.
            eye: Vec3::new(0.0, 10.0, 0.01),
            target: Vec3::ZERO,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        // Low from −x: the card's shadow reaches across the view.
        sun: Some(Sun {
            direction: Vec3::new(1.0, -0.5, 0.0).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(30.0)),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 300.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time,
        moon: None,
        sky: None,
    }
}

#[test]
fn wind_moves_the_lit_pass_the_shadows_and_the_prepass_and_still_air_changes_nothing() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    // A 4 m card standing on the ground, facing +x.
    let card = world.add_mesh(&MeshData {
        positions: vec![
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, 4.0, 0.5),
            Vec3::new(0.0, 4.0, -0.5),
        ],
        normals: vec![Vec3::X; 4],
        uvs: vec![Vec2::ZERO; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..MeshData::default()
    });
    let plain = world.add_material(&StandardMaterial::default());
    let leaves = |wind| StandardMaterial {
        base_color: Vec4::new(0.2, 0.5, 0.1, 1.0),
        double_sided: true,
        wind,
        ..StandardMaterial::default()
    };
    let still = world.add_material(&leaves(None));
    let swaying = world.add_material(&leaves(Some(FoliageWind {
        sway: 1.5,
        height: 4.0,
        branch: 0.1,
        flutter: 0.05,
        weights: WindWeights::Height,
    })));
    let mut viewport = Viewport::new(gpu.renderer(), 96, 96);
    let frame = |viewport: &mut Viewport, material, card_x: f32| {
        let instances = [
            Instance {
                mesh: ground,
                material: plain,
                world_from_local: Mat4::IDENTITY,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
            },
            Instance {
                mesh: card,
                material,
                world_from_local: Mat4::from_rotation_translation(
                    Quat::IDENTITY,
                    Vec3::new(card_x, 0.0, 0.0),
                ),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
            },
        ];
        gpu.render(viewport, &world, &scene(2.5), &instances)
            .unwrap()
            .rgba
    };
    // In view (x = 0) and out of view (x = −7, only its shadow reaches the frame).
    for x in [0.0, -7.0] {
        let reference = frame(&mut viewport, still, x);
        // Still air: the material draws exactly as without its FoliageWind.
        assert_eq!(frame(&mut viewport, swaying, x), reference, "{x}");
        viewport.set_wind(Some(Wind {
            direction: Vec2::Y,
            strength: 1.0,
            ..Wind::default()
        }));
        let windy = frame(&mut viewport, swaying, x);
        assert_eq!(frame(&mut viewport, still, x), reference, "{x}");
        let changed = windy
            .iter()
            .zip(&reference)
            .filter(|(a, b)| a.abs_diff(**b) > 8)
            .count();
        assert!(changed > 200, "{x}: {changed} channels changed");
        viewport.set_wind(None);
    }
    // The SSAO prepass moves along: with it on, a windy frame validates and differs.
    viewport
        .set_ambient_occlusion(gpu.renderer(), Some(AmbientOcclusion::DEFAULT))
        .unwrap();
    let reference = frame(&mut viewport, swaying, 0.0);
    viewport.set_wind(Some(Wind::default()));
    assert_ne!(frame(&mut viewport, swaying, 0.0), reference);
}
