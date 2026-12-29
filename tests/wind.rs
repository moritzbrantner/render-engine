//! Foliage wind (#273): the reference keeps still plants still and bends without stretching, and
//! on the GPU a material in the wind moves in the lit pass, its shadow and the SSAO prepass,
//! while without wind it draws exactly as a material without a `FoliageWind`. Weights from their
//! own attribute, `_WIND` (#312), move as those from the colour and leave the colour a tint.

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
    let white = WindAttributes::default();
    for k in 0..40 {
        let t = k as f32 * 0.37;
        let p = origin + Vec3::new(0.3, 0.05 * k as f32, 0.1);
        let n = Vec3::X;
        assert_eq!(displace(&calm, &plant, t, p, origin, n, white), p);
        // The origin and what is below it stay; above, the distance from the origin is kept
        // and the plant leans downwind (+z).
        assert_eq!(displace(&wind, &plant, t, origin, origin, n, white), origin);
        let below = origin - Vec3::Y * 0.5;
        assert_eq!(displace(&wind, &plant, t, below, origin, n, white), below);
        let q = displace(&wind, &plant, t, p, origin, n, white);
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
    let main_bend = displace(&wind, &plant, 1.0, p, origin, Vec3::X, white);
    let black = WindAttributes::color(Vec4::new(0.0, 0.0, 0.7, 1.0));
    assert_eq!(
        displace(&wind, &tree, 1.0, p, origin, Vec3::X, black),
        main_bend
    );
    // From `_WIND` (#312): the same weights as in the colour, whatever the colour; a mesh
    // without it stays on the main bend alone.
    let attribute = FoliageWind {
        weights: WindWeights::Attribute,
        ..tree
    };
    assert_eq!(
        displace(&wind, &attribute, 1.0, p, origin, Vec3::X, white),
        main_bend
    );
    for (k, w) in [[255, 0, 0, 0], [0, 255, 0, 0], [128, 204, 64, 9]]
        .into_iter()
        .enumerate()
    {
        let t = 0.7 + k as f32;
        let weights = Vec4::from_array(w.map(f32::from)) / 255.0;
        let tinted = WindAttributes {
            color: Vec4::new(0.9, 0.3, 0.2, 1.0),
            ..WindAttributes::wind(w)
        };
        let q = displace(&wind, &attribute, t, p, origin, Vec3::X, tinted);
        assert_eq!(
            q,
            displace(
                &wind,
                &tree,
                t,
                p,
                origin,
                Vec3::X,
                WindAttributes::color(weights)
            )
        );
        assert_ne!(
            q,
            displace(&wind, &plant, t, p, origin, Vec3::X, white),
            "{w:?}"
        );
    }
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
            WindAttributes::color(Vec4::new(0.5, 0.8, 0.25, 1.0)),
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
            WindAttributes::default(),
            Vec3::new(-4.061_428, 0.729_732, 6.238_954),
        ),
        // `_WIND` (#312) next to a tint in the colour.
        (
            FoliageWind {
                weights: WindWeights::Attribute,
                ..tree
            },
            7.75,
            Vec3::new(1.2, 1.9, 0.4),
            Vec3::new(1.0, 0.5, 0.0),
            Vec3::new(0.6, 0.0, 0.8),
            WindAttributes {
                color: Vec4::new(0.3, 0.6, 0.2, 1.0),
                ..WindAttributes::wind([128, 204, 64, 0])
            },
            Vec3::new(1.251_943, 1.827_76, 0.464_743),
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
            up: Vec3::Y,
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
                previous_world_from_local: None,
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
                previous_world_from_local: None,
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

/// A 4 m card standing on the ground at the origin, facing +x, with `colors` and `wind` per
/// corner: the base two, then the top two.
fn card(colors: Vec<Vec4>, wind: Vec<[u8; 4]>) -> MeshData {
    MeshData {
        positions: vec![
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, 4.0, 0.5),
            Vec3::new(0.0, 4.0, -0.5),
        ],
        normals: vec![Vec3::X; 4],
        uvs: vec![Vec2::ZERO; 4],
        colors,
        wind,
        // Counter-clockwise seen from +x, as the normals face.
        indices: vec![0, 3, 2, 0, 2, 1],
        ..MeshData::default()
    }
}

fn changed(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) > 8).count()
}

/// Pixels clearly redder than green: the tinted card's.
fn reddish(rgba: &[u8]) -> usize {
    rgba.chunks(4)
        .filter(|p| i32::from(p[0]) > i32::from(p[1]) + 30)
        .count()
}

/// `WindWeights::Attribute` (#312): a card whose `_WIND` holds its weights moves in the lit pass,
/// its shadow and the SSAO prepass exactly as the same card with those weights in its colour
/// under `VertexColor`, but keeps its tint; without the attribute it stays on the main bend; in
/// still air it draws as without a `FoliageWind`.
#[test]
fn the_wind_attribute_moves_like_vertex_colours_and_keeps_the_tint() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    // Branch, flutter, phase and the spare byte: a fluttering base corner, a free top.
    let weights = vec![
        [0, 0, 0, 0],
        [0, 255, 0, 0],
        [255, 255, 255, 0],
        [255, 0, 0, 0],
    ];
    let tinted = world.add_mesh(&card(
        vec![Vec4::new(1.0, 0.25, 0.25, 1.0); 4],
        weights.clone(),
    ));
    let untinted = world.add_mesh(&card(Vec::new(), weights.clone()));
    let coloured = world.add_mesh(&card(
        weights
            .iter()
            .map(|w| Vec4::new(f32::from(w[0]), f32::from(w[1]), f32::from(w[2]), 255.0) / 255.0)
            .collect(),
        Vec::new(),
    ));
    let bare = world.add_mesh(&card(Vec::new(), Vec::new()));
    let plain = world.add_material(&StandardMaterial::default());
    let leaves = |wind| StandardMaterial {
        base_color: Vec4::new(0.8, 0.8, 0.8, 1.0),
        double_sided: true,
        wind,
        ..StandardMaterial::default()
    };
    let plant = |weights| FoliageWind {
        sway: 0.8,
        height: 4.0,
        branch: 0.3,
        flutter: 0.2,
        weights,
    };
    let still = world.add_material(&leaves(None));
    let attribute = world.add_material(&leaves(Some(plant(WindWeights::Attribute))));
    let vertex_color = world.add_material(&leaves(Some(plant(WindWeights::VertexColor))));
    let main_bend = world.add_material(&leaves(Some(FoliageWind {
        branch: 0.0,
        flutter: 0.0,
        ..plant(WindWeights::Height)
    })));
    // Facing the card, lit from behind the camera; and from above, where only its shadow is in
    // view when it stands at x = −7.
    let front = Scene {
        camera: Camera {
            eye: Vec3::new(7.0, 2.0, 0.0),
            target: Vec3::new(0.0, 2.0, 0.0),
            ..scene(2.5).camera
        },
        sun: Some(Sun {
            direction: Vec3::new(-1.0, -0.5, 0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(30.0)),
        }),
        ..scene(2.5)
    };
    let above = scene(2.5);
    let mut viewport = Viewport::new(gpu.renderer(), 96, 96);
    let frame = |viewport: &mut Viewport, scene: &Scene, mesh, material, x: f32| {
        let instances = [
            Instance {
                mesh: ground,
                material: plain,
                world_from_local: Mat4::IDENTITY,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            },
            Instance {
                mesh,
                material,
                world_from_local: Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            },
        ];
        gpu.render(viewport, &world, scene, &instances)
            .unwrap()
            .rgba
    };
    let wind = Wind {
        direction: Vec2::Y,
        strength: 1.0,
        ..Wind::default()
    };
    for (scene, x) in [(&front, 0.0), (&above, -7.0)] {
        // Still air: as without a FoliageWind, tint and all.
        viewport.set_wind(None);
        let reference = frame(&mut viewport, scene, tinted, still, x);
        assert_eq!(
            frame(&mut viewport, scene, tinted, attribute, x),
            reference,
            "{x}"
        );
        viewport.set_wind(Some(wind));
        // The attribute's weights move the card and its shadow as the colour's do.
        let moved = frame(&mut viewport, scene, untinted, attribute, x);
        assert_eq!(
            moved,
            frame(&mut viewport, scene, coloured, vertex_color, x),
            "{x}"
        );
        // Without the attribute: the main bend alone, which differs from still and from moved.
        let bent = frame(&mut viewport, scene, bare, attribute, x);
        assert_eq!(bent, frame(&mut viewport, scene, bare, main_bend, x), "{x}");
        let resting = frame(&mut viewport, scene, bare, still, x);
        assert!(changed(&bent, &resting) > 50, "{x}: the main bend");
        assert!(changed(&moved, &bent) > 50, "{x}: branches and flutter");
    }
    // The tint stays under `Attribute`; `VertexColor` spends the colour on the weights.
    let tinted_frame = frame(&mut viewport, &front, tinted, attribute, 0.0);
    assert!(reddish(&tinted_frame) > 300, "{}", reddish(&tinted_frame));
    assert_eq!(
        reddish(&frame(&mut viewport, &front, untinted, attribute, 0.0)),
        0
    );
    assert_eq!(
        reddish(&frame(&mut viewport, &front, tinted, vertex_color, 0.0)),
        0
    );
    // The SSAO prepass reads the attribute too.
    viewport
        .set_ambient_occlusion(gpu.renderer(), Some(AmbientOcclusion::DEFAULT))
        .unwrap();
    assert_eq!(
        frame(&mut viewport, &front, untinted, attribute, 0.0),
        frame(&mut viewport, &front, coloured, vertex_color, 0.0)
    );
}
