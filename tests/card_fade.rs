//! Edge-on card fade (#299): a cut-out card facing the camera draws exactly as without the fade,
//! one turned past `end` is gone (masked and alpha-to-coverage alike), one in between covers
//! less, and its shadow, seen from the sun, stays whole.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

fn scene(sun: bool) -> Scene {
    Scene {
        camera: Camera {
            // Looking along −z at a card standing at the origin.
            eye: Vec3::new(0.0, 1.0, 6.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        // From the side (+x), so a card turned edge-on to the camera faces the sun.
        sun: sun.then(|| Sun {
            direction: Vec3::new(-1.0, -0.6, 0.0).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(20.0)),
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

/// A 2 m square card in the xy plane facing +z, its lower edge at y = 0.
fn card() -> MeshData {
    MeshData {
        positions: vec![
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(-1.0, 2.0, 0.0),
        ],
        // Bent up, as foliage kits bend leaf normals out of the crown: the fade must not read them.
        normals: vec![Vec3::new(0.0, 0.8, 0.6).normalize(); 4],
        uvs: vec![
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..MeshData::default()
    }
}

/// Channels of `frame` brighter than 8 (the card is lit, the background black).
fn lit(frame: &[u8]) -> usize {
    frame
        .chunks(4)
        .filter(|p| p[0].max(p[1]).max(p[2]) > 8)
        .count()
}

#[test]
fn cards_fade_as_they_turn_edge_on() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&card());
    let material = |alpha_mode, fade| StandardMaterial {
        base_color: Vec4::new(0.3, 0.8, 0.2, 1.0),
        alpha_mode,
        double_sided: true,
        card_fade: fade,
        ..StandardMaterial::default()
    };
    let mut viewport = Viewport::new(gpu.renderer(), 96, 96);
    for mode in [AlphaMode::Mask(0.5), AlphaMode::AlphaToCoverage] {
        let plain = world.add_material(&material(mode, None));
        let fading = world.add_material(&material(mode, Some(CardFade::FOLIAGE)));
        let mut frame = |material, degrees: f32| {
            let instance = Instance {
                mesh,
                material,
                world_from_local: Mat4::from_rotation_translation(
                    Quat::from_rotation_y(degrees.to_radians()),
                    Vec3::ZERO,
                ),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            };
            gpu.render(&mut viewport, &world, &scene(false), &[instance])
                .unwrap()
                .rgba
        };
        // Facing and at 60° (cos 0.5, above `start`): exactly as without the fade.
        for degrees in [0.0, 60.0] {
            assert_eq!(
                frame(fading, degrees),
                frame(plain, degrees),
                "{mode:?} at {degrees}°"
            );
        }
        // At 87° (cos 0.05, below `end`) the card is gone, where the plain one still shows.
        assert!(
            lit(&frame(plain, 87.0)) > 0,
            "{mode:?}: the plain card shows"
        );
        assert_eq!(
            lit(&frame(fading, 87.0)),
            0,
            "{mode:?}: the faded card is gone"
        );
        // In between (cos 0.2) it covers less, or nothing for a uniformly opaque masked card.
        let (whole, faded) = (lit(&frame(plain, 78.5)), lit(&frame(fading, 78.5)));
        assert!(faded < whole, "{mode:?}: {faded} of {whole}");
    }
}

#[test]
fn an_edge_on_card_keeps_its_shadow() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let grey = world.add_material(&StandardMaterial::color(Vec3::splat(0.5)));
    let mesh = world.add_mesh(&card());
    let fading = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.3, 0.8, 0.2, 1.0),
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: true,
        card_fade: Some(CardFade::FOLIAGE),
        ..StandardMaterial::default()
    });
    let mut viewport = Viewport::new(gpu.renderer(), 96, 96);
    let instances = |with_card: bool| {
        let mut list = vec![Instance {
            mesh: ground,
            material: grey,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        }];
        if with_card {
            // Edge-on to the camera (gone from its view), face-on to the sun.
            list.push(Instance {
                mesh,
                material: fading,
                world_from_local: Mat4::from_rotation_y(88f32.to_radians()),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            });
        }
        list
    };
    let without = gpu
        .render(&mut viewport, &world, &scene(true), &instances(false))
        .unwrap()
        .rgba;
    let with = gpu
        .render(&mut viewport, &world, &scene(true), &instances(true))
        .unwrap()
        .rgba;
    let darker = with
        .chunks(4)
        .zip(without.chunks(4))
        .filter(|(a, b)| u16::from(a[1]) + 12 < u16::from(b[1]))
        .count();
    assert!(darker > 50, "{darker} pixels in the card's shadow");
}
