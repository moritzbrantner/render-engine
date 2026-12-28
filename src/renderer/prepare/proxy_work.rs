//! The groups looked up for shadow proxies follow the kinds of instance, not their number.

use crate::{
    headless::Headless,
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::{Ambient, Camera, MAX_CASCADES, Scene, ShadowMapSizes, Sun, SunShadows},
    world::{Instance, ShadowCasting, World},
};
use glam::{Mat4, Vec3};
use std::cell::Cell;

thread_local! { pub(in crate::renderer) static GROUP_LOOKUPS: Cell<usize> = const { Cell::new(0) }; }

const KINDS: usize = 4;

#[test]
fn proxy_group_work_follows_the_kinds() {
    let gpu = Headless::new().unwrap();
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 5.0, 20.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 1.0,
            near: 0.1,
            ev100: 12.0,
            tonemapping: Default::default(),
            shadow_filter: Default::default(),
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(0.3, -1.0, -0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 100.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    };
    for instances in [64, 512, 4096] {
        let mut world = World::new(gpu.renderer());
        let material = world.add_material(&StandardMaterial::default());
        let mut mesh =
            |size: f32| world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(size))));
        let kinds: Vec<_> = (0..KINDS).map(|_| (mesh(1.0), mesh(1.2))).collect();
        for i in 0..instances {
            // Neighbours of other kinds, as in a forest.
            let (tree, hull) = kinds[i % KINDS];
            world.add_instance(Instance {
                mesh: tree,
                material,
                world_from_local: Mat4::from_translation(Vec3::new(
                    (i % 64) as f32 - 32.0,
                    0.0,
                    -((i / 64) as f32),
                )),
                skin: None,
                shadow: ShadowCasting::proxy(hull),
                appearance: Default::default(),
                previous_world_from_local: None,
            });
        }
        let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
        GROUP_LOOKUPS.set(0);
        gpu.renderer().prepare(&mut viewport, &world, &scene, &[]);
        let lookups = GROUP_LOOKUPS.get();
        crate::work_evidence::record(
            "shadow-proxy-groups",
            serde_json::json!({ "instances": instances }),
            serde_json::json!({ "group_lookups": lookups }),
        );
        assert_eq!(lookups, KINDS * MAX_CASCADES, "{instances} instances");
    }
}
