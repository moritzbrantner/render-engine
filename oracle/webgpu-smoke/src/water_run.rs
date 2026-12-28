//! Water reflections in the browser (#317): a mirror-flat lake reflecting a painted wall on its
//! bank, rendered for several frames with `WaterReflections::skip_hidden` on or off, then with a
//! wall in front of the camera hiding the lake. Each frame goes through `prepare`, `encode` and a
//! submit and is read back, so the occlusion counts of #301 are written, resolved, mapped and
//! read as in a consumer's frame loop. The page fails the run on any WebGPU validation error.

use render_engine::{
    glam::{Mat4, Quat, Vec2, Vec3},
    material::{StandardMaterial, WaterMaterial, WaterReflections},
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::{Ambient, Camera, Scene, ShadowFilter, ShadowMapSizes, Tonemapping},
    world::{Instance, MaterialId, MeshId, World},
};

pub const WIDTH: u32 = 192;
pub const HEIGHT: u32 = 128;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.0, 4.0),
            target: Vec3::new(0.0, 0.0, -2.0),
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

fn placed(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

/// A vertical wall facing +z at `z`, its middle at `y`.
fn wall(z: f32, y: f32) -> Mat4 {
    Mat4::from_rotation_translation(
        Quat::from_rotation_x(90f32.to_radians()),
        Vec3::new(0.0, y, z),
    )
}

/// The lake's world and scene; `open` sees the lake, `hidden` adds a wall in front of the camera.
pub struct Lake {
    pub world: World,
    pub scene: Scene,
    pub open: Vec<Instance>,
    pub hidden: Vec<Instance>,
}

pub fn lake(renderer: &render_engine::renderer::Renderer) -> Lake {
    let mut world = World::new(renderer);
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let painted = world.add_material(&StandardMaterial {
        unlit: true,
        ..StandardMaterial::color(Vec3::new(0.9, 0.7, 0.5))
    });
    let water = world.add_water_material(&WaterMaterial {
        absorption: Vec3::splat(100.0),
        scattering: Vec3::ZERO,
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        refraction: 0.0,
        perceptual_roughness: 0.2,
        ..WaterMaterial::default()
    });
    let surface = placed(water_plane, water, Mat4::IDENTITY);
    let bank = placed(plane, painted, wall(-6.0, 0.0));
    let screen = placed(plane, painted, wall(2.5, 1.0));
    Lake {
        world,
        scene: scene(),
        open: vec![surface, bank],
        hidden: vec![surface, bank, screen],
    }
}

/// A fresh viewport with local reflections, `skip_hidden` as given.
pub fn viewport(renderer: &render_engine::renderer::Renderer, skip_hidden: bool) -> Viewport {
    let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
    viewport.set_water_reflections(
        renderer,
        Some(WaterReflections {
            skip_hidden,
            ..WaterReflections::default()
        }),
    );
    viewport
}

/// The reflection passes the viewport's last prepared frame draws.
pub fn reflection_passes(viewport: &Viewport) -> usize {
    viewport
        .pass_labels()
        .iter()
        .filter(|l| **l == "water reflection")
        .count()
}
