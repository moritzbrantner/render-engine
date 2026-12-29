//! Grass in the browser: a meadow with stones scattered through it and a ball pressing it down, so
//! every compute pass of the grass runs (placement, scatter, trample, drawing order) and every
//! binding meets the browser's own validation, which wgpu's native one does not cover. In December
//! 2026 one empty buffer bound twice for writing made Chromium reject each frame with grass and no
//! temporal anti-aliasing, while every native test passed. The page fails on a validation error or
//! when the blades do not show.

use render_engine::{
    glam::{Mat4, Vec2, Vec3},
    grass::{
        GrassInteractor, GrassSpecies, GrassTile, GrassView, ScatterLevel, ScatterSpecies,
        TileSplit,
    },
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{Msaa, Renderer, TemporalAntiAliasing, Viewport},
    scene::{Ambient, Camera, Scene, ShadowFilter, ShadowMapSizes, Sun, Tonemapping},
    world::{Instance, World},
};

pub const WIDTH: u32 = 192;
pub const HEIGHT: u32 = 128;

/// The meadow's world, its ground and its scene.
pub struct Meadow {
    pub world: World,
    pub scene: Scene,
    pub instances: Vec<Instance>,
}

pub fn meadow(renderer: &Renderer) -> Meadow {
    let mut world = World::new(renderer);
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(32.0))));
    let earth = world.add_material(&StandardMaterial::color(Vec3::new(0.25, 0.12, 0.06)));
    let stone = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.3, 0.2, 0.3))));
    let grey = world.add_material(&StandardMaterial::color(Vec3::splat(0.35)));
    world.set_grass_species(&[GrassSpecies::MEADOW]);
    world.set_grass_scatter(&[ScatterSpecies::stones(
        vec![ScatterLevel {
            parts: vec![(stone, grey)],
            distance: 60.0,
        }],
        3.0,
    )]);
    let samples = 17;
    let points = (samples * samples) as usize;
    world.add_grass_tile(&GrassTile {
        origin: Vec2::splat(-16.0),
        size: 32.0,
        samples,
        heights: vec![0.0; points],
        coverage: vec![[255, 0, 0, 0]; points],
        coverage_1: Vec::new(),
        scatter: vec![[255, 0, 0, 0]; points],
        split: TileSplit::MainDiagonal,
    });
    world.set_grass_interactors(&[GrassInteractor::sphere(Vec3::new(0.0, 0.3, 0.0), 0.5)]);
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.6, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.4, 0.5, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -0.6, 0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 30_000.0,
            shadows: None,
        }),
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 800.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    };
    let instances = vec![Instance {
        mesh: plane,
        material: earth,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    Meadow {
        world,
        scene,
        instances,
    }
}

/// A fresh viewport, with `grass` or bare, under temporal anti-aliasing or multisampling.
pub fn viewport(renderer: &Renderer, grass: bool, temporal: bool) -> Viewport {
    let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
    if temporal {
        viewport.set_msaa(renderer, Msaa::Off);
        viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    }
    viewport.set_grass(grass.then_some(GrassView {
        max_blades: 20_000,
        max_scatter: 1024,
        ..GrassView::HIGH
    }));
    viewport
}

/// The pixels that clearly differ between two frames.
pub fn changed(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 12))
        .count()
}
