//! Depth bias of decal surfaces (#598): a road cut along the triangles of the ground it lies on,
//! as worldgen's ribbons are, z-fights with it drawn as it is and shows whole with
//! `DepthBias::DECAL`, near and far, seen along the road and from above, a kilometre from the
//! world's origin, in every alpha mode and under temporal anti-aliasing; what stands on the road
//! still hides it, and a negative bias puts it under the ground. A warm-up names the biased
//! pipelines.

use glam::{Mat4, Vec3};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{Msaa, TemporalAntiAliasing, Viewport, Warmup},
    scene::*,
    world::*,
};

const SIZE: u32 = 256;
/// Where the road starts, far from the origin as in a large world.
const START: Vec3 = Vec3::new(1037.3, 211.7, -923.1);
/// The ground's lattice step.
const STEP: f32 = 4.0;
/// Its half width and length in steps: 200 m.
const HALF: i32 = 6;
const LENGTH: i32 = 50;
const HALF_ROAD: f32 = 1.7;

const RED: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const GREEN: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const BLUE: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// A valley rising away from the camera, so no part of it hides another.
fn height(x: f32, z: f32) -> f32 {
    0.004 * x * x + 0.0006 * z * z + 0.03 * z + 0.05 * x
}

/// The ground's triangles from the road's start, the road along -z.
fn triangles() -> Vec<[Vec3; 3]> {
    let at = |i: i32, k: i32| {
        let (x, z) = (i as f32 * STEP, k as f32 * STEP);
        Vec3::new(x, height(x, z), -z)
    };
    let mut list = Vec::new();
    for k in 0..LENGTH {
        for i in -HALF..HALF {
            let [a, b, c, d] = [at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)];
            list.extend([[a, b, c], [a, c, d]]);
        }
    }
    list
}

/// The part of `polygon` where `side` is positive.
fn clip(polygon: &[Vec3], side: impl Fn(Vec3) -> f32) -> Vec<Vec3> {
    let mut out = Vec::new();
    for (i, &a) in polygon.iter().enumerate() {
        let b = polygon[(i + 1) % polygon.len()];
        let (da, db) = (side(a), side(b));
        if da >= 0.0 {
            out.push(a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            out.push(a.lerp(b, da / (da - db)));
        }
    }
    out
}

fn mesh(polygons: impl IntoIterator<Item = Vec<Vec3>>) -> MeshData {
    let mut mesh = MeshData::default();
    for p in polygons {
        let base = mesh.positions.len() as u32;
        for i in 1..p.len() as u32 - 1 {
            mesh.indices.extend([base, base + i, base + i + 1]);
        }
        for v in p {
            mesh.positions.push(v);
            mesh.normals.push(Vec3::Y);
            mesh.uvs.push(glam::Vec2::new(v.x, v.z));
        }
    }
    mesh
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye: START + eye,
            target: START + target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 0.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        // The ground's, so the road's edges count alike without it.
        clear_color: RED,
        sun: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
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

/// Along the road at eye height, down at it from near and from far above.
fn views() -> [(&'static str, Scene); 3] {
    [
        (
            "along",
            scene(Vec3::new(0.2, 1.7, 1.0), Vec3::new(0.0, 1.5, -20.0)),
        ),
        (
            "down",
            scene(Vec3::new(1.0, 14.0, -18.0), Vec3::new(0.0, 0.6, -20.0)),
        ),
        (
            "from afar",
            scene(Vec3::new(3.0, 160.0, -90.0), Vec3::new(0.0, 8.0, -100.0)),
        ),
    ]
}

fn unlit(color: Vec3) -> StandardMaterial {
    StandardMaterial {
        base_color: color.extend(1.0),
        unlit: true,
        ..StandardMaterial::default()
    }
}

struct Setup {
    gpu: Headless,
    world: World,
    ground: Instance,
    road: MeshId,
    post: Instance,
}

fn instance(mesh: MeshId, material: MaterialId, at: Vec3) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(START + at),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn setup() -> Setup {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&mesh(triangles().iter().map(|t| t.to_vec())));
    let road = world.add_mesh(&mesh(triangles().iter().filter_map(|t| {
        let left = clip(t, |p| p.x + HALF_ROAD);
        let strip = clip(&left, |p| HALF_ROAD - p.x);
        (strip.len() > 2).then_some(strip)
    })));
    let post = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(1.0, 2.0, 1.0))));
    let red = world.add_material(&unlit(RED));
    let blue = world.add_material(&unlit(BLUE));
    Setup {
        ground: instance(ground, red, Vec3::ZERO),
        post: instance(post, blue, Vec3::new(0.0, height(0.0, 15.0), -15.0)),
        gpu,
        world,
        road,
    }
}

/// How many of the frame's pixels are mostly `channel` (0 red, 1 green, 2 blue).
fn count(
    s: &Setup,
    viewport: &mut Viewport,
    scene: &Scene,
    instances: &[Instance],
    channel: usize,
) -> usize {
    viewport.reset_temporal_history();
    let image = s
        .gpu
        .render(viewport, &s.world, scene, instances)
        .unwrap()
        .rgba;
    let (a, b) = ((channel + 1) % 3, (channel + 2) % 3);
    image
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[channel] > p[a].max(p[b]).saturating_add(60))
        .count()
}

/// The share of a road of `material` that shows on the ground, of what shows of it alone.
fn share(s: &mut Setup, viewport: &mut Viewport, scene: &Scene, material: StandardMaterial) -> f32 {
    let material = s.world.add_material(&material);
    let road = instance(s.road, material, Vec3::ZERO);
    let alone = count(s, viewport, scene, &[road], 1);
    assert!(alone > 1000, "the road is in view ({alone} pixels)");
    count(s, viewport, scene, &[s.ground, road], 1) as f32 / alone as f32
}

const MODES: [AlphaMode; 4] = [
    AlphaMode::Blend,
    AlphaMode::Opaque,
    AlphaMode::Mask(0.5),
    AlphaMode::AlphaToCoverage,
];

/// A decal of each of `modes` shows more than `whole` of itself in every view, an unbiased road
/// clearly less.
fn assert_shows_whole(
    s: &mut Setup,
    viewport: &mut Viewport,
    modes: &[AlphaMode],
    whole: f32,
    what: &str,
) {
    for (view, scene) in views() {
        for &alpha_mode in modes {
            let road = |depth_bias| StandardMaterial {
                alpha_mode,
                depth_bias,
                ..unlit(GREEN)
            };
            let decal = share(s, viewport, &scene, road(DepthBias::DECAL));
            let plain = share(s, viewport, &scene, road(DepthBias::NONE));
            eprintln!("{what}, {view}, {alpha_mode:?}: decal {decal:.4}, unbiased {plain:.4}");
            assert!(
                decal > whole,
                "{what}, {view}, {alpha_mode:?}: the decal shows whole ({decal})"
            );
            assert!(
                plain < 0.98,
                "{what}, {view}, {alpha_mode:?}: without a bias the ground breaks it ({plain})"
            );
        }
    }
}

#[test]
fn a_decal_shows_whole_on_the_ground_it_is_cut_from() {
    let mut s = setup();
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    assert_shows_whole(&mut s, &mut viewport, &MODES, 0.998, "4x MSAA");
}

/// Triangles much larger than the view, cut by its near plane, interpolate their depth worst: it
/// is the slope term that covers it, from the horizon to straight below.
#[test]
fn a_decal_shows_whole_on_two_triangles_of_400_metres() {
    let mut s = setup();
    let plane = MeshData::shape(Shape::Plane(glam::Vec2::splat(400.0)));
    s.ground.mesh = s.world.add_mesh(&plane);
    let edge = |z: f32, side: f32| Vec3::new(side * HALF_ROAD + (0.1 * z).sin(), 0.0, z);
    s.road = s.world.add_mesh(&mesh((0..150).map(|k| {
        let (near, far) = (10.0 - 1.3 * k as f32, 10.0 - 1.3 * (k + 1) as f32);
        vec![
            edge(near, -1.0),
            edge(near, 1.0),
            edge(far, 1.0),
            edge(far, -1.0),
        ]
    })));
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    let views = [
        (Vec3::new(0.2, 1.7, 1.0), Vec3::new(0.0, 1.2, -20.0)),
        (Vec3::new(1.0, 14.0, -18.0), Vec3::new(0.0, 0.0, -22.0)),
        (Vec3::new(0.0, 14.0, -20.0), Vec3::new(0.0, 0.0, -20.1)),
    ];
    for (eye, target) in views {
        let material = StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            depth_bias: DepthBias::DECAL,
            ..unlit(GREEN)
        };
        let shown = share(&mut s, &mut viewport, &scene(eye, target), material);
        eprintln!("from {eye}: {shown:.4}");
        assert!(shown > 0.998, "from {eye}: the decal shows whole ({shown})");
    }
}

#[test]
fn a_decal_shows_whole_under_temporal_anti_aliasing() {
    let mut s = setup();
    let renderer = s.gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    viewport.set_msaa(renderer, Msaa::Off);
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    let modes = [AlphaMode::Blend, AlphaMode::Opaque];
    // The resolve blends the road's edge pixels by the depth beside them, which the ground gives
    // them and the empty frame does not: half a percent more or less.
    assert_shows_whole(&mut s, &mut viewport, &modes, 0.99, "TAA");
}

/// A post on the road keeps its pixels but for a row or so at its foot, and a road biased away
/// from the camera is under the ground.
#[test]
fn a_decal_stays_behind_what_stands_on_it() {
    let mut s = setup();
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    let road = |s: &mut Setup, depth_bias| {
        let material = s.world.add_material(&StandardMaterial {
            alpha_mode: AlphaMode::Blend,
            depth_bias,
            ..unlit(GREEN)
        });
        instance(s.road, material, Vec3::ZERO)
    };
    let decal = road(&mut s, DepthBias::DECAL);
    let (_, along) = &views()[0];
    let post = |instances: &[Instance], viewport: &mut Viewport| {
        count(&s, viewport, along, instances, 2) as f32
    };
    let alone = post(&[s.ground, s.post], &mut viewport);
    let on_road = post(&[s.ground, decal, s.post], &mut viewport);
    eprintln!("post: {alone} pixels, on the decal {on_road}");
    assert!(alone > 200.0);
    // About twenty rows tall.
    assert!(on_road > 0.9 * alone, "{on_road} of {alone}");
    let away = DepthBias {
        constant: -DepthBias::DECAL.constant,
        slope_scale: -DepthBias::DECAL.slope_scale,
    };
    let under = road(&mut s, away);
    for (view, scene) in &views() {
        let shows = count(&s, &mut viewport, scene, &[s.ground, under], 1);
        assert_eq!(shows, 0, "{view}: a bias away hides it");
    }
}

/// `Warmup::of` compiles the biased pipelines, so a decal's first frame compiles none, whichever
/// values its bias has; the water reflections' too.
#[test]
fn a_warm_up_names_the_biased_pipelines() {
    let mut s = setup();
    let renderer = s.gpu.renderer();
    let biases = [
        DepthBias::DECAL,
        DepthBias {
            constant: 0,
            slope_scale: 2.0,
        },
    ];
    let mut instances = vec![s.ground];
    for depth_bias in biases {
        for alpha_mode in MODES {
            let material = s.world.add_material(&StandardMaterial {
                alpha_mode,
                depth_bias,
                ..unlit(GREEN)
            });
            instances.push(instance(s.road, material, Vec3::ZERO));
        }
    }
    s.world.add_water_material(&WaterMaterial::default());
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    viewport.set_water_reflections(renderer, Some(WaterReflections::default()));
    let (_, along) = &views()[0];
    // A frame first, for the scene's tone mapping.
    s.gpu
        .render(&mut viewport, &s.world, along, &[s.ground])
        .unwrap();
    renderer.warm_up(&viewport, &Warmup::of(&s.world));
    let compiled = renderer.compiled_pipelines();
    s.gpu
        .render(&mut viewport, &s.world, along, &instances)
        .unwrap();
    assert_eq!(renderer.compiled_pipelines(), compiled);
}
