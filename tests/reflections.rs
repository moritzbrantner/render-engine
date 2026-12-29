//! Local reflections on water (#228) on whatever adapter is available: off and with nothing to
//! reflect the frame is unchanged; a wall on the bank is mirrored with water's analytical
//! reflectance; what is under the water is not reflected; an object out of view moves in the
//! reflection; surfaces at different heights take a plane each; the targets follow the render
//! scale; the mirrored views draw coarser levels of detail (#294).

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::*,
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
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

fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 4].try_into().unwrap()
}

fn unlit(color: Vec3) -> StandardMaterial {
    StandardMaterial {
        unlit: true,
        ..StandardMaterial::color(color)
    }
}

/// Mirror-flat water that shows nothing of what is under it: only its reflection is seen.
fn mirror_water() -> WaterMaterial {
    WaterMaterial {
        absorption: Vec3::splat(100.0),
        scattering: Vec3::ZERO,
        ripple_strength: 0.0,
        ripple_drift: 0.0,
        refraction: 0.0,
        perceptual_roughness: 0.2,
        ..WaterMaterial::default()
    }
}

/// A vertical wall facing +z at `z`, its middle at `y`.
fn wall(z: f32, y: f32) -> Mat4 {
    Mat4::from_rotation_translation(
        Quat::from_rotation_x(90f32.to_radians()),
        Vec3::new(0.0, y, z),
    )
}

/// The camera above the water looks at the water 6 m ahead: the centre pixel's reflected ray
/// meets a wall 4 m beyond that point, 0.67 m above the water.
const EYE: Vec3 = Vec3::new(0.0, 1.0, 4.0);
const TARGET: Vec3 = Vec3::new(0.0, 0.0, -2.0);

/// `lit.wgsl`'s `F_AB` (Karis' polynomial split-sum terms).
fn f_ab(perceptual_roughness: f32, n_dot_v: f32) -> Vec2 {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = c0 * perceptual_roughness + c1;
    let a004 = (r.x * r.x).min((-9.28 * n_dot_v).exp2()) * r.x + r.y;
    (Vec2::new(-1.04, 1.04) * a004 + Vec2::new(r.z, r.w)).max(Vec2::splat(0.00005))
}

#[test]
fn reflections_with_nothing_to_reflect_change_nothing() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let bed = world.add_material(&StandardMaterial::color(Vec3::new(0.5, 0.45, 0.3)));
    let water = world.add_water_material(&WaterMaterial::default());
    let mut lit = scene(EYE, TARGET);
    lit.sun = Some(Sun {
        direction: Vec3::new(0.3, -1.0, 0.4).normalize(),
        color: Vec3::ONE,
        illuminance: 20_000.0,
        shadows: Some(SunShadows::default()),
    });
    lit.ambient.brightness = 2000.0;
    let instances = [
        placed(
            plane,
            bed,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        ),
        placed(plane, water, Mat4::IDENTITY),
    ];
    let mut without = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let a = gpu.render(&mut without, &world, &lit, &instances).unwrap();
    assert_eq!(without.memory().water_reflection_texture_bytes, 0);
    let mut with = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    with.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let b = gpu.render(&mut with, &world, &lit, &instances).unwrap();
    let labels = with.pass_labels();
    assert_eq!(
        labels.iter().filter(|l| **l == "water reflection").count(),
        1
    );
    // Two half-size layers and their depth.
    assert_eq!(
        with.memory().water_reflection_texture_bytes,
        u64::from(WIDTH / 2 * HEIGHT / 2) * (2 * 8 + 4)
    );
    assert_eq!(
        a.rgba, b.rgba,
        "only the sky above the water: the environment stays"
    );
}

#[test]
fn a_wall_on_the_bank_is_mirrored_with_waters_reflectance() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let color = Vec3::new(0.9, 0.7, 0.5);
    let painted = world.add_material(&unlit(color));
    let material = mirror_water();
    let water = world.add_water_material(&material);
    let look = scene(EYE, TARGET);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let instances = [
        placed(water_plane, water, Mat4::IDENTITY),
        placed(plane, painted, wall(-6.0, 0.0)),
    ];
    let seen = gpu
        .render(&mut viewport, &world, &look, &instances)
        .unwrap();
    // No light: the surface reflects nothing but the wall, and shows nothing under it.
    let n_dot_v = (EYE - TARGET).normalize().y;
    let ab = f_ab(material.perceptual_roughness, n_dot_v);
    let expected = color * (0.02 * ab.x + ab.y);
    let reference = world.add_material(&unlit(expected));
    let mut plain = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let analytic = gpu
        .render(
            &mut plain,
            &world,
            &look,
            &[placed(water_plane, reference, Mat4::IDENTITY)],
        )
        .unwrap();
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    let (got, want) = (pixel(&seen, cx, cy), pixel(&analytic, cx, cy));
    for k in 0..3 {
        assert!(
            got[k].abs_diff(want[k]) <= 2,
            "channel {k}: reflected {got:?}, analytical {want:?}"
        );
    }
    // Setting the settings it has (a quality profile applied every frame) builds nothing anew.
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let again = gpu
        .render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert_eq!(viewport.work().allocations, 0);
    assert!(again.rgba == seen.rgba);
    // Without reflections the water is black here (no environment).
    let mut off = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let dark = gpu.render(&mut off, &world, &look, &instances).unwrap();
    assert!(pixel(&dark, cx, cy)[..3].iter().all(|&c| c <= 1));
}

#[test]
fn what_is_under_the_water_is_not_reflected() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(4.0, 0.8, 1.0))));
    let bright = world.add_material(&unlit(Vec3::ONE));
    let water = world.add_water_material(&mirror_water());
    let look = scene(EYE, TARGET);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let mut frame = |cube_under: bool| {
        let mut instances = vec![placed(water_plane, water, Mat4::IDENTITY)];
        if cube_under {
            // Just under the surface where the reflected rays pass: mirrored, it would show.
            instances.push(placed(
                cube,
                bright,
                Mat4::from_translation(Vec3::new(0.0, -0.45, -4.5)),
            ));
        }
        gpu.render(&mut viewport, &world, &look, &instances)
            .unwrap()
    };
    let empty = frame(false);
    let with_cube = frame(true);
    assert_eq!(empty.rgba, with_cube.rgba);
}

#[test]
fn an_object_out_of_view_moves_in_the_reflection() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 1.8, 0.6))));
    let figure = world.add_material(&unlit(Vec3::new(0.9, 0.2, 0.1)));
    let water = world.add_water_material(&mirror_water());
    // Looking steeply down at the water: the figure standing beyond the frame's top edge is seen
    // only in the water.
    let look = scene(Vec3::new(0.0, 3.0, 2.0), Vec3::new(0.0, 0.0, 0.5));
    let frames = |reflections: bool| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        if reflections {
            viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
        }
        [-1.0f32, 0.0, 1.0].map(|x| {
            let instances = [
                placed(water_plane, water, Mat4::IDENTITY),
                placed(
                    cube,
                    figure,
                    Mat4::from_translation(Vec3::new(x, 0.9, -1.6)),
                ),
            ];
            gpu.render(&mut viewport, &world, &look, &instances)
                .unwrap()
        })
    };
    let still = frames(false);
    assert_eq!(
        still[0].rgba, still[1].rgba,
        "out of view without reflections"
    );
    let moving = frames(true);
    assert_ne!(moving[0].rgba, moving[1].rgba);
    assert_ne!(moving[1].rgba, moving[2].rgba);
}

#[test]
fn surfaces_at_different_heights_take_a_plane_each_and_follow_the_render_scale() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let pool = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(3.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let stone = world.add_material(&StandardMaterial::color(Vec3::splat(0.5)));
    let water = world.add_water_material(&mirror_water());
    let mut look = scene(Vec3::new(0.0, 4.0, 6.0), Vec3::ZERO);
    look.ambient.brightness = 3000.0;
    let instances = [
        // A pond and a raised pool 1 m higher, beside a stone on each bank.
        placed(
            pool,
            water,
            Mat4::from_translation(Vec3::new(-2.0, 0.0, 0.0)),
        ),
        placed(
            pool,
            water,
            Mat4::from_translation(Vec3::new(2.0, 1.0, 0.0)),
        ),
        placed(
            cube,
            stone,
            Mat4::from_translation(Vec3::new(-2.0, 0.5, -2.0)),
        ),
        placed(
            cube,
            stone,
            Mat4::from_translation(Vec3::new(2.0, 1.5, -2.0)),
        ),
    ];
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let count = |v: &Viewport| {
        v.pass_labels()
            .iter()
            .filter(|l| **l == "water reflection")
            .count()
    };
    let two = gpu
        .render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert_eq!(count(&viewport), 2);
    viewport.set_water_reflections(
        gpu.renderer(),
        Some(WaterReflections {
            max_planes: 1,
            ..WaterReflections::default()
        }),
    );
    let one = gpu
        .render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert_eq!(count(&viewport), 1);
    assert_ne!(two.rgba, one.rgba, "the farther pool keeps the environment");
    // A shared plane: within the tolerance both use one.
    viewport.set_water_reflections(
        gpu.renderer(),
        Some(WaterReflections {
            plane_tolerance: 1.5,
            ..WaterReflections::default()
        }),
    );
    gpu.render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert_eq!(count(&viewport), 1);

    // Dynamic resolution: the targets follow the render size.
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    viewport.set_render_scale(gpu.renderer(), 0.5);
    gpu.render(&mut viewport, &world, &look, &instances)
        .unwrap();
    assert_eq!(count(&viewport), 2);
    assert_eq!(
        viewport.memory().water_reflection_texture_bytes,
        u64::from(WIDTH / 4 * HEIGHT / 4) * (2 * 8 + 4)
    );
}

fn reflection_passes(v: &Viewport) -> usize {
    v.pass_labels()
        .iter()
        .filter(|l| **l == "water reflection")
        .count()
}

/// #271: water retained in the world reflects like water listed each frame.
#[test]
fn retained_water_reflects_like_listed_water() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let painted = world.add_material(&unlit(Vec3::new(0.9, 0.7, 0.5)));
    let water = world.add_water_material(&mirror_water());
    let look = scene(EYE, TARGET);
    let wall = placed(plane, painted, wall(-6.0, 0.0));
    let surface = placed(water_plane, water, Mat4::IDENTITY);
    let mut listed = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    listed.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let a = gpu
        .render(&mut listed, &world, &look, &[surface, wall])
        .unwrap();
    assert_eq!(reflection_passes(&listed), 1);
    world.add_instance(surface);
    let mut retained = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    retained.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let b = gpu.render(&mut retained, &world, &look, &[wall]).unwrap();
    assert_eq!(reflection_passes(&retained), 1);
    assert_eq!(a.rgba, b.rgba);
}

/// #271: passes that would add little are skipped: looking steeply down (water reflects about
/// 2 % everywhere in view), a far pond covering a sliver of the frame, and from inside the
/// water volume; with the thresholds at 0 they are drawn.
#[test]
fn reflections_that_add_little_are_skipped() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let pond = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(0.5))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let stone = world.add_material(&unlit(Vec3::splat(0.6)));
    let water = world.add_water_material(&mirror_water());
    let always = WaterReflections {
        min_reflectance: 0.0,
        min_coverage: 0.0,
        ..WaterReflections::default()
    };
    let passes = |look: &Scene, instances: &[Instance], settings, volume| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_reflections(gpu.renderer(), Some(settings));
        viewport.set_water_volume(volume);
        gpu.render(&mut viewport, &world, look, instances).unwrap();
        reflection_passes(&viewport)
    };
    let stone_on_bank = placed(
        cube,
        stone,
        Mat4::from_translation(Vec3::new(0.0, 0.5, -3.0)),
    );

    // Straight down from 6 m: nowhere in view nearer grazing than about 20°.
    let down = scene(Vec3::new(0.0, 6.0, 0.0), Vec3::new(0.0, 0.0, -0.01));
    let lake = [placed(water_plane, water, Mat4::IDENTITY), stone_on_bank];
    assert_eq!(passes(&down, &lake, WaterReflections::default(), None), 0);
    assert_eq!(passes(&down, &lake, always, None), 1);
    // Across the lake from the shore it reflects.
    let shore = scene(EYE, TARGET);
    assert_eq!(passes(&shore, &lake, WaterReflections::default(), None), 1);

    // A 0.5 m pond 40 m away.
    let far = [
        placed(
            pond,
            water,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -40.0)),
        ),
        stone_on_bank,
    ];
    assert_eq!(passes(&shore, &far, WaterReflections::default(), None), 0);
    assert_eq!(passes(&shore, &far, always, None), 1);

    // Inside the lake's volume, its surface bounds a little above the eye's level.
    let volume = WaterVolume::new(
        Vec3::new(-20.0, -3.0, -20.0),
        Vec3::new(20.0, 1.5, 20.0),
        &mirror_water(),
    );
    assert_eq!(passes(&shore, &lake, always, Some(volume)), 0);
}

/// #271: cutting each pass to the part of the frame its water covers changes nothing the water
/// shows: the first frame with `update_interval` 2 draws the whole frame.
#[test]
fn cutting_the_pass_to_the_water_changes_nothing() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let pool = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(3.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let stone = world.add_material(&unlit(Vec3::new(0.8, 0.5, 0.3)));
    let water = world.add_water_material(&WaterMaterial::default());
    let mut look = scene(Vec3::new(0.0, 2.0, 7.0), Vec3::new(0.0, 0.5, 0.0));
    look.ambient.brightness = 3000.0;
    let instances = [
        placed(
            pool,
            water,
            Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0)),
        ),
        placed(
            cube,
            stone,
            Mat4::from_translation(Vec3::new(-1.5, 0.5, -2.0)),
        ),
        placed(
            cube,
            stone,
            Mat4::from_translation(Vec3::new(2.5, 1.5, -2.0)),
        ),
        placed(
            cube,
            stone,
            Mat4::from_translation(Vec3::new(0.0, 3.0, 3.0)),
        ),
    ];
    let frame = |settings| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_reflections(gpu.renderer(), Some(settings));
        let f = gpu
            .render(&mut viewport, &world, &look, &instances)
            .unwrap();
        assert_eq!(reflection_passes(&viewport), 1);
        f
    };
    let cut = frame(WaterReflections::default());
    let whole = frame(WaterReflections {
        update_interval: 2,
        ..WaterReflections::default()
    });
    assert_eq!(cut.rgba, whole.rgba);
}

/// #272: with a sky, the mirrored scene takes the sky's aerial perspective over the reflected
/// light's whole way, as the scene the camera sees does: under a low sun, a black wall 2 km
/// beyond the water shows the haze in its reflection, the same wall 10 m beyond it next to
/// none. One `water reflection haze` pass follows each plane's, and none without a sky.
#[test]
fn the_mirrored_scene_takes_the_skys_haze() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let near_wall = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let far_wall = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4000.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let black = world.add_material(&unlit(Vec3::ZERO));
    let water = world.add_water_material(&mirror_water());
    let mut dusk = scene(EYE, TARGET);
    dusk.camera.ev100 = 11.0;
    dusk.sun = Some(Sun {
        direction: Vec3::new(1.0, -0.05, 0.0).normalize(),
        color: Vec3::ONE,
        illuminance: RAW_SUNLIGHT,
        shadows: None,
    });
    dusk.sky = Some(Sky {
        environment_intensity: None,
        ..Sky::default()
    });
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_water_reflections(gpu.renderer(), Some(WaterReflections::default()));
    let mut seen = |look: &Scene, wall: Instance| {
        let frame = gpu
            .render(
                &mut viewport,
                &world,
                look,
                &[placed(water_plane, water, Mat4::IDENTITY), wall],
            )
            .unwrap();
        let labels = viewport.pass_labels();
        let count = |name| labels.iter().filter(|l| **l == name).count();
        (
            pixel(&frame, WIDTH / 2, HEIGHT / 2),
            count("water reflection"),
            count("water reflection haze"),
        )
    };
    // The centre pixel's reflected ray climbs 1 m per 6 m beyond the water at z = −2.
    let (near, planes, hazes) = seen(&dusk, placed(near_wall, black, wall(-12.0, 0.0)));
    assert_eq!((planes, hazes), (1, 1));
    let (far, ..) = seen(&dusk, placed(far_wall, black, wall(-2002.0, 0.0)));
    let sum = |p: [u8; 4]| p[..3].iter().map(|&c| u32::from(c)).sum::<u32>();
    assert!(
        sum(far) > sum(near) + 6,
        "the far wall's reflection is hazed: far {far:?}, near {near:?}"
    );
    let (_, planes, hazes) = seen(
        &scene(EYE, TARGET),
        placed(near_wall, black, wall(-12.0, 0.0)),
    );
    assert_eq!((planes, hazes), (1, 0));
}

/// #294: the mirrored views draw each mesh `lod_bias` levels coarser along the links
/// `World::set_coarser_level` declares: a figure seen only in the water reflects exactly as its
/// coarser level placed in its stead does, a dropped level not at all, and the links end where
/// they end; at 0, or without links, nothing changes. The camera's own view keeps its level.
#[test]
fn reflections_draw_coarser_levels() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let tall = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 1.8, 0.6))));
    let short = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 0.9, 0.6))));
    let thin = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.2, 1.8, 0.2))));
    let figure = world.add_material(&unlit(Vec3::new(0.9, 0.2, 0.1)));
    let water = world.add_water_material(&mirror_water());
    // Looking steeply down: the figure beyond the frame's top edge is seen only in the water.
    let down = scene(Vec3::new(0.0, 3.0, 2.0), Vec3::new(0.0, 0.0, 0.5));
    let render = |world: &World, look: &Scene, mesh: Option<MeshId>, lod_bias: u32| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_reflections(
            gpu.renderer(),
            Some(WaterReflections {
                lod_bias,
                ..WaterReflections::default()
            }),
        );
        let mut instances = vec![placed(water_plane, water, Mat4::IDENTITY)];
        instances.extend(
            mesh.map(|m| placed(m, figure, Mat4::from_translation(Vec3::new(0.0, 0.9, -1.6)))),
        );
        gpu.render(&mut viewport, world, look, &instances)
            .unwrap()
            .rgba
    };
    let as_tall = render(&world, &down, Some(tall), 1);
    let as_short = render(&world, &down, Some(short), 1);
    let as_thin = render(&world, &down, Some(thin), 1);
    let without = render(&world, &down, None, 1);
    assert_ne!(as_tall, as_short, "the levels reflect apart");
    assert_ne!(as_tall, without);

    // The kit loader declares these links from the material name shared across levels.
    let levels = [tall, short, thin].map(|mesh| render_engine_kits::Model {
        parts: vec![render_engine_kits::ModelPart {
            name: "figure".into(),
            mesh,
            material: figure,
            standard: StandardMaterial::default(),
            wind_weights: false,
            skin: None,
            min: Vec3::ZERO,
            max: Vec3::ONE,
        }],
        skins: Vec::new(),
        min: Vec3::ZERO,
        max: Vec3::ONE,
        triangles: 12,
    });
    let lod = render_engine_kits::LodModel {
        chain: None,
        levels: Vec::from(levels),
        variants: Vec::new(),
    };
    lod.link_levels(&mut world);
    assert_eq!(render(&world, &down, Some(tall), 0), as_tall, "bias 0");
    assert_eq!(render(&world, &down, Some(tall), 1), as_short, "one level");
    assert_eq!(render(&world, &down, Some(tall), 2), as_thin, "two levels");
    assert_eq!(
        render(&world, &down, Some(tall), 5),
        as_thin,
        "past the last"
    );

    world.set_coarser_level(tall, Some(CoarserLevel::Dropped));
    assert_eq!(render(&world, &down, Some(tall), 1), without, "dropped");
    // Seen directly, the figure keeps its own level.
    let level = scene(Vec3::new(0.0, 1.5, 4.0), Vec3::new(0.0, 0.9, -1.6));
    assert_ne!(
        render(&world, &level, Some(tall), 1),
        render(&world, &level, None, 1),
        "the camera still draws it"
    );

    world.set_coarser_level(tall, None);
    assert_eq!(render(&world, &down, Some(tall), 1), as_tall, "no link");
    world.set_coarser_level(tall, Some(CoarserLevel::Mesh(short)));
    world.remove_mesh(short);
    assert_eq!(
        render(&world, &down, Some(tall), 1),
        as_tall,
        "a removed level"
    );
}

/// #301: a plane whose water the camera cannot see draws no pass once the main pass's counts
/// arrive, and the frame does not change; visible water keeps its plane, `skip_hidden: false`
/// draws the hidden one, and the plane draws again a few frames after its water reappears.
#[test]
fn hidden_water_draws_no_plane() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let painted = world.add_material(&unlit(Vec3::new(0.9, 0.7, 0.5)));
    let water = world.add_water_material(&mirror_water());
    let look = scene(EYE, TARGET);
    let surface = placed(water_plane, water, Mat4::IDENTITY);
    let bank = placed(plane, painted, wall(-6.0, 0.0));
    // A wall 1.5 m in front of the camera hides everything behind it.
    let screen = placed(plane, painted, wall(2.5, 1.0));
    let hidden = [surface, bank, screen];
    let open = [surface, bank];
    // Frames until the counts are back: mapped two prepares after their frame, then read.
    let settle = 6;
    let run = |settings: WaterReflections, sequence: &[&[Instance]]| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_reflections(gpu.renderer(), Some(settings));
        sequence
            .iter()
            .map(|instances| {
                let frame = gpu.render(&mut viewport, &world, &look, instances).unwrap();
                (reflection_passes(&viewport), frame)
            })
            .collect::<Vec<_>>()
    };

    let frames = run(WaterReflections::default(), &vec![&hidden[..]; settle]);
    assert_eq!(frames[0].0, 1, "the first frame has no counts yet");
    assert_eq!(
        frames[settle - 1].0,
        0,
        "then the hidden water's plane is skipped"
    );
    assert_eq!(
        frames[0].1.rgba,
        frames[settle - 1].1.rgba,
        "and nothing changes"
    );

    let kept = WaterReflections {
        skip_hidden: false,
        ..WaterReflections::default()
    };
    let frames = run(kept, &vec![&hidden[..]; settle]);
    assert_eq!(frames[settle - 1].0, 1);

    let frames = run(WaterReflections::default(), &vec![&open[..]; settle]);
    assert!(
        frames.iter().all(|(passes, _)| *passes == 1),
        "visible water keeps its plane"
    );

    // Hidden, then the wall goes: the plane draws again within a few frames.
    let mut sequence = vec![&hidden[..]; settle];
    sequence.extend(vec![&open[..]; settle]);
    let frames = run(WaterReflections::default(), &sequence);
    assert_eq!(frames[settle - 1].0, 0);
    assert_eq!(frames[2 * settle - 1].0, 1);
    let back = frames[settle..].iter().position(|(p, _)| *p == 1).unwrap();
    assert!(back <= 4, "back after {back} frames");
}

/// #357: a plane whose water the main pass saw cover less than `min_coverage` of the frame (a
/// strip under a wall here) draws no pass once the counts arrive, while `min_coverage: 0` keeps
/// it (its water is not hidden); water that covers enough keeps its plane and its frame; and a
/// plane whose water shrinks to a strip keeps drawing for 30 frames before it goes.
#[test]
fn a_sliver_of_water_draws_no_plane() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0))));
    let water_plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(40.0))));
    let painted = world.add_material(&unlit(Vec3::new(0.9, 0.7, 0.5)));
    let water = world.add_water_material(&mirror_water());
    let look = scene(EYE, TARGET);
    let surface = placed(water_plane, water, Mat4::IDENTITY);
    let bank = placed(plane, painted, wall(-6.0, 0.0));
    // A wall 1.5 m in front of the camera, its lower edge 0.25 m over the water: only the
    // bottom few rows see the water under it.
    let screen = placed(plane, painted, wall(2.5, 6.25));
    let sliver = [surface, bank, screen];
    let open = [surface, bank];
    // The strip covers about 8 % of this small frame, the open lake about 60 %.
    let settings = |min_coverage| WaterReflections {
        min_coverage,
        ..WaterReflections::default()
    };
    let settle = 6;
    let run = |settings: WaterReflections, sequence: &[&[Instance]]| {
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        viewport.set_water_reflections(gpu.renderer(), Some(settings));
        sequence
            .iter()
            .map(|instances| {
                let frame = gpu.render(&mut viewport, &world, &look, instances).unwrap();
                (reflection_passes(&viewport), frame)
            })
            .collect::<Vec<_>>()
    };

    let frames = run(settings(0.2), &vec![&sliver[..]; settle]);
    assert_eq!(frames[0].0, 1, "the first frame has no counts yet");
    assert_eq!(frames[settle - 1].0, 0, "then the strip's plane is skipped");
    let frames = run(settings(0.0), &vec![&sliver[..]; settle]);
    assert!(
        frames.iter().all(|(passes, _)| *passes == 1),
        "seen water keeps its plane at 0"
    );

    let shown = run(settings(0.2), &vec![&open[..]; settle]);
    assert!(
        shown.iter().all(|(passes, _)| *passes == 1),
        "water covering enough keeps its plane"
    );
    let reference = run(
        WaterReflections {
            skip_hidden: false,
            ..settings(0.2)
        },
        &vec![&open[..]; settle],
    );
    for ((_, a), (_, b)) in shown.iter().zip(&reference) {
        assert_eq!(a.rgba, b.rgba, "and its frame");
    }

    // Open, then the wall comes: the plane is held for 30 frames after the counts last saw
    // enough water, then skipped.
    let mut sequence = vec![&open[..]; settle];
    sequence.extend(vec![&sliver[..]; 40]);
    let frames = run(settings(0.2), &sequence);
    let held = frames[settle..]
        .iter()
        .take_while(|(passes, _)| *passes == 1)
        .count();
    assert!((28..=36).contains(&held), "held for {held} frames");
    assert_eq!(frames.last().unwrap().0, 0);
}
