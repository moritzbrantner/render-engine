//! A rigged figure (#667): the fixture `make-skinned-kit.py` writes, its skeleton against the
//! file's own numbers, and drawn at rest and posed.

use render_engine::{
    glam::{Mat4, Quat, Vec3},
    headless::{Frame, Headless},
    renderer::Viewport,
    scene::{Ambient, Camera, Scene as Lights, ShadowFilter, ShadowMapSizes, Sun, Tonemapping},
    world::{Instance, World},
};
use render_engine_animation::{
    BlendWorkspace, Channel, CrossFade, PlaybackClock, PlaybackMode, TransitionClock,
    TransitionCurve,
};
use render_engine_kits::{Dir, Error, Files, Joint, Kit, Loader, Skeleton, Transform, scene::Skin};
use serde_json::{Value as Json, json};
use std::collections::HashMap;

const FIGURE: &str = "fixture.kit.figure";
const SCENE: &str = "scenes/fixture.kit.figure/default.gltf";

fn files() -> Dir {
    Dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/skinned-kit").into())
}

fn kit() -> Kit<Dir> {
    Kit::open(files()).expect("the skinned fixture kit")
}

fn document() -> Json {
    serde_json::from_slice(&files().read(SCENE).unwrap()).unwrap()
}

/// The fixture with `lod1` as well, its document as `edit` leaves it.
fn edited(edit: impl FnOnce(&mut Json)) -> Kit<HashMap<String, Vec<u8>>> {
    let mut document = document();
    edit(&mut document);
    let lod1 = "scenes/fixture.kit.figure/lod1.gltf";
    let manifest = json!({"assets": [
        {"key": FIGURE, "variant": "default", "path": SCENE},
        {"key": FIGURE, "variant": "lod1", "path": lod1},
    ]});
    let mut kit = HashMap::from([
        ("manifest.json".to_owned(), manifest.to_string().into()),
        (lod1.to_owned(), document.to_string().into()),
    ]);
    for path in [SCENE, "resources/figure.bin"] {
        kit.insert(path.to_owned(), files().read(path).unwrap().into_owned());
    }
    Kit::open(kit).unwrap()
}

#[test]
fn the_skeleton_is_the_files() {
    let scene = kit().scene(FIGURE, "default").unwrap();
    let [Skin { skeleton, .. }] = &scene.skins[..] else {
        panic!("{} skins", scene.skins.len())
    };
    let joints = skeleton.joints();
    let tree: Vec<_> = joints
        .iter()
        .map(|j| (j.name.as_str(), j.parent.map(|p| joints[p].name.as_str())))
        .collect();
    // In the file's order; `shoulder` and `armature` are no joints.
    assert_eq!(
        tree,
        [
            ("arm.left", Some("spine")),
            ("arm.right", Some("spine")),
            ("spine", Some("hips")),
            ("hips", None),
        ]
    );
    assert_eq!(skeleton.joint("spine"), Some(2));
    assert_eq!(joints[3].base, Mat4::from_scale(Vec3::splat(0.01)));
    assert_eq!(
        joints[0].base,
        Mat4::from_translation(Vec3::new(10., 40., 0.))
    );
    assert_eq!(joints[0].rest.translation, Vec3::new(20., 0., 0.));
    assert_eq!(
        (joints[1].base, joints[2].base),
        (Mat4::IDENTITY, Mat4::IDENTITY)
    );

    // The inverse bind matrices against the buffer's own floats.
    let document = document();
    let at = document["skins"][0]["inverseBindMatrices"]
        .as_u64()
        .unwrap() as usize;
    let view = document["accessors"][at]["bufferView"].as_u64().unwrap() as usize;
    let offset = document["bufferViews"][view]["byteOffset"]
        .as_u64()
        .unwrap() as usize;
    let buffer = files().read("resources/figure.bin").unwrap().into_owned();
    let floats: Vec<f32> = buffer[offset..][..64 * joints.len()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let read: Vec<f32> = joints
        .iter()
        .flat_map(|j| j.inverse_bind.to_cols_array())
        .collect();
    assert_eq!(read, floats);

    // Bound as it rests: every joint only scales the armature's centimetres to metres.
    for matrix in skeleton.rest_palette() {
        assert!(matrix.abs_diff_eq(Mat4::from_scale(Vec3::splat(0.01)), 1e-5));
    }

    // The figure's vertices stay the file's; the plate's are placed by its node.
    let [plate, figure] = &scene.parts[..] else {
        panic!("{} parts", scene.parts.len())
    };
    assert_eq!((plate.skin, figure.skin), (None, Some(0)));
    assert!(plate.mesh.joints.is_empty() && plate.mesh.weights.is_empty());
    assert_eq!(plate.mesh.positions[0], Vec3::new(-1., -0.05, -1.));
    assert_eq!(figure.mesh.positions[0], Vec3::new(-20., 0., 10.));
    assert_eq!(figure.mesh.joints.len(), figure.mesh.positions.len());
    for weights in &figure.mesh.weights {
        assert!((weights.element_sum() - 1.0).abs() < 1e-6);
    }
    // At rest it is 1.6 m tall, whatever its own node's translation says.
    let (min, max) = scene.bounds().unwrap();
    assert!(min.abs_diff_eq(Vec3::new(-1., -0.05, -1.), 1e-5), "{min}");
    assert!(max.abs_diff_eq(Vec3::new(1., 1.6, 1.), 1e-5), "{max}");
}

/// Metres to a pixel of the frames [`draw`] makes, on the plane the figure stands in.
fn pixel(frame: &Frame, x: f32, y: f32) -> [u8; 4] {
    let metre = SIZE as f32 / 2.0 / (4.0 * 22.5f32.to_radians().tan());
    let column = (SIZE as f32 / 2.0 + x * metre) as u32;
    let row = (SIZE as f32 / 2.0 - (y - 0.8) * metre) as u32;
    let at = ((row * SIZE + column) * 4) as usize;
    frame.rgba[at..at + 4].try_into().unwrap()
}

const SIZE: u32 = 128;

fn draw(gpu: &Headless, viewport: &mut Viewport, world: &World, instances: &[Instance]) -> Frame {
    let scene = Lights {
        camera: Camera {
            eye: Vec3::new(0., 0.8, 4.),
            target: Vec3::new(0., 0.8, 0.),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 10.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::Z,
        sun: Some(Sun {
            direction: Vec3::new(-0.3, -0.4, -1.),
            color: Vec3::ONE,
            illuminance: 10_000.,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 200.,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.,
        moon: None,
        sky: None,
    };
    gpu.render(viewport, world, &scene, instances).unwrap()
}

#[test]
fn a_figure_draws_at_rest_and_posed() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let model = Loader::default()
        .model(&mut world, &kit(), FIGURE, "default")
        .unwrap();
    assert_eq!((model.min.y, model.parts[1].skin), (-0.05, Some(0)));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    // The clear colour is blue, the figure red.
    let figure = |frame: &Frame, x: f32, y: f32| {
        let [r, _, b, _] = pixel(frame, x, y);
        r > b
    };
    // Where its hands and its head are at rest, and the left hand and the head when posed.
    let (left, right, head) = ((0.8, 1.2), (-0.8, 1.2), (0., 1.5));
    let raised = (0.3, 1.7);

    let own = model.add_skins(&mut world);
    let at_rest: Vec<_> = model.instances(Mat4::IDENTITY).collect();
    let moving: Vec<_> = model.skinned_instances(Mat4::IDENTITY, &own).collect();
    let rest = draw(&gpu, &mut viewport, &world, &at_rest);
    for (x, y) in [left, right, head, (0., 0.4)] {
        assert!(figure(&rest, x, y), "at rest at {x} {y}");
    }
    assert!(!figure(&rest, raised.0, raised.1));
    assert!(draw(&gpu, &mut viewport, &world, &moving).rgba == rest.rgba);

    // Its left arm up: nothing else moves, nor does a figure at rest.
    let skeleton = &model.skins[0].skeleton;
    let arm = skeleton.joint("arm.left").unwrap();
    let mut pose = skeleton.rest_pose();
    pose[arm].rotation = Quat::IDENTITY;
    world.set_skin(own[0], &skeleton.palette(&pose));
    let up = draw(&gpu, &mut viewport, &world, &moving);
    for (x, y) in [raised, right, head] {
        assert!(figure(&up, x, y), "arm up at {x} {y}");
    }
    assert!(!figure(&up, left.0, left.1));
    assert!(draw(&gpu, &mut viewport, &world, &at_rest).rgba == rest.rgba);

    // Bent over at the spine, a quarter to its right (-X): head and arms go along.
    let spine = skeleton.joint("spine").unwrap();
    pose[spine].rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    world.set_skin(own[0], &skeleton.palette(&pose));
    let bent = draw(&gpu, &mut viewport, &world, &moving);
    // `raised` and `head` turned about the spine at (0, 0.8).
    for (x, y) in [(-0.9, 1.1), (-0.7, 0.8), (0., 0.4)] {
        assert!(figure(&bent, x, y), "bent at {x} {y}");
    }
    for (x, y) in [raised, right, head] {
        assert!(!figure(&bent, x, y), "bent, yet at {x} {y}");
    }
}

#[test]
fn the_clips_are_the_files() {
    let scene = kit().scene(FIGURE, "default").unwrap();
    let Skin { skeleton, clips } = &scene.skins[0];
    let read: Vec<_> = clips.iter().map(|c| (c.name(), c.duration())).collect();
    assert_eq!(read, [("wave", 1.), ("bow", 1.)]);
    // `wave` also moves the plate, which is no joint.
    let (arm, spine) = (0, 2);
    let moved =
        |clip: usize| -> Vec<_> { clips[clip].channels().iter().map(Channel::joint).collect() };
    assert_eq!((moved(0), moved(1)), (vec![arm], vec![spine; 3]));

    let rest = skeleton.rest_pose();
    let pose = |clip: usize, time: f32| {
        let mut pose = rest.clone();
        clips[clip].sample(time, &mut pose).unwrap();
        pose
    };
    let turned = |q: Quat, degrees: f32| {
        let expected = Quat::from_rotation_z(degrees.to_radians());
        assert!(
            q.angle_between(expected) < 1e-3,
            "{q}, not {degrees} degrees"
        );
    };
    // Linear, from normalized shorts.
    for (time, degrees) in [
        (0., -90.),
        (0.25, -45.),
        (0.5, 0.),
        (0.75, -45.),
        (1., -90.),
    ] {
        let pose = pose(0, time);
        turned(pose[arm].rotation, degrees);
        assert_eq!(pose[1..], rest[1..]);
    }
    // A spline through its keys; the spine sinks in a step at the second one, and stretches.
    for (time, degrees) in [(0., 0.), (0.5, 90.), (1., 0.)] {
        turned(pose(1, time)[spine].rotation, degrees);
    }
    // Before the middle, the tangent out of the first key has it ahead of the half way.
    let quarter = pose(1, 0.25)[spine]
        .rotation
        .to_scaled_axis()
        .z
        .to_degrees();
    assert!((55. ..65.).contains(&quarter), "{quarter} degrees");
    let height = |time| pose(1, time)[spine].translation.y;
    assert_eq!(
        [0., 0.49, 0.5, 0.99, 1.].map(height),
        [40., 40., 30., 30., 40.]
    );
    assert!((pose(1, 0.5)[spine].scale.y - 1.1).abs() < 1e-6);
}

#[test]
fn a_figure_draws_as_its_clips_move_it() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let model = Loader::default()
        .model(&mut world, &kit(), FIGURE, "default")
        .unwrap();
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let own = model.add_skins(&mut world);
    let moving: Vec<_> = model.skinned_instances(Mat4::IDENTITY, &own).collect();
    let skin = &model.skins[0];
    let (wave, bow) = (skin.clip("wave").unwrap(), skin.clip("bow").unwrap());
    let rest = skin.skeleton.rest_pose();
    let mut palette = Vec::new();
    let mut frame = |pose: &[Transform]| {
        skin.skeleton.palette_into(pose, &mut palette);
        world.set_skin(own[0], &palette);
        draw(&gpu, &mut viewport, &world, &moving)
    };
    let figure = |frame: &Frame, x: f32, y: f32| {
        let [r, _, b, _] = pixel(frame, x, y);
        r > b
    };
    let (left, raised) = ((0.8, 1.2), (0.3, 1.7));

    let mut pose = rest.clone();
    wave.sample(0., &mut pose).unwrap();
    let down = frame(&pose);
    wave.sample(0.5, &mut pose).unwrap();
    let up = frame(&pose);
    assert!(figure(&down, left.0, left.1) && !figure(&down, raised.0, raised.1));
    assert!(figure(&up, raised.0, raised.1) && !figure(&up, left.0, left.1));
    // The two frames differ where the left arm is in either, and nowhere else.
    let [before, after] = [&down, &up].map(|frame| frame.rgba.as_chunks::<4>().0);
    let differ = before.iter().zip(after);
    let differ: Vec<_> = differ
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| (i as u32 % SIZE, i as u32 / SIZE))
        .collect();
    assert!(differ.len() > 200, "{} pixels", differ.len());
    for (column, row) in differ {
        // Right of the trunk, above its middle.
        assert!(column > SIZE / 2 + 5 && row < SIZE / 2, "at {column} {row}");
    }

    // The arm up fades into the bow, both held at 0.5 s: at the end bent, on the way between.
    let held = |duration| {
        let mut clock = PlaybackClock::new(duration, PlaybackMode::Clamp).unwrap();
        clock.advance(0.5).unwrap();
        clock.with_speed(0.).unwrap()
    };
    let transition = TransitionClock::new(0.2, TransitionCurve::SmoothStep).unwrap();
    let mut fade = CrossFade::new(held(wave.duration()), held(bow.duration()), transition);
    let mut workspace = BlendWorkspace::default();
    let mut shown = |fade: &CrossFade| {
        fade.sample(wave, bow, &mut workspace, &rest, &mut pose)
            .unwrap();
        frame(&pose)
    };
    assert!(shown(&fade).rgba == up.rgba);
    fade.advance(0.1).unwrap();
    let between = shown(&fade);
    fade.advance(0.1).unwrap();
    assert!(fade.transition().is_complete());
    let bent = shown(&fade);
    // The right hand after an eighth of a turn about the spine, the head after a quarter.
    let (hand, head) = ((-0.8, 0.51), (-0.77, 0.7));
    assert!(figure(&between, hand.0, hand.1) && !figure(&between, 0., 1.6));
    assert!(figure(&bent, head.0, head.1) && !figure(&bent, 0., 1.6));
    assert!(!figure(&up, hand.0, hand.1) && !figure(&bent, hand.0, hand.1));
    assert!(!figure(&up, head.0, head.1));
}

#[test]
fn a_clip_the_skeleton_cannot_play_is_refused() {
    let read = |edit: fn(&mut Json)| edited(edit).scene(FIGURE, "lod1");
    let refused = |edit: fn(&mut Json), message: &str| {
        let error = read(edit).expect_err(message);
        assert!(error.message.contains(message), "{error}");
    };
    // `shoulder` is between two joints, `armature` above them all.
    refused(
        |d| d["animations"][1]["channels"][0]["target"]["node"] = json!(3),
        r#"animation 1 "bow": it moves node 3 "shoulder""#,
    );
    refused(
        |d| d["animations"][0]["channels"][0]["target"]["node"] = json!(0),
        r#"it moves node 0 "armature""#,
    );
    refused(
        |d| d["animations"][1]["samplers"][0]["interpolation"] = json!("LINEAR"),
        "joint 2: 9 values where the keys need 3",
    );
    // An animation of other nodes alone is no clip.
    let scene = read(|d| d["animations"][0]["channels"][0]["target"]["node"] = json!(6)).unwrap();
    let names: Vec<_> = scene.skins[0].clips.iter().map(|c| c.name()).collect();
    assert_eq!(names, ["bow"]);
}

/// A level is drawn with the instance's skin, so only one on the same skeleton stands in.
#[test]
fn levels_stand_in_on_the_same_skeleton_alone() {
    let mut world = World::mirrored();
    let mut proxy = |edit: fn(&mut Json)| {
        let lod = Loader::default()
            .lods(&mut world, &edited(edit), FIGURE, false)
            .unwrap();
        lod.link_levels(&mut world);
        let hull = lod.levels[1].parts[1].mesh;
        (lod.shadow(0, 1, 2).proxies[2], hull)
    };
    let (same, hull) = proxy(|_| {});
    assert_eq!(same, Some(hull));
    let (other, _) = proxy(|d| d["nodes"][5]["name"] = json!("hook"));
    assert_eq!(other, None);
}

#[test]
fn a_skin_the_figure_does_not_fit_is_refused() {
    let read = |edit: fn(&mut Json)| edited(edit).scene(FIGURE, "lod1").map(|_| ());
    let refused = |result: Result<(), Error>, message: &str| {
        let error = result.expect_err(message);
        assert!(error.message.contains(message), "{error}");
    };
    fn attributes(d: &mut Json) -> &mut Json {
        &mut d["meshes"][0]["primitives"][0]["attributes"]
    }
    read(|_| {}).unwrap();
    refused(read(|d| attributes(d)["JOINTS_1"] = json!(2)), "JOINTS_1");
    refused(
        read(|d| {
            attributes(d).as_object_mut().unwrap().remove("WEIGHTS_0");
        }),
        "0 WEIGHTS_0",
    );
    refused(
        read(|d| d["skins"][0]["joints"] = json!([4, 5, 2])),
        "names joint 3 of a skin of 3",
    );
    refused(
        read(|d| d["skins"][0]["joints"] = json!([4, 5, 2, 1, 0])),
        "4 inverse bind matrices for 5 joints",
    );

    let joint = |parent| Joint {
        name: String::new(),
        parent,
        base: Mat4::IDENTITY,
        rest: Transform::IDENTITY,
        inverse_bind: Mat4::IDENTITY,
    };
    assert!(Skeleton::new(vec![joint(Some(1)), joint(None)]).is_ok());
    assert!(Skeleton::new(vec![joint(Some(1)), joint(Some(0))]).is_err());
    assert!(Skeleton::new(vec![joint(Some(1))]).is_err());
}
