//! Grass that reacts to objects (#590): the GPU's trample map is the CPU reference's
//! (`grass::TrampleField`) frame after frame as a ball rolls and a body stands in the grass and
//! the window follows the eye; blades lie flat behind what passed, stand up over their species'
//! recovery, and once they have, or while nothing touches the grass, the frame is exactly the
//! frame without interactors. The reference's frames are committed in
//! `tests/fixtures/grass/trample.json`, which three-lighting's `GrassTrample` checks its own map
//! against.

use glam::{Mat4, UVec2, Vec2, Vec3, Vec4};
use render_engine::{
    grass::*,
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{ClusterConfig, LightAssignment, TemporalAntiAliasing, Viewport},
    scene::*,
    world::*,
};
use serde_json::{Value, json};

/// A 16 m tile sloping up along +x, its cells twisted (split along the anti-diagonal), meadow
/// everywhere.
fn tile() -> GrassTile {
    let (size, samples, origin) = (16.0f32, 17u32, Vec2::new(-8.0, -8.0));
    let spacing = size / (samples - 1) as f32;
    let mut heights = Vec::new();
    for r in 0..samples {
        for c in 0..samples {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(
                0.12 * p.x + 0.2 * (p.y * 0.4).sin() + 0.1 * (p.x * 0.9).sin() * (p.y * 0.7).cos(),
            );
        }
    }
    GrassTile {
        origin,
        size,
        samples,
        heights,
        coverage: vec![[255, 0, 0, 0]; (samples * samples) as usize],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::AntiDiagonal,
    }
}

/// The ground a contact measures its crush from, as the world's store finds it.
fn ground(t: &GrassTile) -> impl Fn(Vec2) -> Option<(f32, Vec2)> + '_ {
    move |p| {
        let inside = p.cmpge(t.origin).all() && p.cmplt(t.origin + Vec2::splat(t.size)).all();
        inside.then(|| {
            let n = t.normal_at(p);
            (t.height_at(p), Vec2::new(-n.x / n.y, -n.z / n.y))
        })
    }
}

const TEXELS: u32 = 32;
const EXTENT: f32 = 8.0;

fn view() -> GrassView {
    GrassView {
        trample_extent: EXTENT,
        trample_texels: TEXELS,
        ..GrassView::HIGH
    }
}

/// One frame of the sequence: the eye, the scene's time and the interactors.
struct Step {
    eye: Vec3,
    time: f32,
    interactors: Vec<GrassInteractor>,
}

/// A ball rolling up the slope along x through the meadow while the eye walks beside it (the
/// window moving on by texels), a body standing still for a while, something hovering above
/// the grass (no contact) and, after the ball has gone, a few seconds of recovery. Times are whole
/// age steps, so each frame's advance is its time step.
fn steps(t: &GrassTile) -> Vec<Step> {
    let ground = ground(t);
    let at =
        |x: f32, z: f32, above: f32| Vec3::new(x, ground(Vec2::new(x, z)).unwrap().0 + above, z);
    let mut out = Vec::new();
    for k in 0..16 {
        let x = -3.0 + 0.4 * k as f32;
        let mut interactors = vec![
            GrassInteractor::sphere(at(x, 0.5, 0.42), 0.45),
            GrassInteractor::sphere(at(-1.0, -2.0, 3.0), 0.5),
        ];
        if (4..10).contains(&k) {
            let feet = at(1.5, -1.5, 0.3);
            interactors.push(GrassInteractor::capsule(feet + Vec3::Y * 1.2, feet, 0.3));
        }
        out.push(Step {
            eye: at(-2.0 + 0.3 * k as f32, -2.5, 1.7),
            time: 10.0 + 0.125 * k as f32,
            interactors,
        });
    }
    for (k, dt) in [0.25f32, 1.0, 2.5].into_iter().enumerate() {
        let last = out.last().unwrap();
        out.push(Step {
            eye: last.eye + Vec3::X * 0.1 * k as f32,
            time: last.time + dt,
            interactors: Vec::new(),
        });
    }
    out
}

/// The reference's map after each step.
fn reference(t: &GrassTile, species: &[GrassSpecies], steps: &[Step]) -> Vec<TrampleField> {
    let tallest = species
        .iter()
        .map(|s| s.height[1] * (1.0 + 0.4 * s.clumping) * (1.0 + 0.5 * s.variation))
        .fold(0.0, f32::max);
    let mut field = TrampleField::new(TEXELS);
    let mut before: Option<f32> = None;
    let mut out = Vec::new();
    for s in steps {
        let window = TrampleWindow::around(s.eye, EXTENT, TEXELS);
        let contacts = trample_contacts(&s.interactors, ground(t), s.eye, &window, tallest);
        field.step(window, &contacts, before.map_or(0.0, |b| s.time - b));
        before = Some(s.time);
        out.push(field.clone());
    }
    out
}

fn scene(eye: Vec3, target: Vec3, time: f32) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.4, 0.5, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -0.6, 0.3).normalize(),
            color: Vec3::ONE,
            illuminance: 30_000.0,
            shadows: Some(SunShadows::single_cascade(30.0)),
        }),
        ambient: Ambient {
            color: Vec3::new(0.6, 0.7, 1.0),
            brightness: 800.0,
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

/// Texels of `gpu` and `reference` that differ by more than half-float rounding (2 units in the
/// last place of the larger), and the largest difference among the others.
fn mismatches(gpu: &[Vec4], reference: &[Vec4]) -> (usize, f32) {
    let mut bad = 0;
    let mut worst = 0.0f32;
    for (a, b) in gpu.iter().zip(reference) {
        let d = (*a - *b).abs();
        let tolerance = a.abs().max(b.abs()).max(Vec4::splat(0.25)) * (2.0 / 1024.0);
        if d.cmpgt(tolerance).any() {
            bad += 1;
        } else {
            worst = worst.max(d.max_element());
        }
    }
    (bad, worst)
}

#[test]
fn the_gpu_map_is_the_reference_map_frame_after_frame() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let t = tile();
    let species = [GrassSpecies::MEADOW];
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&species);
    world.add_grass_tile(&t);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 48);
    viewport.set_grass(Some(view()));
    let steps = steps(&t);
    let reference = reference(&t, &species, &steps);
    let mut touched = 0;
    for (k, (s, r)) in steps.iter().zip(&reference).enumerate() {
        world.set_grass_interactors(&s.interactors);
        let target = s.eye + Vec3::new(1.0, -1.2, 4.0);
        gpu.render(&mut viewport, &world, &scene(s.eye, target, s.time), &[])
            .unwrap();
        let (window, texels) = pollster::block_on(gpu.renderer().read_grass_trample(&viewport))
            .unwrap_or_else(|| panic!("step {k}: a trample map"));
        assert_eq!(Some(window), r.window(), "step {k}");
        let (bad, worst) = mismatches(&texels, r.texels());
        let fresh = r.texels().iter().filter(|v| v.w < 4.0).count();
        touched = touched.max(fresh);
        // A texel on an interactor's edge may fall in or out by a rounding: a few per frame.
        assert!(
            bad <= 4,
            "step {k}: {bad} texels differ (worst kept {worst})"
        );
        assert!(worst < 0.02, "step {k}: {worst}");
    }
    assert!(touched > 60, "{touched} texels trampled");
    // Long after the last touch, past every species' recovery, the map is gone: the blades
    // read none and cost nothing.
    world.set_grass_interactors(&[]);
    let last = steps.last().unwrap();
    gpu.render(
        &mut viewport,
        &world,
        &scene(
            last.eye,
            Vec3::ZERO,
            last.time + GrassSpecies::MEADOW.recovery,
        ),
        &[],
    )
    .unwrap();
    assert!(pollster::block_on(gpu.renderer().read_grass_trample(&viewport)).is_none());
}

/// The cross-port reference: the sequence and the reference's map after its frames, sparse
/// (texels not at rest). Written with `GRASS_FIXTURE=write`; otherwise the committed file must
/// still be what the reference keeps. `packages/three-lighting/grass-trample.test.js` stamps the
/// same frames on WebGL 2.
#[test]
fn the_reference_fixture_matches_the_map() {
    let t = tile();
    let species = [GrassSpecies::MEADOW];
    let steps = steps(&t);
    let reference = reference(&t, &species, &steps);
    let r = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
    let v3 = |v: Vec3| [r(v.x), r(v.y), r(v.z)];
    let frames: Vec<Value> = steps
        .iter()
        .zip(&reference)
        .map(|(s, field)| {
            let window = field.window().unwrap();
            let texels: Vec<Value> = (0..TEXELS * TEXELS)
                .filter_map(|k| {
                    let slot = UVec2::new(k % TEXELS, k / TEXELS);
                    let v = field.texel(slot);
                    (v != TRAMPLE_REST).then(|| json!([slot.x, slot.y, v.x, v.y, v.z, v.w]))
                })
                .collect();
            json!({
                "eye": v3(s.eye),
                "time": s.time,
                "interactors": s.interactors.iter().map(|i| json!({
                    "start": v3(i.start), "end": v3(i.end), "radius": r(i.radius),
                })).collect::<Vec<_>>(),
                "origin": [window.origin.x, window.origin.y],
                "texels": texels,
            })
        })
        .collect();
    let fixture = json!({
        "tile": {
            "origin": [t.origin.x, t.origin.y],
            "size": t.size,
            "samples": t.samples,
            "heights": t.heights.iter().map(|&h| r(h)).collect::<Vec<_>>(),
            "coverage": t.coverage.iter().flatten().collect::<Vec<_>>(),
            "split": "antiDiagonal",
        },
        "species": species.iter().map(|s| json!({
            "height": [r(s.height[0]), r(s.height[1])], "recovery": r(s.recovery),
            "trailTint": v3(s.trail_tint),
        })).collect::<Vec<_>>(),
        "view": { "trampleExtent": EXTENT, "trampleTexels": TEXELS },
        "frames": frames,
    });
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grass/trample.json");
    if std::env::var("GRASS_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&fixture).unwrap() + "\n").unwrap();
    }
    let committed: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).expect(
        "tests/fixtures/grass/trample.json (GRASS_FIXTURE=write cargo test --test grass_trample)",
    );
    assert_eq!(committed, fixture);
    let last = &fixture["frames"][15]["texels"];
    assert!(last.as_array().unwrap().len() > 60);
}

/// Grass around a ball rolling through it, close up from above and beside.
struct Meadow {
    gpu: Headless,
    world: World,
    viewport: Viewport,
    instances: [Instance; 1],
}

impl Meadow {
    fn new(species: &[GrassSpecies]) -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(32.0))));
        let soil = world.add_material(&StandardMaterial::color(Vec3::new(0.12, 0.09, 0.05)));
        let mut flat = tile();
        flat.heights.fill(0.0);
        world.set_grass_species(species);
        world.add_grass_tile(&flat);
        let mut viewport = Viewport::new(gpu.renderer(), 128, 96);
        viewport.set_grass(Some(view()));
        viewport.set_wind(None);
        let instances = [Instance {
            mesh: ground,
            material: soil,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        }];
        Self {
            gpu,
            world,
            viewport,
            instances,
        }
    }

    fn frame(&mut self, time: f32) -> Vec<u8> {
        let s = scene(Vec3::new(-3.0, 2.2, -2.0), Vec3::new(0.0, 0.0, 0.5), time);
        self.gpu
            .render(&mut self.viewport, &self.world, &s, &self.instances)
            .unwrap()
            .rgba
    }

    /// The ball rolling along x at z = 0.5 from `time` for a second, 8 frames.
    fn roll(&mut self, time: f32) -> Vec<u8> {
        let mut last = Vec::new();
        for k in 0..8 {
            let ball = GrassInteractor::sphere(Vec3::new(-2.0 + 0.5 * k as f32, 0.3, 0.5), 0.35);
            self.world.set_grass_interactors(&[ball]);
            last = self.frame(time + 0.125 * k as f32);
        }
        self.world.set_grass_interactors(&[]);
        last
    }

    fn trampled(&self) -> bool {
        pollster::block_on(self.gpu.renderer().read_grass_trample(&self.viewport)).is_some()
    }
}

fn changed(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.abs_diff(**y) > 8).count()
}

#[test]
fn a_ball_leaves_a_trail_that_recovers_to_the_untouched_frame() {
    let mut m = Meadow::new(&[GrassSpecies::MEADOW, GrassSpecies::SHORT]);
    let untouched = m.frame(1.0);
    assert!(!m.trampled());
    // Something above the grass touches nothing: no map, the same frame.
    m.world
        .set_grass_interactors(&[GrassInteractor::sphere(Vec3::new(0.0, 3.0, 0.5), 0.5)]);
    assert_eq!(m.frame(1.0), untouched);
    assert!(!m.trampled());
    let rolled = m.roll(1.0);
    assert!(m.trampled());
    let trail = changed(&rolled, &untouched);
    assert!(trail > 600, "{trail} channels show the trail");
    // Two seconds on, half way through the meadow's recovery: rising, not yet up.
    let rising = m.frame(4.0);
    let left = changed(&rising, &untouched);
    assert!(
        left > 100 && left < trail,
        "{left} of {trail} channels still down"
    );
    // Past every species' recovery: the map is gone and the frame is the untouched one.
    let up = m.frame(2.0 + GrassSpecies::MEADOW.recovery + 0.5);
    assert!(!m.trampled());
    assert_eq!(up, untouched);
}

#[test]
fn recovered_blades_draw_as_untouched_while_the_map_lives() {
    // A dry species with a long recovery keeps the map, though only the meadow grows here.
    let mut m = Meadow::new(&[GrassSpecies::MEADOW, GrassSpecies::TALL_DRY]);
    let untouched = m.frame(1.0);
    m.roll(1.0);
    let up = m.frame(2.0 + GrassSpecies::MEADOW.recovery + 0.5);
    assert!(m.trampled());
    assert_eq!(up, untouched);
}

#[test]
fn trampled_blades_have_motion_vectors_under_temporal_anti_aliasing() {
    let mut m = Meadow::new(&[GrassSpecies::MEADOW]);
    m.viewport
        .set_temporal_anti_aliasing(m.gpu.renderer(), Some(TemporalAntiAliasing::DEFAULT));
    let untouched = m.frame(1.0);
    let rolled = m.roll(1.0);
    assert!(changed(&rolled, &untouched) > 1_000);
}

/// The blades bind their trample group in the clustered light assignment's group 3: blended draws
/// after them (glass, water) find their clusters bound again, with a map and without, under both
/// light assignments.
#[test]
fn blended_draws_after_the_grass_keep_their_lights() {
    let mut m = Meadow::new(&[GrassSpecies::MEADOW]);
    let pane = m
        .world
        .add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(1.5, 1.0, 0.05))));
    let glass = m.world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        base_color: Vec4::new(0.3, 0.5, 0.9, 0.5),
        ..StandardMaterial::default()
    });
    let pane = Instance {
        mesh: pane,
        material: glass,
        world_from_local: Mat4::from_translation(Vec3::new(-0.5, 0.6, 0.5)),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut s = scene(Vec3::new(-3.0, 2.2, -2.0), Vec3::new(0.0, 0.0, 0.5), 1.0);
    for assignment in [
        LightAssignment::Clustered(ClusterConfig::default()),
        LightAssignment::PerFragment,
    ] {
        m.viewport
            .set_light_assignment(m.gpu.renderer(), assignment)
            .unwrap();
        let instances = [m.instances[0], pane];
        // A minute on: the last assignment's trail has recovered and its map is gone.
        s.time += 60.0;
        m.world.set_grass_interactors(&[]);
        let plain = m
            .gpu
            .render(&mut m.viewport, &m.world, &s, &instances)
            .unwrap()
            .rgba;
        m.world
            .set_grass_interactors(&[GrassInteractor::sphere(Vec3::new(0.0, 0.3, -0.5), 0.35)]);
        let trampled = m
            .gpu
            .render(&mut m.viewport, &m.world, &s, &instances)
            .unwrap()
            .rgba;
        assert!(m.trampled(), "{assignment:?}");
        assert!(changed(&trampled, &plain) > 30, "{assignment:?}");
        // The pane draws over the grass either way.
        assert!(changed(&plain, &m.frame(s.time)) > 1_000, "{assignment:?}");
    }
}
