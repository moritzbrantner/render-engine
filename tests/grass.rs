//! Procedural grass (#298): the GPU placement keeps the blades the CPU reference keeps, under
//! both light assignments the blades draw and move with the wind, and a world without grass
//! renders exactly as before. The CPU reference's blades for a fixed tile and eye are committed in
//! `tests/fixtures/grass/place.json`, which three-lighting's port checks its own against (#304).

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    grass::*,
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{ClusterConfig, LightAssignment, Viewport},
    scene::*,
    wind::Wind,
    world::*,
};

/// A 32 m tile of gently rolling ground: a clearing of `MEADOW` in the middle filled with
/// `SHORT`. `twist` adds a cross term, so the lattice cells twist and their split matters.
fn tile(origin: Vec2, split: TileSplit, twist: f32) -> GrassTile {
    let (size, samples) = (32.0, 33);
    let spacing = size / (samples - 1) as f32;
    let mut heights = Vec::new();
    let mut coverage = Vec::new();
    for r in 0..samples {
        for c in 0..samples {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(
                0.4 * (p.x * 0.13).sin()
                    + 0.3 * (p.y * 0.09).cos()
                    + twist * (p.x * 0.5).sin() * (p.y * 0.5).sin(),
            );
            let d = (p - origin - Vec2::splat(16.0)).length();
            let open = ((d - 5.0) / 5.0).clamp(0.0, 1.0);
            coverage.push([(open * 255.0) as u8, ((1.0 - open) * 200.0) as u8, 0, 0]);
        }
    }
    GrassTile {
        origin,
        size,
        samples,
        heights,
        coverage,
        split,
    }
}

fn scene(eye: Vec3, target: Vec3, time: f32) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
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
            shadows: Some(SunShadows::single_cascade(60.0)),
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

const SPECIES: [GrassSpecies; 2] = [GrassSpecies::MEADOW, GrassSpecies::SHORT];

#[test]
fn the_gpu_keeps_the_blades_the_reference_keeps() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&SPECIES);
    let origin = Vec2::new(-16.0, -16.0);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    // Full density everywhere (level 0 only) from above, then the default view's thinning
    // (every level) from farther off and lower; the whole tile is in view each time. Then
    // full density again on twisted ground split along the other diagonal (#308).
    let full = GrassView {
        near: 200.0,
        distance: 400.0,
        max_blades: 1_000_000,
        ..GrassView::HIGH
    };
    let above = Vec3::new(0.0, 60.0, 0.01);
    let twisted = tile(origin, TileSplit::AntiDiagonal, 0.5);
    // The split matters there: the other diagonal moves most roots by more than a millimetre.
    let other = place(
        &GrassTile {
            split: TileSplit::MainDiagonal,
            ..twisted.clone()
        },
        &SPECIES,
        &full,
        above,
    );
    let moved = place(&twisted, &SPECIES, &full, above)
        .iter()
        .zip(&other)
        .filter(|(a, b)| (a.root.y - b.root.y).abs() > 2e-3)
        .count();
    assert!(
        moved * 2 > other.len(),
        "{moved} of {} roots move",
        other.len()
    );
    let cases = [
        (full, above, tile(origin, TileSplit::MainDiagonal, 0.0)),
        (
            GrassView::HIGH,
            Vec3::new(-58.0, 26.0, 0.0),
            tile(origin, TileSplit::MainDiagonal, 0.0),
        ),
        (full, above, twisted),
    ];
    for (view, eye, t) in cases {
        let id = world.add_grass_tile(&t);
        check(&gpu, &mut viewport, &world, view, eye, &[&t]);
        world.remove_grass_tile(id);
    }
    // Tiles of different samples in one world (#308), one in the words a removed one freed:
    // a 33-sample tile, one far out of view, the first removed, then two 17-sample tiles.
    let coarse = |origin| GrassTile {
        samples: 17,
        ..resample(&tile(origin, TileSplit::AntiDiagonal, 0.5), 17)
    };
    let gone = world.add_grass_tile(&tile(origin, TileSplit::MainDiagonal, 0.0));
    world.add_grass_tile(&tile(Vec2::splat(600.0), TileSplit::MainDiagonal, 0.0));
    world.remove_grass_tile(gone);
    let (left, right) = (
        coarse(Vec2::new(-32.0, -16.0)),
        coarse(Vec2::new(0.0, -16.0)),
    );
    world.add_grass_tile(&left);
    world.add_grass_tile(&right);
    let wide = Vec3::new(0.0, 80.0, 0.01);
    let both = GrassView {
        max_blades: 2_000_000,
        ..full
    };
    check(&gpu, &mut viewport, &world, both, wide, &[&left, &right]);
}

/// `tile` sampled at `samples` per side over the same square.
fn resample(t: &GrassTile, samples: u32) -> GrassTile {
    let spacing = t.size / (samples - 1) as f32;
    let at = |c: u32, r: u32| t.origin + Vec2::new(c as f32, r as f32) * spacing;
    let points: Vec<Vec2> = (0..samples)
        .flat_map(|r| (0..samples).map(move |c| (c, r)))
        .map(|(c, r)| at(c, r))
        .collect();
    GrassTile {
        samples,
        heights: points.iter().map(|&p| t.height_at(p)).collect(),
        coverage: points
            .iter()
            .map(|&p| {
                (t.coverage_at(p) * 255.0)
                    .round()
                    .to_array()
                    .map(|v| v as u8)
            })
            .collect(),
        ..t.clone()
    }
}

/// Renders `world` (holding `tiles` in view) from `eye` and checks the GPU kept the blades the
/// reference keeps.
fn check(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &World,
    view: GrassView,
    eye: Vec3,
    tiles: &[&GrassTile],
) {
    {
        viewport.set_grass(Some(view));
        gpu.render(viewport, world, &scene(eye, Vec3::ZERO, 0.0), &[])
            .unwrap();
        let reference: Vec<Blade> = tiles
            .iter()
            .flat_map(|t| place(t, &SPECIES, &view, eye))
            .collect();
        let blades = pollster::block_on(gpu.renderer().read_grass_blades(viewport)).unwrap();
        let work = viewport.grass_work();
        assert_eq!(work.tiles as usize, tiles.len());
        // Every reference blade has a GPU blade at its root, drawn at its height (stored as
        // f16); f32 rounding may move a blade across its threshold, so allow a few per mille.
        let key = |p: Vec3| p.to_array().map(|v| (v * 1000.0).round() as i64);
        let gpu_blades: std::collections::HashMap<[i64; 3], f32> =
            blades.iter().map(|b| (key(b.truncate()), b.w)).collect();
        let find = |p: Vec3| {
            let k = key(p);
            let mut near = vec![k];
            for axis in 0..3 {
                for d in [-1, 1] {
                    let mut n = k;
                    n[axis] += d;
                    near.push(n);
                }
            }
            near.iter().find_map(|n| gpu_blades.get(n).copied())
        };
        let mut missing = 0;
        let mut wrong_height = 0;
        for b in &reference {
            match find(b.root) {
                None => missing += 1,
                Some(h) if (h - b.drawn_height).abs() > 2e-3 * b.drawn_height + 1e-4 => {
                    wrong_height += 1
                }
                Some(_) => {}
            }
        }
        let (n, m) = (reference.len(), blades.len());
        assert!(n > 5_000, "{n} reference blades");
        assert!(
            missing * 1000 <= n * 3
                && wrong_height * 1000 <= n * 3
                && n.abs_diff(m) * 1000 <= n * 3,
            "{:?} {view:?}: reference {n}, gpu {m}, missing {missing}, wrong height {wrong_height}",
            tiles
                .iter()
                .map(|t| (t.samples, t.split))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn grass_draws_and_moves_with_the_wind_under_both_light_assignments() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(64.0))));
    let soil = world.add_material(&StandardMaterial::color(Vec3::new(0.12, 0.09, 0.05)));
    let instances = [Instance {
        mesh: ground,
        material: soil,
        world_from_local: Mat4::from_translation(Vec3::new(0.0, -0.8, 0.0)),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let mut viewport = Viewport::new(gpu.renderer(), 96, 64);
    let eye = Vec3::new(-14.0, 2.0, 0.0);
    let look = Vec3::new(4.0, 0.0, 0.0);
    let bare = gpu
        .render(&mut viewport, &world, &scene(eye, look, 1.0), &instances)
        .unwrap()
        .rgba;
    world.set_grass_species(&SPECIES);
    world.add_grass_tile(&tile(Vec2::new(-16.0, -16.0), TileSplit::MainDiagonal, 0.0));
    for assignment in [
        LightAssignment::PerFragment,
        LightAssignment::Clustered(ClusterConfig::default()),
    ] {
        viewport
            .set_light_assignment(gpu.renderer(), assignment)
            .unwrap();
        viewport.set_wind(None);
        let grassy = gpu
            .render(&mut viewport, &world, &scene(eye, look, 1.0), &instances)
            .unwrap()
            .rgba;
        let changed = grassy
            .iter()
            .zip(&bare)
            .filter(|(a, b)| a.abs_diff(**b) > 8)
            .count();
        assert!(
            changed > 4_000,
            "{assignment:?}: {changed} channels show grass"
        );
        assert!(viewport.pass_labels().contains(&"grass"));
        // Still air at another time: the same frame. In the wind: the blades move.
        let later = gpu
            .render(&mut viewport, &world, &scene(eye, look, 2.0), &instances)
            .unwrap()
            .rgba;
        assert_eq!(later, grassy, "{assignment:?}");
        viewport.set_wind(Some(Wind {
            strength: 1.0,
            ..Wind::default()
        }));
        let a = gpu
            .render(&mut viewport, &world, &scene(eye, look, 1.0), &instances)
            .unwrap()
            .rgba;
        let b = gpu
            .render(&mut viewport, &world, &scene(eye, look, 2.0), &instances)
            .unwrap()
            .rgba;
        let moved = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.abs_diff(**y) > 8)
            .count();
        assert!(moved > 500, "{assignment:?}: {moved} channels moved");
    }
}

#[test]
fn a_world_without_grass_renders_as_before() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let grey = world.add_material(&StandardMaterial::color(Vec3::splat(0.4)));
    let instances = [Instance {
        mesh: ground,
        material: grey,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let s = scene(Vec3::new(-8.0, 3.0, 0.0), Vec3::ZERO, 0.0);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    viewport.set_grass(None);
    let without = gpu
        .render(&mut viewport, &world, &s, &instances)
        .unwrap()
        .rgba;
    let labels = viewport.pass_labels();
    viewport.set_grass(Some(GrassView::HIGH));
    // Species alone grow nothing: no tile.
    world.set_grass_species(&SPECIES);
    let with = gpu
        .render(&mut viewport, &world, &s, &instances)
        .unwrap()
        .rgba;
    assert_eq!(with, without);
    assert_eq!(viewport.pass_labels(), labels);
    assert!(!labels.iter().any(|l| l.contains("grass")));
}

/// The cross-port reference (#304): `grass::place`'s blades for a 16 m tile of two thinned
/// species, seen from beside it under a view whose falloff and far fade both cross it. Written
/// with `GRASS_FIXTURE=write`; otherwise the committed file must still be what `place` keeps.
/// `packages/three-lighting/grass.test.js` places the same blades in JavaScript.
#[test]
fn the_reference_fixture_matches_the_placement() {
    use serde_json::{Value, json};
    let (size, samples, origin) = (16.0f32, 17u32, Vec2::new(-8.0, -8.0));
    let spacing = size / (samples - 1) as f32;
    let mut heights = Vec::new();
    let mut coverage = Vec::new();
    for r in 0..samples {
        for c in 0..samples {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            // Twisted cells split along the anti-diagonal (#308): the port must follow the split.
            heights.push(
                0.35 * (p.x * 0.21).sin()
                    + 0.25 * (p.y * 0.17).cos()
                    + 0.02 * p.x
                    + 0.3 * (p.x * 0.9).sin() * (p.y * 0.8).sin(),
            );
            // Meadow around a clearing of short grass, with an empty corner.
            let d = (p - Vec2::new(1.0, -1.0)).length();
            let open = ((d - 2.5) / 3.0).clamp(0.0, 1.0);
            let empty = p.x > 5.0 && p.y > 5.0;
            let meadow = if empty { 0.0 } else { open * 255.0 };
            coverage.push([meadow as u8, ((1.0 - open) * 220.0) as u8, 0, 0]);
        }
    }
    let tile = GrassTile {
        origin,
        size,
        samples,
        heights,
        coverage,
        split: TileSplit::AntiDiagonal,
    };
    let species = [
        GrassSpecies {
            density: 60.0,
            ..GrassSpecies::MEADOW
        },
        GrassSpecies {
            density: 90.0,
            ..GrassSpecies::SHORT
        },
    ];
    let view = GrassView {
        distance: 24.0,
        near: 3.0,
        density: 0.85,
        lod_distance: 10.0,
        max_blades: 100_000,
    };
    let eye = Vec3::new(-13.0, 1.7, 2.0);
    let blades = place(&tile, &species, &view, eye);
    let r = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
    let rgb = |v: Vec3| [r(v.x), r(v.y), r(v.z)];
    let fixture = json!({
        "tile": {
            "origin": [tile.origin.x, tile.origin.y],
            "size": tile.size,
            "samples": tile.samples,
            "heights": tile.heights.iter().map(|&h| r(h)).collect::<Vec<_>>(),
            "coverage": tile.coverage.iter().flatten().collect::<Vec<_>>(),
            "split": "antiDiagonal",
        },
        "species": species.iter().map(|s| json!({
            "density": s.density, "height": [r(s.height[0]), r(s.height[1])], "width": r(s.width),
            "curvature": r(s.curvature), "lean": r(s.lean), "clumpSize": r(s.clump_size),
            "clumping": r(s.clumping), "rootColor": rgb(s.root_color), "tipColor": rgb(s.tip_color),
            "dryColor": rgb(s.dry_color), "dryness": r(s.dryness), "variation": r(s.variation),
            "perceptualRoughness": r(s.perceptual_roughness), "translucency": r(s.translucency),
            "rootOcclusion": r(s.root_occlusion), "stiffness": r(s.stiffness),
            "edgeNoise": r(s.edge_noise), "broadBlades": r(s.broad_blades),
        })).collect::<Vec<_>>(),
        "view": {
            "distance": view.distance, "near": view.near, "density": r(view.density),
            "lodDistance": view.lod_distance, "maxBlades": view.max_blades,
        },
        "eye": [r(eye.x), r(eye.y), r(eye.z)],
        "blades": blades.iter().map(|b| json!([
            b.species, b.cell.x, b.cell.y, r(b.root.x), r(b.root.y), r(b.root.z), r(b.rank),
            r(b.threshold), r(b.height), r(b.drawn_height), r(b.facing.x), r(b.facing.y),
            r(b.lean), r(b.tone), r(b.blade_value), r(b.dryness), r(b.cover), r(b.canopy_top),
            r(b.clump_edge),
        ])).collect::<Vec<_>>(),
    });
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grass/place.json");
    if std::env::var("GRASS_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&fixture).unwrap() + "\n").unwrap();
    }
    let committed: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap())
        .expect("tests/fixtures/grass/place.json (GRASS_FIXTURE=write cargo test --test grass)");
    let (a, b) = (&committed["blades"], &fixture["blades"]);
    assert!(
        (500..5_000).contains(&b.as_array().unwrap().len()),
        "{} blades",
        b.as_array().unwrap().len()
    );
    assert_eq!(a.as_array().unwrap().len(), b.as_array().unwrap().len());
    let close = |x: &Value, y: &Value| {
        let (x, y) = (x.as_array().unwrap(), y.as_array().unwrap());
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(p, q)| (p.as_f64().unwrap() - q.as_f64().unwrap()).abs() < 1e-5)
    };
    for (x, y) in a.as_array().unwrap().iter().zip(b.as_array().unwrap()) {
        assert!(close(x, y), "committed {x} placed {y}");
    }
    for key in ["species", "view", "eye"] {
        assert_eq!(committed[key], fixture[key], "{key}");
    }
    assert!(close(
        &committed["tile"]["heights"],
        &fixture["tile"]["heights"]
    ));
    assert_eq!(committed["tile"]["coverage"], fixture["tile"]["coverage"]);
    assert_eq!(committed["tile"]["split"], fixture["tile"]["split"]);
}
