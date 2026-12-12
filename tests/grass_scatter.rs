//! The grass scatter (#368): the GPU placement keeps the plants the CPU reference keeps, at
//! their placements, levels and fades; the plants draw through their kit materials and hold
//! still from frame to frame (temporal anti-aliasing's jitter included); over the capacity they
//! thin evenly; and grass without scatter coverage renders exactly as before.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    grass::*,
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{Msaa, ScatterRow, TemporalAntiAliasing, Viewport},
    scene::*,
    wind::Wind,
    world::*,
};

/// A 32 m tile of rolling ground: meadow grass but for a clearing, scatter channel 0 rising
/// across x, channel 1 a band along x, channel 2 the clearing.
fn tile(origin: Vec2, scatter: bool) -> GrassTile {
    let size = 32.0;
    let samples = 33;
    let mut heights = Vec::new();
    let mut coverage = Vec::new();
    let mut channels = Vec::new();
    for r in 0..samples {
        for c in 0..samples {
            let p = origin + Vec2::new(c as f32, r as f32);
            heights.push(0.5 * (p.x * 0.13).sin() + 0.3 * (p.y * 0.09).cos());
            let d = (p - origin - Vec2::splat(16.0)).length();
            let open = ((d - 5.0) / 5.0).clamp(0.0, 1.0);
            coverage.push([(open * 255.0) as u8, 0, 0, 0]);
            let rising = ((p.x - origin.x) / size).clamp(0.0, 1.0);
            let band = (1.0 - ((p.y - origin.y - 22.0).abs() / 5.0)).clamp(0.0, 1.0);
            channels.push([
                (rising * 255.0) as u8,
                (band * 230.0) as u8,
                ((1.0 - open) * 200.0) as u8,
                0,
            ]);
        }
    }
    GrassTile {
        origin,
        size,
        samples,
        heights,
        coverage,
        scatter: if scatter { channels } else { Vec::new() },
        split: TileSplit::MainDiagonal,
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

const GRASS: [GrassSpecies; 1] = [GrassSpecies::MEADOW];

/// Three species of small meshes: masked "flowers" (two levels, the first of two parts, one with
/// tangents) gathering in the meadow's lush clumps, opaque "stones" (two levels) and
/// alpha-to-coverage "ferns" (one level) in the wind.
fn species(world: &mut World) -> Vec<ScatterSpecies> {
    let mut card = MeshData::shape(Shape::Plane(Vec2::new(0.5, 0.4)));
    card.uvs = card
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) + 0.5)
        .collect();
    card.generate_tangents().expect("a plane has UVs");
    let card = world.add_mesh(&card);
    let stem = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.03, 0.4, 0.03))));
    let small = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.2, 0.2, 0.2))));
    let stone = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 0.25,
        sectors: 8,
        stacks: 6,
    }));
    let pebble = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.3, 0.15, 0.3))));
    let petals = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: true,
        ..StandardMaterial::color(Vec3::new(0.8, 0.7, 0.1))
    });
    let green = world.add_material(&StandardMaterial::color(Vec3::new(0.1, 0.3, 0.05)));
    let grey = world.add_material(&StandardMaterial::color(Vec3::splat(0.35)));
    let fronds = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::AlphaToCoverage,
        double_sided: true,
        wind: Some(render_engine::wind::FoliageWind::grass(0.4)),
        ..StandardMaterial::color(Vec3::new(0.05, 0.25, 0.04))
    });
    vec![
        ScatterSpecies {
            coverage: 0.7,
            ..ScatterSpecies::flowers(
                vec![
                    ScatterLevel {
                        parts: vec![(card, petals), (stem, green)],
                        distance: 14.0,
                    },
                    ScatterLevel {
                        parts: vec![(small, petals)],
                        distance: 40.0,
                    },
                ],
                4.0,
            )
        },
        ScatterSpecies {
            channel: 2,
            ..ScatterSpecies::stones(
                vec![
                    ScatterLevel {
                        parts: vec![(stone, grey)],
                        distance: 25.0,
                    },
                    ScatterLevel {
                        parts: vec![(pebble, grey)],
                        distance: 70.0,
                    },
                ],
                3.0,
            )
        },
        ScatterSpecies {
            channel: 1,
            ..ScatterSpecies::ferns(
                vec![ScatterLevel {
                    parts: vec![(stem, fronds)],
                    distance: 60.0,
                }],
                3.0,
            )
        },
    ]
}

/// The rows the reference's plants draw: per plant, per level it draws and part, its list, model
/// matrix and fade.
fn reference_rows(plants: &[Plant], species: &[ScatterSpecies]) -> Vec<(u32, Mat4, f32)> {
    let first_lists: Vec<Vec<u32>> = {
        let mut next = 0u32;
        species
            .iter()
            .map(|s| {
                s.levels
                    .iter()
                    .map(|l| {
                        let first = next;
                        next += l.parts.len() as u32;
                        first
                    })
                    .collect()
            })
            .collect()
    };
    let mut rows = Vec::new();
    for p in plants {
        let s = &species[p.species as usize];
        for (level, fade) in p.draws() {
            let first = first_lists[p.species as usize][level as usize];
            for part in 0..s.levels[level as usize].parts.len() as u32 {
                rows.push((first + part, p.world_from_local, fade));
            }
        }
    }
    rows
}

/// `Appearance::fade_bits`' value.
fn fade_of(bits: u16) -> f32 {
    (i32::from(bits) - 32_768) as f32 / 32_767.0
}

/// Checks the GPU wrote the reference's rows: each reference row has a GPU row of its list at its
/// origin with its model matrix and fade; f32 rounding may move a plant across its threshold or
/// a level's switch, so allow a few per mille.
fn assert_matches(reference: &[(u32, Mat4, f32)], rows: &[ScatterRow], what: &str) {
    let key = |list: u32, m: &Mat4| {
        let p = m
            .w_axis
            .truncate()
            .to_array()
            .map(|v| (v * 1000.0).round() as i64);
        (list, p)
    };
    let gpu: std::collections::HashMap<_, &ScatterRow> = rows
        .iter()
        .map(|r| (key(r.list, &r.world_from_local), r))
        .collect();
    let find = |list: u32, m: &Mat4| {
        let (l, k) = key(list, m);
        let mut near = vec![k];
        for axis in 0..3 {
            for d in [-1, 1] {
                let mut n = k;
                n[axis] += d;
                near.push(n);
            }
        }
        near.iter().find_map(|n| gpu.get(&(l, *n)).copied())
    };
    let (mut missing, mut wrong) = (0, 0);
    for (list, m, fade) in reference {
        match find(*list, m) {
            None => missing += 1,
            Some(r) => {
                let off = (r.world_from_local - *m)
                    .to_cols_array()
                    .iter()
                    .fold(0f32, |a, v| a.max(v.abs()));
                if off > 2e-4 || (fade_of(r.fade_bits) - fade).abs() > 2e-3 {
                    wrong += 1;
                }
            }
        }
    }
    let (n, m) = (reference.len(), rows.len());
    eprintln!("{what}: reference {n}, gpu {m}, missing {missing}, wrong {wrong}");
    assert!(
        missing * 1000 <= n * 3 + 1
            && wrong * 1000 <= n * 3 + 1
            && n.abs_diff(m) * 1000 <= n * 3 + 1,
        "{what}: reference {n}, gpu {m}, missing {missing}, wrong {wrong}"
    );
}

fn world_with_scatter(gpu: &Headless, scatter: bool) -> (World, Vec<ScatterSpecies>) {
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&GRASS);
    let s = species(&mut world);
    world.set_grass_scatter(&s);
    world.add_grass_tile(&tile(Vec2::splat(-16.0), scatter));
    (world, s)
}

#[test]
fn the_gpu_keeps_the_plants_the_reference_keeps() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let (world, species) = world_with_scatter(&gpu, true);
    let t = tile(Vec2::splat(-16.0), true);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    // From above (every plant near, the whole tile in view), then from beside it at the default
    // view: the distance's thinning, the dither fades and the levels' cross-fades.
    for (eye, target, view, what) in [
        (
            Vec3::new(0.0, 40.0, 0.01),
            Vec3::ZERO,
            GrassView {
                distance: 200.0,
                ..GrassView::HIGH
            },
            "above",
        ),
        (
            Vec3::new(-22.0, 3.0, 2.0),
            Vec3::new(0.0, 0.0, 0.0),
            GrassView::MEDIUM,
            "beside",
        ),
    ] {
        viewport.set_grass(Some(view));
        gpu.render(&mut viewport, &world, &scene(eye, target, 0.0), &[])
            .unwrap();
        let mut plants = scatter(&t, &GRASS, &species, &view, eye);
        if what == "beside" {
            // The frustum (50° wide from 30 m off) holds the tile: no plant culled.
            plants.retain(|p| {
                let at = p.world_from_local.w_axis.truncate();
                (at - eye).normalize().dot((target - eye).normalize()) > 0.95
            });
        }
        let reference = reference_rows(&plants, &species);
        let rows = pollster::block_on(gpu.renderer().read_grass_scatter_rows(&viewport)).unwrap();
        let counts = pollster::block_on(gpu.renderer().read_grass_scatter(&viewport)).unwrap();
        assert_eq!(counts.share, 1.0, "{what}");
        assert_eq!(counts.rows as usize, rows.len(), "{what}");
        assert!(
            reference.len() > 500,
            "{what}: {} reference rows",
            reference.len()
        );
        // Every list draws something: both species' levels, both parts.
        if what == "beside" {
            assert!(
                counts.lists.iter().all(|&n| n > 0),
                "{what}: {:?}",
                counts.lists
            );
            assert!(reference.iter().any(|r| r.2 < 0.0), "{what}: no cross-fade");
            assert!(
                reference.iter().any(|r| r.2 > 0.0 && r.2 < 1.0),
                "{what}: no fade"
            );
        }
        let gpu_rows: Vec<ScatterRow> = if what == "beside" {
            rows.into_iter()
                .filter(|r| {
                    let p = r.world_from_local.w_axis.truncate();
                    (p - eye).normalize().dot((target - eye).normalize()) > 0.95
                })
                .collect()
        } else {
            rows
        };
        assert_matches(&reference, &gpu_rows, what);
    }
}

#[test]
fn plants_draw_hold_still_and_take_temporal_anti_aliasing() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let (world, _) = world_with_scatter(&gpu, true);
    let (bare_world, _) = world_with_scatter(&gpu, false);
    let mut viewport = Viewport::new(gpu.renderer(), 96, 64);
    let (eye, look) = (Vec3::new(-14.0, 2.5, 0.0), Vec3::new(4.0, 0.0, 0.0));
    let s = scene(eye, look, 1.0);
    let bare = gpu
        .render(&mut viewport, &bare_world, &s, &[])
        .unwrap()
        .rgba;
    let a = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
    let changed = a
        .iter()
        .zip(&bare)
        .filter(|(x, y)| x.abs_diff(**y) > 8)
        .count();
    assert!(changed > 1_000, "{changed} channels show plants");
    // The same plants every frame: byte-identical in still air.
    let b = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
    assert!(a == b, "the same frame twice");
    // In the wind the ferns move.
    viewport.set_wind(Some(Wind {
        strength: 1.0,
        ..Wind::default()
    }));
    let w1 = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
    let w2 = gpu
        .render(&mut viewport, &world, &scene(eye, look, 2.0), &[])
        .unwrap()
        .rgba;
    let moved = w1
        .iter()
        .zip(&w2)
        .filter(|(x, y)| x.abs_diff(**y) > 8)
        .count();
    assert!(moved > 100, "{moved} channels moved in the wind");
    viewport.set_wind(None);
    // Under temporal anti-aliasing (#356) the plants write their motion, and a still view keeps
    // the same plants however the frustum jitters: only plants at the frame's edges, wholly
    // outside one jittered frustum or another, come and go.
    let renderer = gpu.renderer();
    viewport.set_msaa(renderer, Msaa::Off);
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    let forward = (look - eye).normalize();
    let mut kept = Vec::new();
    for _ in 0..6 {
        gpu.render(&mut viewport, &world, &s, &[]).unwrap();
        let counts = pollster::block_on(renderer.read_grass_scatter(&viewport)).unwrap();
        assert_eq!(counts.share, 1.0);
        let rows = pollster::block_on(renderer.read_grass_scatter_rows(&viewport)).unwrap();
        let mut inside: Vec<_> = rows
            .iter()
            .filter(|r| {
                let p = r.world_from_local.w_axis.truncate();
                (p - eye).normalize().dot(forward) > 0.95
            })
            .map(|r| {
                (
                    r.list,
                    r.fade_bits,
                    r.world_from_local.to_cols_array().map(f32::to_bits),
                )
            })
            .collect();
        inside.sort_unstable();
        kept.push(inside);
    }
    assert!(kept[0].len() > 100, "{}", kept[0].len());
    assert!(kept.windows(2).all(|w| w[0] == w[1]));
}

/// Equal scatter serials and content ticks in two worlds may refer to different mesh ranges.
#[test]
fn reused_scatter_draws_follow_the_world_and_mesh() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let make = |padding: bool, shape, color| {
        let mut world = World::new(r);
        if padding {
            world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::ONE)));
            world.add_material(&StandardMaterial::color(Vec3::Y));
        }
        let small = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::splat(0.15))));
        let mesh = world.add_mesh(&MeshData::shape(shape));
        let material = world.add_material(&StandardMaterial::color(color));
        world.set_grass_scatter(&[ScatterSpecies::stones(
            vec![ScatterLevel {
                parts: vec![(small, material), (mesh, material)],
                distance: 80.0,
            }],
            0.4,
        )]);
        world.add_grass_tile(&tile(Vec2::splat(-16.0), true));
        (world, mesh, material)
    };
    let plane = Shape::Plane(Vec2::splat(1.0));
    let (a, _, _) = make(false, plane, Vec3::X);
    let (mut b, mesh, material) = make(true, Shape::Cuboid(Vec3::ONE), Vec3::Z);
    let scene = scene(Vec3::new(-14.0, 3.0, 0.0), Vec3::ZERO, 0.0);
    let viewport = || Viewport::new(r, 96, 64);
    let render = |v: &mut Viewport, w: &World| gpu.render(v, w, &scene, &[]).unwrap().rgba;
    let mut reused = viewport();
    let first = render(&mut reused, &a);
    let second = render(&mut reused, &b);
    assert!(first != second, "the two worlds draw different plants");
    assert!(
        second == render(&mut viewport(), &b),
        "stale draw after switching worlds"
    );
    let mut reversed = MeshData::shape(plane);
    for triangle in reversed.indices.as_chunks_mut::<3>().0 {
        triangle.swap(1, 2);
    }
    b.set_mesh(mesh, &reversed);
    let edited = render(&mut reused, &b);
    assert!(edited != second, "changing topology changes the frame");
    assert!(
        edited == render(&mut viewport(), &b),
        "stale draw after changing topology"
    );
    b.set_material(
        material,
        &StandardMaterial {
            double_sided: true,
            ..StandardMaterial::color(Vec3::Z)
        },
    );
    let two_sided = render(&mut reused, &b);
    assert!(
        edited != two_sided,
        "the reversed plane becomes visible from above"
    );
    assert!(
        two_sided == render(&mut viewport(), &b),
        "stale face culling after material edit"
    );
}

/// A scatter species that gathers in a grass species the world has not set gathers nowhere:
/// the GPU keeps the plants the reference keeps without any grass.
#[test]
fn a_grass_species_the_world_lacks_gathers_no_plants() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let species = species(&mut world);
    assert!(
        species
            .iter()
            .any(|s| s.grass.is_some() && s.lushness > 0.0)
    );
    world.set_grass_scatter(&species);
    world.add_grass_tile(&tile(Vec2::splat(-16.0), true));
    let t = tile(Vec2::splat(-16.0), true);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let eye = Vec3::new(0.0, 40.0, 0.01);
    let view = GrassView {
        distance: 200.0,
        ..GrassView::HIGH
    };
    viewport.set_grass(Some(view));
    gpu.render(&mut viewport, &world, &scene(eye, Vec3::ZERO, 0.0), &[])
        .unwrap();
    let reference = reference_rows(&scatter(&t, &[], &species, &view, eye), &species);
    let rows = pollster::block_on(gpu.renderer().read_grass_scatter_rows(&viewport)).unwrap();
    assert_matches(&reference, &rows, "without grass species");
}

#[test]
fn over_its_cap_the_scatter_thins_evenly_and_holds_still() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let (world, species) = world_with_scatter(&gpu, true);
    let t = tile(Vec2::splat(-16.0), true);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let eye = Vec3::new(0.0, 40.0, 0.01);
    let open = GrassView {
        distance: 200.0,
        ..GrassView::HIGH
    };
    viewport.set_grass(Some(open));
    gpu.render(&mut viewport, &world, &scene(eye, Vec3::ZERO, 0.0), &[])
        .unwrap();
    let all = pollster::block_on(gpu.renderer().read_grass_scatter(&viewport)).unwrap();
    // A cap of about a third of the rows.
    let capped = GrassView {
        max_scatter: (all.rows / 3).next_multiple_of(64),
        ..open
    };
    viewport.set_grass(Some(capped));
    let mut frames = Vec::new();
    for frame in 0..4 {
        frames.push(
            gpu.render(&mut viewport, &world, &scene(eye, Vec3::ZERO, 0.0), &[])
                .unwrap()
                .rgba,
        );
        let counts = pollster::block_on(gpu.renderer().read_grass_scatter(&viewport)).unwrap();
        assert!(counts.rows <= capped.max_scatter, "{counts:?}");
        assert!(
            counts.rows as f32 > 0.85 * capped.max_scatter as f32,
            "{} of {}",
            counts.rows,
            capped.max_scatter
        );
        assert!(counts.share < 0.5 && counts.share > 0.2, "{counts:?}");
        // The first frame over the cap finds its share and places again at it; the frames after
        // keep the share and place once.
        assert_eq!(counts.placed_again, frame == 0, "frame {frame}: {counts:?}");
        // The plants the reference keeps at that much lower a density.
        let at = GrassView {
            scatter_density: counts.share,
            ..open
        };
        let reference = reference_rows(&scatter(&t, &GRASS, &species, &at, eye), &species);
        let rows = pollster::block_on(gpu.renderer().read_grass_scatter_rows(&viewport)).unwrap();
        assert_matches(&reference, &rows, "capped");
        // Evenly: each quadrant keeps about the share of its own plants.
        let quadrant = |m: &Mat4| {
            let p = m.w_axis;
            usize::from(p.x > 0.0) + 2 * usize::from(p.z > 0.0)
        };
        let mut kept = [0f32; 4];
        let mut full = [0f32; 4];
        for r in &rows {
            kept[quadrant(&r.world_from_local)] += 1.0;
        }
        for (_, m, _) in reference_rows(&scatter(&t, &GRASS, &species, &open, eye), &species) {
            full[quadrant(&m)] += 1.0;
        }
        for q in 0..4 {
            let share = kept[q] / full[q] / counts.share;
            assert!((share - 1.0).abs() < 0.12, "quadrant {q}: {share}");
        }
    }
    assert!(frames.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn grass_without_scatter_coverage_renders_as_before() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let s = scene(Vec3::new(-14.0, 2.5, 0.0), Vec3::new(4.0, 0.0, 0.0), 0.0);
    let mut plain = World::new(gpu.renderer());
    plain.set_grass_species(&GRASS);
    plain.add_grass_tile(&tile(Vec2::splat(-16.0), false));
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let before = gpu.render(&mut viewport, &plain, &s, &[]).unwrap().rgba;
    let labels = viewport.pass_labels();
    // Scatter species, but no tile with scatter coverage.
    let (world, _) = world_with_scatter(&gpu, false);
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let after = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
    assert_eq!(after, before);
    assert_eq!(viewport.pass_labels(), labels);
}

/// The cross-port reference (#369): `grass::scatter`'s plants for a 24 m tile of three species
/// (flowers in the meadow's lush clumps over two levels, stones along the slope over two levels,
/// ferns over one), seen from beside it under a view whose falloff, far fade and level switches
/// all cross it. Written with `GRASS_FIXTURE=write`, like `tests/grass.rs`'s `place.json`;
/// otherwise the committed file must still be what `scatter` keeps.
/// `packages/three-lighting/scatter.test.js` places the same plants in JavaScript.
#[test]
fn the_reference_fixture_matches_the_scatter() {
    use serde_json::{Value, json};
    let (size, samples, origin) = (24.0f32, 25u32, Vec2::new(-4.0, -12.0));
    let spacing = size / (samples - 1) as f32;
    let (mut heights, mut coverage, mut channels) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..samples {
        for c in 0..samples {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(
                0.4 * (p.x * 0.23).sin() + 0.3 * (p.y * 0.19).cos() + 0.04 * p.x
                    - 0.25 * (p.x * 0.7).cos() * (p.y * 0.6).sin(),
            );
            // Meadow but for a clearing of short grass.
            let d = (p - Vec2::new(8.0, -2.0)).length();
            let open = ((d - 2.0) / 3.0).clamp(0.0, 1.0);
            coverage.push([(open * 255.0) as u8, ((1.0 - open) * 200.0) as u8, 0, 0]);
            // Flowers rising across x, stones in a band, ferns in a corner.
            let rising = ((p.x - origin.x) / size).clamp(0.0, 1.0);
            let band = (1.0 - (p.y + 3.0).abs() / 5.0).clamp(0.0, 1.0);
            let corner = if p.x > 4.0 && p.y > -4.0 { 230 } else { 0 };
            channels.push([(rising * 255.0) as u8, (band * 240.0) as u8, corner, 0]);
        }
    }
    let tile = GrassTile {
        origin,
        size,
        samples,
        heights,
        coverage,
        scatter: channels,
        split: TileSplit::AntiDiagonal,
    };
    let grass = [
        GrassSpecies {
            clumping: 0.7,
            ..GrassSpecies::MEADOW
        },
        GrassSpecies::SHORT,
    ];
    let level = |distance| ScatterLevel {
        parts: Vec::new(),
        distance,
    };
    let species = [
        ScatterSpecies {
            coverage: 0.8,
            near: 6.0,
            distance: 30.0,
            ..ScatterSpecies::flowers(vec![level(9.0), level(30.0)], 10.0)
        },
        ScatterSpecies {
            channel: 1,
            near: 8.0,
            distance: 34.0,
            ..ScatterSpecies::stones(vec![level(12.0), level(40.0)], 4.0)
        },
        ScatterSpecies {
            channel: 2,
            grass: Some(1),
            lushness: 0.5,
            near: 10.0,
            distance: 26.0,
            ..ScatterSpecies::ferns(vec![level(40.0)], 6.0)
        },
    ];
    let view = GrassView {
        distance: 32.0,
        scatter_density: 0.85,
        ..GrassView::HIGH
    };
    let eye = Vec3::new(-7.0, 1.7, 3.0);
    let plants = scatter(&tile, &grass, &species, &view, eye);
    let r = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
    let rgb = |v: Vec3| [r(v.x), r(v.y), r(v.z)];
    let fixture = json!({
        "tile": {
            "origin": [tile.origin.x, tile.origin.y],
            "size": tile.size,
            "samples": tile.samples,
            "heights": tile.heights.iter().map(|&h| r(h)).collect::<Vec<_>>(),
            "coverage": tile.coverage.iter().flatten().collect::<Vec<_>>(),
            "scatter": tile.scatter.iter().flatten().collect::<Vec<_>>(),
            "split": "antiDiagonal",
        },
        "grass": grass.iter().map(|s| json!({
            "density": s.density, "height": [r(s.height[0]), r(s.height[1])], "width": r(s.width),
            "curvature": r(s.curvature), "lean": r(s.lean), "clumpSize": r(s.clump_size),
            "clumping": r(s.clumping), "coverClumping": r(s.cover_clumping), "rootColor": rgb(s.root_color), "tipColor": rgb(s.tip_color),
            "dryColor": rgb(s.dry_color), "dryness": r(s.dryness), "variation": r(s.variation),
            "perceptualRoughness": r(s.perceptual_roughness), "translucency": r(s.translucency),
            "rootOcclusion": r(s.root_occlusion), "stiffness": r(s.stiffness),
            "edgeNoise": r(s.edge_noise), "broadBlades": r(s.broad_blades),
        })).collect::<Vec<_>>(),
        "species": species.iter().map(|s| json!({
            "levels": s.levels.iter().map(|l| r(l.distance)).collect::<Vec<_>>(),
            "density": r(s.density), "channel": s.channel, "coverage": r(s.coverage),
            "driftSize": r(s.drift_size), "drifting": r(s.drifting), "grass": s.grass,
            "lushness": r(s.lushness), "scale": [r(s.scale[0]), r(s.scale[1])], "sink": r(s.sink),
            "align": r(s.align), "tilt": r(s.tilt), "tint": rgb(s.tint), "variation": r(s.variation),
            "near": r(s.near), "distance": r(s.distance),
        })).collect::<Vec<_>>(),
        "view": { "distance": view.distance, "scatterDensity": r(view.scatter_density) },
        "eye": [r(eye.x), r(eye.y), r(eye.z)],
        // Per plant: species, cell x and z, ground x, y and z, rank, threshold, visibility, the
        // model matrix's columns (x, y, z axes and translation), tint, level and blend.
        "plants": plants.iter().map(|p| {
            let m = p.world_from_local;
            let mut row = vec![
                json!(p.species), json!(p.cell.x), json!(p.cell.y), json!(r(p.ground.x)),
                json!(r(p.ground.y)), json!(r(p.ground.z)), json!(r(p.rank)),
                json!(r(p.threshold)), json!(r(p.visibility)),
            ];
            for axis in [m.x_axis, m.y_axis, m.z_axis, m.w_axis] {
                row.extend(axis.truncate().to_array().map(|v| json!(r(v))));
            }
            row.extend(p.tint.to_array().map(|v| json!(r(v))));
            row.extend([json!(p.level), json!(r(p.blend))]);
            Value::Array(row)
        }).collect::<Vec<_>>(),
    });
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/grass/scatter.json");
    if std::env::var("GRASS_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&fixture).unwrap() + "\n").unwrap();
    }
    let committed: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).expect(
        "tests/fixtures/grass/scatter.json (GRASS_FIXTURE=write cargo test --test grass_scatter)",
    );
    let (a, b) = (&committed["plants"], &fixture["plants"]);
    let n = b.as_array().unwrap().len();
    assert!((300..3_000).contains(&n), "{n} plants");
    for k in 0..species.len() as u64 {
        assert!(
            b.as_array().unwrap().iter().any(|p| p[0] == k),
            "species {k} keeps plants"
        );
    }
    assert!(plants.iter().any(|p| p.blend > 0.0) && plants.iter().any(|p| p.visibility < 1.0));
    assert_eq!(a.as_array().unwrap().len(), n);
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
    for key in ["grass", "species", "view", "eye"] {
        assert_eq!(committed[key], fixture[key], "{key}");
    }
    assert!(close(
        &committed["tile"]["heights"],
        &fixture["tile"]["heights"]
    ));
    for key in ["coverage", "scatter", "split"] {
        assert_eq!(committed["tile"][key], fixture["tile"][key], "{key}");
    }
}

/// CPU placement from the public entry points, including collecting and releasing the rows.
#[test]
#[ignore = "release CPU benchmark"]
fn time_native_placement() {
    use std::{hint::black_box, time::Instant};

    fn time(label: &str, size: f32, repeats: u32, mut run: impl FnMut() -> usize) {
        let count = run();
        let mut times = [0.0; 9];
        for t in &mut times {
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(run());
            }
            *t = start.elapsed().as_secs_f64() * 1e6 / f64::from(repeats);
        }
        times.sort_by(f64::total_cmp);
        println!("{label} side={size} rows={count} us={:.3}", times[4]);
    }

    let view = GrassView::HIGH;
    let levels = vec![
        ScatterLevel {
            parts: Vec::new(),
            distance: 18.0,
        },
        ScatterLevel {
            parts: Vec::new(),
            distance: 60.0,
        },
    ];
    let scatter_species = [
        ScatterSpecies::flowers(levels.clone(), 4.0),
        ScatterSpecies {
            channel: 1,
            ..ScatterSpecies::ferns(levels, 2.0)
        },
    ];
    for size in [8.0, 16.0, 32.0] {
        let mut ground = tile(Vec2::ZERO, true);
        ground.size = size;
        let eye = Vec3::new(size * 0.5, 1.7, size * 0.5);
        time("blades", size, 1, || {
            black_box(place(black_box(&ground), &GRASS, &view, eye)).len()
        });
        time("scatter", size, 16, || {
            black_box(scatter(
                black_box(&ground),
                &GRASS,
                &scatter_species,
                &view,
                eye,
            ))
            .len()
        });
        ground.scatter.clear();
        time("no-scatter", size, 256, || {
            black_box(scatter(
                black_box(&ground),
                &GRASS,
                &scatter_species,
                &view,
                eye,
            ))
            .len()
        });
    }
}
