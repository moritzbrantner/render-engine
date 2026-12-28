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
    renderer::{ClusterConfig, GrassCounts, LightAssignment, Msaa, TemporalAntiAliasing, Viewport},
    scene::*,
    wind::Wind,
    world::*,
};

#[test]
fn ground_color_combines_the_three_channels_after_root_occlusion() {
    let species = GrassSpecies {
        root_color: Vec3::new(0.2, 0.5, 0.9),
        tip_color: Vec3::new(0.7, 0.25, 0.4),
        dry_color: Vec3::new(0.4, 0.8, 0.3),
        ..GrassSpecies::MEADOW
    };
    for (root_occlusion, dryness, expected) in [
        (0.0, 0.0, Vec3::new(0.56, 0.32, 0.54)),
        (0.5, 0.0, Vec3::new(0.49, 0.28, 0.4725)),
        (0.5, 0.8, Vec3::new(0.438, 0.456, 0.3915)),
    ] {
        let sample = GrassSpecies {
            root_occlusion,
            dryness,
            ..species
        };
        assert!(sample.ground_color().abs_diff_eq(expected, 1e-6));
    }
}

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
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split,
    }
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
        check(&gpu, &mut viewport, &world, view, eye, &[&t], &SPECIES);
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
    // The slot has been reused. The old generation cannot remove its new tile.
    world.remove_grass_tile(gone);
    let wide = Vec3::new(0.0, 80.0, 0.01);
    let both = GrassView {
        max_blades: 2_000_000,
        ..full
    };
    check(
        &gpu,
        &mut viewport,
        &world,
        both,
        wide,
        &[&left, &right],
        &SPECIES,
    );
}

/// `tile` sampled at `samples` per side over the same square.
fn resample(t: &GrassTile, samples: u32) -> GrassTile {
    let spacing = t.size / (samples - 1) as f32;
    let at = |c: u32, r: u32| t.origin + Vec2::new(c as f32, r as f32) * spacing;
    let points: Vec<Vec2> = (0..samples)
        .flat_map(|r| (0..samples).map(move |c| (c, r)))
        .map(|(c, r)| at(c, r))
        .collect();
    // A set of four species' coverage (from species `first`) at every point.
    let set = |first: usize| -> Vec<[u8; 4]> {
        points
            .iter()
            .map(|&p| {
                let c = t.coverage_at(p);
                std::array::from_fn(|s| (c[first + s] * 255.0).round() as u8)
            })
            .collect()
    };
    GrassTile {
        samples,
        heights: points.iter().map(|&p| t.height_at(p)).collect(),
        coverage: set(0),
        coverage_1: if t.coverage_1.is_empty() {
            Vec::new()
        } else {
            set(4)
        },
        ..t.clone()
    }
}

/// Renders `world` (holding `tiles` in view, growing `species`) from `eye` and checks the GPU
/// kept the blades the reference keeps.
fn check(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &World,
    view: GrassView,
    eye: Vec3,
    tiles: &[&GrassTile],
    species: &[GrassSpecies],
) {
    {
        viewport.set_grass(Some(view));
        gpu.render(viewport, world, &scene(eye, Vec3::ZERO, 0.0), &[])
            .unwrap();
        let reference: Vec<Blade> = tiles
            .iter()
            .flat_map(|t| place(t, species, &view, eye))
            .collect();
        let blades = pollster::block_on(gpu.renderer().read_grass_blades(viewport)).unwrap();
        let work = viewport.grass_work();
        assert_eq!(work.tiles as usize, tiles.len());
        let what = format!(
            "{:?} {view:?}",
            tiles
                .iter()
                .map(|t| (t.samples, t.split))
                .collect::<Vec<_>>()
        );
        assert!(
            reference.len() > 5_000,
            "{what}: {} reference blades",
            reference.len()
        );
        assert_matches(&reference, &blades, &what);
    }
}

/// Checks the GPU kept the reference's blades: every reference blade has a GPU blade (root and
/// drawn height, `read_grass_blades`) at its root, drawn at its height (stored as f16); f32
/// rounding may move a blade across its threshold, so allow a few per mille.
fn assert_matches(reference: &[Blade], blades: &[glam::Vec4], what: &str) {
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
    for b in reference {
        match find(b.root) {
            None => missing += 1,
            Some(h) if (h - b.drawn_height).abs() > 2e-3 * b.drawn_height + 1e-4 => {
                wrong_height += 1
            }
            Some(_) => {}
        }
    }
    let (n, m) = (reference.len(), blades.len());
    assert!(
        missing * 1000 <= n * 3 && wrong_height * 1000 <= n * 3 && n.abs_diff(m) * 1000 <= n * 3,
        "{what}: reference {n}, gpu {m}, missing {missing}, wrong height {wrong_height}"
    );
}

/// The reference's blades of `t` thinned as the GPU's lists were (#365): those within
/// `view.lod_distance` of the eye as that much lower a density as the near list's share keeps
/// them, the rest as the far list's.
fn thinned_reference(t: &GrassTile, view: GrassView, eye: Vec3, counts: GrassCounts) -> Vec<Blade> {
    let at = |share: f32| GrassView {
        density: view.density * share,
        ..view
    };
    let near = place(t, &SPECIES, &at(counts.near_share), eye)
        .into_iter()
        .filter(|b| (b.root - eye).length() < view.lod_distance);
    let far = place(t, &SPECIES, &at(counts.far_share), eye)
        .into_iter()
        .filter(|b| (b.root - eye).length() >= view.lod_distance);
    near.chain(far).collect()
}

/// Per quadrant of the tile around the origin: the blades rooted in it.
fn quadrants(blades: &[glam::Vec4]) -> [usize; 4] {
    let mut q = [0; 4];
    for b in blades {
        q[usize::from(b.x >= 0.0) + 2 * usize::from(b.z >= 0.0)] += 1;
    }
    q
}

/// Per quadrant of the frame: the share of its pixels that differ from `bare` (grass).
fn grass_pixels(frame: &[u8], bare: &[u8], size: u32) -> [f64; 4] {
    let mut q = [0.0; 4];
    for (i, (a, b)) in frame.chunks(4).zip(bare.chunks(4)).enumerate() {
        let (x, y) = (i as u32 % size, i as u32 / size);
        if a.iter().zip(b).any(|(p, q)| p.abs_diff(*q) > 2) {
            q[usize::from(x >= size / 2) + 2 * usize::from(y >= size / 2)] += 1.0;
        }
    }
    q.map(|n| n / f64::from(size * size / 4))
}

/// Over the blade cap (#365): a list thins evenly, as a lower density would (no quadrant of the
/// ground or the frame short of the others), keeps the same blades from frame to frame, and
/// keeps the reference's blades thinned by its share; within the cap nothing changes, and a view
/// that fits again draws as if it had never been over.
#[test]
fn a_list_over_its_cap_thins_evenly_and_holds_still() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&SPECIES);
    let t = tile(Vec2::new(-16.0, -16.0), TileSplit::MainDiagonal, 0.0);
    world.add_grass_tile(&t);
    let size = 128;
    let mut viewport = Viewport::new(gpu.renderer(), size, size);
    let full_density = GrassView {
        near: 200.0,
        distance: 400.0,
        max_blades: 1_000_000,
        ..GrassView::HIGH
    };
    // From above at full density, all far; the same with the near list the tile's middle (within
    // 43 m) and the far list its corners, each thinned to its own share (so the frame's coverage
    // is not one share: not compared); and the default view from beside the tile, all far,
    // thinned by distance.
    let above = Vec3::new(0.0, 40.0, 0.01);
    let cases = [
        (full_density, above, true),
        (
            GrassView {
                lod_distance: 43.0,
                ..full_density
            },
            above,
            false,
        ),
        (
            GrassView {
                max_blades: 1_000_000,
                ..GrassView::HIGH
            },
            Vec3::new(-58.0, 26.0, 0.0),
            true,
        ),
    ];
    let r = gpu.renderer();
    for (view, eye, one_share) in cases {
        let s = scene(eye, Vec3::ZERO, 0.0);
        viewport.set_grass(None);
        let bare = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
        let frame = |viewport: &mut Viewport, view: GrassView| {
            viewport.set_grass(Some(view));
            let rgba = gpu.render(viewport, &world, &s, &[]).unwrap().rgba;
            let counts = pollster::block_on(r.read_grass_counts(viewport)).unwrap();
            let blades = pollster::block_on(r.read_grass_blades(viewport)).unwrap();
            (rgba, counts, blades)
        };
        let (full, counts, all) = frame(&mut viewport, view);
        assert_eq!((counts.near_share, counts.far_share), (1.0, 1.0));
        // Within the cap, exactly: the same frame and blades.
        let fits = GrassView {
            max_blades: counts.near.max(counts.far),
            ..view
        };
        let (rgba, at_cap, _) = frame(&mut viewport, fits);
        assert_eq!(at_cap, counts, "{view:?}");
        assert!(rgba == full, "{view:?}: a view within its cap changed");

        // A quarter of the larger list.
        let cap = counts.near.max(counts.far) / 4;
        let capped = GrassView {
            max_blades: cap,
            ..view
        };
        let mut previous: Option<(Vec<u8>, GrassCounts, Vec<[u32; 3]>)> = None;
        for k in 0..3 {
            let (rgba, thinned, blades) = frame(&mut viewport, capped);
            let what = format!("{view:?} capped at {cap}, frame {k}");
            for (kept, all, share) in [
                (thinned.near, counts.near, thinned.near_share),
                (thinned.far, counts.far, thinned.far_share),
            ] {
                if all > cap {
                    // Fits, and uses most of the room: about the share's part of the blades.
                    assert!(
                        kept <= cap && kept * 10 >= cap * 9,
                        "{what}: {kept} of {all}"
                    );
                    assert!(share < 1.0, "{what}");
                } else {
                    assert_eq!((kept, share), (all, 1.0), "{what}");
                }
            }
            // Evenly: each quadrant of the ground keeps its part of each list's share.
            let lists = |b: &[glam::Vec4], c: GrassCounts| {
                let (near, far) = b.split_at(c.near as usize);
                [quadrants(near), quadrants(far)]
            };
            let (q0, q1) = (lists(&all, counts), lists(&blades, thinned));
            let mut ratios = Vec::new();
            for (list, (kept, all)) in [(thinned.near, counts.near), (thinned.far, counts.far)]
                .into_iter()
                .enumerate()
            {
                let share = f64::from(kept) / f64::from(all.max(1));
                for i in 0..4 {
                    if q0[list][i] >= 2_000 {
                        ratios.push(q1[list][i] as f64 / q0[list][i] as f64 / share);
                    }
                }
            }
            assert!(
                ratios.iter().all(|r| (0.95..1.05).contains(r)),
                "{what}: quadrants keep {ratios:?} of their list's share ({q1:?} of {q0:?})"
            );
            // And the frame: the grass covers each quadrant about alike.
            let (p0, p1) = (
                grass_pixels(&full, &bare, size),
                grass_pixels(&rgba, &bare, size),
            );
            let cover: Vec<f64> = (0..4)
                .filter(|&i| p0[i] > 0.05)
                .map(|i| p1[i] / p0[i])
                .collect();
            let (lo, hi) = cover
                .iter()
                .fold((f64::MAX, 0.0f64), |(lo, hi), &c| (lo.min(c), hi.max(c)));
            assert!(
                !one_share || hi - lo < 0.1,
                "{what}: grass pixels per quadrant {p1:?} against {p0:?}"
            );
            eprintln!(
                "{what}: kept {} / {} near, {} / {} far (shares {:.3}, {:.3}); ground quadrants \
                 {ratios:.3?} of the share; frame quadrants' grass pixels {cover:.3?} of uncapped",
                thinned.near,
                counts.near,
                thinned.far,
                counts.far,
                thinned.near_share,
                thinned.far_share
            );
            assert_matches(&thinned_reference(&t, view, eye, thinned), &blades, &what);
            // Still: the same blades and frame as the frame before, the first one included
            // (placed again over the cap at once), in the same order (#413: blades that tie in
            // depth then cover each other alike, whichever placement workgroups ran first).
            let roots: Vec<[u32; 3]> = blades
                .iter()
                .map(|b| [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()])
                .collect();
            if let Some((rgba_before, counts_before, roots_before)) = &previous {
                assert_eq!(&thinned, counts_before, "{what}");
                assert!(
                    &roots == roots_before,
                    "{what}: the kept blades moved or changed order"
                );
                assert!(&rgba == rgba_before, "{what}: the frame changed");
            }
            previous = Some((rgba, thinned, roots));
        }
        // Under temporal anti-aliasing (#356) the frustum is jittered every frame: the kept
        // blades stay the same all the same (the whole tile is in view), so their motion vectors
        // hold.
        let (_, held, held_roots) = previous.expect("frames");
        viewport.set_msaa(r, Msaa::Off);
        viewport.set_temporal_anti_aliasing(r, Some(TemporalAntiAliasing::DEFAULT));
        for k in 0..4 {
            let (_, thinned, blades) = frame(&mut viewport, capped);
            let roots: Vec<[u32; 3]> = blades
                .iter()
                .map(|b| [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()])
                .collect();
            assert_eq!(thinned, held, "{view:?} under TAA, frame {k}");
            assert!(
                roots == held_roots,
                "{view:?} under TAA, frame {k}: the blades moved"
            );
        }
        viewport.set_temporal_anti_aliasing(r, None);
        viewport.set_msaa(r, Msaa::Sample4);

        // A view that fits again (a sparser one, under the same cap): one frame at the cut the
        // frame before kept, then as if it had never been over.
        let sparse = GrassView {
            density: 0.15 * view.density,
            ..capped
        };
        viewport.set_grass(Some(sparse));
        gpu.render(&mut viewport, &world, &s, &[]).unwrap();
        let again = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
        let counts = pollster::block_on(r.read_grass_counts(&viewport)).unwrap();
        assert_eq!(
            (counts.near_share, counts.far_share),
            (1.0, 1.0),
            "{view:?}"
        );
        let mut fresh = Viewport::new(r, size, size);
        fresh.set_grass(Some(sparse));
        let never = gpu.render(&mut fresh, &world, &s, &[]).unwrap().rgba;
        assert!(
            again == never,
            "{view:?}: a view back within its cap changed"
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

/// More than four species (#591): species 4 to 7 grow from the tiles' second coverage set, the
/// GPU keeps the reference's blades of every species, and each draws in its own colours (the
/// species' third bit survives the placement: species 5 is not drawn as species 1).
#[test]
fn more_than_four_species_place_and_draw_on_the_gpu() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let colored = |c: Vec3| GrassSpecies {
        density: 400.0,
        root_color: c * 0.5,
        tip_color: c,
        dry_color: c,
        dryness: 0.0,
        variation: 0.0,
        ..GrassSpecies::SHORT
    };
    let (green, red) = (Vec3::new(0.02, 0.5, 0.02), Vec3::new(0.5, 0.02, 0.02));
    let species = [
        GrassSpecies::MEADOW,
        colored(green),
        GrassSpecies::TALL_DRY,
        GrassSpecies::SHORT,
        GrassSpecies {
            density: 300.0,
            ..GrassSpecies::LAWN
        },
        colored(red),
        GrassSpecies::SHORT,
        GrassSpecies::MEADOW,
    ];
    world.set_grass_species(&species);
    let origin = Vec2::new(-16.0, -16.0);
    // The test tile's meadow and short grass, a lawn (4) cut into its west and the red species
    // (5) in its east.
    let mut t = tile(origin, TileSplit::MainDiagonal, 0.0);
    let n = t.samples as usize;
    for k in 0..n * n {
        let x = origin.x + (k % n) as f32 * t.spacing();
        let (lawn, east) = (x < -6.0, x > 6.0);
        if lawn || east {
            t.coverage[k] = [0; 4];
        }
        t.coverage_1
            .push([if lawn { 255 } else { 0 }, if east { 255 } else { 0 }, 0, 0]);
    }
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let full = GrassView {
        near: 200.0,
        distance: 400.0,
        max_blades: 1_000_000,
        ..GrassView::HIGH
    };
    let above = Vec3::new(0.0, 60.0, 0.01);
    let id = world.add_grass_tile(&t);
    let reference = place(&t, &species, &full, above);
    for s in [0, 1, 4, 5] {
        assert!(reference.iter().any(|b| b.species == s), "species {s}");
    }
    check(&gpu, &mut viewport, &world, full, above, &[&t], &species);
    world.remove_grass_tile(id);

    // A metre-wide walk between 2 m terrain vertices. Keep the two coverage sets
    // at 25 cm spacing with a coarse scatter layer packed between them.
    let mut garden = resample(&t, 17);
    garden.scatter = vec![[127; 4]; 17 * 17];
    garden.coverage.clear();
    garden.coverage_1.clear();
    for _ in 0..129 {
        for x in 0..129 {
            garden
                .coverage
                .push([if x < 66 { 255 } else { 0 }, 0, 0, 0]);
            garden
                .coverage_1
                .push([if x > 70 { 255 } else { 0 }, 0, 0, 0]);
        }
    }
    assert_eq!(garden.coverage_at(Vec2::new(0.375, 0.0))[0], 0.5);
    assert_eq!(garden.coverage_at(Vec2::splat(16.0))[4], 1.0);
    let blades = place(&garden, &species, &full, above);
    assert!(blades.iter().all(|b| !(0.5..=1.5).contains(&b.root.x)));
    for s in [0, 4] {
        assert!(
            blades
                .iter()
                .any(|b| b.species == s && (b.root.x - 1.0).abs() < 1.0)
        );
    }
    let id = world.add_grass_tile(&garden);
    check(
        &gpu,
        &mut viewport,
        &world,
        full,
        above,
        &[&garden],
        &species,
    );
    world.remove_grass_tile(id);

    // Species 5 alone, then species 1 alone, over the whole tile, from above.
    let mut viewport = Viewport::new(gpu.renderer(), 48, 48);
    viewport.set_grass(Some(full));
    let s = scene(Vec3::new(0.0, 12.0, 0.01), Vec3::ZERO, 0.0);
    let mut drawn = |coverage: [u8; 4], coverage_1: [u8; 4]| {
        let one = GrassTile {
            coverage: vec![coverage; n * n],
            coverage_1: vec![coverage_1; n * n],
            ..t.clone()
        };
        let id = world.add_grass_tile(&one);
        let rgba = gpu.render(&mut viewport, &world, &s, &[]).unwrap().rgba;
        world.remove_grass_tile(id);
        let sum = |c: usize| rgba.chunks(4).map(|p| u64::from(p[c])).sum::<u64>();
        (sum(0), sum(1))
    };
    let (r, g) = drawn([0; 4], [0, 255, 0, 0]);
    assert!(r > 2 * g, "species 5 draws red: {r} red, {g} green");
    let (r, g) = drawn([0, 255, 0, 0], [0; 4]);
    assert!(g > 2 * r, "species 1 draws green: {r} red, {g} green");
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
    let (tile, species, view, eye) = fixture_scene();
    check_fixture("place.json", &tile, &species, &view, eye);
}

/// The cross-port reference for more than four species (#591): the fixture's ground with a mown
/// lawn (`LAWN`, species 4) cut into it and a tinted meadow (species 5) in a corner, both in
/// the second coverage set, beside the four of the first (species 2 and 3 grow nowhere).
#[test]
fn the_reference_fixture_of_eight_species_matches_the_placement() {
    let (mut tile, two, view, eye) = fixture_scene();
    let n = tile.samples as usize;
    let (origin, spacing) = (tile.origin, tile.spacing());
    for k in 0..n * n {
        let p = origin + Vec2::new((k % n) as f32, (k / n) as f32) * spacing;
        let lawn = p.x > -4.0 && p.x < 2.0 && p.y > -6.0 && p.y < 4.0;
        let corner = p.x < -4.0 && p.y > 4.0;
        if lawn {
            tile.coverage[k] = [0; 4];
        }
        tile.coverage_1.push([
            if lawn { 255 } else { 0 },
            if corner { 200 } else { 0 },
            0,
            0,
        ]);
    }
    let species = [
        two[0],
        two[1],
        GrassSpecies::TALL_DRY,
        GrassSpecies::SHORT,
        GrassSpecies {
            density: 150.0,
            ..GrassSpecies::LAWN
        },
        GrassSpecies {
            density: 50.0,
            tip_color: Vec3::new(0.3, 0.2, 0.05),
            ..GrassSpecies::MEADOW
        },
    ];
    let blades = check_fixture("place-eight.json", &tile, &species, &view, eye);
    for s in [0, 1, 4, 5] {
        assert!(blades.iter().any(|b| b.species == s), "species {s}");
    }
    assert!(blades.iter().all(|b| b.species != 2 && b.species != 3));
}

/// The fixture's tile, two thinned species, view and eye.
fn fixture_scene() -> (GrassTile, [GrassSpecies; 2], GrassView, Vec3) {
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
        coverage_1: Vec::new(),
        scatter: Vec::new(),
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
        ..GrassView::HIGH
    };
    let eye = Vec3::new(-13.0, 1.7, 2.0);
    (tile, species, view, eye)
}

/// `grass::place`'s blades for `tile` as the committed fixture `name` (written with
/// `GRASS_FIXTURE=write`), checked against it; the blades.
fn check_fixture(
    name: &str,
    tile: &GrassTile,
    species: &[GrassSpecies],
    view: &GrassView,
    eye: Vec3,
) -> Vec<Blade> {
    use serde_json::{Value, json};
    let blades = place(tile, species, view, eye);
    let r = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
    let rgb = |v: Vec3| [r(v.x), r(v.y), r(v.z)];
    let mut tile_json = json!({
        "origin": [tile.origin.x, tile.origin.y],
        "size": tile.size,
        "samples": tile.samples,
        "heights": tile.heights.iter().map(|&h| r(h)).collect::<Vec<_>>(),
        "coverage": tile.coverage.iter().flatten().collect::<Vec<_>>(),
        "split": "antiDiagonal",
    });
    if !tile.coverage_1.is_empty() {
        tile_json["coverage1"] = json!(tile.coverage_1.iter().flatten().collect::<Vec<_>>());
    }
    let fixture = json!({
        "tile": tile_json,
        "species": species.iter().map(|s| json!({
            "density": s.density, "height": [r(s.height[0]), r(s.height[1])], "width": r(s.width),
            "curvature": r(s.curvature), "lean": r(s.lean), "clumpSize": r(s.clump_size),
            "clumping": r(s.clumping), "coverClumping": r(s.cover_clumping), "rootColor": rgb(s.root_color), "tipColor": rgb(s.tip_color),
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
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/grass")
        .join(name);
    if std::env::var("GRASS_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string(&fixture).unwrap() + "\n").unwrap();
    }
    let committed: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap())
        .unwrap_or_else(|_| {
            panic!("tests/fixtures/grass/{name} (GRASS_FIXTURE=write cargo test --test grass)")
        });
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
    assert_eq!(committed["tile"]["coverage1"], fixture["tile"]["coverage1"]);
    assert_eq!(committed["tile"]["split"], fixture["tile"]["split"]);
    blades
}

#[path = "grass/storage.rs"]
mod storage;
