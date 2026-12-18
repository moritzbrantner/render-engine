//! Work with independently varying scene size, view count, resident grass and pixel count.

use super::{Fixture, Lights, SPARSE, record, scene};
use glam::Vec2;
use render_engine::{
    grass::{GrassSpecies, GrassTile, GrassView},
    material::WaterReflections,
    renderer::{AmbientOcclusion, Bloom, Culling, TemporalAntiAliasing},
};
use serde_json::json;

#[test]
fn indirect_culling_dispatches_one_box_per_opaque_instance_and_view() {
    use render_engine::calibration::{self, Allow, Identity, Overrides, Support, Work};
    let f = Fixture::new();
    let mut v = f.viewport();
    let r = f.gpu.renderer();
    let selection = calibration::select(
        None,
        &Identity::of(&f.gpu.adapter),
        Support::of(&r.capabilities()),
        Allow::default(),
        Overrides {
            culling: Some(Culling::GpuIndirect),
            ..Default::default()
        },
        Work::default(),
    );
    selection.apply(&mut v, r).unwrap();
    assert_eq!(v.culling(), selection.culling);
    assert_eq!(v.cut_selection(), selection.cut);
    if v.culling() == Culling::Cpu {
        return;
    }
    for n in [64, 256, 1024] {
        let instances = f.instances(n, SPARSE);
        for cascades in [0, 1, 4] {
            let mut s = scene(if cascades == 0 {
                Lights::None
            } else {
                Lights::SunShadows
            });
            if let Some(shadows) = s.sun.as_mut().and_then(|sun| sun.shadows.as_mut()) {
                shadows.num_cascades = cascades;
            }
            let w = f.prepare(&mut v, &s, &instances);
            assert_eq!(w.views, 1 + cascades as u32);
            assert_eq!(w.gpu_bounds_tests, u64::from(n) * u64::from(w.views));
            assert_eq!(w.bounds_tests, 0);
            assert!(v.memory().gpu_culling_bytes > 0);
            record(
                "indirect-cull",
                json!({ "instances": n, "views": w.views }),
                json!({ "gpu_tests": w.gpu_bounds_tests, "cpu_tests": w.bounds_tests }),
            );
        }
    }
}

#[test]
fn adding_grass_outside_the_view_adds_no_placement_work() {
    let mut f = Fixture::new();
    f.world.set_grass_species(&[GrassSpecies::MEADOW]);
    let tile = GrassTile {
        origin: Vec2::new(-4.0, -16.0),
        size: 8.0,
        samples: 2,
        heights: vec![0.0; 4],
        coverage: vec![[255, 0, 0, 0]; 4],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: Default::default(),
    };
    let mut offscreen = tile.clone();
    offscreen.origin.x = 1000.0;
    let s = scene(Lights::None);
    let mut v = f.viewport();
    v.set_grass(Some(GrassView {
        max_blades: 4096,
        ..GrassView::HIGH
    }));
    let mut visible_work = None;
    let mut previous_bytes = 0;
    let mut last_visible = None;
    for n in [1, 16, 128] {
        let hidden: Vec<_> = (1..n).map(|_| f.world.add_grass_tile(&offscreen)).collect();
        let visible = f.world.add_grass_tile(&tile);
        if let Some(stale) = last_visible {
            f.world.remove_grass_tile(stale);
        }
        f.prepare(&mut v, &s, &[]);
        let dense = v.grass_work();
        let bytes = f.world.grass_memory();
        assert!(bytes > previous_bytes);
        previous_bytes = bytes;
        assert!(v.memory().grass_bytes > 0);
        assert_eq!(dense.tiles, 1);
        assert!(dense.candidates > 0 && dense.jobs > 0);
        let placement = (dense.jobs, dense.candidates);
        assert_eq!(placement, *visible_work.get_or_insert(placement));

        for id in hidden {
            f.world.remove_grass_tile(id);
        }
        f.prepare(&mut v, &s, &[]);
        let sparse = v.grass_work();
        assert_eq!(
            (sparse.tiles, sparse.jobs, sparse.candidates),
            (1, dense.jobs, dense.candidates)
        );
        record(
            "grass-placement",
            json!({ "resident_tiles": n }),
            json!({ "jobs": dense.jobs, "candidates": dense.candidates,
                "resident_slots": dense.tile_slots_examined, "remaining_slots": sparse.tile_slots_examined }),
        );
        assert_eq!(dense.tile_slots_examined, n);
        assert_eq!(sparse.tile_slots_examined, 1);
        last_visible = Some(visible);
        f.world.remove_grass_tile(visible);
        f.prepare(&mut v, &s, &[]);
        assert_eq!(v.grass_work(), Default::default());
        assert_eq!(v.memory().grass_bytes, 0);
    }
}

#[test]
fn scatter_draw_setup_follows_mesh_edits_and_storage_follows_list_count() {
    use render_engine::{
        grass::{ScatterLevel, ScatterSpecies},
        mesh::{MeshData, Shape},
    };
    let mut f = Fixture::new();
    f.world.set_grass_species(&[GrassSpecies::MEADOW]);
    f.world.add_grass_tile(&GrassTile {
        origin: Vec2::new(-4.0, -16.0),
        size: 8.0,
        samples: 2,
        heights: vec![0.0; 4],
        coverage: vec![[255, 0, 0, 0]; 4],
        coverage_1: Vec::new(),
        scatter: vec![[255, 0, 0, 0]; 4],
        split: Default::default(),
    });
    let cube = MeshData::shape(Shape::Cuboid(glam::Vec3::ONE));
    let plane = MeshData::shape(Shape::Plane(Vec2::ONE));
    let edited_mesh = f.world.add_mesh(&cube);
    let mut v = f.viewport();
    for lists in [1u32, 8, 32] {
        let parts = lists.min(8);
        let mut levels: Vec<_> = (0..lists / parts)
            .map(|k| ScatterLevel {
                parts: vec![(f.cube, f.materials[0]); parts as usize],
                distance: 20.0 * (k + 1) as f32,
            })
            .collect();
        let middle = lists / 2;
        levels[(middle / parts) as usize].parts[(middle % parts) as usize].0 = edited_mesh;
        f.world.set_material(f.materials[0], &Default::default());
        f.world.set_mesh(edited_mesh, &cube);
        f.world
            .set_grass_scatter(&[ScatterSpecies::stones(levels, 1.0)]);
        let mut view = GrassView {
            max_blades: 512,
            max_scatter: 128,
            ..GrassView::HIGH
        };
        v.set_grass(Some(view));
        let mut s = scene(Lights::None);
        f.prepare(&mut v, &s, &[]);
        let first = v.grass_work();
        assert_eq!(first.scatter_lists_examined, lists);
        assert!(first.scatter_candidates > 0);
        let bytes = v.memory().grass_bytes;
        s.time += 1.0;
        s.camera.eye.x += 1.0;
        f.prepare(&mut v, &s, &[]);
        let moving = v.grass_work();
        assert!(moving.scatter_candidates > 0);
        assert_eq!(moving.scatter_lists_examined, 0);

        f.world.set_mesh(edited_mesh, &cube);
        f.prepare(&mut v, &s, &[]);
        let same_topology = v.grass_work();
        assert_eq!(same_topology.scatter_lists_examined, 0);
        assert_eq!(same_topology.scatter_reset_bytes, 0);

        // A material edit can change the draw pipeline while leaving its indices alone.
        f.world.set_material(
            f.materials[0],
            &render_engine::material::StandardMaterial {
                double_sided: true,
                ..Default::default()
            },
        );
        f.prepare(&mut v, &s, &[]);
        let material = v.grass_work();
        assert_eq!(material.scatter_lists_examined, lists);
        f.world.set_mesh(edited_mesh, &plane);
        f.prepare(&mut v, &s, &[]);
        let edited = v.grass_work();
        assert_eq!(edited.scatter_lists_examined, lists);
        let full_upload = 20 * u64::from(lists);
        assert_eq!(
            (first.scatter_reset_bytes, edited.scatter_reset_bytes),
            (full_upload, 20)
        );
        assert_eq!(
            (moving.scatter_reset_bytes, material.scatter_reset_bytes),
            (0, 0)
        );

        // Doubling the capacity adds 128 instance rows and 128 indices per draw list.
        view.max_scatter *= 2;
        v.set_grass(Some(view));
        f.prepare(&mut v, &s, &[]);
        let extra = v.memory().grass_bytes - bytes;
        assert_eq!(extra, 128 * (128 + 4 * u64::from(lists)));
        assert_eq!(v.grass_work().scatter_reset_bytes, full_upload);
        record(
            "scatter-draws",
            json!({"lists": lists}),
            json!({
                "initial_bytes": first.scatter_reset_bytes, "moving_lists": moving.scatter_lists_examined,
                "moving_bytes": moving.scatter_reset_bytes, "same_topology_lists": same_topology.scatter_lists_examined,
                "material_bytes": material.scatter_reset_bytes,
                "mesh_bytes": edited.scatter_reset_bytes, "extra_capacity_bytes": extra,
            }),
        );
    }
}

#[test]
fn post_processing_targets_follow_render_pixels_and_bloom_uses_its_fixed_height() {
    let f = Fixture::new();
    let r = f.gpu.renderer();
    if r.supports_ambient_occlusion().is_err() {
        return;
    }
    let mut v = f.viewport();
    v.set_temporal_anti_aliasing(r, Some(TemporalAntiAliasing::DEFAULT));
    v.set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .unwrap();
    v.set_bloom(r, Some(Bloom::NATURAL));
    v.set_water_reflections(r, Some(WaterReflections::default()));
    assert!(v.water_reflections().is_some() && v.temporal_anti_aliasing().is_some());
    let mut first = None;
    for side in [64, 128, 256] {
        v.resize(r, side, side);
        f.prepare(&mut v, &scene(Lights::None), &[]);
        let m = v.memory();
        let pixels = side * side;
        let base = first.get_or_insert(m);
        assert_eq!(m.bloom_texture_bytes, base.bloom_texture_bytes);
        assert!(
            m.bloom_texture_bytes > 0
                && m.ambient_occlusion_texture_bytes > 0
                && m.temporal_anti_aliasing_bytes > 0
                && m.water_reflection_texture_bytes > 0
        );
        record(
            "viewport-targets",
            json!({ "pixels": pixels }),
            json!({
                "bloom_bytes": m.bloom_texture_bytes,
                "ao_bytes": m.ambient_occlusion_texture_bytes,
                "taa_bytes": m.temporal_anti_aliasing_bytes,
                "reflection_bytes": m.water_reflection_texture_bytes
            }),
        );
    }
    v.set_temporal_anti_aliasing(r, None);
    v.set_ambient_occlusion(r, None).unwrap();
    v.set_bloom(r, None);
    v.set_water_reflections(r, None);
    assert!(v.water_reflections().is_none() && v.temporal_anti_aliasing().is_none());
    let m = v.memory();
    assert_eq!(
        (
            m.bloom_texture_bytes,
            m.ambient_occlusion_texture_bytes,
            m.temporal_anti_aliasing_bytes,
            m.water_reflection_texture_bytes
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn rebuilding_a_churned_retained_grid_preserves_the_survivors_and_reused_slots() {
    let mut f = Fixture::new();
    let s = scene(Lights::SunShadows);
    let all = f.instances(4096, 4096);
    let ids: Vec<_> = all.iter().map(|&i| f.world.add_instance(i)).collect();
    let mut v = f.viewport();
    f.prepare(&mut v, &s, &[]);
    for &id in &ids[1024..] {
        f.world.remove_instance(id);
    }
    let rebuilt = f.prepare(&mut v, &s, &[]);
    assert_eq!(rebuilt.regrouped, 1024);
    let mut survivors = all[..1024].to_vec();
    let newcomer = f.at(1, glam::Vec3::NEG_Z * 8.0);
    survivors.push(newcomer);
    let replacement = f.world.add_instance(newcomer);
    let reused = f.prepare(&mut v, &s, &[]);
    assert_eq!(
        (reused.instance_writes, reused.retained_slots_examined),
        (1, 1)
    );
    for id in ids[..1024].iter().chain([&replacement]) {
        f.world.remove_instance(*id);
    }
    let mut reference = f.viewport();
    let listed = f.prepare(&mut reference, &s, &survivors);
    assert_eq!(
        (
            reused.visible,
            reused.draws,
            reused.shadow_visible,
            reused.shadow_draws
        ),
        (
            listed.visible,
            listed.draws,
            listed.shadow_visible,
            listed.shadow_draws
        )
    );
}

#[test]
fn switching_quality_profiles_updates_the_world_and_viewport_in_both_directions() {
    use render_engine::{cloud_shadows::CloudShadows, quality::QualityProfile};
    let mut f = Fixture::new();
    let mut v = f.viewport();
    let caps = f.gpu.renderer().capabilities();
    let clouds = Some(CloudShadows::default());
    for profile in [
        QualityProfile::High,
        QualityProfile::Low,
        QualityProfile::Medium,
        QualityProfile::High,
    ] {
        let q = profile.resolve(&caps);
        q.apply_particles(&mut f.world);
        q.apply_textures(&mut f.world);
        q.apply_water(&mut v);
        q.apply_light_shafts(&mut v);
        q.apply_cloud_shadows(&mut v, clouds);
        assert_eq!(
            f.world.cosmetic_particle_scale(),
            q.settings.cosmetic_particles
        );
        assert_eq!(f.world.texture_anisotropy(), q.settings.texture_anisotropy);
        assert_eq!(v.water_effects(), q.settings.water);
        assert_eq!(v.light_shafts(), q.settings.light_shafts);
        assert_eq!(
            v.cloud_shadows(),
            clouds.filter(|_| q.settings.cloud_shadows)
        );
    }
}

#[test]
fn retained_instances_change_passes_when_a_material_becomes_water() {
    use glam::Vec3;
    use render_engine::{
        material::{StandardMaterial, WaterMaterial},
        renderer::Viewport,
    };
    let mut f = Fixture::new();
    let mut v = f.viewport();
    let scene = scene(Lights::SunShadows);
    let instance = f.at(0, Vec3::new(0.0, 0.0, -3.0));
    let handle = f.world.add_instance(instance);
    let render =
        |f: &Fixture, v: &mut Viewport| f.gpu.render(v, &f.world, &scene, &[]).unwrap().rgba;
    let original = render(&f, &mut v);
    let before = f.world.work();
    f.world
        .set_water_material(instance.material, &WaterMaterial::default());
    let water = render(&f, &mut v);
    assert_ne!(water, original);
    assert_eq!(v.work().regrouped, 1);
    assert_eq!((f.world.work() - before).material_builds, 1);
    // Compare the retained row with a new listed draw of this same water material.
    f.world.remove_instance(handle);
    let listed = f.gpu.render(&mut v, &f.world, &scene, &[instance]).unwrap();
    assert_eq!(water, listed.rgba);

    f.world.add_instance(instance);
    f.world.set_material(
        instance.material,
        &StandardMaterial {
            base_color: glam::Vec4::splat(0.2),
            ..Default::default()
        },
    );
    assert_eq!(render(&f, &mut v), original);
}

#[test]
fn repeated_kit_texture_references_read_and_upload_each_color_space_once() {
    use render_engine_kits::{FromFn, Kit, Loader, texture::Encoding};
    use std::{cell::Cell, path::Path};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("kits/tests/fixtures/kit");
    let reads = Cell::new(0);
    let kit = Kit::open(FromFn(|path: &str| {
        reads.set(reads.get() + 1);
        std::fs::read(root.join(path)).ok()
    }))
    .unwrap();
    let scene = kit.scene("fixture.kit.tree", "default").unwrap();
    let color = scene.parts[0].material.base_color_texture.as_ref().unwrap();
    let mut data = color.clone();
    data.srgb = false;
    let mut f = Fixture::new();
    for references in [2, 32, 1024] {
        let mut loader = Loader::new(Encoding::Rgba8);
        let before = f.world.work();
        reads.set(0);
        let color_id = loader.texture(&mut f.world, &kit, color).unwrap();
        let data_id = loader.texture(&mut f.world, &kit, &data).unwrap();
        assert_ne!(color_id, data_id);
        let hits = allocation_counter::measure(|| {
            for i in 2..references {
                let (texture, id) = if i % 2 == 0 {
                    (color, color_id)
                } else {
                    (&data, data_id)
                };
                assert_eq!(loader.texture(&mut f.world, &kit, texture).unwrap(), id);
            }
        });
        let uploads = (f.world.work() - before).texture_uploads;
        assert_eq!((reads.get(), uploads), (2, 2));
        assert_eq!(hits.count_total, 0, "warm references allocate");
        record(
            "kit-textures",
            json!({ "references": references }),
            json!({ "file_reads": reads.get(), "texture_uploads": uploads, "hit_allocations": hits.count_total }),
        );
    }
}

/// Overlapping translucent cubes have identical coverage and never write depth. Their work
/// grows with the layers while a single masked cube behind them keeps its shading and depth work.
#[test]
fn fragment_statistics_separate_masked_and_blended_draws() {
    use render_engine::material::{AlphaMode, StandardMaterial};
    let mut f = Fixture::new();
    if !f
        .gpu
        .device
        .features()
        .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
    {
        return;
    }
    let mut v = f.viewport();
    let masked = f.world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        ..Default::default()
    });
    let blended = f.world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        base_color: glam::Vec4::new(1.0, 0.1, 0.1, 0.5),
        ..Default::default()
    });
    let back = super::Instance {
        material: masked,
        ..f.at(0, glam::Vec3::NEG_Z * 4.0)
    };
    let front = super::Instance {
        material: blended,
        ..f.at(0, glam::Vec3::NEG_Z * 2.0)
    };
    let queries = super::fragment_queries::FragmentQueries::new(&f.gpu);
    for split in [false, true] {
        let mut s = scene(Lights::None);
        if split {
            if !f
                .gpu
                .device
                .features()
                .contains(wgpu::Features::FLOAT32_FILTERABLE)
            {
                continue;
            }
            s.sky = Some(render_engine::scene::Sky {
                environment_intensity: None,
                ..Default::default()
            });
        }
        let mut baseline = None;
        for layers in [1, 4, 16] {
            let mut instances = vec![front; layers];
            instances.push(back);
            v.set_fragment_statistics(None);
            let plain = f.gpu.render(&mut v, &f.world, &s, &instances).unwrap();
            v.set_fragment_statistics(Some(queries.set.clone()));
            let observed = f.gpu.render(&mut v, &f.world, &s, &instances).unwrap();
            assert_eq!(plain.rgba, observed.rgba);
            let counts = queries.counts(&f.gpu);
            let [opaque, alpha, depth] = counts;
            assert!(
                opaque > 0 && alpha > 0 && depth > 0,
                "split {split}, layers {layers}: {counts:?}"
            );
            let &[o, a, d] = &*baseline.get_or_insert(counts);
            assert_eq!(counts, [o, a * layers as u64, d]);
            if !split {
                record(
                    "fragment-overdraw",
                    json!({"layers": layers}),
                    json!({"opaque":opaque, "blended":alpha, "depth":depth}),
                );
            }
        }
    }
}

#[test]
fn root_grid_storage_grows_with_its_border() {
    use render_engine::{
        mesh::MeshData,
        virtual_geometry::{ClusterMeshData, GridClusters},
    };
    for cells in [16, 64, 256] {
        let side = cells + 1;
        let positions: Vec<_> = (0..side * side)
            .map(|i| glam::Vec3::new((i % side) as f32, 0.0, (i / side) as f32))
            .collect();
        let mesh = MeshData {
            normals: vec![glam::Vec3::Y; positions.len()],
            positions,
            ..Default::default()
        };
        let data = ClusterMeshData::from_grid(
            mesh,
            cells,
            GridClusters {
                cluster_cells: 4,
                drop_levels: u32::MAX,
                ..Default::default()
            },
        )
        .unwrap();
        data.validate().unwrap();
        assert_eq!(data.clusters.len(), 1);
        let indices = &data.mesh.indices;
        // Four outer edges preserve every source cell boundary. The 24 shared edges of
        // the 4 × 4 fans each contribute one triangle from each adjacent fan.
        assert_eq!(indices.len(), 3 * (4 * cells as usize + 48));
        record(
            "grid-root-storage",
            json!({"cells_per_side": cells}),
            json!({"index_bytes": indices.capacity() * size_of::<u32>(),
                   "cluster_slots": data.clusters.capacity()}),
        );
    }
}

#[test]
fn grass_storage_reuses_fragmented_gpu_buffers() {
    use render_engine::grass::{ScatterLevel, ScatterSpecies};

    let mut f = Fixture::new();
    assert_eq!(f.world.grass_memory(), 0);
    f.world.set_grass_species(&[GrassSpecies::MEADOW]);
    let grass_bytes = f.world.grass_memory();
    assert!(grass_bytes > 0);
    f.world.set_grass_scatter(&[ScatterSpecies::stones(
        vec![ScatterLevel {
            distance: 32.0,
            parts: vec![(f.cube, f.materials[0])],
        }],
        1.0,
    )]);
    let species_bytes = f.world.grass_memory();
    assert!(species_bytes > grass_bytes);
    let tile = GrassTile {
        origin: Vec2::ZERO,
        size: 2.0,
        samples: 2,
        heights: vec![0.0; 4],
        coverage: vec![[255; 4]; 4],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: Default::default(),
    };
    let scattered_tile = GrassTile {
        scatter: vec![[255; 4]; 4],
        ..tile.clone()
    };
    for count in [8, 64, 512] {
        let ids: Vec<_> = (0..count).map(|_| f.world.add_grass_tile(&tile)).collect();
        let full = f.world.grass_memory();
        // Eight data words and a 48-byte GPU header per tile, in power-of-two buffers.
        let tile_bytes = ((count * 32u64).next_power_of_two().max(256))
            + (count * 48u64).next_power_of_two().max(256);
        assert_eq!(full, species_bytes + tile_bytes);
        for id in ids.iter().step_by(2) {
            f.world.remove_grass_tile(*id);
        }
        let allocations = allocation_counter::measure(|| {
            assert_eq!(std::hint::black_box(&f.world).grass_memory(), full);
        })
        .count_total;
        let replacements: Vec<_> = (0..count / 2)
            .map(|_| f.world.add_grass_tile(&tile))
            .collect();
        let refilled = f.world.grass_memory();
        for id in ids.into_iter().chain(replacements) {
            f.world.remove_grass_tile(id);
        }
        let empty = f.world.grass_memory();
        let scattered_ids: Vec<_> = (0..count)
            .map(|_| f.world.add_grass_tile(&scattered_tile))
            .collect();
        let with_scatter = f.world.grass_memory() - species_bytes;
        // A scatter channel adds one word per sample. The four-sample data and header
        // now each occupy 48 bytes per tile before rounding to the buffer capacity.
        assert_eq!(
            with_scatter,
            2 * (count * 48u64).next_power_of_two().max(256)
        );
        for id in scattered_ids {
            f.world.remove_grass_tile(id);
        }
        record(
            "grass-storage-memory",
            json!({"tile_slots":count}),
            json!({
                "scatter_tile_buffer_bytes": with_scatter, "tile_buffer_bytes": full-species_bytes, "reuse_delta":refilled.abs_diff(full),
                "empty_delta":empty.abs_diff(full), "query_allocations":allocations,
            }),
        );
        assert_eq!((refilled, empty, allocations), (full, full, 0));
    }
}
