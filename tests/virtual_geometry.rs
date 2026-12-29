//! Opt-in virtual geometry (#165): a cluster mesh draws its source as an ordinary mesh by
//! default, and with `VirtualGeometry::Cut` the cut its camera's view of the errors picks:
//! the source at a zero budget, fewer triangles farther away, never a crack, in every view.

#[path = "../examples/virtual_geometry/heightfield.rs"]
mod heightfield;

use glam::{Mat4, Vec3};
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{GpuCutView, PrepareWork, Viewport},
    scene::*,
    virtual_geometry::{ClusterError, CutSelection, VirtualGeometry},
    world::{Instance, MaterialId, MeshId, ShadowCasting, World},
};

const SIZE: u32 = 192;
/// Nothing in the scene is this colour: a pixel of it is a crack (or the sky).
const CLEAR: Vec3 = Vec3::new(1.0, 0.0, 1.0);

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: CLEAR,
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 2_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

struct Fixture {
    gpu: Headless,
    world: World,
    terrain: MeshId,
    material: MaterialId,
    leaves: u32,
    source_triangles: u64,
}

fn fixture() -> Option<Fixture> {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return None;
    };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    // 8 × 8 leaves of 8 × 8 quads, 0.5 m apart: a 32 m square, four levels.
    let data = heightfield::build(8, 3, 0.5);
    let leaves = data.clusters.iter().filter(|c| c.lod.error == 0.0).count() as u32;
    let terrain = world.add_cluster_mesh(&data).expect("a valid hierarchy");
    Some(Fixture {
        gpu,
        world,
        terrain,
        material,
        leaves,
        source_triangles: 64 * 64 * 2,
    })
}

fn terrain(f: &Fixture, at: Vec3) -> Instance {
    Instance {
        mesh: f.terrain,
        material: f.material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn render(
    f: &Fixture,
    mode: VirtualGeometry,
    scene: &Scene,
    instances: &[Instance],
) -> (Frame, PrepareWork) {
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE, SIZE);
    viewport.set_virtual_geometry(mode);
    let frame = f
        .gpu
        .render(&mut viewport, &f.world, scene, instances)
        .unwrap();
    (frame, viewport.work())
}

/// The same frame with the cut selected and culled by the compute pass (`CutSelection::Gpu`,
/// #195), and what each view drew of it; `None` where the device cannot.
fn render_on_gpu(
    f: &Fixture,
    mode: VirtualGeometry,
    scene: &Scene,
    instances: &[Instance],
) -> Option<(Frame, PrepareWork, Vec<GpuCutView>)> {
    let renderer = f.gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    viewport.set_virtual_geometry(mode);
    if viewport
        .set_cut_selection(renderer, CutSelection::Gpu)
        .is_err()
    {
        assert!(!renderer.supports_gpu_cut());
        assert_eq!(viewport.cut_selection(), CutSelection::Cpu);
        eprintln!("skipped: the device cannot select a cut on the GPU");
        return None;
    }
    assert_eq!(viewport.cut_selection(), CutSelection::Gpu);
    let frame = f
        .gpu
        .render(&mut viewport, &f.world, scene, instances)
        .unwrap();
    assert_eq!(viewport.virtual_geometry(), mode);
    assert!(viewport.memory().gpu_cut_bytes > 0);
    let views = pollster::block_on(renderer.read_gpu_cut(&viewport)).expect("a readback");
    Some((frame, viewport.work(), views))
}

/// The compute pass drew what the CPU path draws: the same frame bit for bit, and the same
/// triangles in the camera's view and over the shadow views.
fn assert_same_cut(
    f: &Fixture,
    mode: VirtualGeometry,
    scene: &Scene,
    instances: &[Instance],
    at: &str,
) {
    let (cpu, w) = render(f, mode, scene, instances);
    let Some((gpu, wg, views)) = render_on_gpu(f, mode, scene, instances) else {
        return;
    };
    assert_eq!(differing(&cpu, &gpu), 0, "{at}: the frames differ");
    assert_eq!(views.len() as u32, w.views, "{at}");
    // The GPU path still counts the ordinary meshes' triangles on the CPU.
    assert_eq!(
        views[0].triangles + wg.cpu_triangles,
        w.cpu_triangles,
        "{at}: {views:?}"
    );
    let shadows: u64 = views[1..].iter().map(|v| v.triangles).sum();
    assert_eq!(
        shadows + wg.cpu_shadow_triangles,
        w.cpu_shadow_triangles,
        "{at}: {views:?}"
    );
    // `prepare` selected nothing itself.
    assert_eq!(
        (wg.virtual_clusters, wg.virtual_groups_tested),
        (0, 0),
        "{at}"
    );
    assert_eq!(
        wg.virtual_source_triangles, w.virtual_source_triangles,
        "{at}"
    );
    assert!(wg.virtual_gpu_tests > 0, "{at}");
}

fn differing(a: &Frame, b: &Frame) -> usize {
    let (a, b) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Pixels of the clear colour: with the terrain filling the view, cracks.
fn holes(frame: &Frame) -> usize {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 200 && p[1] < 40 && p[2] > 200)
        .count()
}

#[test]
fn streamed_grid_draws_the_same_uv1_texture_as_the_original_root() {
    use render_engine::material::{TextureData, UvChannel};
    use render_engine::virtual_geometry::{ClusterMeshData, GridClusters};
    let Some(mut f) = fixture() else { return };
    let full = heightfield::build(4, 3, 0.5);
    let mut mesh = full.mesh;
    mesh.uvs_1 = mesh
        .positions
        .iter()
        .map(|p| glam::Vec2::new(p.x, p.z) / 16.0)
        .collect();
    let root = full.clusters.last().unwrap().indices.clone();
    mesh.indices = mesh.indices[root.start as usize..root.end as usize].to_vec();
    let reference = f.world.add_mesh(&mesh);
    let lod = ClusterMeshData::from_grid(
        mesh,
        32,
        GridClusters {
            cluster_cells: 4,
            drop_levels: u32::MAX,
            ..Default::default()
        },
    )
    .unwrap();
    let streamed = f.world.add_cluster_mesh(&lod).unwrap();
    let texture = f.world.add_texture(&TextureData {
        width: 2,
        height: 1,
        format: render_engine::wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![vec![255, 0, 0, 255, 0, 255, 0, 255]],
        sampler: Default::default(),
    });
    let painted = StandardMaterial {
        base_color_texture: Some(texture),
        base_color_channel: UvChannel::Uv1,
        unlit: true,
        ..Default::default()
    };
    let uv1 = f.world.add_material(&painted);
    let uv0 = f.world.add_material(&StandardMaterial {
        base_color_channel: UvChannel::Uv0,
        ..painted
    });
    let view = scene(Vec3::new(0.0, 22.0, 5.0), Vec3::ZERO);
    let draw = |mesh, material| {
        render(
            &f,
            VirtualGeometry::Off,
            &view,
            &[Instance {
                mesh,
                material,
                ..terrain(&f, Vec3::ZERO)
            }],
        )
        .0
    };
    let original = draw(reference, uv1);
    assert_eq!(differing(&original, &draw(streamed, uv1)), 0);
    assert!(differing(&original, &draw(streamed, uv0)) > 100);
}

#[test]
fn off_draws_the_source_as_an_ordinary_mesh_and_a_zero_budget_the_same() {
    let Some(f) = fixture() else { return };
    let view = scene(Vec3::new(0.0, 30.0, 18.0), Vec3::ZERO);
    let instances = [terrain(&f, Vec3::ZERO)];
    let (off, w_off) = render(&f, VirtualGeometry::Off, &view, &instances);
    let (zero, w_zero) = render(&f, VirtualGeometry::Cut { pixels: 0.0 }, &view, &instances);
    assert_eq!(w_off.virtual_clusters, 0);
    assert_eq!(w_off.cpu_triangles, f.source_triangles);
    // A zero budget picks every source cluster: the same triangles, the same image.
    assert_eq!(w_zero.virtual_clusters, f.leaves);
    assert_eq!(w_zero.virtual_triangles, f.source_triangles);
    assert_eq!(w_zero.virtual_source_triangles, f.source_triangles);
    assert_eq!(w_zero.cpu_triangles, f.source_triangles);
    assert_eq!(holes(&off), 0, "the terrain fills the view");
    assert_eq!(differing(&off, &zero), 0);
    // The compute pass selects the same: every source cluster, in the frame of Off bit for bit.
    let zero_px = VirtualGeometry::Cut { pixels: 0.0 };
    if let Some((gpu, _, views)) = render_on_gpu(&f, zero_px, &view, &instances) {
        assert_eq!(views[0].triangles, f.source_triangles, "{views:?}");
        assert_eq!(differing(&off, &gpu), 0);
    }
    assert_same_cut(&f, zero_px, &view, &instances, "0 px");
}

#[test]
fn a_cut_draws_fewer_triangles_far_away_without_cracks_in_any_view() {
    let Some(f) = fixture() else { return };
    let instances = [terrain(&f, Vec3::ZERO)];
    let mut previous = u64::MAX;
    // Farther and farther, looking straight down so the terrain fills the view.
    for height in [20.0, 45.0, 90.0] {
        let view = scene(Vec3::new(0.0, height, 0.01), Vec3::ZERO);
        let fov = 50f32.to_radians();
        // Keep the 32 m square filling the view: narrower at the larger heights.
        let mut view = view;
        view.camera.fov_y = fov.min(2.0 * (12.0 / height).atan());
        let (source, _) = render(&f, VirtualGeometry::Off, &view, &instances);
        for pixels in [0.5, 1.0, 4.0] {
            let (cut, w) = render(&f, VirtualGeometry::Cut { pixels }, &view, &instances);
            let at = format!("{height} m, {pixels} px");
            assert!(w.virtual_triangles <= f.source_triangles, "{at}");
            assert_eq!(holes(&cut), 0, "{at}: cracks");
            assert_eq!(holes(&source), 0, "{at}");
            if pixels == 4.0 {
                if height == 90.0 {
                    assert!(w.virtual_triangles < f.source_triangles, "{at}: {w:?}");
                }
                assert!(
                    w.virtual_triangles <= previous,
                    "{at}: farther draws no more"
                );
                previous = w.virtual_triangles;
            }
            // Each view draws what of the cut it sees: at most all of it, in each cascade.
            assert!(w.cpu_triangles <= w.virtual_triangles, "{at}");
            assert!(w.cpu_shadow_triangles <= 4 * w.virtual_triangles, "{at}");
            assert_same_cut(&f, VirtualGeometry::Cut { pixels }, &view, &instances, &at);
        }
    }
}

#[test]
fn cluster_meshes_mix_with_ordinary_meshes_and_listed_with_retained() {
    let Some(mut f) = fixture() else { return };
    let cube = f.world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let view = scene(Vec3::new(0.0, 30.0, 18.0), Vec3::ZERO);
    let box_on_top = Instance {
        mesh: cube,
        material: f.material,
        world_from_local: Mat4::from_translation(Vec3::new(0.0, 14.0, 0.0)),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let listed = [terrain(&f, Vec3::ZERO), box_on_top];
    let mode = VirtualGeometry::Cut { pixels: 1.0 };
    let (a, wa) = render(&f, mode, &view, &listed);
    assert!(wa.virtual_clusters > 0);
    assert_same_cut(&f, mode, &view, &listed, "listed");
    assert_eq!(
        wa.cpu_triangles,
        wa.virtual_triangles + 12,
        "the cut and the cube"
    );
    // The same terrain retained.
    let id = f.world.add_instance(terrain(&f, Vec3::ZERO));
    let (b, wb) = render(&f, mode, &view, &[box_on_top]);
    assert_same_cut(&f, mode, &view, &[box_on_top], "retained");
    f.world.remove_instance(id);
    assert_eq!(
        (wb.virtual_clusters, wb.virtual_triangles, wb.cpu_triangles),
        (wa.virtual_clusters, wa.virtual_triangles, wa.cpu_triangles)
    );
    assert_eq!(differing(&a, &b), 0);
}

#[test]
fn an_inconsistent_hierarchy_is_refused() {
    let Some(mut f) = fixture() else { return };
    let mut data = heightfield::build(4, 1, 1.0);
    data.clusters[0].parent = None;
    assert!(matches!(
        f.world.add_cluster_mesh(&data),
        Err(ClusterError::Group { .. })
    ));
}

/// Pixels the cut leaves at the clear colour where the source drew terrain: cracks.
fn cracks(source: &Frame, cut: &Frame) -> usize {
    let clear = |p: &[u8; 4]| p[0] > 200 && p[1] < 40 && p[2] > 200;
    let (s, c) = (source.rgba.as_chunks::<4>().0, cut.rgba.as_chunks::<4>().0);
    s.iter()
        .zip(c)
        .filter(|(s, c)| clear(c) && !clear(s))
        .count()
}

#[test]
fn a_cut_mixing_levels_across_an_oblique_view_has_no_cracks() {
    let Some(mut f) = fixture() else { return };
    // A 128 m square of 256 × 256 quads, six levels.
    let large = heightfield::build(8, 5, 0.5);
    let uniform: Vec<u32> = (0..=5).map(|l| 1u32 << (2 * (5 - l))).collect();
    let mesh = f.world.add_cluster_mesh(&large).unwrap();
    let instances = [Instance {
        mesh,
        ..terrain(&f, Vec3::ZERO)
    }];
    let source_triangles = 256 * 256 * 2;
    // Low over the near edge, looking across: fine clusters near, coarse ones far.
    let view = scene(Vec3::new(4.0, 16.0, 70.0), Vec3::new(0.0, 0.0, -40.0));
    let (source, _) = render(&f, VirtualGeometry::Off, &view, &instances);
    let mut mixed = 0;
    for pixels in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let (cut, w) = render(&f, VirtualGeometry::Cut { pixels }, &view, &instances);
        assert_eq!(cracks(&source, &cut), 0, "{pixels} px");
        let mode = VirtualGeometry::Cut { pixels };
        assert_same_cut(&f, mode, &view, &instances, &format!("{pixels} px"));
        // Neither all source nor a single root: levels mix along the view.
        // (A single level would be 4^k clusters.)
        if w.virtual_triangles < source_triangles && !uniform.contains(&w.virtual_clusters) {
            mixed += 1;
        }
    }
    assert!(mixed >= 2, "only {mixed} budgets mixed levels");
}

/// Each view culls the cut cluster by cluster, and an instance's neighbouring clusters draw as
/// one range: an oblique view draws less than the cut, in fewer draws than clusters, with the
/// image of drawing every cluster on its own (the source frame's, within the cut's error).
#[test]
fn views_cull_the_cut_by_cluster_and_merge_neighbours() {
    let Some(mut f) = fixture() else { return };
    let large = heightfield::build(8, 5, 0.5);
    let mesh = f.world.add_cluster_mesh(&large).unwrap();
    let instances = [Instance {
        mesh,
        ..terrain(&f, Vec3::ZERO)
    }];
    let view = scene(Vec3::new(4.0, 16.0, 70.0), Vec3::new(0.0, 0.0, -40.0));
    let (_, w) = render(&f, VirtualGeometry::Cut { pixels: 1.0 }, &view, &instances);
    assert!(w.cpu_triangles < w.virtual_triangles, "{w:?}");
    assert!(w.cpu_shadow_triangles < 4 * w.virtual_triangles, "{w:?}");
    assert!(w.virtual_draws_merged > 0, "{w:?}");
    assert!(w.draws < w.virtual_clusters, "{w:?}");
    // Each view walks the tree of groups: fewer tests than a box per selected cluster and view.
    assert!(
        w.bounds_tests < u64::from(w.virtual_clusters) * u64::from(w.views),
        "{w:?}"
    );
    // The walk tests the groups above and on the cut, far fewer than the clusters.
    assert!(
        (w.virtual_groups_tested as usize) < large.clusters.len() / 4,
        "{w:?}"
    );
}

/// `CutSelection::Gpu` (#195) against the CPU path on what the walks differ by: several
/// instances of two cluster meshes, scaled, turned and mirrored, some casting into no view or
/// the first cascade alone, under a sun, a shadowed spot light and a shadowed point light (a
/// light's range and six more views), beside an ordinary mesh.
#[test]
fn the_compute_pass_selects_and_culls_the_cut_of_the_walks() {
    let Some(mut f) = fixture() else { return };
    let large = f
        .world
        .add_cluster_mesh(&heightfield::build(8, 5, 0.5))
        .unwrap();
    let masked = f.world.add_material(&StandardMaterial {
        alpha_mode: render_engine::material::AlphaMode::Mask(0.5),
        double_sided: true,
        ..StandardMaterial::default()
    });
    let cube = f.world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let place = |mesh, material, m: Mat4, shadow| Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let first_cascade = ShadowCasting {
        sun_cascades: 1,
        ..ShadowCasting::ALL
    };
    let instances = [
        place(large, f.material, Mat4::IDENTITY, ShadowCasting::ALL),
        place(
            f.terrain,
            f.material,
            Mat4::from_translation(Vec3::new(-30.0, 9.0, 10.0))
                * Mat4::from_rotation_y(0.6)
                * Mat4::from_scale(Vec3::new(1.5, 3.0, 0.75)),
            first_cascade,
        ),
        place(
            f.terrain,
            masked,
            Mat4::from_translation(Vec3::new(25.0, 12.0, 20.0))
                * Mat4::from_rotation_x(0.4)
                * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
            ShadowCasting::ALL,
        ),
        place(
            large,
            f.material,
            Mat4::from_translation(Vec3::new(0.0, 30.0, -90.0))
                * Mat4::from_scale(Vec3::splat(0.4)),
            ShadowCasting::NONE,
        ),
        place(
            cube,
            f.material,
            Mat4::from_translation(Vec3::new(0.0, 14.0, 20.0)),
            ShadowCasting::ALL,
        ),
    ];
    let mut view = scene(Vec3::new(6.0, 26.0, 75.0), Vec3::new(0.0, 4.0, -20.0));
    view.point_lights.push(PointLight {
        position: Vec3::new(-20.0, 16.0, 15.0),
        range: 40.0,
        shadows: Some(LightShadows::POINT),
        ..PointLight::default()
    });
    view.spot_lights.push(SpotLight {
        position: Vec3::new(20.0, 30.0, 30.0),
        direction: Vec3::new(-0.2, -1.0, -0.3),
        range: 70.0,
        shadows: Some(LightShadows::SPOT),
        ..SpotLight::default()
    });
    for pixels in [0.0, 0.5, 1.0, 3.0, 8.0] {
        let mode = VirtualGeometry::Cut { pixels };
        assert_same_cut(&f, mode, &view, &instances, &format!("{pixels} px"));
    }
    // The same with the instances retained, and with the ordinary instances culled by the #71
    // compute pass beside the cut's.
    let ids: Vec<_> = instances.iter().map(|i| f.world.add_instance(*i)).collect();
    let mode = VirtualGeometry::Cut { pixels: 1.0 };
    assert_same_cut(&f, mode, &view, &[], "retained");
    let renderer = f.gpu.renderer();
    let (cpu, _) = render(&f, mode, &view, &[]);
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    viewport.set_virtual_geometry(mode);
    if viewport
        .set_cut_selection(renderer, CutSelection::Gpu)
        .is_ok()
        && viewport
            .set_culling(renderer, render_engine::renderer::Culling::GpuIndirect)
            .is_ok()
    {
        let both = f.gpu.render(&mut viewport, &f.world, &view, &[]).unwrap();
        assert_eq!(differing(&cpu, &both), 0, "with GPU culling");
        // A second frame reuses the buffers: nothing is allocated, and the frame is the same.
        let again = f.gpu.render(&mut viewport, &f.world, &view, &[]).unwrap();
        assert_eq!(viewport.work().allocations, 0);
        assert_eq!(differing(&cpu, &again), 0, "a second frame");
    }
    for id in ids {
        f.world.remove_instance(id);
    }
}

/// A cut's clusters draw with the opaque instances, before the blended ones: a blended
/// instance in front of a cluster mesh blends over it, as with virtual geometry off.
#[test]
fn a_blended_instance_blends_over_a_cut() {
    let Some(mut f) = fixture() else { return };
    let glass = f.world.add_material(&StandardMaterial {
        base_color: glam::Vec4::new(0.1, 0.9, 0.2, 0.5),
        alpha_mode: render_engine::material::AlphaMode::Blend,
        ..StandardMaterial::default()
    });
    let cube = f.world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let view = scene(Vec3::new(0.0, 30.0, 18.0), Vec3::ZERO);
    let instances = [
        terrain(&f, Vec3::ZERO),
        Instance {
            mesh: cube,
            material: glass,
            world_from_local: Mat4::from_translation(Vec3::new(0.0, 12.0, 0.0))
                * Mat4::from_scale(Vec3::new(12.0, 0.2, 12.0)),
            skin: None,
            shadow: ShadowCasting::NONE,
            appearance: Default::default(),
            previous_world_from_local: None,
        },
    ];
    let (off, _) = render(&f, VirtualGeometry::Off, &view, &instances);
    let zero = VirtualGeometry::Cut { pixels: 0.0 };
    let (cut, _) = render(&f, zero, &view, &instances);
    assert_eq!(differing(&off, &cut), 0, "the walks' cut");
    if let Some((gpu, ..)) = render_on_gpu(&f, zero, &view, &instances) {
        assert_eq!(differing(&off, &gpu), 0, "the compute pass's cut");
    }
}

/// A device without counted multi-draws (a browser's WebGPU, Metal) refuses
/// `CutSelection::Gpu`: the viewport stays on the walks and draws the same cut.
#[test]
fn a_device_without_counted_multi_draws_selects_on_the_cpu() {
    let Ok(gpu) = Headless::without(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT) else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    assert!(!renderer.supports_gpu_cut());
    let mut world = World::new(renderer);
    let material = world.add_material(&StandardMaterial::default());
    let mesh = world
        .add_cluster_mesh(&heightfield::build(8, 3, 0.5))
        .unwrap();
    let instances = [Instance {
        mesh,
        material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let view = scene(Vec3::new(0.0, 45.0, 0.01), Vec3::ZERO);
    let mut frames = Vec::new();
    for ask in [false, true] {
        let mut viewport = Viewport::new(renderer, SIZE, SIZE);
        viewport.set_virtual_geometry(VirtualGeometry::Cut { pixels: 2.0 });
        if ask {
            let refused = viewport.set_cut_selection(renderer, CutSelection::Gpu);
            assert_eq!(refused, Err(render_engine::renderer::GpuCutUnsupported));
        }
        assert_eq!(viewport.cut_selection(), CutSelection::Cpu);
        frames.push(
            gpu.render(&mut viewport, &world, &view, &instances)
                .unwrap(),
        );
        assert!(viewport.work().virtual_clusters > 0);
        assert_eq!(viewport.work().virtual_gpu_tests, 0);
        assert!(pollster::block_on(renderer.read_gpu_cut(&viewport)).is_none());
    }
    assert_eq!(differing(&frames[0], &frames[1]), 0);
}

/// `World::set_mesh` drops a cluster mesh's hierarchy; a viewport that drew its retained
/// instance at a cut draws the new mesh as an ordinary one from the next frame.
#[test]
fn a_retained_cluster_mesh_replaced_by_set_mesh_draws_as_an_ordinary_mesh() {
    let Some(mut f) = fixture() else { return };
    let view = scene(Vec3::new(0.0, 30.0, 18.0), Vec3::ZERO);
    let mode = VirtualGeometry::Cut { pixels: 1.0 };
    f.world.add_instance(terrain(&f, Vec3::ZERO));
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE, SIZE);
    viewport.set_virtual_geometry(mode);
    f.gpu.render(&mut viewport, &f.world, &view, &[]).unwrap();
    assert!(viewport.work().virtual_clusters > 0);

    let plane = MeshData::shape(Shape::Plane(glam::Vec2::splat(32.0)));
    f.world.set_mesh(f.terrain, &plane);
    let frame = f.gpu.render(&mut viewport, &f.world, &view, &[]).unwrap();
    let work = viewport.work();
    assert_eq!((work.virtual_clusters, work.cpu_triangles), (0, 2));
    // As a viewport that never saw the hierarchy draws it.
    let (fresh, _) = render(&f, mode, &view, &[]);
    assert_eq!(differing(&frame, &fresh), 0);
}

#[test]
fn streamed_tables_keep_resident_and_replacement_meshes_visible() {
    let Some(mut f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    let cut = VirtualGeometry::Cut { pixels: 1.0 };
    viewport.set_virtual_geometry(cut);
    if viewport
        .set_cut_selection(renderer, CutSelection::Gpu)
        .is_err()
    {
        assert!(!renderer.supports_gpu_cut());
        return;
    }
    let scene = scene(Vec3::new(0.0, 22.0, 52.0), Vec3::ZERO);
    let resident = terrain(&f, Vec3::new(-12.0, 0.0, 0.0));
    let resident_only = f
        .gpu
        .render(&mut viewport, &f.world, &scene, &[resident])
        .unwrap();
    for levels in [2, 4, 1, 3] {
        let data = heightfield::build(8, levels, 0.5);
        let mesh = f.world.add_cluster_mesh(&data).unwrap();
        let added = Instance {
            mesh,
            ..terrain(&f, Vec3::new(14.0, 0.0, 0.0))
        };
        let instances = [resident, added];
        let (reference, _) = render(&f, cut, &scene, &instances);
        assert!(
            differing(&reference, &resident_only) > 0,
            "replacement must be visible"
        );
        let frame = f
            .gpu
            .render(&mut viewport, &f.world, &scene, &instances)
            .unwrap();
        assert_eq!(differing(&frame, &reference), 0, "{levels} levels");
        f.world.remove_mesh(mesh);
    }
}
