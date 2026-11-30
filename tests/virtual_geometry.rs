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
    renderer::{PrepareWork, Viewport},
    scene::*,
    virtual_geometry::{ClusterError, VirtualGeometry},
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
    };
    let listed = [terrain(&f, Vec3::ZERO), box_on_top];
    let mode = VirtualGeometry::Cut { pixels: 1.0 };
    let (a, wa) = render(&f, mode, &view, &listed);
    assert!(wa.virtual_clusters > 0);
    assert_eq!(
        wa.cpu_triangles,
        wa.virtual_triangles + 12,
        "the cut and the cube"
    );
    // The same terrain retained.
    let id = f.world.add_instance(terrain(&f, Vec3::ZERO));
    let (b, wb) = render(&f, mode, &view, &[box_on_top]);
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
