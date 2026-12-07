//! Compact vertices (#165, `render_engine::compact`): a mesh stored at 16 bytes a vertex draws the
//! frame its full mesh draws, up to its quantization, through the usual pipelines: under a
//! shadowed sun, scaled, turned and mirrored, culled on the CPU or the GPU, as a cluster mesh at
//! a cut selected either way. Meshes that share border vertices and a quantum meet without
//! cracks.

#[path = "../examples/virtual_geometry/heightfield.rs"]
mod heightfield;

use glam::{Mat4, Quat, Vec3, Vec4};
use render_engine::{
    compact::CompactError,
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{Culling, Viewport},
    scene::*,
    virtual_geometry::{ClusterError, ClusterMeshData, CutSelection, VirtualGeometry},
    world::{Instance, MaterialId, MeshId, ShadowCasting, World},
};

const SIZE: u32 = 192;
/// Nothing in the scene is this colour: a pixel of it is a crack (or the sky).
const CLEAR: Vec3 = Vec3::new(1.0, 0.0, 1.0);
const QUANTUM: f32 = 1.0 / 512.0;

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

fn gpu() -> Option<Headless> {
    match Headless::new() {
        Ok(gpu) => Some(gpu),
        Err(_) => {
            eprintln!("skipped: no wgpu adapter");
            None
        }
    }
}

fn at(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: ShadowCasting::ALL,
    }
}

/// The heightfield of the virtual geometry example with a colour per vertex, so the colour
/// stream is exercised too.
fn coloured(data: &mut ClusterMeshData) {
    data.mesh.colors = data
        .mesh
        .positions
        .iter()
        .map(|p| Vec4::new(0.4 + 0.04 * p.y, 0.5, 0.6 - 0.03 * p.y, 1.0))
        .collect();
}

fn render(
    gpu: &Headless,
    world: &World,
    scene: &Scene,
    instances: &[Instance],
    setup: impl Fn(&mut Viewport),
) -> Frame {
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    setup(&mut viewport);
    gpu.render(&mut viewport, world, scene, instances)
        .expect("a frame")
}

/// Share of pixels whose channels differ by more than `limit`.
fn off(a: &Frame, b: &Frame, limit: u8) -> f64 {
    let (a, b) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
    let n = a
        .iter()
        .zip(b)
        .filter(|(x, y)| (0..3).any(|i| x[i].abs_diff(y[i]) > limit))
        .count();
    n as f64 / a.len() as f64
}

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
fn a_compact_mesh_draws_its_full_mesh_frame() {
    let Some(gpu) = gpu() else { return };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let mut data = heightfield::build(8, 3, 0.5);
    coloured(&mut data);
    let full = world.add_mesh(&data.mesh);
    let before = world.work().upload_bytes;
    let compact = world
        .add_compact_mesh(&data.mesh, QUANTUM)
        .expect("a compact mesh");
    let bytes = world.work().upload_bytes - before;
    let (vertices, indices) = (
        data.mesh.positions.len() as u64,
        data.mesh.indices.len() as u64,
    );
    assert_eq!(bytes, vertices * 16 + indices * 4, "16 bytes a vertex");
    let sphere = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 2.0,
        sectors: 24,
        stacks: 16,
    }));
    let view = scene(Vec3::new(4.0, 22.0, 26.0), Vec3::new(0.0, 4.0, 0.0));
    // Placed, scaled, turned and mirrored; a sphere beside it casts onto it.
    for (name, m) in [
        ("identity", Mat4::IDENTITY),
        (
            "turned",
            Mat4::from_scale_rotation_translation(
                Vec3::new(1.2, 2.0, 1.2),
                Quat::from_rotation_y(0.7),
                Vec3::new(1.0, -2.0, 0.5),
            ),
        ),
        ("mirrored", Mat4::from_scale(Vec3::new(-1.0, 1.5, 1.0))),
    ] {
        let ball = at(
            sphere,
            material,
            Mat4::from_translation(Vec3::new(2.0, 9.0, 1.0)),
        );
        let reference = render(&gpu, &world, &view, &[at(full, material, m), ball], |_| {});
        let frame = render(
            &gpu,
            &world,
            &view,
            &[at(compact, material, m), ball],
            |_| {},
        );
        assert_eq!(holes(&reference), 0, "{name}: the terrain fills the view");
        assert_eq!(holes(&frame), 0, "{name}: cracks");
        let share = off(&reference, &frame, 8);
        assert!(share < 0.01, "{name}: {:.3} % of pixels off", share * 100.0);
        // Culled on the GPU: the same frame as on the CPU.
        let culled = render(
            &gpu,
            &world,
            &view,
            &[at(compact, material, m), ball],
            |v| {
                if v.set_culling(gpu.renderer(), Culling::GpuIndirect).is_err() {
                    eprintln!("no GPU culling on this device");
                }
            },
        );
        assert_eq!(off(&frame, &culled, 0), 0.0, "{name}: GPU culling differs");
    }
}

#[test]
fn neighbours_sharing_a_quantum_meet_without_cracks() {
    let Some(gpu) = gpu() else { return };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let data = heightfield::build(8, 3, 0.5);
    // The same grid as two meshes, split along a column of shared vertices, each with its own
    // bounds (so its own origin on the quantum's grid).
    let side = 65u32;
    let split = 23u32;
    let half = |x0: u32, x1: u32| {
        let mut mesh = MeshData::default();
        let w = x1 - x0 + 1;
        for z in 0..side {
            for x in x0..=x1 {
                let i = (z * side + x) as usize;
                mesh.positions.push(data.mesh.positions[i]);
                mesh.normals.push(data.mesh.normals[i]);
            }
        }
        for z in 0..side - 1 {
            for x in 0..w - 1 {
                let a = z * w + x;
                let (b, c, d) = (a + 1, a + w + 1, a + w);
                mesh.indices.extend_from_slice(&[a, c, b, a, d, c]);
            }
        }
        mesh
    };
    let left = world.add_compact_mesh(&half(0, split), QUANTUM).unwrap();
    let right = world
        .add_compact_mesh(&half(split, side - 1), QUANTUM)
        .unwrap();
    let instances = [
        at(left, material, Mat4::IDENTITY),
        at(right, material, Mat4::IDENTITY),
    ];
    for (eye, target) in [
        (Vec3::new(-4.6, 3.0, 9.0), Vec3::new(-4.6, 1.0, -6.0)),
        (Vec3::new(0.0, 30.0, 18.0), Vec3::ZERO),
        (Vec3::new(-20.0, 6.0, 2.0), Vec3::new(0.0, 2.0, 0.0)),
    ] {
        let frame = render(&gpu, &world, &scene(eye, target), &instances, |_| {});
        assert_eq!(
            holes(&frame),
            0,
            "cracks along the shared border from {eye}"
        );
    }
}

#[test]
fn a_compact_cluster_mesh_draws_the_same_cut_selected_either_way() {
    let Some(gpu) = gpu() else { return };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let mut data = heightfield::build(8, 3, 0.5);
    coloured(&mut data);
    let full = world.add_cluster_mesh(&data).unwrap();
    let compact = world.add_compact_cluster_mesh(&data, QUANTUM).unwrap();
    let view = scene(Vec3::new(0.0, 5.0, 20.0), Vec3::new(0.0, 2.0, -10.0));
    let cut = |v: &mut Viewport| v.set_virtual_geometry(VirtualGeometry::Cut { pixels: 2.0 });
    let m = Mat4::from_scale(Vec3::new(1.0, 1.5, 1.0));
    let reference = render(&gpu, &world, &view, &[at(full, material, m)], cut);
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    cut(&mut viewport);
    let frame = gpu
        .render(&mut viewport, &world, &view, &[at(compact, material, m)])
        .unwrap();
    let work = viewport.work();
    assert!(work.virtual_clusters > 0);
    assert!(
        work.virtual_triangles < 64 * 64 * 2,
        "a cut, not the source"
    );
    assert_eq!(holes(&frame), 0, "cracks in the compact cut");
    let share = off(&reference, &frame, 8);
    assert!(
        share < 0.01,
        "{:.3} % of pixels off the full cut",
        share * 100.0
    );
    let renderer = gpu.renderer();
    let mut on_gpu = Viewport::new(renderer, SIZE, SIZE);
    cut(&mut on_gpu);
    if on_gpu
        .set_cut_selection(renderer, CutSelection::Gpu)
        .is_err()
    {
        eprintln!("skipped: no GPU cut selection on this device");
        return;
    }
    let gpu_frame = gpu
        .render(&mut on_gpu, &world, &view, &[at(compact, material, m)])
        .unwrap();
    assert_eq!(
        off(&frame, &gpu_frame, 0),
        0.0,
        "the compute pass's cut differs"
    );
}

#[test]
fn what_compact_vertices_cannot_hold_is_refused() {
    let Some(gpu) = gpu() else { return };
    let mut world = World::new(gpu.renderer());
    let textured = MeshData::shape(Shape::Plane(glam::Vec2::splat(2.0)));
    let mut textured_with_uvs = textured.clone();
    textured_with_uvs.uvs = vec![glam::Vec2::ZERO; textured.positions.len()];
    assert_eq!(
        world.add_compact_mesh(&textured_with_uvs, QUANTUM).err(),
        Some(CompactError::Attributes)
    );
    assert!(world.add_compact_mesh(&textured, QUANTUM).is_ok());
    let data = heightfield::build(4, 1, 1.0);
    assert!(matches!(
        world.add_compact_cluster_mesh(&data, 1e-4),
        Err(ClusterError::Compact(CompactError::Extent { .. }))
    ));
}
