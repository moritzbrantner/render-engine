//! Work contracts (BENCH-018; `docs/consumer-integration.md`, "Work contracts"): what
//! `Renderer::prepare` and the `World`'s edits do, counted by `Viewport::work` and
//! `World::work`, over a small matrix of instance counts and sparse or dense visibility.
//! Exact counts, not timings: a change that adds hidden, repeated or unrelated work fails here.

#[path = "work/clouds.rs"]
mod clouds;
#[path = "work/fragment_queries.rs"]
mod fragment_queries;
#[path = "work/impostor.rs"]
mod impostor;
#[path = "work/layered.rs"]
mod layered;
#[path = "work/mist.rs"]
mod mist;
#[path = "work/probe.rs"]
mod probe;
#[path = "work/wind.rs"]
mod wind;

#[path = "work/environment.rs"]
mod environment;
#[path = "work/evidence.rs"]
mod evidence;
#[path = "work/overlay.rs"]
mod overlay;
#[path = "work/parallax.rs"]
mod parallax;
#[path = "work/retained_churn.rs"]
mod retained_churn;
#[path = "work/sampling.rs"]
mod sampling;
#[path = "work/scaling.rs"]
mod scaling;
#[path = "work/stone.rs"]
mod stone;
#[path = "work/textures.rs"]
mod textures;
#[path = "work/timestamps.rs"]
mod timestamps;

use evidence::record;
use glam::{Mat4, Vec3};
use render_engine::{
    headless::Headless,
    material::{StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    renderer::{PrepareWork, Viewport},
    scene::*,
    world::{Instance, MaterialId, MeshId, World},
};
use serde_json::json;

/// Instance counts: small, medium and the size of the oracle's `many_instances` (about
/// 22 400 instances) as the large control.
const SIZES: [u32; 3] = [64, 1024, 22_400];
/// Instances the camera sees in a sparse scene; the rest stand behind it.
const SPARSE: u32 = 8;

#[derive(Clone, Copy)]
enum Lights {
    None,
    SunShadows,
    PointShadows,
}

/// A camera at the origin looking down −Z with a 90° square view.
fn scene(lights: Lights) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::ZERO,
            target: Vec3::NEG_Z,
            up: Vec3::Y,
            fov_y: 90f32.to_radians(),
            near: 0.1,
            ev100: 10.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::ZERO,
        sun: matches!(lights, Lights::SunShadows).then(|| Sun {
            direction: Vec3::new(0.2, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 100.0,
        },
        point_lights: match lights {
            Lights::PointShadows => vec![PointLight {
                position: Vec3::new(0.0, 5.0, -10.0),
                range: 30.0,
                shadows: Some(LightShadows::POINT),
                ..PointLight::default()
            }],
            _ => Vec::new(),
        },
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
    cube: MeshId,
    materials: [MaterialId; 2],
}

impl Fixture {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let materials = [0.2, 0.8].map(|g| {
            world.add_material(&StandardMaterial {
                base_color: glam::Vec4::new(g, g, g, 1.0),
                ..StandardMaterial::default()
            })
        });
        Self {
            gpu,
            world,
            cube,
            materials,
        }
    }

    fn at(&self, i: u32, translation: Vec3) -> Instance {
        Instance {
            mesh: self.cube,
            material: self.materials[i as usize % 2],
            world_from_local: Mat4::from_translation(translation),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        }
    }

    /// `n` unit cubes on a 10 × 10 m grid, the first `visible` 10 m in front of the camera,
    /// the rest 10 m behind it.
    fn instances(&self, n: u32, visible: u32) -> Vec<Instance> {
        (0..n)
            .map(|i| {
                let (x, y) = ((i % 150) as f32, (i / 150) as f32);
                let z = if i < visible { -10.0 } else { 10.0 };
                self.at(i, Vec3::new(x / 15.0 - 5.0, y / 15.0 - 5.0, z))
            })
            .collect()
    }

    fn prepare(
        &self,
        viewport: &mut Viewport,
        scene: &Scene,
        instances: &[Instance],
    ) -> PrepareWork {
        self.gpu
            .renderer()
            .prepare(viewport, &self.world, scene, instances);
        viewport.work()
    }

    fn viewport(&self) -> Viewport {
        Viewport::new(self.gpu.renderer(), 64, 64)
    }
}

/// Culling tests every listed instance once per view, however few the views keep (no hierarchy
/// for listed instances: `O(N · V)`), while what the camera keeps alone drives its draws and its share of the
/// visible-index upload. Each light dimension adds its own exact term.
#[test]
fn culling_is_linear_in_instances_and_views_and_uploads_follow_visibility() {
    let f = Fixture::new();
    let mut viewport = f.viewport();
    let none = scene(Lights::None);
    // A viewport's first frame without local lights also uploads the table of empty clusters,
    // which the frames after keep.
    f.prepare(&mut viewport, &none, &[]);
    // Upload bytes per frame, by size: (sparse, dense).
    let mut bytes = Vec::new();
    for n in SIZES {
        let mut per_size = [0; 2];
        for (j, k) in [SPARSE, n].into_iter().enumerate() {
            let w = f.prepare(&mut viewport, &none, &f.instances(n, k));
            let at = format!("N = {n}, k = {k}");
            assert_eq!(w.instances, n, "{at}");
            assert_eq!(w.views, 1, "{at}");
            assert_eq!(w.bounds_tests, u64::from(n), "{at}");
            assert_eq!(w.visible, k, "{at}");
            assert_eq!(w.cpu_triangles, u64::from(k) * 12, "{at}");
            assert_eq!(w.cpu_shadow_triangles, 0, "{at}");
            // One draw per material, however many instances share it.
            assert_eq!(w.draws, 2, "{at}");
            assert_eq!((w.shadow_visible, w.shadow_draws), (0, 0), "{at}");
            record(
                if j == 0 {
                    "listed-sparse"
                } else {
                    "listed-dense"
                },
                json!({ "instances": n }),
                json!({ "bounds_tests": w.bounds_tests, "visible": w.visible,
                    "draws": w.draws, "upload_bytes": w.upload_bytes }),
            );
            per_size[j] = w.upload_bytes;
        }
        // Dense uploads one more visible index (4 bytes) per extra visible instance.
        assert_eq!(
            per_size[1] - per_size[0],
            4 * u64::from(n - SPARSE),
            "N = {n}"
        );
        bytes.push(per_size[0]);
    }
    // Sparse frames grow by the same bytes per instance (its instance data) at every size:
    // hidden instances cost their instance data and nothing that grows with them.
    let per_instance = (bytes[1] - bytes[0]) / u64::from(SIZES[1] - SIZES[0]);
    assert!(per_instance > 0);
    for (n, b) in SIZES.iter().zip(&bytes) {
        assert_eq!(
            b - bytes[0],
            per_instance * u64::from(n - SIZES[0]),
            "N = {n}"
        );
    }

    // A shadowed sun adds one view per cascade, each testing every instance.
    let cascades = SunShadows::default().num_cascades as u32;
    for n in [SIZES[0], SIZES[1]] {
        let w = f.prepare(
            &mut viewport,
            &scene(Lights::SunShadows),
            &f.instances(n, SPARSE),
        );
        assert_eq!(w.views, 1 + cascades, "N = {n}");
        assert_eq!(w.bounds_tests, u64::from(n * (1 + cascades)), "N = {n}");
        assert_eq!(w.visible, SPARSE, "N = {n}");
        assert_eq!(w.cpu_triangles, u64::from(SPARSE) * 12);
        assert_eq!(w.cpu_shadow_triangles, u64::from(w.shadow_visible) * 12);
        assert!(w.cpu_shadow_triangles > 0);
    }
    // A shadowed point light adds six cube faces plus one range test per instance.
    for n in [SIZES[0], SIZES[1]] {
        let w = f.prepare(
            &mut viewport,
            &scene(Lights::PointShadows),
            &f.instances(n, SPARSE),
        );
        assert_eq!(w.views, 7, "N = {n}");
        assert_eq!(w.bounds_tests, u64::from(n * 8), "N = {n}");
        assert_eq!(w.visible, SPARSE, "N = {n}");
    }
}

/// Preparing the same frame again repeats the same per-frame work, allocates nothing and
/// leaves the world's content alone.
#[test]
fn an_unchanged_frame_repeats_its_work_without_allocating() {
    let f = Fixture::new();
    let mut viewport = f.viewport();
    for lights in [Lights::None, Lights::SunShadows, Lights::PointShadows] {
        let scene = scene(lights);
        for n in [SIZES[0], SIZES[1]] {
            let instances = f.instances(n, SPARSE);
            f.prepare(&mut viewport, &scene, &instances);
            let world_before = f.world.work();
            let first = f.prepare(&mut viewport, &scene, &instances);
            let second = f.prepare(&mut viewport, &scene, &instances);
            assert_eq!(first.allocations, 0, "N = {n}");
            assert_eq!(second, first, "N = {n}");
            assert_eq!(f.world.work(), world_before, "prepare uploads no content");
        }
    }
}

/// One edit costs that edit alone, whatever else the world holds; a moved instance changes
/// nothing about the next `prepare`'s work, which is a full pass either way.
#[test]
fn one_mesh_material_or_transform_edit_costs_that_edit_alone() {
    let mut deltas = Vec::new();
    for meshes in [4, 256] {
        let mut f = Fixture::new();
        let shape = MeshData::shape(Shape::Cuboid(Vec3::ONE));
        let ids: Vec<MeshId> = (0..meshes).map(|_| f.world.add_mesh(&shape)).collect();
        let materials: Vec<MaterialId> = (0..meshes)
            .map(|_| f.world.add_material(&StandardMaterial::default()))
            .collect();

        let before = f.world.work();
        f.world.set_mesh(ids[1], &shape);
        let mesh = f.world.work() - before;
        assert_eq!((mesh.mesh_rewrites, mesh.mesh_builds), (1, 0));

        let before = f.world.work();
        let mut bigger = shape.clone();
        bigger.positions.iter_mut().for_each(|p| *p *= 2.0);
        f.world
            .set_mesh_positions_normals(ids[2], &bigger.positions, &bigger.normals);
        let pose = f.world.work() - before;
        assert_eq!(pose.mesh_rewrites, 1);
        assert!(pose.upload_bytes < mesh.upload_bytes);

        let before = f.world.work();
        f.world.set_material(
            materials[3],
            &StandardMaterial {
                perceptual_roughness: 0.2,
                ..StandardMaterial::default()
            },
        );
        let material = f.world.work() - before;
        assert_eq!(
            (material.material_rewrites, material.material_builds),
            (1, 0),
            "a uniform-only edit writes the material's buffer in place"
        );
        record(
            "edit-resources",
            json!({ "resources_per_kind": meshes }),
            json!({ "mesh_bytes": mesh.upload_bytes, "pose_bytes": pose.upload_bytes,
                "material_bytes": material.upload_bytes }),
        );
        deltas.push((mesh, pose, material));

        // A moved instance: the same prepare work as the unchanged frame.
        let mut viewport = f.viewport();
        let scene = scene(Lights::SunShadows);
        let mut instances = f.instances(1024, SPARSE);
        f.prepare(&mut viewport, &scene, &instances);
        let unchanged = f.prepare(&mut viewport, &scene, &instances);
        instances[3].world_from_local *= Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
        assert_eq!(f.prepare(&mut viewport, &scene, &instances), unchanged);
    }
    assert_eq!(
        deltas[0], deltas[1],
        "edits cost the same in a larger world"
    );
}

/// Nothing culled is kept from one frame to the next: moved, removed and resized instances and
/// a camera cut show in the very next `prepare`.
#[test]
fn mutation_removal_bounds_and_camera_cuts_take_effect_next_frame() {
    let mut f = Fixture::new();
    let mut viewport = f.viewport();
    let mut scene = scene(Lights::None);
    let n = 256;
    let mut instances = f.instances(n, SPARSE);
    assert_eq!(f.prepare(&mut viewport, &scene, &instances).visible, SPARSE);

    // A hidden instance moves into view.
    instances[SPARSE as usize].world_from_local = Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0));
    assert_eq!(
        f.prepare(&mut viewport, &scene, &instances).visible,
        SPARSE + 1
    );

    // A visible instance is removed.
    instances.remove(0);
    let w = f.prepare(&mut viewport, &scene, &instances);
    assert_eq!((w.visible, w.bounds_tests), (SPARSE, u64::from(n - 1)));

    // Bounds follow a mesh edit: a small mesh just outside the view's edge grows into it.
    let small = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    let edge = f.world.add_mesh(&small);
    instances.push(Instance {
        mesh: edge,
        ..f.at(0, Vec3::new(12.0, 0.0, -10.0))
    });
    assert_eq!(f.prepare(&mut viewport, &scene, &instances).visible, SPARSE);
    let mut grown = small.clone();
    grown.positions.iter_mut().for_each(|p| *p *= 6.0);
    f.world
        .set_mesh_positions_normals(edge, &grown.positions, &grown.normals);
    assert_eq!(
        f.prepare(&mut viewport, &scene, &instances).visible,
        SPARSE + 1
    );

    // A camera cut: turned around, it sees the instances that stood behind it.
    scene.camera.target = Vec3::Z;
    let w = f.prepare(&mut viewport, &scene, &instances);
    assert_eq!(w.visible, n - SPARSE - 1);
    assert_eq!(w.bounds_tests, u64::from(n));
}

/// Retained instances (`World::add_instance`) are culled like listed ones every frame, but
/// written once: an unchanged frame writes none, and an edit writes that instance alone,
/// whatever else the world retains.
#[test]
fn retained_instances_are_written_once_and_again_only_when_edited() {
    let scene = scene(Lights::SunShadows);
    let stride = 128;
    let mut edits = Vec::new();
    for n in SIZES {
        let mut f = Fixture::new();
        let all = f.instances(n, SPARSE);
        let mut listed_viewport = f.viewport();
        f.prepare(&mut listed_viewport, &scene, &all);
        let listed = f.prepare(&mut listed_viewport, &scene, &all);
        let ids: Vec<_> = all.iter().map(|i| f.world.add_instance(*i)).collect();
        assert_eq!(f.world.work().instance_edits, u64::from(n));

        let mut viewport = f.viewport();
        let first = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!(
            first.instance_writes, n,
            "N = {n}: the first frame writes them all"
        );
        assert_eq!(first.regrouped, n, "N = {n}: and places them all");
        let steady = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!(steady.instance_writes, 0, "N = {n}");
        assert_eq!(steady.retained_slots_examined, 0);
        record(
            "retained-idle",
            json!({ "instances": n }),
            json!({ "slots_examined": steady.retained_slots_examined,
                "instance_writes": steady.instance_writes }),
        );
        assert_eq!((steady.allocations, steady.regrouped), (0, 0), "N = {n}");
        // The same culling and draws as listing them, without the instance upload, through
        // whole grid cells instead of a test per instance and view.
        assert_eq!(
            PrepareWork {
                instance_writes: n,
                instance_uploads: 1,
                upload_bytes: steady.upload_bytes + stride * u64::from(n),
                bounds_tests: listed.bounds_tests,
                cell_tests: 0,
                regrouped: 0,
                ..steady
            },
            listed,
            "N = {n}"
        );
        assert!(steady.bounds_tests < listed.bounds_tests, "N = {n}");

        // A newly streamed mesh or material cannot invalidate an existing handle.
        let shape = MeshData::shape(Shape::Cuboid(Vec3::ONE));
        let extra = f.world.add_mesh(&shape);
        let material = f.world.add_material(&StandardMaterial::default());
        let added = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!(added, steady);
        record(
            "stream-resources",
            json!({ "instances": n }),
            json!({ "slots_examined": added.retained_slots_examined, "instance_writes": added.instance_writes }),
        );
        f.world.remove_mesh(extra);
        f.world.remove_material(material);

        // Setting an unchanged value is no edit.
        let before = f.world.work();
        f.world.set_instance(ids[1], all[1]);
        assert_eq!(f.world.work(), before);
        assert_eq!(f.prepare(&mut viewport, &scene, &[]), steady);

        // A moved instance: one row written.
        let mut moved = all[3];
        moved.world_from_local *= Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
        f.world.set_instance(ids[3], moved);
        let w = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!(
            (w.instance_writes, w.regrouped),
            (1, 0),
            "N = {n}: it stays in its cell"
        );
        assert_eq!(w.upload_bytes, steady.upload_bytes + stride, "N = {n}");
        assert_eq!(w.retained_slots_examined, 1, "N = {n}");
        record(
            "retained-edit",
            json!({ "instances": n }),
            json!({ "slots_examined": w.retained_slots_examined,
                "instance_writes": w.instance_writes }),
        );

        // A removed instance: its row is cleared, and it is no longer drawn or tested.
        f.world.remove_instance(ids[0]);
        let w = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!((w.instances, w.instance_writes), (n - 1, 1), "N = {n}");
        assert_eq!((w.visible, w.regrouped), (SPARSE - 1, 0), "N = {n}");
        edits.push(f.world.work() - before);

        // Added back and moved across the world: each places that instance alone.
        let back = f.world.add_instance(all[0]);
        let w = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!((w.visible, w.regrouped), (SPARSE, 1), "N = {n}");
        let mut far = all[0];
        far.world_from_local = Mat4::from_translation(Vec3::new(500.0, 0.0, 500.0));
        f.world.set_instance(back, far);
        let w = f.prepare(&mut viewport, &scene, &[]);
        assert_eq!((w.visible, w.regrouped), (SPARSE - 1, 1), "N = {n}");

        // A second viewport writes every row once.
        let mut other = f.viewport();
        assert_eq!(f.prepare(&mut other, &scene, &[]).instance_writes, n);

        // A listed tail and an edited first row upload only their two rows across a wide gap.
        let listed_tail = &all[n as usize - 1..];
        f.prepare(&mut viewport, &scene, listed_tail);
        let tail_only = f.prepare(&mut viewport, &scene, listed_tail);
        f.world.set_instance(ids[3], all[3]);
        let sparse = f.prepare(&mut viewport, &scene, listed_tail);
        assert_eq!(
            (tail_only.instance_uploads, sparse.instance_uploads),
            (1, 2)
        );
        assert_eq!(sparse.upload_bytes, tail_only.upload_bytes + stride);
        // An edited final retained row joins that same listed tail in a single upload.
        let last = n as usize - 1;
        let mut shifted = all[last];
        shifted.world_from_local *= Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
        f.world.set_instance(ids[last], shifted);
        let adjacent = f.prepare(&mut viewport, &scene, listed_tail);
        assert_eq!(
            (adjacent.instance_writes, adjacent.instance_uploads),
            (2, 1)
        );
    }
    assert!(
        edits.windows(2).all(|pair| pair[0] == pair[1]),
        "edits cost the same in a larger world"
    );
}

/// Retained static instances are culled by grid cell (#183): a view tests each cell once and
/// only the instances of the cells it straddles one by one, so the culling work grows with the
/// cells and what lies across a view's edge, not with instances × views. The views keep exactly
/// what testing each instance keeps (the listed path).
#[test]
fn retained_culling_grows_with_cells_and_edges_not_instances_times_views() {
    for lights in [Lights::None, Lights::SunShadows, Lights::PointShadows] {
        let scene = scene(lights);
        let mut by_size = Vec::new();
        for n in SIZES {
            let mut f = Fixture::new();
            // Spread over 256 × 256 m around the camera, in front of and behind it.
            let all: Vec<Instance> = (0..n)
                .map(|i| {
                    let side = (n as f32).sqrt().ceil() as u32;
                    let (x, z) = ((i % side) as f32, (i / side) as f32);
                    let step = 256.0 / side as f32;
                    f.at(i, Vec3::new(x * step - 128.0, 0.0, z * step - 128.0))
                })
                .collect();
            let mut listed_viewport = f.viewport();
            let listed = f.prepare(&mut listed_viewport, &scene, &all);
            for instance in &all {
                f.world.add_instance(*instance);
            }
            let mut viewport = f.viewport();
            let retained = f.prepare(&mut viewport, &scene, &[]);
            let at = format!("N = {n}");
            assert_eq!(
                (retained.visible, retained.shadow_visible, retained.draws),
                (listed.visible, listed.shadow_visible, listed.draws),
                "{at}"
            );
            assert_eq!(listed.cell_tests, 0, "{at}");
            if !matches!(lights, Lights::PointShadows) {
                assert_eq!(
                    listed.bounds_tests,
                    u64::from(n) * u64::from(listed.views),
                    "{at}"
                );
            }
            // (N = 64 is sparser than a cell per instance; the larger sizes fill every cell.)
            if n > SIZES[0] {
                assert!(
                    retained.bounds_tests * 5 < listed.bounds_tests,
                    "{at}: {} tests against {} listed",
                    retained.bounds_tests,
                    listed.bounds_tests
                );
            }
            by_size.push(retained);
        }
        // 22 times the instances in the same cells: the same cell tests, and instance tests
        // only for the denser cells along the views' edges.
        let (medium, large) = (by_size[1], by_size[2]);
        assert_eq!(medium.cell_tests, large.cell_tests);
        assert!(medium.cell_tests > 0);
        assert!(large.bounds_tests < u64::from(SIZES[2]) * u64::from(large.views) / 5);
    }
}

/// `set_material` rebuilds a material only when its textures change, never for a removed
/// texture's old handle whose slot a new upload took; otherwise it writes the uniform alone.
#[test]
fn set_material_rebuilds_only_for_new_textures() {
    let mut f = Fixture::new();
    let texel = TextureData {
        width: 1,
        height: 1,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![vec![255; 4]],
        sampler: Default::default(),
    };
    let first = f.world.add_texture(&texel);
    let mut material = StandardMaterial::default();
    let id = f.world.add_material(&material);
    let set = |f: &mut Fixture, material: &StandardMaterial| {
        let before = f.world.work();
        f.world.set_material(id, material);
        let work = f.world.work() - before;
        (work.material_rewrites, work.material_builds)
    };

    material.base_color.x = 0.5;
    assert_eq!(set(&mut f, &material), (1, 0), "colour alone");
    material.base_color_texture = Some(first);
    assert_eq!(set(&mut f, &material), (0, 1), "a texture added");
    material.emissive = Vec3::ONE;
    assert_eq!(set(&mut f, &material), (1, 0), "same texture");
    // A removed texture's slot is reused under a new handle (#397): the material keeps the
    // texture it binds through the old one, and only the new handle rebinds it.
    f.world.remove_texture(first);
    let second = f.world.add_texture(&texel);
    assert_ne!(second, first, "a removed handle is never handed out again");
    assert_eq!(
        set(&mut f, &material),
        (1, 0),
        "the old handle still names the texture the material keeps"
    );
    material.base_color_texture = Some(second);
    assert_eq!(set(&mut f, &material), (0, 1), "the new texture");
}

fn encode_target(gpu: &Headless, width: u32, height: u32) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_engine::headless::COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// What `Renderer::encode` records (#221), counted by the `EncodeWork` it returns: draws of
/// different meshes bind nothing in between, because unskinned and skinned meshes each share
/// mesh buffers; each pass binds the state its draws read once; an unchanged frame records the
/// same calls.
#[test]
fn encode_binds_shared_mesh_buffers_once_per_pass_however_many_meshes() {
    let mut f = Fixture::new();
    let scene = scene(Lights::SunShadows);
    let mut skinned = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    skinned.joints = vec![[0; 4]; skinned.positions.len()];
    skinned.weights = vec![glam::Vec4::X; skinned.positions.len()];
    let plain = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    let skin = f.world.add_skin(&[Mat4::IDENTITY]);
    let view = encode_target(&f.gpu, 64, 64);
    let mut viewport = f.viewport();
    let mut encode = |f: &Fixture, instances: &[Instance]| {
        f.prepare(&mut viewport, &scene, instances);
        let mut encoder = f.gpu.device.create_command_encoder(&Default::default());
        let work = f
            .gpu
            .renderer()
            .encode(&mut encoder, &viewport, &f.world, &view, None);
        f.gpu.queue.submit([encoder.finish()]);
        work
    };
    for (data, skin) in [(&plain, None), (&skinned, Some(skin))] {
        let mut by_meshes = Vec::new();
        for meshes in [1, 32] {
            let ids: Vec<MeshId> = (0..meshes).map(|_| f.world.add_mesh(data)).collect();
            let instances: Vec<Instance> = f
                .instances(64, 64)
                .into_iter()
                .enumerate()
                .map(|(i, instance)| Instance {
                    mesh: ids[i % ids.len()],
                    skin,
                    ..instance
                })
                .collect();
            let work = encode(&f, &instances);
            assert_eq!(encode(&f, &instances), work, "an unchanged frame");
            record(
                if skin.is_some() {
                    "encode-skinned"
                } else {
                    "encode-plain"
                },
                json!({ "meshes": meshes }),
                json!({ "state_calls": work.set.total(),
                    "passes": work.passes, "draws": work.draws }),
            );
            by_meshes.push(work);
            for id in ids {
                f.world.remove_mesh(id);
            }
        }
        let [one, many] = by_meshes[..] else {
            unreachable!()
        };
        let kind = if skin.is_some() {
            "skinned"
        } else {
            "unskinned"
        };
        assert!(
            many.draws > one.draws,
            "{kind}: a draw per mesh and material"
        );
        assert_eq!(
            (many.passes, many.set, many.skipped),
            (one.passes, one.set, one.skipped),
            "{kind}: the same state calls for 1 and 32 meshes"
        );
        // Per pass at most the four streams and the indices; the tone mapping and blit
        // passes bind no mesh.
        assert!(
            many.set.vertex_buffers <= 4 * (many.passes - 2),
            "{kind}: {many:?}"
        );
        assert!(
            many.set.index_buffers <= many.passes - 2,
            "{kind}: {many:?}"
        );
        // A pass starts with nothing bound: each binds its own pipeline and groups again,
        // whatever the pass before it left bound.
        assert!(many.set.pipelines >= many.passes, "{kind}: {many:?}");
        assert!(many.set.bind_groups >= many.passes, "{kind}: {many:?}");
        assert_eq!(many.skipped.pipelines, 0, "{kind}: {many:?}");
    }
}

#[test]
fn clustered_assignment_scales_with_the_lights_reaching_each_cluster() {
    let f = Fixture::new();
    if !f.gpu.renderer().supports_clustered_lighting() {
        return;
    }
    let mut v = f.viewport();
    let r = f.gpu.renderer();
    v.set_light_assignment(
        r,
        render_engine::renderer::LightAssignment::Clustered(
            render_engine::renderer::ClusterConfig {
                diagnostic: true,
                ..Default::default()
            },
        ),
    )
    .unwrap();
    let cube = f.at(0, Vec3::new(0.0, 0.0, -8.0));
    let mut s = scene(Lights::None);
    let mut per_light = None;
    for n in [1, 8, 64] {
        s.point_lights.resize(
            n,
            PointLight {
                position: Vec3::new(0.0, 0.0, -8.0),
                range: 2.0,
                ..Default::default()
            },
        );
        f.gpu.render(&mut v, &f.world, &s, &[cube]).unwrap();
        let w = v.work();
        let (fragments, light_visits) = pollster::block_on(r.read_cluster_diagnostic(&v)).unwrap();
        assert!(fragments > 0);
        assert_eq!(light_visits, fragments * n as u64);
        let &(tests, entries) =
            &*per_light.get_or_insert((w.light_cluster_tests, w.light_cluster_entries));
        assert!(entries > 0 && tests >= entries);
        assert_eq!(
            (w.light_cluster_tests, w.light_cluster_entries),
            (tests * n as u64, entries * n as u64)
        );
        record(
            "cluster-lights",
            json!({ "lights": n }),
            json!({ "cluster_tests": w.light_cluster_tests, "cluster_entries": w.light_cluster_entries, "fragments": fragments, "light_visits": light_visits }),
        );
    }
}

#[test]
fn delayed_viewports_recover_every_retained_edit_after_history_wraps() {
    let mut f = Fixture::new();
    let s = scene(Lights::None);
    let mut all = f.instances(1024, 0);
    let ids: Vec<_> = all.iter().map(|&i| f.world.add_instance(i)).collect();
    let mut delayed = f.viewport();
    let mut current = f.viewport();
    f.prepare(&mut delayed, &s, &[]);
    f.prepare(&mut current, &s, &[]);
    // The older viewport misses a move, a removal and reuse, and repeated edits of one slot.
    all[0] = f.at(0, Vec3::NEG_Z * 8.0);
    f.world.set_instance(ids[0], all[0]);
    f.world.remove_instance(ids[1]);
    all[1] = f.at(1, Vec3::NEG_Z * 9.0);
    f.world.add_instance(all[1]);
    for step in 0..300 {
        all[2] = f.at(2, Vec3::NEG_Z * (8.0 + (step % 2) as f32));
        f.world.set_instance(ids[2], all[2]);
    }
    let catchup = f.prepare(&mut current, &s, &[]);
    assert_eq!(catchup.retained_slots_examined, 1024);
    assert_eq!((catchup.visible, catchup.instance_writes), (3, 3));
    f.world.remove_instance(ids[0]);
    let caught = f.prepare(&mut current, &s, &[]);
    let behind = f.prepare(&mut delayed, &s, &[]);
    assert_eq!(
        (
            caught.retained_slots_examined,
            behind.retained_slots_examined
        ),
        (1, 1024)
    );
    assert_eq!((caught.visible, behind.visible), (2, 2));
    assert_eq!((caught.instance_writes, behind.instance_writes), (1, 3));
}
