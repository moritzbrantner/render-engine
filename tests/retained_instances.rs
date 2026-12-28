//! Retained instances (`World::add_instance`, #95) against the listed reference path on one
//! device: two worlds with the same content, one drawing its instances from the frame's list and
//! one retaining them, give identical images and per-view counts through edits, removal, mesh
//! and material changes, a mix of retained and listed instances, camera cuts and (where the
//! device has it) GPU culling.

#[path = "work/evidence.rs"]
mod evidence;

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{AlphaMode, Sampler, StandardMaterial, TextureData, UvChannel},
    mesh::{MeshData, Shape},
    renderer::{Culling, PrepareWork, Viewport},
    scene::*,
    wgpu,
    world::{Instance, InstanceId, MaterialId, MeshId, SkinId, World},
};

const SIZE: u32 = 128;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 6.0, 22.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 9.7,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::splat(0.1),
        sun: Some(Sun {
            direction: Vec3::new(-0.6, -1.0, -0.4),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 200.0,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(-3.0, 5.0, 2.0),
            range: 25.0,
            intensity: 800_000.0,
            shadows: Some(LightShadows::POINT),
            ..PointLight::default()
        }],
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// The handles of [`build`], the same in every world it is built in.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Content {
    ground: MeshId,
    cube: MeshId,
    sphere: MeshId,
    figure: MeshId,
    skin: SkinId,
    grey: MaterialId,
    mask: MaterialId,
    blend: MaterialId,
}

fn build(world: &mut World) -> Content {
    let mut figure = MeshData::shape(Shape::Cuboid(Vec3::new(0.6, 1.8, 0.4)));
    figure.joints = figure
        .positions
        .iter()
        .map(|p| [u16::from(p.y > 0.0), 0, 0, 0])
        .collect();
    figure.weights = vec![Vec4::new(1.0, 0.0, 0.0, 0.0); figure.positions.len()];
    Content {
        ground: world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(120.0)))),
        cube: world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE))),
        sphere: world.add_mesh(&MeshData::shape(Shape::Sphere {
            radius: 0.5,
            sectors: 16,
            stacks: 8,
        })),
        figure: world.add_mesh(&figure),
        skin: world.add_skin(&[Mat4::IDENTITY, Mat4::from_rotation_z(0.4)]),
        grey: world.add_material(&StandardMaterial::default()),
        mask: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.8, 0.5, 0.1, 0.9),
            alpha_mode: AlphaMode::Mask(0.5),
            ..StandardMaterial::default()
        }),
        blend: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.1, 0.4, 0.9, 0.5),
            alpha_mode: AlphaMode::Blend,
            ..StandardMaterial::default()
        }),
    }
}

/// A ground plane, a grid of opaque and masked props (one mirrored), two blended props and a
/// skinned figure.
fn instances(c: &Content) -> Vec<Instance> {
    let at = |mesh, material, m| Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut list = vec![at(c.ground, c.grey, Mat4::IDENTITY)];
    for z in -6..6 {
        for x in -6..6 {
            let (mesh, material) = if (x + z) % 3 == 0 {
                (c.sphere, c.mask)
            } else {
                (c.cube, c.grey)
            };
            list.push(at(
                mesh,
                material,
                Mat4::from_rotation_translation(
                    Quat::from_rotation_y(x as f32),
                    Vec3::new(x as f32 * 2.5, 0.5, z as f32 * 2.5),
                ),
            ));
        }
    }
    list[7].world_from_local *= Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    list.push(at(
        c.cube,
        c.blend,
        Mat4::from_translation(Vec3::new(0.0, 3.0, 12.0)),
    ));
    list.push(at(
        c.sphere,
        c.blend,
        Mat4::from_translation(Vec3::new(1.0, 3.0, 14.0)),
    ));
    list.push(Instance {
        skin: Some(c.skin),
        ..at(
            c.figure,
            c.grey,
            Mat4::from_translation(Vec3::new(-2.0, 0.9, 8.0)),
        )
    });
    list
}

/// What both paths must agree on. The bounds tests differ: the retained path takes or drops
/// whole grid cells (#183), so it tests at most what the listed path tests.
fn counts(w: PrepareWork) -> [u64; 5] {
    [
        w.instances.into(),
        w.visible.into(),
        w.shadow_visible.into(),
        w.draws.into(),
        w.shadow_draws.into(),
    ]
}

struct Pair {
    gpu: Headless,
    /// Draws its instances from the frame's list.
    listed: World,
    /// Retains them.
    retained: World,
    content: Content,
    reference: Viewport,
    viewport: Viewport,
    /// `retained`'s instances on the GPU culling path, where the device has it.
    gpu_culled: Option<Viewport>,
}

impl Pair {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut listed = World::new(gpu.renderer());
        let mut retained = World::new(gpu.renderer());
        let content = build(&mut listed);
        assert_eq!(build(&mut retained), content);
        let renderer = gpu.renderer();
        let gpu_culled = renderer.supports_gpu_culling().then(|| {
            let mut v = Viewport::new(renderer, SIZE, SIZE);
            v.set_culling(renderer, Culling::GpuIndirect)
                .expect("supported");
            v
        });
        Self {
            reference: Viewport::new(renderer, SIZE, SIZE),
            viewport: Viewport::new(renderer, SIZE, SIZE),
            gpu_culled,
            gpu,
            listed,
            retained,
            content,
        }
    }

    /// Renders `all` listed in the reference world, and the retained world with `listed`.
    fn compare(&mut self, label: &str, scene: &Scene, all: &[Instance], listed: &[Instance]) {
        let a = self
            .gpu
            .render(&mut self.reference, &self.listed, scene, all)
            .expect("listed frame");
        let b = self
            .gpu
            .render(&mut self.viewport, &self.retained, scene, listed)
            .expect("retained frame");
        assert!(a.rgba == b.rgba, "{label}: images differ");
        assert_eq!(
            counts(self.reference.work()),
            counts(self.viewport.work()),
            "{label}: work differs"
        );
        let (by_list, by_retained) = (self.reference.work(), self.viewport.work());
        assert!(
            by_retained.bounds_tests <= by_list.bounds_tests,
            "{label}: {} retained tests against {} listed",
            by_retained.bounds_tests,
            by_list.bounds_tests
        );
        assert_eq!(
            by_list.cell_tests, 0,
            "{label}: listed instances are in no cell"
        );
        if let Some(v) = &mut self.gpu_culled {
            let c = self
                .gpu
                .render(v, &self.retained, scene, listed)
                .expect("gpu-culled frame");
            assert!(a.rgba == c.rgba, "{label}: images differ with GPU culling");
        }
    }
}

#[test]
fn retained_instances_match_the_listed_path_through_edits() {
    let mut p = Pair::new();
    let mut scene = scene();
    let mut all = instances(&p.content);
    let mut ids: Vec<InstanceId> = all.iter().map(|i| p.retained.add_instance(*i)).collect();
    p.compare("all retained", &scene, &all, &[]);
    p.compare("unchanged", &scene, &all, &[]);
    assert_eq!(
        p.viewport.work().instance_writes,
        1,
        "the skinned figure alone"
    );

    // Moved into view, made blended, removed, added.
    all[3].world_from_local = Mat4::from_translation(Vec3::new(0.5, 1.0, 16.0));
    p.retained.set_instance(ids[3], all[3]);
    all[10].material = p.content.blend;
    p.retained.set_instance(ids[10], all[10]);
    all.remove(20);
    p.retained.remove_instance(ids.remove(20));
    p.compare("edited", &scene, &all, &[]);
    assert_eq!(p.viewport.work().instance_writes, 1 + 3);
    let extra = Instance {
        world_from_local: Mat4::from_translation(Vec3::new(-1.0, 2.0, 15.0)),
        ..all[4]
    };
    // The new instance takes the freed slot, which sorts it where the removed one stood.
    all.insert(20, extra);
    ids.insert(20, p.retained.add_instance(extra));
    p.compare("added", &scene, &all, &[]);

    // Mesh bounds and a material's phase change under the instances that use them.
    let mut big = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    big.positions.iter_mut().for_each(|v| *v *= 1.5);
    for world in [&mut p.listed, &mut p.retained] {
        world.set_mesh_positions_normals(p.content.cube, &big.positions, &big.normals);
        world.set_material(
            p.content.mask,
            &StandardMaterial {
                base_color: Vec4::new(0.8, 0.5, 0.1, 0.6),
                alpha_mode: AlphaMode::Blend,
                ..StandardMaterial::default()
            },
        );
    }
    p.compare("mesh and material edits", &scene, &all, &[]);

    // A pose moves the skinned figure's bounds and vertices.
    for world in [&mut p.listed, &mut p.retained] {
        world.set_skin(
            p.content.skin,
            &[Mat4::from_rotation_y(0.5), Mat4::from_rotation_z(-0.6)],
        );
    }
    p.compare("posed", &scene, &all, &[]);

    // Camera cut.
    scene.camera.eye = Vec3::new(10.0, 4.0, -18.0);
    p.compare("camera cut", &scene, &all, &[]);
}

#[test]
fn retained_and_listed_instances_draw_together() {
    let mut p = Pair::new();
    let scene = scene();
    let all = instances(&p.content);
    // Retained instances come first in the rows, so tie-breaks match a list in that order.
    let (kept, listed) = all.split_at(all.len() / 2);
    for i in kept {
        p.retained.add_instance(*i);
    }
    p.compare("mixed", &scene, &all, listed);
    p.compare("mixed again", &scene, &all, listed);
    assert_eq!(
        p.viewport.work().instance_writes,
        listed.len() as u32,
        "only the listed instances are written"
    );
}

#[test]
fn a_viewport_follows_the_world_it_is_given() {
    let mut p = Pair::new();
    let scene = scene();
    let all = instances(&p.content);
    for i in &all {
        p.retained.add_instance(*i);
    }
    p.compare("retained world", &scene, &all, &[]);
    // The same viewport on the listed world drops the retained rows.
    let renderer = p.gpu.renderer();
    renderer.prepare(&mut p.viewport, &p.listed, &scene, &all);
    assert_eq!(p.viewport.work().instances, all.len() as u32);
    // And back: every retained row is written again.
    renderer.prepare(&mut p.viewport, &p.retained, &scene, &[]);
    assert_eq!(p.viewport.work().instance_writes, all.len() as u32);
    p.compare("back", &scene, &all, &[]);
}

/// `set_mesh` may change a mesh's vertex streams under its retained instances (a second UV set
/// comes or goes): their draws take the new streams' pipelines, as the listed path's do.
#[test]
fn retained_draws_follow_a_mesh_whose_vertex_streams_change() {
    let mut p = Pair::new();
    let scene = scene();
    // Two crates textured through the second UV set, which only one of them starts with.
    let mut plain = MeshData::shape(Shape::Cuboid(Vec3::splat(2.0)));
    plain.uvs = plain
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) * 0.5 + 0.5)
        .collect();
    let mut second_set = plain.clone();
    second_set.uvs_1 = second_set.uvs.iter().map(|uv| *uv * 0.25).collect();
    let checker = TextureData {
        width: 2,
        height: 2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![[[255, 40, 40, 255], [40, 40, 255, 255]].concat().repeat(2)],
        sampler: Sampler {
            mag_filter: wgpu::FilterMode::Nearest,
            ..Sampler::default()
        },
    };
    let mut crates = [None; 2];
    for (k, world) in [&mut p.listed, &mut p.retained].into_iter().enumerate() {
        let texture = world.add_texture(&checker);
        let material = world.add_material(&StandardMaterial {
            base_color_texture: Some(texture),
            base_color_channel: UvChannel::Uv1,
            ..StandardMaterial::default()
        });
        let meshes = [world.add_mesh(&plain), world.add_mesh(&second_set)];
        assert!(k == 0 || crates[0] == Some((material, meshes)));
        crates[k] = Some((material, meshes));
    }
    let (material, meshes) = crates[0].expect("built");
    let mut all = instances(&p.content);
    for (k, mesh) in meshes.into_iter().enumerate() {
        all.push(Instance {
            mesh,
            material,
            world_from_local: Mat4::from_translation(Vec3::new(k as f32 * 4.0 - 2.0, 3.0, 10.0)),
            ..all[0]
        });
    }
    for i in &all {
        p.retained.add_instance(*i);
    }
    p.compare("as built", &scene, &all, &[]);
    for (label, streams) in [
        ("swapped", [&second_set, &plain]),
        ("back", [&plain, &second_set]),
    ] {
        for world in [&mut p.listed, &mut p.retained] {
            world.set_mesh(meshes[0], streams[0]);
            world.set_mesh(meshes[1], streams[1]);
        }
        p.compare(label, &scene, &all, &[]);
    }
}

#[test]
fn region_unload_preserves_mixed_retained_draws_and_slot_reuse() {
    let mut p = Pair::new();
    let scene = scene();
    let mut all = instances(&p.content);
    let water = p.retained.add_water_material(&Default::default());
    assert_eq!(p.listed.add_water_material(&Default::default()), water);
    all.push(Instance {
        material: water,
        world_from_local: Mat4::from_scale_rotation_translation(
            Vec3::splat(0.08),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.3, 5.0),
        ),
        ..all[0]
    });
    for &instance in &all {
        p.retained.add_instance(instance);
    }
    let offscreen = Instance {
        world_from_local: Mat4::from_translation(Vec3::splat(1000.0)),
        ..all[1]
    };
    let ids: Vec<_> = (0..1536)
        .map(|_| p.retained.add_instance(offscreen))
        .collect();
    p.gpu
        .renderer()
        .prepare(&mut p.viewport, &p.retained, &scene, &[]);
    if let Some(viewport) = &mut p.gpu_culled {
        p.gpu.renderer().prepare(viewport, &p.retained, &scene, &[]);
    }
    for id in ids {
        p.retained.remove_instance(id);
    }
    p.compare("rebuilt grid", &scene, &all, &[]);
    let mut reused = all;
    let new = Instance {
        world_from_local: Mat4::from_translation(Vec3::new(0.0, 1.0, 5.0)),
        ..reused[1]
    };
    p.retained.add_instance(new);
    reused.push(new);
    p.compare("reused slot after rebuild", &scene, &reused, &[]);

    // Planar reflections run on the CPU culling path. Check its retained water list too.
    let reflections = Some(render_engine::material::WaterReflections {
        skip_hidden: false,
        ..Default::default()
    });
    p.viewport
        .set_water_reflections(p.gpu.renderer(), reflections);
    p.reference
        .set_water_reflections(p.gpu.renderer(), reflections);
    let expected = p
        .gpu
        .render(&mut p.reference, &p.listed, &scene, &reused)
        .unwrap();
    let actual = p
        .gpu
        .render(&mut p.viewport, &p.retained, &scene, &[])
        .unwrap();
    assert!(p.viewport.pass_labels().contains(&"water reflection"));
    assert!(
        expected.rgba == actual.rgba,
        "rebuilt water reflections differ"
    );
}

/// A material's look (colours, roughness) is no part of its instances: editing it writes none of
/// them again, however many share it. An edit that moves their draws reaches every one.
#[test]
fn a_materials_look_leaves_its_instances_alone() {
    let gpu = Headless::new().unwrap();
    for instances in [64u32, 1024, 16_384] {
        let mut world = World::new(gpu.renderer());
        let mesh = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
        let look = StandardMaterial::default();
        let material = world.add_material(&look);
        for i in 0..instances {
            world.add_instance(Instance {
                mesh,
                material,
                world_from_local: Mat4::from_translation(Vec3::new(
                    (i % 128) as f32 * 2.0,
                    0.0,
                    -((i / 128) as f32) * 2.0,
                )),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            });
        }
        let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
        let mut writes = |world: &World| {
            gpu.renderer().prepare(&mut viewport, world, &scene(), &[]);
            viewport.work().instance_writes
        };
        assert_eq!(writes(&world), instances);
        world.set_material_colors(material, Vec4::ONE, Vec3::splat(5.0));
        let colors = writes(&world);
        world.set_material(
            material,
            &StandardMaterial {
                perceptual_roughness: 0.2,
                ..look
            },
        );
        let rough = writes(&world);
        evidence::record(
            "material-look-edit",
            serde_json::json!({ "instances": instances }),
            serde_json::json!({ "instance_writes": colors + rough }),
        );
        assert_eq!((colors, rough), (0, 0), "{instances} instances");
        for draws in [
            StandardMaterial {
                double_sided: true,
                ..look
            },
            StandardMaterial {
                alpha_mode: AlphaMode::Blend,
                ..look
            },
        ] {
            world.set_material(material, &draws);
            assert_eq!(writes(&world), instances);
        }
    }
}

/// A forest whose trees cast through different proxies, culled by grid cell when retained and one
/// by one when listed: the same frame, views, draws and triangles, before and after edits that
/// change proxies, casting and places. The cells spare the retained one most of its tests.
#[test]
fn proxied_instances_in_cells_draw_as_listed_ones() {
    use render_engine::world::ShadowCasting;
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let ball = |radius, sectors| {
        MeshData::shape(Shape::Sphere {
            radius,
            sectors,
            stacks: 4,
        })
    };
    let tree = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(1.0, 3.0, 1.0))));
    let hulls = [6, 8].map(|sectors| world.add_mesh(&ball(1.2, sectors)));
    let material = world.add_material(&StandardMaterial::default());
    let casting = |i: usize| {
        let [a, b] = hulls.map(Some);
        match i % 6 {
            0 => ShadowCasting::ALL,
            1 => ShadowCasting::proxy(hulls[0]),
            2 => ShadowCasting {
                proxies: [None, None, a, b],
                ..ShadowCasting::ALL
            },
            3 => ShadowCasting {
                proxies: [None, None, b, b],
                sun_cascades: 3,
                ..ShadowCasting::ALL
            },
            4 => ShadowCasting::NONE,
            _ => ShadowCasting {
                proxies: [a, b, None, None],
                ..ShadowCasting::ALL
            },
        }
    };
    let place = |i: usize, shift: f32| Instance {
        mesh: tree,
        material,
        world_from_local: Mat4::from_translation(Vec3::new(
            (i % 64) as f32 * 3.0 - 96.0 + shift,
            1.5,
            20.0 - (i / 64) as f32 * 3.0,
        )),
        skin: None,
        shadow: casting(i),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut scene = scene();
    scene.point_lights.push(PointLight {
        position: Vec3::new(3.0, 6.0, 0.0),
        range: 25.0,
        intensity: 500_000.0,
        shadows: Some(LightShadows::POINT),
        ..PointLight::default()
    });
    let mut instances: Vec<Instance> = (0..4096).map(|i| place(i, 0.0)).collect();
    let ids: Vec<_> = instances.iter().map(|&i| world.add_instance(i)).collect();
    let mut retained = Viewport::new(gpu.renderer(), 160, 90);
    let mut check = |world: &World, instances: &[Instance], what: &str| {
        let kept = gpu.render(&mut retained, world, &scene, &[]).unwrap();
        let cells = retained.work();
        // The same trees listed, in a world that retains none.
        let mut bare = World::new(gpu.renderer());
        let tree = bare.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(1.0, 3.0, 1.0))));
        let own = [6, 8].map(|sectors| bare.add_mesh(&ball(1.2, sectors)));
        let material = bare.add_material(&StandardMaterial::default());
        let listed: Vec<Instance> = instances
            .iter()
            .map(|i| {
                let mut i = *i;
                (i.mesh, i.material) = (tree, material);
                i.shadow.proxies = i
                    .shadow
                    .proxies
                    .map(|p| p.map(|p| own[hulls.iter().position(|&h| h == p).expect("a hull")]));
                i
            })
            .collect();
        let mut viewport = Viewport::new(gpu.renderer(), 160, 90);
        let one_by_one = gpu.render(&mut viewport, &bare, &scene, &listed).unwrap();
        let tested = viewport.work();
        let same = |w: &PrepareWork| {
            (
                (w.visible, w.shadow_visible, w.views),
                (w.draws, w.shadow_draws),
                (w.cpu_triangles, w.cpu_shadow_triangles),
            )
        };
        assert_eq!(same(&cells), same(&tested), "{what}");
        assert_eq!(kept.rgba, one_by_one.rgba, "{what}");
        assert!(cells.shadow_visible > 0 && cells.visible > 0, "{what}");
        let tests = |w: &PrepareWork| w.bounds_tests + w.cell_tests;
        assert!(
            tests(&cells) * 2 < tests(&tested),
            "{what}: {} tests in cells, {} one by one",
            tests(&cells),
            tests(&tested)
        );
    };
    check(&world, &instances, "as added");
    for (i, instance) in instances.iter_mut().enumerate() {
        match i % 7 {
            // Other proxies where it stands, another place, or both.
            0 => instance.shadow = casting(i + 1),
            1 => *instance = place(i, 1.0),
            2 => {
                *instance = place(i, -40.0);
                instance.shadow = casting(i + 3);
            }
            _ => continue,
        }
        world.set_instance(ids[i], *instance);
    }
    check(&world, &instances, "edited");
    for &id in &ids[2048..] {
        world.remove_instance(id);
    }
    instances.truncate(2048);
    check(&world, &instances, "half removed");
}
