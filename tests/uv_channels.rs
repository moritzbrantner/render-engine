//! A second UV set with a UV channel per texture (#337, Bevy `UvChannel`): every texture slot on
//! `UvChannel::Uv1` reads `TEXCOORD_1`, in the lit pass, alpha-masked shadows and the SSAO
//! prepass, and through a world-mapped `Sampling` too (which maps only the `Uv0` textures); a mesh
//! without a second set reads `TEXCOORD_0` there, as Bevy does; and the set costs a mesh without
//! it no vertex bytes.
//!
//! Each check draws a plane whose first UVs tile four times and whose second UVs run once across
//! it, with the texture on `Uv1`, against the same plane with the second set's values as its
//! first UVs and the texture on `Uv0`: the frames match byte for byte, and differ from the
//! tiling read, so the test sees which set was read.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Viewport, Warmup},
    scene::*,
    wgpu,
    world::*,
};

const SIZE: u32 = 96;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 3.6, 2.6),
            target: Vec3::new(0.0, 0.0, 0.2),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.05,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(-0.6, -1.0, -0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 6_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

/// An 8 × 8 texture of four distinct quadrants, `texel(quadrant)` each (0 to 3, row-major from
/// the top left), linear or sRGB, repeating.
fn quadrants(srgb: bool, texel: impl Fn(usize) -> [u8; 4]) -> TextureData {
    let mut px = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8 {
        for x in 0..8 {
            px.extend(texel(usize::from(y >= 4) * 2 + usize::from(x >= 4)));
        }
    }
    TextureData {
        width: 8,
        height: 8,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels: vec![px],
        sampler: Sampler::default(),
    }
}

/// A 4 m plane: `uvs` per position from its xz in [−2, 2], and `uvs_1` likewise when given.
fn plane(
    uvs: impl Fn(Vec2) -> Vec2,
    uvs_1: Option<&dyn Fn(Vec2) -> Vec2>,
    skinned: bool,
) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(4.0)));
    let xz: Vec<Vec2> = mesh.positions.iter().map(|p| Vec2::new(p.x, p.z)).collect();
    mesh.uvs = xz.iter().map(|&p| uvs(p)).collect();
    if let Some(f) = uvs_1 {
        mesh.uvs_1 = xz.iter().map(|&p| f(p)).collect();
    }
    if skinned {
        mesh.joints = vec![[0; 4]; mesh.positions.len()];
        mesh.weights = vec![Vec4::X; mesh.positions.len()];
    }
    mesh
}

/// Once across the plane: the second set's values.
fn once(p: Vec2) -> Vec2 {
    p / 4.0 + 0.5
}

/// Four times across it: the tiling first set.
fn tiling(p: Vec2) -> Vec2 {
    p
}

/// A frame of `material` on `mesh`, and of a small alpha-masked card above it whose shadow falls
/// on it when `caster` is given.
fn render(
    gpu: &Headless,
    world: &mut World,
    mesh: &MeshData,
    material: &StandardMaterial,
    caster: Option<(&MeshData, &StandardMaterial)>,
    ssao: bool,
) -> Vec<u8> {
    let skin = (!mesh.joints.is_empty()).then(|| world.add_skin(&[Mat4::IDENTITY]));
    let instance = |world: &mut World, mesh: &MeshData, material, at: Mat4| Instance {
        mesh: world.add_mesh(mesh),
        material: world.add_material(material),
        world_from_local: at,
        skin: (!mesh.joints.is_empty()).then(|| skin.expect("a skin")),
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut instances = vec![instance(world, mesh, material, Mat4::IDENTITY)];
    if let Some((card, card_material)) = caster {
        instances.push(instance(
            world,
            card,
            card_material,
            Mat4::from_translation(Vec3::new(0.3, 0.8, 0.0)) * Mat4::from_scale(Vec3::splat(0.4)),
        ));
    }
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    if ssao {
        viewport
            .set_ambient_occlusion(gpu.renderer(), Some(AmbientOcclusion::default()))
            .expect("ambient occlusion");
    }
    gpu.render(&mut viewport, world, &scene(), &instances)
        .unwrap()
        .rgba
}

fn max_difference(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

/// Every texture slot that takes a channel, as a material reading `texture` there at `channel`.
fn slots(
    texture: TextureId,
    mask: TextureId,
    channel: UvChannel,
) -> Vec<(&'static str, StandardMaterial)> {
    let base = StandardMaterial {
        base_color: Vec4::new(0.7, 0.7, 0.7, 1.0),
        perceptual_roughness: 0.5,
        ..StandardMaterial::default()
    };
    vec![
        (
            "base colour",
            StandardMaterial {
                base_color_texture: Some(texture),
                base_color_channel: channel,
                ..base
            },
        ),
        (
            "emissive",
            StandardMaterial {
                emissive: Vec3::splat(2_000.0),
                emissive_texture: Some(texture),
                emissive_channel: channel,
                ..base
            },
        ),
        (
            "metallic-roughness",
            StandardMaterial {
                metallic: 1.0,
                perceptual_roughness: 1.0,
                metallic_roughness_texture: Some(texture),
                metallic_roughness_channel: channel,
                ..base
            },
        ),
        (
            "occlusion",
            StandardMaterial {
                occlusion_texture: Some(texture),
                occlusion_channel: channel,
                ..base
            },
        ),
        (
            "object-space normal map",
            StandardMaterial {
                normal_map_texture: Some(texture),
                normal_map_space: NormalMapSpace::Object,
                normal_map_channel: channel,
                ..base
            },
        ),
        (
            "surface mask",
            StandardMaterial {
                moss: Some(Moss {
                    mask: SurfaceMask::Texture(Channel::R),
                    ..Moss::FOREST
                }),
                surface_mask_texture: Some(mask),
                surface_mask_channel: channel,
                ..base
            },
        ),
    ]
}

/// The quadrants' texels: distinct colours, roughness, metallic and occlusion, and normals tilted
/// a different way each, all far from the defaults.
fn texel(q: usize) -> [u8; 4] {
    [
        [230, 60, 40, 255],
        [40, 200, 70, 255],
        [60, 90, 230, 255],
        [220, 210, 50, 255],
    ][q]
}

#[test]
fn every_slot_reads_the_second_uv_set() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let texture = world.add_texture(&quadrants(false, texel));
    let mask = world.add_texture(&quadrants(false, |q| {
        [[255, 0, 0, 0], [0; 4], [0; 4], [255, 0, 0, 0]][q]
    }));
    for skinned in [false, true] {
        let both = plane(tiling, Some(&once), skinned);
        let reference = plane(once, None, skinned);
        let uv1 = slots(texture, mask, UvChannel::Uv1);
        let uv0 = slots(texture, mask, UvChannel::Uv0);
        for ((name, on_uv1), (_, on_uv0)) in uv1.iter().zip(&uv0) {
            let a = render(&gpu, &mut world, &both, on_uv1, None, false);
            let b = render(&gpu, &mut world, &reference, on_uv0, None, false);
            let tiled = render(&gpu, &mut world, &both, on_uv0, None, false);
            assert_eq!(
                max_difference(&a, &b),
                0,
                "{name} (skinned {skinned}): on Uv1 as the same UVs on Uv0"
            );
            assert!(
                max_difference(&a, &tiled) > 8,
                "{name} (skinned {skinned}): the tiling first set reads differently ({})",
                max_difference(&a, &tiled)
            );
        }
    }
}

/// A mesh without `uvs_1` reads `TEXCOORD_0` for `Uv1`, as Bevy falls back (`world::streams`
/// aliases location 8 onto the first set's bytes).
#[test]
fn a_mesh_without_a_second_set_reads_the_first() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let texture = world.add_texture(&quadrants(false, texel));
    let mask = world.add_texture(&quadrants(false, |q| {
        [[255, 0, 0, 0], [0; 4], [0; 4], [255, 0, 0, 0]][q]
    }));
    let mesh = plane(tiling, None, false);
    for ((name, on_uv1), (_, on_uv0)) in
        slots(texture, mask, UvChannel::Uv1)
            .iter()
            .zip(&slots(texture, mask, UvChannel::Uv0))
    {
        let a = render(&gpu, &mut world, &mesh, on_uv1, None, false);
        let b = render(&gpu, &mut world, &mesh, on_uv0, None, false);
        assert_eq!(max_difference(&a, &b), 0, "{name}");
    }
}

/// An alpha-masked card's cut-out on `Uv1`: in the lit pass, its shadow on the ground and the SSAO
/// prepass.
#[test]
fn masked_cut_outs_read_the_second_set() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // Two opposite quadrants cut out.
    let cut = world.add_texture(&quadrants(true, |q| {
        [
            [200, 180, 160, 255],
            [200, 180, 160, 0],
            [200, 180, 160, 0],
            [200, 180, 160, 255],
        ][q]
    }));
    let ground = StandardMaterial::color(Vec3::splat(0.6));
    let ground_mesh = plane(once, None, false);
    let card = |channel| StandardMaterial {
        base_color_texture: Some(cut),
        base_color_channel: channel,
        alpha_mode: AlphaMode::Mask(0.5),
        ..StandardMaterial::default()
    };
    for ssao in [false, true] {
        let a = render(
            &gpu,
            &mut world,
            &ground_mesh,
            &ground,
            Some((&plane(tiling, Some(&once), false), &card(UvChannel::Uv1))),
            ssao,
        );
        let b = render(
            &gpu,
            &mut world,
            &ground_mesh,
            &ground,
            Some((&plane(once, None, false), &card(UvChannel::Uv0))),
            ssao,
        );
        let tiled = render(
            &gpu,
            &mut world,
            &ground_mesh,
            &ground,
            Some((&plane(tiling, Some(&once), false), &card(UvChannel::Uv0))),
            ssao,
        );
        assert_eq!(max_difference(&a, &b), 0, "ssao {ssao}");
        assert!(max_difference(&a, &tiled) > 8, "ssao {ssao}");
    }
}

/// A world-mapped `Sampling` maps only the textures on `Uv0`: one on `Uv1` is read at
/// `TEXCOORD_1` as without sampling (a baked map beside a triplanar ground texture).
#[test]
fn sampling_leaves_the_second_set_alone() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let texture = world.add_texture(&quadrants(false, texel));
    let mask = world.add_texture(&quadrants(false, |q| {
        [[255, 0, 0, 0], [0; 4], [0; 4], [255, 0, 0, 0]][q]
    }));
    let both = plane(tiling, Some(&once), false);
    let sampling = Sampling {
        mapping: Mapping::WorldPlanar {
            up: Axis::Y,
            metres_per_tile: 0.7,
        },
        ..Sampling::default()
    };
    for (name, material) in slots(texture, mask, UvChannel::Uv1)
        .into_iter()
        .filter(|(name, _)| *name != "surface mask")
    {
        let plain = render(&gpu, &mut world, &both, &material, None, false);
        let sampled = render(
            &gpu,
            &mut world,
            &both,
            &StandardMaterial {
                sampling: Some(sampling),
                ..material
            },
            None,
            false,
        );
        assert!(
            max_difference(&plain, &sampled) <= 1,
            "{name}: {}",
            max_difference(&plain, &sampled)
        );
    }
}

/// The second set takes its own 8-byte stream: a mesh without it uploads what it did before.
#[test]
fn the_second_set_costs_a_mesh_without_it_nothing() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let upload = |world: &mut World, mesh: &MeshData| {
        let before = world.work().upload_bytes;
        world.add_mesh(mesh);
        world.work().upload_bytes - before
    };
    let without = plane(tiling, None, false);
    let with = plane(tiling, Some(&once), false);
    let (n, indices) = (without.positions.len() as u64, without.indices.len() as u64);
    // Positions and normals (12 bytes each), the surface stream (uv, tangent, colour, wind: 44)
    // and 32-bit indices.
    assert_eq!(upload(&mut world, &without), n * 68 + indices * 4);
    assert_eq!(upload(&mut world, &with), n * 76 + indices * 4);
}

/// Meshes without a second set draw with the pipelines they had; those with one have a vertex kind
/// of their own (rigid and skinned), whose pipelines compile only where such a mesh is drawn or
/// warmed up for. Opaque casters' shadows read positions alone and share the others' pipelines.
#[test]
fn the_second_set_adds_pipelines_only_where_it_is_drawn() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let viewport = Viewport::new(renderer, SIZE, SIZE);
    let mut world = World::new(renderer);
    assert!(!Warmup::of(&world).uv1);
    world.add_mesh(&plane(tiling, Some(&once), false));
    assert!(Warmup::of(&world).uv1);
    // Skinned and masked meshes, not `Warmup::ALL`: every variant crossed with every other grew
    // lavapipe past several GB (#388).
    let some = Warmup {
        skinned: true,
        masked: true,
        double_sided: true,
        ..Warmup::default()
    };
    let without = renderer.warm_up(&viewport, &some);
    let with = renderer.warm_up(&viewport, &Warmup { uv1: true, ..some });
    println!("{without} pipelines without the second set, {with} more with it");
    assert!(with > 0 && with < without, "{with} of {without}");
}
