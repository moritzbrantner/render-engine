//! Object-space normal maps (#329, `NormalMapSpace::Object`): a map of the flat normal draws as no
//! map; the map's normals turn with their instance; and the case they are for, a level of detail:
//! a flat two-triangle plane with an object-space map baked from finely bumped ground shades like
//! the bumped ground, far closer than the plane alone, under a non-uniform scale as well. Under a
//! layered surface (#609, worldgen#158's coarse terrain rings) the map is the base its layers
//! build on: a flat map draws as none, and a coarse plane with a baked map shades closer to the
//! bumped ground, layers on, than the plane alone, on either UV set.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, layered::*, material::*, mesh::*, renderer::Viewport, scene::*, wgpu,
    world::*,
};
use std::f32::consts::{PI, TAU};

const SIZE: u32 = 128;

fn scene(eye: Vec3, sun: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 40f32.to_radians(),
            near: 0.05,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: sun.normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 1_000.0,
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

/// An object-space normal map, `width` × `height`, from a normal per UV (linear RGBA8, ×0.5 + 0.5).
fn normal_map(width: u32, height: u32, normal: impl Fn(Vec2) -> Vec3) -> TextureData {
    let mut px = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let uv = Vec2::new(
                (x as f32 + 0.5) / width as f32,
                (y as f32 + 0.5) / height as f32,
            );
            let n = normal(uv).normalize() * 0.5 + Vec3::splat(0.5);
            px.extend((n * 255.0).round().to_array().map(|c| c as u8));
            px.push(255);
        }
    }
    TextureData {
        width,
        height,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![px],
        sampler: Sampler {
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Sampler::default()
        },
    }
}

fn grey(normal_map_texture: Option<TextureId>) -> StandardMaterial {
    StandardMaterial {
        base_color: Vec4::new(0.6, 0.6, 0.6, 1.0),
        perceptual_roughness: 0.6,
        normal_map_texture,
        normal_map_space: NormalMapSpace::Object,
        ..StandardMaterial::default()
    }
}

fn render(
    gpu: &Headless,
    world: &World,
    mesh: MeshId,
    material: MaterialId,
    world_from_local: Mat4,
    scene: &Scene,
) -> Vec<u8> {
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let instance = Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    gpu.render(&mut viewport, world, scene, &[instance])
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

/// A 4 m ground plane, UVs 0–1 across it, without tangents.
fn ground() -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(4.0)));
    mesh.uvs = mesh
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0 + 0.5)
        .collect();
    mesh.tangents.clear();
    mesh
}

#[test]
fn flat_object_map_draws_as_without() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground());
    let up = world.add_texture(&normal_map(8, 8, |_| Vec3::Y));
    let plain = world.add_material(&grey(None));
    let mapped = world.add_material(&grey(Some(up)));
    let scene = scene(Vec3::new(0.0, 4.0, 3.0), Vec3::new(-1.0, -1.0, 0.3));
    let a = render(&gpu, &world, mesh, plain, Mat4::IDENTITY, &scene);
    let b = render(&gpu, &world, mesh, mapped, Mat4::IDENTITY, &scene);
    // The map's 8 bits put +Y at 128/255, a tilt of 0.2°.
    assert!(max_difference(&a, &b) <= 2, "{}", max_difference(&a, &b));
}

#[test]
fn object_map_turns_with_its_instance() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground());
    // Ridges along z: the normal leans ±x across the plane, so a turn that left the map's normals
    // behind would light them differently.
    let ridges = world.add_texture(&normal_map(64, 64, |uv| {
        Vec3::new((uv.x * 6.0 * PI).sin() * 0.7, 1.0, 0.0)
    }));
    let material = world.add_material(&grey(Some(ridges)));
    let (eye, sun) = (Vec3::new(0.5, 4.0, 3.0), Vec3::new(-1.0, -0.7, 0.2));
    let a = render(
        &gpu,
        &world,
        mesh,
        material,
        Mat4::IDENTITY,
        &scene(eye, sun),
    );
    // The plane, the camera and the sun all turned 1 rad about y: the same picture.
    let turn = Quat::from_rotation_y(1.0);
    let b = render(
        &gpu,
        &world,
        mesh,
        material,
        Mat4::from_quat(turn),
        &scene(turn * eye, turn * sun),
    );
    // The ridges show (against the plane without its map), and turned with the plane they light
    // as before, up to the rasterisation of the turned triangles; read in the world instead of
    // the object, their lean across x would face the turned sun differently.
    let plain = world.add_material(&grey(None));
    let flat = render(&gpu, &world, mesh, plain, Mat4::IDENTITY, &scene(eye, sun));
    let ridged = mean_difference(&a, &flat);
    let turned = mean_difference(&a, &b);
    assert!(ridged > 4.0, "the ridges show: {ridged}");
    assert!(
        turned < 0.1 * ridged,
        "turned with the instance: {turned} (ridges {ridged})"
    );
}

fn mean_difference(a: &[u8], b: &[u8]) -> f32 {
    let sum: u32 = a
        .chunks(4)
        .zip(b.chunks(4))
        .map(|(x, y)| (0..3).map(|c| u32::from(x[c].abs_diff(y[c]))).sum::<u32>())
        .sum();
    sum as f32 / (a.len() / 4 * 3) as f32
}

/// Bumped ground's height (m) and normal at `(x, z)` on the 4 m plane: a 5 cm egg crate of
/// 0.5 m cells, slopes up to about 0.6.
fn bump(x: f32, z: f32) -> (f32, Vec3) {
    let (a, k) = (0.025, TAU / 0.5);
    let h = a * (k * x).sin() * (k * z).sin();
    let dx = a * k * (k * x).cos() * (k * z).sin();
    let dz = a * k * (k * x).sin() * (k * z).cos();
    (h, Vec3::new(-dx, 1.0, -dz).normalize())
}

/// The bumped ground as a fine grid: the full detail a baked level stands in for.
fn bumped_ground(cells: u32) -> MeshData {
    let mut mesh = MeshData::default();
    for i in 0..=cells {
        for j in 0..=cells {
            let (x, z) = (
                j as f32 / cells as f32 * 4.0 - 2.0,
                i as f32 / cells as f32 * 4.0 - 2.0,
            );
            let (h, n) = bump(x, z);
            mesh.positions.push(Vec3::new(x, h, z));
            mesh.normals.push(n);
        }
    }
    for i in 0..cells {
        for j in 0..cells {
            let k = i * (cells + 1) + j;
            let below = k + cells + 1;
            mesh.indices
                .extend([k, below, k + 1, k + 1, below, below + 1]);
        }
    }
    mesh
}

#[test]
fn flat_level_with_a_baked_map_shades_like_the_full_detail() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let fine = world.add_mesh(&bumped_ground(256));
    let coarse = world.add_mesh(&ground());
    // Baked from the full detail onto the plane's UVs (x and z from −2 to 2 m).
    let baked = world.add_texture(&normal_map(256, 256, |uv| {
        bump(uv.x * 4.0 - 2.0, uv.y * 4.0 - 2.0).1
    }));
    let plain = world.add_material(&grey(None));
    let mapped = world.add_material(&grey(Some(baked)));
    let scene = scene(Vec3::new(0.4, 3.6, 2.4), Vec3::new(-0.6, -0.5, 0.3));
    // Uniformly and non-uniformly scaled: the map's normals go through the instance's inverse
    // transpose, as the full detail's vertex normals do.
    for scale in [Vec3::ONE, Vec3::new(1.4, 1.0, 0.7)] {
        let at = Mat4::from_scale(scale);
        let reference = render(&gpu, &world, fine, plain, at, &scene);
        let alone = mean_difference(&reference, &render(&gpu, &world, coarse, plain, at, &scene));
        let with_map = mean_difference(
            &reference,
            &render(&gpu, &world, coarse, mapped, at, &scene),
        );
        eprintln!(
            "scale {scale}: the flat level alone {alone:.2}, with its baked map {with_map:.2}"
        );
        assert!(
            with_map < 0.2 * alone,
            "scale {scale}: {with_map} vs {alone}"
        );
    }
}

/// A constant tangent-space layer normal map tilted along the map's x by `slope`.
fn tilted(slope: f32) -> TextureData {
    let v = Vec3::new(slope, 0.0, 1.0).normalize() * 0.5 + 0.5;
    TextureData {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![
            [v.x, v.y, v.z, 1.0]
                .map(|c| (c * 255.0).round() as u8)
                .repeat(16),
        ],
        sampler: Sampler::default(),
    }
}

fn solid(rgb: [u8; 3]) -> TextureData {
    TextureData {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![[rgb[0], rgb[1], rgb[2], 255].repeat(16)],
        sampler: Sampler::default(),
    }
}

/// Textured ground as worldgen lays it (#393): rock with a tilted normal map, and grass over it
/// where the ground faces up (a slope term on the base normal), world-mapped.
fn layered_ground(world: &mut World) -> LayeredSurface {
    let library = LayerLibrary {
        colors: world.add_texture_array(&[solid([150, 140, 125]), solid([70, 110, 40])]),
        normals: Some(world.add_texture_array(&[tilted(0.5)])),
    };
    let mut surface = LayeredSurface {
        projection: LayerProjection::World,
        masks: LayerMasks::Texture { second: None },
        ..LayeredSurface::new(
            library,
            SurfaceLayer {
                normal: Some(0),
                ..SurfaceLayer::new(0, 0.5)
            },
        )
    };
    surface.overlays[0] = Some(Overlay {
        layer: SurfaceLayer::new(1, 0.5),
        cover: Cover {
            mask: None,
            threshold: None,
            amount: 1.0,
            slope: Some(Slope {
                facing: 0.93,
                softness: 0.04,
            }),
            aspect: None,
        },
    });
    surface
}

fn layered_material(
    surface: LayeredSurface,
    map: Option<TextureId>,
    channel: UvChannel,
) -> StandardMaterial {
    StandardMaterial {
        layered: Some(surface),
        normal_map_channel: channel,
        ..grey(map)
    }
}

/// The coarse plane, its UVs on both sets.
fn ground_both_sets() -> MeshData {
    let mut mesh = ground();
    mesh.uvs_1 = mesh.uvs.clone();
    mesh
}

#[test]
fn flat_object_map_under_layers_draws_as_without() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground_both_sets());
    let up = world.add_texture(&normal_map(8, 8, |_| Vec3::Y));
    let surface = layered_ground(&mut world);
    let scene = scene(Vec3::new(0.0, 4.0, 3.0), Vec3::new(-1.0, -1.0, 0.3));
    let plain = world.add_material(&layered_material(surface, None, UvChannel::Uv0));
    let a = render(&gpu, &world, mesh, plain, Mat4::IDENTITY, &scene);
    for channel in [UvChannel::Uv0, UvChannel::Uv1] {
        let mapped = world.add_material(&layered_material(surface, Some(up), channel));
        let b = render(&gpu, &world, mesh, mapped, Mat4::IDENTITY, &scene);
        // The map's 8 bits put +Y at 128/255, a tilt of 0.2°.
        let d = max_difference(&a, &b);
        assert!(d <= 2, "{channel:?}: {d}");
    }
}

#[test]
fn coarse_layered_level_with_a_baked_map_shades_like_the_full_detail() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let fine = world.add_mesh(&bumped_ground(256));
    let coarse = world.add_mesh(&ground_both_sets());
    let baked = world.add_texture(&normal_map(256, 256, |uv| {
        bump(uv.x * 4.0 - 2.0, uv.y * 4.0 - 2.0).1
    }));
    let surface = layered_ground(&mut world);
    let plain = world.add_material(&layered_material(surface, None, UvChannel::Uv0));
    let scene = scene(Vec3::new(0.4, 3.6, 2.4), Vec3::new(-0.6, -0.5, 0.3));
    let reference = render(&gpu, &world, fine, plain, Mat4::IDENTITY, &scene);
    // The layers show: the grass's slope term and the rock's normal map follow the bumps.
    let unlayered = world.add_material(&grey(None));
    let bare = render(&gpu, &world, fine, unlayered, Mat4::IDENTITY, &scene);
    let layers = mean_difference(&reference, &bare);
    assert!(layers > 4.0, "the layers show: {layers}");
    let alone = mean_difference(
        &reference,
        &render(&gpu, &world, coarse, plain, Mat4::IDENTITY, &scene),
    );
    for channel in [UvChannel::Uv0, UvChannel::Uv1] {
        let mapped = world.add_material(&layered_material(surface, Some(baked), channel));
        let with_map = mean_difference(
            &reference,
            &render(&gpu, &world, coarse, mapped, Mat4::IDENTITY, &scene),
        );
        eprintln!("{channel:?}: the flat level alone {alone:.2}, with its baked map {with_map:.2}");
        assert!(with_map < 0.2 * alone, "{channel:?}: {with_map} vs {alone}");
    }
}
