//! Detail normals and moss and wetness masks (#314): out of reach (a detail normal beyond its
//! fade, wetness above its height) the frame is exactly the one without; up close the detail
//! adds relief along mesh tangents, along a frame from the UVs without them, and world-mapped;
//! moss settles on up-facing surfaces where its mask allows, not on walls; wetness darkens. A
//! map's +Y tilts the surface towards decreasing v in all three frames, as glTF's (#355).

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, wgpu, world::*,
};

const SIZE: u32 = 96;

/// Looking down at the ground from `height` metres, the sun from the side so relief shows.
fn scene(height: f32) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, height, 0.01),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 30f32.to_radians(),
            near: 0.05,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(-1.0, -0.5, 0.2).normalize(),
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

/// A tangent-space normal map of ridges along u, `period` texels apart (+Y up, repeating).
fn ridges(period: u32) -> TextureData {
    let n = 64;
    let mut texels = Vec::with_capacity((n * n * 4) as usize);
    for _ in 0..n {
        for x in 0..n {
            let slope = (std::f32::consts::TAU * x as f32 / period as f32).cos() * 0.8;
            let v = Vec3::new(-slope, 0.0, 1.0).normalize() * 0.5 + 0.5;
            texels.extend([v.x, v.y, v.z].map(|c| (c * 255.0).round() as u8));
            texels.push(255);
        }
    }
    TextureData {
        width: n,
        height: n,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![texels],
        sampler: Sampler::default(),
    }
}

/// A constant tangent-space normal tilted along the map's x and y by `slope`.
fn tilted(slope: Vec2) -> TextureData {
    let n = 4;
    let v = slope.extend(1.0).normalize() * 0.5 + 0.5;
    let texel = [v.x, v.y, v.z, 1.0].map(|c| (c * 255.0).round() as u8);
    TextureData {
        width: n,
        height: n,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![texel.repeat((n * n) as usize)],
        sampler: Sampler::default(),
    }
}

/// A mask whose red channel is 1 on the left half (u < 0.5) and 0 on the right, green 1.
fn half_mask() -> TextureData {
    let n = 8;
    let texels = (0..n * n)
        .flat_map(|i| [if i % n < n / 2 { 255 } else { 0 }, 255, 0, 255])
        .collect();
    TextureData {
        width: n,
        height: n,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![texels],
        sampler: Sampler {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Sampler::default()
        },
    }
}

/// A 4 m ground plane, UVs 0–1 across it, with or without MikkTSpace tangents.
fn ground(tangents: bool) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(4.0)));
    mesh.uvs = mesh
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0 + 0.5)
        .collect();
    if tangents {
        mesh.generate_tangents().expect("tangents");
    } else {
        mesh.tangents.clear();
    }
    mesh
}

fn render(
    gpu: &Headless,
    world: &World,
    mesh: MeshId,
    material: MaterialId,
    height: f32,
) -> Vec<u8> {
    render_at(gpu, world, mesh, material, Mat4::IDENTITY, &scene(height))
}

fn render_at(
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

/// The mean and standard deviation of the frame's green channel.
fn stats(frame: &[u8]) -> (f32, f32) {
    let g: Vec<f32> = frame.chunks(4).map(|p| f32::from(p[1])).collect();
    let mean = g.iter().sum::<f32>() / g.len() as f32;
    let var = g.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / g.len() as f32;
    (mean, var.sqrt())
}

/// The mean colour of the frame's columns in `columns`.
fn mean_color(frame: &[u8], columns: std::ops::Range<u32>) -> Vec3 {
    let mut sum = Vec3::ZERO;
    let mut count = 0.0;
    for (i, p) in frame.chunks(4).enumerate() {
        if columns.contains(&(i as u32 % SIZE)) {
            sum += Vec3::new(f32::from(p[0]), f32::from(p[1]), f32::from(p[2]));
            count += 1.0;
        }
    }
    sum / count
}

fn grey() -> StandardMaterial {
    StandardMaterial {
        base_color: Vec4::new(0.5, 0.5, 0.5, 1.0),
        perceptual_roughness: 0.6,
        ..StandardMaterial::default()
    }
}

#[test]
fn out_of_reach_draws_as_without() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let detail = world.add_texture(&ridges(8));
    for tangents in [true, false] {
        let mesh = world.add_mesh(&ground(tangents));
        let plain = world.add_material(&grey());
        // Seen from 3 m, a detail fading out by 2 m is gone.
        let faded = world.add_material(&StandardMaterial {
            detail_normal: Some(DetailNormal {
                fade_start: 1.0,
                fade_end: 2.0,
                ..DetailNormal::new(detail, 8.0)
            }),
            ..grey()
        });
        // Wet only half a metre below the ground.
        let dry = world.add_material(&StandardMaterial {
            wetness: Some(Wetness {
                height: Some(WetHeight {
                    level: -1.0,
                    fade: 0.5,
                }),
                ..Wetness::SOAKED
            }),
            ..grey()
        });
        let without = render(&gpu, &world, mesh, plain, 3.0);
        assert_eq!(
            render(&gpu, &world, mesh, faded, 3.0),
            without,
            "tangents {tangents}"
        );
        assert_eq!(
            render(&gpu, &world, mesh, dry, 3.0),
            without,
            "tangents {tangents}"
        );
    }
}

#[test]
fn detail_normals_add_relief_up_close() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let detail = world.add_texture(&ridges(8));
    let with_detail = |material: StandardMaterial| StandardMaterial {
        detail_normal: Some(DetailNormal::new(detail, 4.0)),
        ..material
    };
    let world_mapped = StandardMaterial {
        sampling: Some(Sampling {
            mapping: Mapping::WorldPlanar {
                up: Axis::Y,
                metres_per_tile: 4.0,
            },
            ..Sampling::default()
        }),
        ..grey()
    };
    for (name, tangents, base) in [
        ("tangents", true, grey()),
        ("cotangent frame", false, grey()),
        ("world-mapped", false, world_mapped),
    ] {
        let mesh = world.add_mesh(&ground(tangents));
        let plain = world.add_material(&base);
        let detailed = world.add_material(&with_detail(base));
        let (_, flat) = stats(&render(&gpu, &world, mesh, plain, 3.0));
        let (_, relief) = stats(&render(&gpu, &world, mesh, detailed, 3.0));
        assert!(relief > flat + 4.0, "{name}: {relief} against {flat}");
        // Strength 0 is no detail at all.
        let none = world.add_material(&StandardMaterial {
            detail_normal: Some(DetailNormal {
                strength: 0.0,
                ..DetailNormal::new(detail, 4.0)
            }),
            ..base
        });
        assert_eq!(
            render(&gpu, &world, mesh, none, 3.0),
            render(&gpu, &world, mesh, plain, 3.0),
            "{name}"
        );
    }
}

/// glTF's tangent frame (#355): a map's +X tilts the surface towards increasing u and its +Y,
/// the image's up, towards decreasing v, along MikkTSpace tangents, along the UVs' cotangent
/// frame and world-mapped alike.
#[test]
fn the_maps_axes_tilt_as_gltfs_frame_in_every_frame() {
    // The ground's u and the world planar projection's grow along +X, their v along +Z: the
    // sun low from +X lights a +X tilt, from −Z a +Y one.
    for (axis, sun) in [
        (Vec2::X, Vec3::new(-1.0, -0.5, 0.0)),
        (Vec2::Y, Vec3::new(0.0, -0.5, 1.0)),
    ] {
        tilts_towards_the_sun(axis, sun.normalize());
    }
}

fn tilts_towards_the_sun(axis: Vec2, sun: Vec3) {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut low_sun = scene(3.0);
    low_sun.sun.as_mut().unwrap().direction = sun;
    let [up, down] = [0.5, -0.5].map(|s| world.add_texture(&tilted(axis * s)));
    let world_mapped = StandardMaterial {
        sampling: Some(Sampling {
            mapping: Mapping::WorldPlanar {
                up: Axis::Y,
                metres_per_tile: 4.0,
            },
            ..Sampling::default()
        }),
        ..grey()
    };
    let mut means = Vec::new();
    for (name, tangents, base) in [
        ("tangents", true, grey()),
        ("cotangent frame", false, grey()),
        ("world-mapped", false, world_mapped),
    ] {
        let mesh = world.add_mesh(&ground(tangents));
        let mut mean = |detail: Option<TextureId>| {
            let material = world.add_material(&StandardMaterial {
                detail_normal: detail.map(|texture| DetailNormal::new(texture, 4.0)),
                ..base
            });
            stats(&render_at(
                &gpu,
                &world,
                mesh,
                material,
                Mat4::IDENTITY,
                &low_sun,
            ))
            .0
        };
        let (flat, towards, away) = (mean(None), mean(Some(up)), mean(Some(down)));
        assert!(
            towards > flat + 8.0 && away < flat - 8.0,
            "{name}, {axis}: towards {towards}, away {away}, flat {flat}"
        );
        means.push((name, towards, away));
    }
    let (_, reference_towards, reference_away) = means[0];
    for (name, towards, away) in &means[1..] {
        assert!(
            (towards - reference_towards).abs() < 1.5 && (away - reference_away).abs() < 1.5,
            "{name}, {axis}: {towards}, {away} against the tangents' {reference_towards}, \
             {reference_away}"
        );
    }
}

#[test]
fn moss_settles_on_up_facing_surfaces_where_its_mask_allows() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground(true));
    let mask = world.add_texture(&half_mask());
    let plain = world.add_material(&grey());
    let mossy = world.add_material(&StandardMaterial {
        moss: Some(Moss {
            mask: SurfaceMask::Texture(Channel::R),
            ..Moss::FOREST
        }),
        surface_mask_texture: Some(mask),
        ..grey()
    });
    // The ground: green on the half where the mask's red is 1, as without on the other (which
    // side of the frame that is depends on the camera's roll: either).
    let without = render(&gpu, &world, mesh, plain, 3.0);
    let with = render(&gpu, &world, mesh, mossy, 3.0);
    let halves = [0..SIZE / 2 - 4, SIZE / 2 + 4..SIZE];
    let [a, b] = halves.map(|h| (mean_color(&with, h.clone()), mean_color(&without, h)));
    let ((moss, bare), (masked, unmasked)) = if a.0.y - a.0.x > b.0.y - b.0.x {
        (a, b)
    } else {
        (b, a)
    };
    assert!(
        moss.y > moss.x + 8.0 && moss.y > moss.z * 1.3 && moss.length() < bare.length(),
        "moss {moss} over {bare}"
    );
    assert!(
        (masked - unmasked).abs().max_element() < 1.0,
        "{masked} against {unmasked}"
    );

    // A wall facing the camera gathers none.
    let wall = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let mut front = scene(3.0);
    front.camera.eye = Vec3::new(0.0, 0.0, 3.0);
    front.sun.as_mut().unwrap().direction = Vec3::new(-0.3, -0.2, -1.0).normalize();
    let wall_without = mean_color(&render_at(&gpu, &world, mesh, plain, wall, &front), 0..SIZE);
    let wall_with = mean_color(&render_at(&gpu, &world, mesh, mossy, wall, &front), 0..SIZE);
    assert!(
        (wall_with - wall_without).abs().max_element() < 1.0,
        "{wall_with} against {wall_without}"
    );
}

#[test]
fn wetness_darkens_below_its_height() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground(true));
    let plain = world.add_material(&grey());
    let wet = world.add_material(&StandardMaterial {
        wetness: Some(Wetness {
            height: Some(WetHeight {
                level: 0.5,
                fade: 0.5,
            }),
            ..Wetness::SOAKED
        }),
        ..grey()
    });
    // A vertex colour mask of zero keeps it dry.
    let mut dry_mesh = ground(true);
    dry_mesh.colors = vec![Vec4::new(1.0, 1.0, 1.0, 0.0); dry_mesh.positions.len()];
    let dry_mesh = world.add_mesh(&dry_mesh);
    let masked = world.add_material(&StandardMaterial {
        wetness: Some(Wetness {
            mask: SurfaceMask::VertexColor(Channel::A),
            ..Wetness::SOAKED
        }),
        ..grey()
    });
    let (dry, _) = stats(&render(&gpu, &world, mesh, plain, 3.0));
    let (soaked, _) = stats(&render(&gpu, &world, mesh, wet, 3.0));
    assert!(soaked < dry * 0.8, "{soaked} against {dry}");
    assert_eq!(
        render(&gpu, &world, dry_mesh, masked, 3.0),
        render(&gpu, &world, dry_mesh, plain, 3.0)
    );
}
