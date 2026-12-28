//! Geometric specular anti-aliasing (#264): the roughness it shades with never decreases and is
//! unchanged where the normal does not vary (on the CPU reference and on the GPU), and it widens
//! the highlights of a finely normal-mapped ground. Its temporal stability against a supersampled
//! reference is evidence (`examples/specular_aa.rs`, `docs/specular-aa.md`).

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

#[test]
fn roughness_never_decreases_and_a_constant_normal_keeps_it() {
    let aa = SpecularAntiAliasing::default();
    for i in 0..=100 {
        let p = i as f32 / 100.0;
        assert_eq!(aa.roughness(p, 0.0), p);
        let mut last = p;
        for k in 0..=200 {
            let change = (k as f32 / 20.0).powi(3);
            let r = aa.roughness(p, change);
            assert!(r >= p && r <= 1.0_f32.max(p), "{p} {change}: {r}");
            // More normal change never lowers it either.
            assert!(r >= last - 1e-6, "{p} {change}: {r} after {last}");
            last = r;
        }
        // The threshold bounds what it adds: α² grows by at most 0.2.
        let alpha2 = p.powi(4);
        assert!(aa.roughness(p, 1e9).powi(4) <= (alpha2 + aa.threshold).min(1.0) + 1e-5);
    }
}

/// 64 × 64 texels and their box-filtered mips from `texel(x, y)`.
fn texture(srgb: bool, texel: impl Fn(u32, u32) -> [u8; 4]) -> TextureData {
    let size = 64u32;
    let mut levels = vec![
        (0..size * size)
            .flat_map(|i| texel(i % size, i / size))
            .collect::<Vec<u8>>(),
    ];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = Vec::new();
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: u32, dy: u32| {
                        u32::from(prev[(((2 * y + dy) * s + 2 * x + dx) * 4 + c) as usize])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: size,
        height: size,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// Bumps a few texels across, steep enough to sparkle under a low sun.
fn bumps(x: u32, y: u32) -> [u8; 4] {
    let h = render_engine::material::sampling::pcg3d([x / 2, y / 2, 5]);
    let n = Vec3::new(
        (h[0] >> 8) as f32 / 16_777_216.0 - 0.5,
        (h[1] >> 8) as f32 / 16_777_216.0 - 0.5,
        0.6,
    )
    .normalize();
    let e = (n * 0.5 + 0.5) * 255.0;
    [e.x.round() as u8, e.y.round() as u8, e.z.round() as u8, 255]
}

fn scene(eye_x: f32) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(eye_x, 1.7, 0.0),
            target: Vec3::new(eye_x, 0.6, -10.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.3, 0.4, 0.6),
        // Low and ahead: its reflection off the ground comes towards the camera.
        sun: Some(Sun {
            direction: Vec3::new(0.0, -0.25, 1.0).normalize(),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 500.0,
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

#[test]
fn a_constant_normal_shades_as_without_and_bumps_widen_the_lobe() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut plane = MeshData::shape(Shape::Plane(Vec2::splat(200.0)));
    plane.uvs = plane
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) * 2.0)
        .collect();
    plane.generate_tangents().unwrap();
    let mesh = world.add_mesh(&plane);
    let flat = world.add_texture(&texture(false, |_, _| [128, 128, 255, 255]));
    let bumpy = world.add_texture(&texture(false, bumps));
    let material = |world: &mut World, normal, aa| {
        world.add_material(&StandardMaterial {
            base_color: glam::Vec4::new(0.3, 0.3, 0.3, 1.0),
            perceptual_roughness: 0.15,
            normal_map_texture: normal,
            specular_anti_aliasing: aa,
            ..StandardMaterial::default()
        })
    };
    let aa = Some(SpecularAntiAliasing::default());
    let mut viewport = Viewport::new(gpu.renderer(), 160, 90);
    let mut frame = |world: &World, material, eye_x| {
        let instance = Instance {
            mesh,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(&mut viewport, world, &scene(eye_x), &[instance])
            .unwrap()
            .rgba
    };
    // A constant normal (no map, or a flat one) has no derivatives: nothing changes.
    for normal in [None, Some(flat)] {
        let off = material(&mut world, normal, None);
        let on = material(&mut world, normal, aa);
        assert_eq!(
            frame(&world, on, 0.0),
            frame(&world, off, 0.0),
            "{normal:?}"
        );
    }
    // Bumps: the filter widens the lobe where the normal varies, and only there (the sky above
    // the horizon, the upper third of the frame, stays as it was).
    let off = material(&mut world, Some(bumpy), None);
    let on = material(&mut world, Some(bumpy), aa);
    let (before, after) = (frame(&world, off, 0.0), frame(&world, on, 0.0));
    let row = 160 * 4;
    assert_eq!(before[..30 * row], after[..30 * row]);
    let changed = before
        .iter()
        .zip(&after)
        .filter(|(x, y)| x.abs_diff(**y) > 2)
        .count();
    assert!(changed > before.len() / 50, "{changed} channels changed");
}
