//! Parallax mapping (#362, Bevy `depth_map`): a depth map of the surface itself draws as none; a
//! constant depth draws the texture where a plane that much lower would show it (the march meets a
//! flat field exactly, so this checks its direction in the tangent frame, #355, and its distance),
//! for both methods, for a texture on the second UV set carried over from the first and back, and
//! for an alpha-masked material through the masked depth prepass; the distance fade marches as
//! without it before its start and not at all past its end; and the CPU reference agrees.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, wgpu, world::*,
};

const SIZE: u32 = 128;
/// Metres per UV unit on [`ground`].
const METRES_PER_UV: f32 = 4.0;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.3, 2.2, 2.6),
            target: Vec3::new(0.0, 0.0, -0.4),
            fov_y: 40f32.to_radians(),
            near: 0.05,
            ev100: 0.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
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

/// An 8 m ground plane, 4 m per UV unit on its first set and twice as fine on its second, with
/// tangents from the first.
fn ground() -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(8.0)));
    mesh.uvs = mesh
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / METRES_PER_UV)
        .collect();
    mesh.uvs_1 = mesh.uvs.iter().map(|uv| *uv * 2.0 + 0.25).collect();
    mesh.generate_tangents().expect("tangents");
    mesh
}

fn texture(size: u32, texel: impl Fn(u32, u32) -> [u8; 4]) -> TextureData {
    let texel = &texel;
    TextureData {
        width: size,
        height: size,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![
            (0..size)
                .flat_map(|y| (0..size).flat_map(move |x| texel(x, y)))
                .collect(),
        ],
        sampler: Sampler {
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Sampler::default()
        },
    }
}

/// A checker of 8 × 8 cells, red and green, with a blue ramp along u; its alpha 0 in the dark cells
/// of a coarser checker (for the masked case).
fn checker() -> TextureData {
    texture(64, |x, y| {
        let on = (x / 8 + y / 8) % 2 == 0;
        let keep = (x / 16 + y / 16) % 2 == 0;
        [
            if on { 230 } else { 30 },
            if on { 40 } else { 200 },
            (x * 4) as u8,
            if keep { 255 } else { 0 },
        ]
    })
}

fn depth(value: u8) -> TextureData {
    texture(4, |_, _| [value, value, value, 255])
}

fn unlit(base_color_texture: TextureId) -> StandardMaterial {
    StandardMaterial {
        base_color: Vec4::ONE,
        base_color_texture: Some(base_color_texture),
        unlit: true,
        ..StandardMaterial::default()
    }
}

fn render(gpu: &Headless, world: &World, mesh: MeshId, material: MaterialId, y: f32) -> Vec<u8> {
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let instance = Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(Vec3::Y * y),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    gpu.render(&mut viewport, world, &scene(), &[instance])
        .unwrap()
        .rgba
}

/// The mean and largest RGB difference over the image's middle half, which both planes cover.
fn difference(a: &[u8], b: &[u8]) -> (f32, u8) {
    let (mut sum, mut max, mut n) = (0u32, 0u8, 0u32);
    for y in SIZE / 4..SIZE * 3 / 4 {
        for x in SIZE / 4..SIZE * 3 / 4 {
            let i = ((y * SIZE + x) * 4) as usize;
            for c in 0..3 {
                let d = a[i + c].abs_diff(b[i + c]);
                sum += u32::from(d);
                max = max.max(d);
                n += 1;
            }
        }
    }
    (sum as f32 / n as f32, max)
}

struct Setup {
    gpu: Headless,
    world: World,
    mesh: MeshId,
    checker: TextureId,
}

fn setup() -> Setup {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&ground());
    let checker = world.add_texture(&checker());
    Setup {
        gpu,
        world,
        mesh,
        checker,
    }
}

#[test]
fn depth_map_of_the_surface_draws_as_none() {
    let mut s = setup();
    let surface = s.world.add_texture(&depth(0));
    let plain = s.world.add_material(&unlit(s.checker));
    let reference = render(&s.gpu, &s.world, s.mesh, plain, 0.0);
    for method in [
        ParallaxMappingMethod::Occlusion,
        ParallaxMappingMethod::Relief { max_steps: 0 },
        ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
    ] {
        let mapped = s.world.add_material(&StandardMaterial {
            depth_map: Some(surface),
            parallax_mapping_method: method,
            ..unlit(s.checker)
        });
        let actual = render(&s.gpu, &s.world, s.mesh, mapped, 0.0);
        let different = actual
            .chunks_exact(4)
            .zip(reference.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(different, 0, "a zero-depth texel with {method:?}");
    }
}

/// A constant depth `d` (of 255) under `material` draws as the plain material on the plane
/// lowered by `d × parallax_depth_scale` UV units, and not as the plane where it is.
fn assert_lowered(s: &mut Setup, material: StandardMaterial, plain: StandardMaterial, what: &str) {
    let d = 128u8;
    let field = s.world.add_texture(&depth(d));
    let scale = 0.1;
    let mapped = s.world.add_material(&StandardMaterial {
        depth_map: Some(field),
        parallax_depth_scale: scale,
        ..material
    });
    let plain = s.world.add_material(&plain);
    let lowered = -(f32::from(d) / 255.0) * scale * METRES_PER_UV;
    let parallaxed = render(&s.gpu, &s.world, s.mesh, mapped, 0.0);
    let expected = render(&s.gpu, &s.world, s.mesh, plain, lowered);
    let unmoved = render(&s.gpu, &s.world, s.mesh, plain, 0.0);
    let (mean, max) = difference(&parallaxed, &expected);
    let (moved, _) = difference(&unmoved, &expected);
    eprintln!(
        "{what}: against the lowered plane {mean:.3} (max {max}), the plane itself {moved:.2}"
    );
    assert!(moved > 20.0, "{what}: the depth shows ({moved})");
    assert!(
        mean < 0.03 * moved,
        "{what}: drawn as the lowered plane: {mean} (max {max}) against {moved}"
    );
}

#[test]
fn constant_depth_draws_as_a_lower_plane() {
    let mut s = setup();
    let base = unlit(s.checker);
    assert_lowered(&mut s, base, base, "occlusion");
    assert_lowered(
        &mut s,
        StandardMaterial {
            parallax_mapping_method: ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
            max_parallax_layer_count: 32.0,
            ..base
        },
        base,
        "relief",
    );
}

#[test]
fn second_uv_set_moves_with_the_first() {
    let mut s = setup();
    let on_uv1 = StandardMaterial {
        base_color_channel: UvChannel::Uv1,
        ..unlit(s.checker)
    };
    // Marched on the first set, the colour read on the second follows through the gradients.
    assert_lowered(&mut s, on_uv1, on_uv1, "colour on UV1");
    // Marched on the second (twice as fine: the same depth scale is half as deep), the colour on
    // the first follows.
    let base = unlit(s.checker);
    let field = s.world.add_texture(&depth(128));
    let mapped = s.world.add_material(&StandardMaterial {
        depth_map: Some(field),
        depth_map_channel: UvChannel::Uv1,
        parallax_depth_scale: 0.2,
        ..base
    });
    let plain = s.world.add_material(&base);
    let lowered = -(128.0 / 255.0) * 0.2 * METRES_PER_UV / 2.0;
    let (mean, max) = difference(
        &render(&s.gpu, &s.world, s.mesh, mapped, 0.0),
        &render(&s.gpu, &s.world, s.mesh, plain, lowered),
    );
    eprintln!("depth on UV1: against the lowered plane {mean:.3} (max {max})");
    assert!(mean < 0.6, "depth map on UV1: {mean} (max {max})");
}

#[test]
fn masked_cut_outs_follow_the_relief() {
    let mut s = setup();
    let masked = StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        ..unlit(s.checker)
    };
    assert_lowered(&mut s, masked, masked, "masked");
}

#[test]
fn fade_marches_as_without_before_and_not_past() {
    let fade = ParallaxFade {
        start: 5.0,
        end: 15.0,
    };
    assert_eq!(
        [0.0, 5.0, 10.0, 15.0, 20.0].map(|d| fade.share(d)),
        [1.0, 1.0, 0.5, 0.0, 0.0]
    );
    let mut s = setup();
    let field = s.world.add_texture(&depth(128));
    let mapped = StandardMaterial {
        depth_map: Some(field),
        ..unlit(s.checker)
    };
    let without_fade = s.world.add_material(&mapped);
    let far_fade = s.world.add_material(&StandardMaterial {
        parallax_fade: Some(ParallaxFade {
            start: 50.0,
            end: 60.0,
        }),
        ..mapped
    });
    let near_fade = s.world.add_material(&StandardMaterial {
        parallax_fade: Some(ParallaxFade {
            start: 0.5,
            end: 1.0,
        }),
        ..mapped
    });
    let plain = s.world.add_material(&unlit(s.checker));
    let marched = render(&s.gpu, &s.world, s.mesh, without_fade, 0.0);
    assert_eq!(
        marched,
        render(&s.gpu, &s.world, s.mesh, far_fade, 0.0),
        "before its start the fade marches as without"
    );
    assert_eq!(
        render(&s.gpu, &s.world, s.mesh, plain, 0.0),
        render(&s.gpu, &s.world, s.mesh, near_fade, 0.0),
        "past its end the fade does not march"
    );
}

/// The CPU reference: a flat field at depth `d` meets the ray `d × scale` along it (occlusion
/// exactly, relief within its last step), and a field of zero leaves the UV.
#[test]
fn cpu_reference_meets_a_flat_field() {
    let vt = Vec3::new(0.3, -0.2, -0.6).normalize();
    let uv = Vec2::new(0.4, 0.7);
    let expected = uv + 0.5 * 0.1 * Vec2::new(vt.x, -vt.y) / vt.z.abs();
    let occlusion = parallaxed_uv(|_| 0.5, 0.1, 16.0, ParallaxMappingMethod::Occlusion, uv, vt);
    assert!((occlusion - expected).length() < 1e-6, "{occlusion}");
    let relief = parallaxed_uv(
        |_| 0.5,
        0.1,
        16.0,
        ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
        uv,
        vt,
    );
    assert!((relief - expected).length() < 0.01, "{relief}");
    let surface = parallaxed_uv(|_| 0.0, 0.1, 16.0, ParallaxMappingMethod::Occlusion, uv, vt);
    assert_eq!(surface, uv);
    // A wall: deep before u = 0.45, the surface beyond it; the ray going down towards +u meets it.
    let step = parallaxed_uv(
        |p| if p.x < 0.45 { 1.0 } else { 0.0 },
        0.2,
        64.0,
        ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
        uv,
        vt,
    );
    assert!((step.x - 0.45).abs() < 0.01, "{step}");
}
