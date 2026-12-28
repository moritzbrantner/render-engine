//! Baked occlusion (#373, `StandardMaterial::baked_occlusion`): micro-shadowing and specular
//! occlusion from the occlusion map. On the CPU reference: an occlusion of 1 changes nothing,
//! both terms stay in [0, 1] and finite, light along the normal is never darkened while grazing
//! light in a cavity is, and with screen-space occlusion the specular term takes the darker of the
//! two, never their product. On the GPU: a map of 1, or no map, draws the frame as without; light
//! along the normal draws it as without; grazing sun and point light and the environment's
//! reflections darken in a cavity, each term alone; with screen-space occlusion a map of 1 still
//! changes nothing. Its look against detailed geometry and its cost are evidence
//! (`examples/baked_occlusion.rs`, `docs/baked-occlusion.md`).

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Viewport},
    scene::*,
    world::*,
};
use std::sync::Arc;

#[test]
fn an_occlusion_of_one_changes_nothing() {
    for i in -10..=100 {
        let c = i as f32 / 100.0;
        assert_eq!(BakedOcclusion::micro_shadowing(c.max(0.0), 1.0), 1.0, "{c}");
        assert_eq!(BakedOcclusion::micro_shadowing(c, 1.5), 1.0, "{c}");
        for r in 0..=10 {
            let roughness = r as f32 / 10.0;
            let s = BakedOcclusion::specular_occlusion(c.max(1e-4), 1.0, roughness);
            assert_eq!(s, 1.0, "{c} {roughness}");
        }
    }
}

#[test]
fn both_terms_are_bounded_and_finite() {
    let occlusions =
        (0..=1000)
            .map(|i| i as f32 / 1000.0)
            .chain([1.0 - f32::EPSILON, 1.0 - 1e-7, -0.5, 2.0]);
    for ao in occlusions {
        for i in -100..=100 {
            let c = i as f32 / 100.0;
            let m = BakedOcclusion::micro_shadowing(c, ao);
            assert!(m.is_finite() && (0.0..=1.0).contains(&m), "{c} {ao}: {m}");
            for r in 0..=10 {
                let s = BakedOcclusion::specular_occlusion(
                    c.clamp(1e-4, 1.0),
                    ao.clamp(0.0, 1.0),
                    r as f32 / 10.0,
                );
                assert!(s.is_finite() && (0.0..=1.0).contains(&s), "{c} {ao}: {s}");
            }
        }
    }
}

#[test]
fn grazing_light_darkens_in_a_cavity_and_light_along_the_normal_never() {
    for i in 0..=100 {
        let ao = i as f32 / 100.0;
        // Along the normal: never darkened.
        assert_eq!(BakedOcclusion::micro_shadowing(1.0, ao), 1.0, "{ao}");
        // More light the steeper it falls and the more open the cavity.
        let mut last = 0.0;
        for k in 0..=100 {
            let c = k as f32 / 100.0;
            let m = BakedOcclusion::micro_shadowing(c, ao);
            assert!(m >= last, "{c} {ao}");
            assert!(m + 1e-6 >= BakedOcclusion::micro_shadowing(c, (ao - 0.05).max(0.0)));
            last = m;
        }
    }
    // A closed cavity: n·l² of the light, a sun 10° above it keeps 3 %.
    let low = 10f32.to_radians().sin();
    assert!((BakedOcclusion::micro_shadowing(low, 0.0) - low * low).abs() < 1e-6);
    // An open one (0.9: an aperture of √10) keeps that sun's light half, a steeper one whole.
    let half = BakedOcclusion::micro_shadowing(low, 0.9);
    assert!((0.2..0.4).contains(&half), "{half}");
    assert_eq!(BakedOcclusion::micro_shadowing(0.4, 0.9), 1.0);
    // Specular: occluded more in a deeper cavity, more for a smooth surface seen edge-on.
    let s = |v, ao, r| BakedOcclusion::specular_occlusion(v, ao, r);
    assert!(s(0.5, 0.3, 0.2) < s(0.5, 0.6, 0.2));
    assert!(s(0.1, 0.5, 0.05) < s(0.9, 0.5, 0.05));
    assert!(s(0.3, 0.5, 0.05) < s(0.3, 0.5, 0.5));
}

#[test]
fn with_screen_space_occlusion_the_darker_of_the_two_never_both() {
    for i in 0..=20 {
        for j in 0..=20 {
            let (ao, ssao) = (i as f32 / 20.0, j as f32 / 20.0);
            assert_eq!(BakedOcclusion::visibility(ao, Some(ssao)), ao.min(ssao));
            assert_eq!(BakedOcclusion::visibility(ao, None), ao);
            // A map of 1 leaves the screen-space term exactly as Bevy computes it.
            assert_eq!(BakedOcclusion::visibility(1.0, Some(ssao)), ssao);
        }
    }
}

const SIZE: (u32, u32) = (160, 90);

/// A 64² occlusion map of `value` everywhere, as data, with its mips.
fn occlusion(value: u8) -> TextureData {
    let mut levels = Vec::new();
    let mut s = 64u32;
    while s >= 1 {
        levels.push([value, value, value, 255].repeat((s * s) as usize));
        s /= 2;
    }
    TextureData {
        width: 64,
        height: 64,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels,
        sampler: Sampler::default(),
    }
}

fn tiergarten() -> EnvironmentMap {
    let cube = |bytes: &[u8]| Arc::new(Cubemap::from_ktx2(bytes).expect("committed cube map"));
    EnvironmentMap {
        diffuse: cube(include_bytes!("../assets/ibl/tiergarten_diffuse.ktx2")),
        specular: cube(include_bytes!("../assets/ibl/tiergarten_specular.ktx2")),
        intensity: 2000.0,
    }
}

/// The ground from eye height, lit by a sun from `to_sun` (none when zero), `points` and
/// the Tiergarten environment when `environment`.
fn scene(to_sun: Vec3, points: Vec<PointLight>, environment: bool) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.7, 0.0),
            target: Vec3::new(0.0, 0.0, -6.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.3, 0.4, 0.6),
        sun: (to_sun != Vec3::ZERO).then(|| Sun {
            direction: -to_sun.normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 200.0,
        },
        point_lights: points,
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: environment.then(tiergarten),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

struct Fixture {
    gpu: Headless,
    world: World,
    plane: MeshId,
    open: TextureId,
    cavity: TextureId,
}

fn fixture() -> Fixture {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut plane = MeshData::shape(Shape::Plane(Vec2::splat(60.0)));
    plane.uvs = plane
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z))
        .collect();
    let plane = world.add_mesh(&plane);
    let open = world.add_texture(&occlusion(255));
    // An occlusion of 0.2: a deep crevice.
    let cavity = world.add_texture(&occlusion(51));
    Fixture {
        gpu,
        world,
        plane,
        open,
        cavity,
    }
}

impl Fixture {
    fn frame(
        &mut self,
        viewport: &mut Viewport,
        scene: &Scene,
        map: Option<TextureId>,
        baked: Option<BakedOcclusion>,
    ) -> Vec<u8> {
        let material = self.world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.5, 0.45, 0.4, 1.0),
            perceptual_roughness: 0.3,
            occlusion_texture: map,
            baked_occlusion: baked,
            ..StandardMaterial::default()
        });
        let instance = Instance {
            mesh: self.plane,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        self.gpu
            .render(viewport, &self.world, scene, &[instance])
            .unwrap()
            .rgba
    }
}

const MICRO: BakedOcclusion = BakedOcclusion {
    micro_shadowing: true,
    specular_occlusion: false,
};
const SPECULAR: BakedOcclusion = BakedOcclusion {
    micro_shadowing: false,
    specular_occlusion: true,
};
const BOTH: BakedOcclusion = BakedOcclusion {
    micro_shadowing: true,
    specular_occlusion: true,
};

fn grazing_point() -> PointLight {
    PointLight {
        position: Vec3::new(-3.0, 0.3, -5.0),
        color: Vec3::ONE,
        intensity: 400_000.0,
        range: 30.0,
        radius: 0.05,
        shadows: None,
    }
}

/// The sum of every channel, and that no pixel of `after` is brighter than `before`'s.
fn darker(before: &[u8], after: &[u8]) -> (u64, u64) {
    for (i, (b, a)) in before.iter().zip(after).enumerate() {
        assert!(a <= b, "channel {i} brighter: {b} → {a}");
    }
    let sum = |v: &[u8]| v.iter().map(|&x| u64::from(x)).sum::<u64>();
    (sum(before), sum(after))
}

#[test]
fn a_map_of_one_or_no_map_draws_the_frame_as_without() {
    let mut f = fixture();
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE.0, SIZE.1);
    let low_sun = Vec3::new(0.3, 0.2, -1.0);
    let scene = scene(low_sun, vec![grazing_point()], true);
    for map in [None, Some(f.open)] {
        let off = f.frame(&mut viewport, &scene, map, None);
        let on = f.frame(&mut viewport, &scene, map, Some(BOTH));
        assert_eq!(on, off, "{map:?}");
    }
}

#[test]
fn light_along_the_normal_is_never_darkened() {
    let mut f = fixture();
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE.0, SIZE.1);
    let scene = scene(Vec3::Y, Vec::new(), false);
    let off = f.frame(&mut viewport, &scene, Some(f.cavity), None);
    let on = f.frame(&mut viewport, &scene, Some(f.cavity), Some(MICRO));
    assert_eq!(on, off);
}

#[test]
fn micro_shadowing_darkens_grazing_light_in_a_cavity() {
    let mut f = fixture();
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE.0, SIZE.1);
    // The sun 12° up, ahead and to the side; then a point light low over the ground alone.
    let low_sun = Vec3::new(0.3, 0.22, -1.0);
    for scene in [
        scene(low_sun, Vec::new(), false),
        scene(Vec3::ZERO, vec![grazing_point()], false),
    ] {
        let off = f.frame(&mut viewport, &scene, Some(f.cavity), None);
        let on = f.frame(&mut viewport, &scene, Some(f.cavity), Some(MICRO));
        let (before, after) = darker(&off, &on);
        assert!(after * 100 < before * 95, "{before} → {after}");
        // The specular term alone leaves direct light (and, without an environment, all) alone.
        let specular = f.frame(&mut viewport, &scene, Some(f.cavity), Some(SPECULAR));
        assert_eq!(specular, off);
    }
}

#[test]
fn specular_occlusion_darkens_reflections_in_a_cavity_and_leaves_the_sky() {
    let mut f = fixture();
    let mut viewport = Viewport::new(f.gpu.renderer(), SIZE.0, SIZE.1);
    let scene = scene(Vec3::ZERO, Vec::new(), true);
    let off = f.frame(&mut viewport, &scene, Some(f.cavity), None);
    let on = f.frame(&mut viewport, &scene, Some(f.cavity), Some(SPECULAR));
    let (before, after) = darker(&off, &on);
    assert!(after * 100 < before * 97, "{before} → {after}");
    // The sky above the horizon (the top sixth) is as it was.
    let row = SIZE.0 as usize * 4;
    assert_eq!(on[..15 * row], off[..15 * row]);
    // Micro-shadowing alone leaves the environment's light alone: no direct light here.
    let micro = f.frame(&mut viewport, &scene, Some(f.cavity), Some(MICRO));
    assert_eq!(micro, off);
}

#[test]
fn with_screen_space_occlusion_a_map_of_one_changes_nothing() {
    let mut f = fixture();
    let r = f.gpu.renderer();
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    if viewport
        .set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
        .is_err()
    {
        eprintln!("skipped: screen-space ambient occlusion unsupported");
        return;
    }
    let scene = scene(Vec3::new(0.3, 0.22, -1.0), vec![grazing_point()], true);
    let off = f.frame(&mut viewport, &scene, Some(f.open), None);
    let on = f.frame(&mut viewport, &scene, Some(f.open), Some(BOTH));
    assert_eq!(on, off);
    // With a cavity, the specular term under screen-space occlusion only ever darkens.
    let off = f.frame(&mut viewport, &scene, Some(f.cavity), None);
    let on = f.frame(&mut viewport, &scene, Some(f.cavity), Some(SPECULAR));
    let (before, after) = darker(&off, &on);
    assert!(after < before, "{before} → {after}");
}
