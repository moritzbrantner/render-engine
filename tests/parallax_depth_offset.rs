//! Pixel depth offset (#382, beyond Bevy): a parallax-mapped ground with a constant depth writes
//! the depth of the plane that much lower, so a quad between the two shows through it and one
//! just below the lowered plane does not (the written depth within 5 % of the marched one), for
//! both methods, masked materials (shaded at once, outside the masked depth prepass's depth part),
//! temporal anti-aliasing's single-sampled main pass and its motion variant, and with the SSAO
//! prepass; without the offset the mesh's surface hides the quad. Over a depth map of grooves the
//! quad shows in the grooves alone: the intersection follows the relief. The shading itself is the
//! mesh's: alone, the ground draws the same frame with the offset as without. Every depth-offset
//! variant (main pass, SSAO prepass, water reflections) compiles. The CPU reference's hit depth
//! is the field's.

#[path = "work/evidence.rs"]
mod evidence;
#[path = "work/fragment_queries.rs"]
mod fragment_queries;

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Msaa, TemporalAntiAliasing, Viewport, Warmup},
    scene::*,
    wgpu,
    world::*,
};

const SIZE: u32 = 128;
/// Metres per UV unit on [`ground`].
const METRES_PER_UV: f32 = 4.0;
const DEPTH_SCALE: f32 = 0.1;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.3, 2.2, 2.6),
            target: Vec3::new(0.0, 0.0, -0.4),
            up: Vec3::Y,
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

/// An 8 m ground plane, 4 m per UV unit, with tangents.
fn ground() -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(8.0)));
    mesh.uvs = mesh
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / METRES_PER_UV)
        .collect();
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
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Sampler::default()
        },
    }
}

fn unlit(color: Vec3) -> StandardMaterial {
    StandardMaterial {
        base_color: color.extend(1.0),
        unlit: true,
        ..StandardMaterial::default()
    }
}

const RED: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const GREEN: Vec3 = Vec3::new(0.0, 1.0, 0.0);

struct Setup {
    gpu: Headless,
    world: World,
    ground: MeshId,
    quad: MeshId,
    green: MaterialId,
}

fn setup() -> Setup {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let ground = world.add_mesh(&ground());
    let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(2.5))));
    let green = world.add_material(&unlit(GREEN));
    Setup {
        gpu,
        world,
        ground,
        quad,
        green,
    }
}

fn instance(mesh: MeshId, material: MaterialId, y: f32) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(Vec3::new(0.0, y, -0.4)),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

/// The share of green pixels over the image's middle quarter, which the quad covers.
fn green_share(rgba: &[u8]) -> f32 {
    let (mut green, mut n) = (0, 0);
    for y in SIZE * 3 / 8..SIZE * 5 / 8 {
        for x in SIZE * 3 / 8..SIZE * 5 / 8 {
            let i = ((y * SIZE + x) * 4) as usize;
            if rgba[i + 1] > rgba[i].saturating_add(60) {
                green += 1;
            }
            n += 1;
        }
    }
    green as f32 / n as f32
}

fn render(s: &Setup, viewport: &mut Viewport, instances: &[Instance]) -> Vec<u8> {
    s.gpu
        .render(viewport, &s.world, &scene(), instances)
        .unwrap()
        .rgba
}

/// The green quad `below` metres under the ground (of `material`) at 0, in `viewport`: the share
/// of it that shows.
fn shows(s: &Setup, viewport: &mut Viewport, material: MaterialId, below: f32) -> f32 {
    green_share(&render(
        s,
        viewport,
        &[
            instance(s.ground, material, 0.0),
            instance(s.quad, s.green, -below),
        ],
    ))
}

/// A constant depth of 128 writes the depth of the plane `128 / 255 × 0.1 × 4` m lower: a quad
/// at 95 % of that shows through the ground, one at 105 % does not, and none does without the
/// offset.
fn assert_lowered(s: &mut Setup, viewport: &mut Viewport, material: StandardMaterial, what: &str) {
    let field = s
        .world
        .add_texture(&texture(4, |_, _| [128, 128, 128, 255]));
    let mapped = StandardMaterial {
        depth_map: Some(field),
        parallax_depth_scale: DEPTH_SCALE,
        ..material
    };
    let offset = s.world.add_material(&StandardMaterial {
        parallax_depth_offset: true,
        ..mapped
    });
    let flat = s.world.add_material(&mapped);
    let lowered = 128.0 / 255.0 * DEPTH_SCALE * METRES_PER_UV;
    let above = shows(s, viewport, offset, 0.95 * lowered);
    let under = shows(s, viewport, offset, 1.05 * lowered);
    let without = shows(s, viewport, flat, 0.5 * lowered);
    eprintln!("{what}: above the lowered plane {above:.3}, under it {under:.3}, flat {without:.3}");
    assert!(
        above > 0.99,
        "{what}: the quad above the relief shows ({above})"
    );
    assert_eq!(under, 0.0, "{what}: the quad under the relief is hidden");
    assert_eq!(
        without, 0.0,
        "{what}: without the offset the mesh hides the quad"
    );
}

#[test]
fn constant_depth_writes_the_lower_plane() {
    let mut s = setup();
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    let base = unlit(RED);
    assert_lowered(&mut s, &mut viewport, base, "occlusion");
    assert_lowered(
        &mut s,
        &mut viewport,
        StandardMaterial {
            parallax_mapping_method: ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
            max_parallax_layer_count: 32.0,
            ..base
        },
        "relief",
    );
    // Masked: drawn at once in the masked depth prepass's shading part, not its depth part.
    let masked = StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        ..base
    };
    assert_lowered(&mut s, &mut viewport, masked, "masked");
    let coverage = StandardMaterial {
        alpha_mode: AlphaMode::AlphaToCoverage,
        ..base
    };
    assert_lowered(&mut s, &mut viewport, coverage, "alpha-to-coverage");
}

#[test]
fn temporal_anti_aliasing_and_ssao_keep_the_offset() {
    let mut s = setup();
    let renderer = s.gpu.renderer();
    let mut taa = Viewport::new(renderer, SIZE, SIZE);
    taa.set_msaa(renderer, Msaa::Off);
    taa.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    assert_lowered(&mut s, &mut taa, unlit(RED), "TAA");
    let masked = StandardMaterial {
        alpha_mode: AlphaMode::Mask(0.5),
        ..unlit(RED)
    };
    assert_lowered(&mut s, &mut taa, masked, "TAA, masked");
    let mut ssao = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    ssao.set_ambient_occlusion(s.gpu.renderer(), Some(AmbientOcclusion::default()))
        .expect("SSAO");
    assert_lowered(&mut s, &mut ssao, unlit(RED), "SSAO");
    assert_lowered(&mut s, &mut ssao, masked, "SSAO, masked");
}

fn covered_ground(s: &mut Setup, alpha: f32, offset: bool, field: TextureId) -> MaterialId {
    s.world.add_material(&StandardMaterial {
        base_color: RED.extend(alpha),
        alpha_mode: AlphaMode::AlphaToCoverage,
        depth_map: Some(field),
        parallax_depth_offset: offset,
        parallax_depth_scale: DEPTH_SCALE,
        ..unlit(RED)
    })
}

fn multisampled_taa(s: &Setup, size: u32) -> Viewport {
    let renderer = s.gpu.renderer();
    let mut viewport = Viewport::new(renderer, size, size);
    viewport.set_msaa(renderer, Msaa::Sample4);
    viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    viewport
}

#[test]
fn multisampled_motion_preserves_coverage_and_displaced_depth() {
    let mut s = setup();
    let mut view = multisampled_taa(&s, SIZE);
    let field = s
        .world
        .add_texture(&texture(4, |_, _| [128, 128, 128, 255]));
    let lowered = 128.0 / 255.0 * DEPTH_SCALE * METRES_PER_UV;
    let mut centre = |alpha, offset, below: f32| {
        let material = covered_ground(&mut s, alpha, offset, field);
        view.reset_temporal_history();
        let image = render(
            &s,
            &mut view,
            &[
                instance(s.ground, material, 0.0),
                instance(s.quad, s.green, -below),
            ],
        );
        let start = 4 * (SIZE as usize / 2 * SIZE as usize + SIZE as usize / 2);
        [u16::from(image[start]), u16::from(image[start + 1])]
    };

    let under = 1.05 * lowered;
    let clear = centre(0.0, true, under);
    let covered = centre(1.0, true, under);
    let edge = centre(0.5, true, under);
    assert!(clear[1] > clear[0] + 60 && covered[0] > covered[1] + 60);
    assert!(
        edge[0] > clear[0] + 10 && edge[0] + 10 < covered[0],
        "red {edge:?}, {clear:?}, {covered:?}"
    );
    assert!(
        edge[1] > covered[1] + 10 && edge[1] + 10 < clear[1],
        "green {edge:?}, {clear:?}, {covered:?}"
    );
    // Raise the green quad just above the displaced surface, still below the mesh.
    let above = 0.95 * lowered;
    assert_eq!(centre(0.5, true, above), clear);
    assert_eq!(centre(0.5, false, above), edge);
}

#[test]
fn covered_depth_offset_fragment_work_follows_the_viewport_area() {
    let mut s = setup();
    if !s
        .gpu
        .device
        .features()
        .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
    {
        return;
    }
    let field = s
        .world
        .add_texture(&texture(4, |_, _| [128, 128, 128, 255]));
    let flat = covered_ground(&mut s, 0.5, false, field);
    let offset = covered_ground(&mut s, 0.5, true, field);
    let queries = fragment_queries::FragmentQueries::new(&s.gpu);
    for size in [64, 128, 256] {
        let mut view = multisampled_taa(&s, size);
        view.set_fragment_statistics(Some(queries.set.clone()));
        let mut measure = |material| {
            s.gpu
                .render(
                    &mut view,
                    &s.world,
                    &scene(),
                    &[instance(s.ground, material, 0.0)],
                )
                .unwrap();
            queries.counts(&s.gpu)
        };
        let [_, _, flat_depth] = measure(flat);
        let [shaded, blended, offset_depth] = measure(offset);
        assert!(flat_depth > 0 && shaded > 0);
        assert_eq!([blended, offset_depth], [0, 0]);
        evidence::record(
            "temporal-covered-depth",
            serde_json::json!({ "pixels": size * size }),
            serde_json::json!({ "shaded": shaded, "depth_prepass": offset_depth }),
        );
    }
}

#[test]
#[ignore = "release GPU timing under scripts/gpu-timing.sh"]
fn time_multisampled_motion_depth_offset() {
    let mut s = setup();
    let field = s
        .world
        .add_texture(&texture(4, |_, _| [128, 128, 128, 255]));
    let scene = scene();
    for size in [64, 128, 256] {
        let mut view = multisampled_taa(&s, size);
        for offset in [false, true] {
            let material = covered_ground(&mut s, 0.5, offset, field);
            let instances = [
                instance(s.ground, material, 0.0),
                instance(s.quad, s.green, -0.22),
            ];
            let times = s
                .gpu
                .gpu_frame_times(&mut view, &mut s.world, &scene, &instances, 101, None)
                .unwrap();
            let labels = view.pass_labels();
            let opaque = labels
                .iter()
                .position(|label| *label == "lit opaque")
                .unwrap();
            let mut samples: Vec<_> = times.passes.iter().map(|frame| frame[opaque]).collect();
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "{size} px, offset {offset}, median opaque pass {:.4} ms on {}",
                samples[samples.len() / 2],
                s.gpu.adapter.name
            );
        }
    }
}

#[test]
fn intersection_follows_the_relief() {
    let mut s = setup();
    // Grooves along v, 0.4 m deep, between ridges at the surface: four columns a repeat.
    let grooves = s.world.add_texture(&texture(4, |x, _| {
        let v = if x % 2 == 0 { 255 } else { 0 };
        [v, v, v, 255]
    }));
    let material = StandardMaterial {
        depth_map: Some(grooves),
        parallax_depth_scale: DEPTH_SCALE,
        max_parallax_layer_count: 64.0,
        ..unlit(RED)
    };
    let offset = s.world.add_material(&StandardMaterial {
        parallax_depth_offset: true,
        ..material
    });
    let flat = s.world.add_material(&material);
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    // Halfway down the grooves.
    let below = 0.5 * DEPTH_SCALE * METRES_PER_UV;
    let with = shows(&s, &mut viewport, offset, below);
    let without = shows(&s, &mut viewport, flat, below);
    eprintln!("grooves: the quad shows on {with:.3} with the offset, {without:.3} without");
    assert!(
        (0.15..0.85).contains(&with),
        "the quad shows in the grooves, not on the ridges: {with}"
    );
    assert_eq!(without, 0.0);
}

#[test]
fn shading_stays_the_meshs() {
    let mut s = setup();
    let field = s.world.add_texture(&texture(4, |x, y| {
        let v = ((x * 4 + y) * 16) as u8;
        [v, v, v, 255]
    }));
    let checker = s.world.add_texture(&texture(16, |x, y| {
        if (x + y) % 2 == 0 {
            [230, 40, 30, 255]
        } else {
            [30, 200, 60, 255]
        }
    }));
    let material = StandardMaterial {
        base_color: Vec4::ONE,
        base_color_texture: Some(checker),
        depth_map: Some(field),
        unlit: true,
        ..StandardMaterial::default()
    };
    let flat = s.world.add_material(&material);
    let offset = s.world.add_material(&StandardMaterial {
        parallax_depth_offset: true,
        ..material
    });
    let mut viewport = Viewport::new(s.gpu.renderer(), SIZE, SIZE);
    let a = render(&s, &mut viewport, &[instance(s.ground, flat, 0.0)]);
    let b = render(&s, &mut viewport, &[instance(s.ground, offset, 0.0)]);
    assert_eq!(a, b, "the offset moves the depth alone");
}

#[test]
fn every_depth_offset_variant_compiles() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE, SIZE);
    viewport.set_water_reflections(renderer, Some(WaterReflections::default()));
    viewport
        .set_ambient_occlusion(renderer, Some(AmbientOcclusion::default()))
        .expect("SSAO");
    // Masked, alpha-to-coverage and water (the reflections' variants) on plain meshes: what the
    // offset adds to them (the main pass's three slots, the SSAO prepass's two, the
    // reflections' two).
    let base = Warmup {
        masked: true,
        alpha_to_coverage: true,
        water: true,
        ..Warmup::default()
    };
    let without = renderer.warm_up(&viewport, &base);
    let offset = Warmup {
        depth_offset: true,
        ..base
    };
    let with = renderer.warm_up(&viewport, &offset);
    eprintln!("{without} variants without the offset, {with} more with it");
    assert_eq!(with, 7, "the depth-offset variants compiled");
    // And with motion vectors.
    let mut taa = Viewport::new(renderer, SIZE, SIZE);
    taa.set_msaa(renderer, Msaa::Off);
    taa.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    assert!(renderer.warm_up(&taa, &offset) > 0);
    // A material with the offset asks for its variants; without a depth map it has none.
    let map = World::new(renderer).add_texture(&texture(4, |_, _| [128, 128, 128, 255]));
    let with_map = StandardMaterial {
        depth_map: Some(map),
        parallax_depth_offset: true,
        ..StandardMaterial::default()
    };
    assert!(Warmup::default().material(&with_map).depth_offset);
    let without_map = StandardMaterial {
        parallax_depth_offset: true,
        ..StandardMaterial::default()
    };
    assert!(!Warmup::default().material(&without_map).depth_offset);
}

/// The CPU reference: a flat field at depth `d` is met at depth `d` (occlusion exactly, relief
/// within its last step), and a field of zero at the surface.
#[test]
fn cpu_reference_hit_depth() {
    let vt = Vec3::new(0.3, -0.2, -0.6).normalize();
    let uv = Vec2::new(0.4, 0.7);
    let (_, occlusion) = parallax_hit(|_| 0.5, 0.1, 16.0, ParallaxMappingMethod::Occlusion, uv, vt);
    assert!((occlusion - 0.5).abs() < 1e-6, "{occlusion}");
    let (_, relief) = parallax_hit(
        |_| 0.5,
        0.1,
        16.0,
        ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING,
        uv,
        vt,
    );
    assert!((relief - 0.5).abs() < 0.01, "{relief}");
    let (at, surface) = parallax_hit(|_| 0.0, 0.1, 16.0, ParallaxMappingMethod::Occlusion, uv, vt);
    assert_eq!((at, surface), (uv, 0.0));
}
