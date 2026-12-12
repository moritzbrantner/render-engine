//! Layered surfaces (#393): the CPU reference of the blend's weights is asset-tooling's
//! reference blend for its layered limestone kit and is what three-lighting computes (the
//! committed fixture `tests/fixtures/layered/shares.json`); on the GPU a layered surface draws
//! the colour the reference blends from its layers' colours, by vertex masks, a mask texture,
//! slope and aspect; its layers stick to the instance in its frame and to the world in the
//! world's; their normal maps tilt the shading normal without UVs or tangents; and it draws
//! under the SSAO prepass, temporal anti-aliasing and a detail normal.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    layered::*,
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Msaa, TemporalAntiAliasing, Viewport},
    scene::*,
    wgpu,
    world::*,
};

#[path = "layered_surface/shader_timing.rs"]
mod shader_timing;

const SIZE: u32 = 48;

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            fov_y: 30f32.to_radians(),
            near: 0.05,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(-1.0, -0.6, 0.0).normalize(),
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

/// Looking straight down at the origin from 3 m.
fn above() -> Scene {
    scene(Vec3::new(0.0, 3.0, 0.001), Vec3::ZERO)
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// A 4² texture of one sRGB colour.
fn solid(rgb: [u8; 3]) -> TextureData {
    TextureData {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![[rgb[0], rgb[1], rgb[2], 255].repeat(16)],
        sampler: Sampler::default(),
    }
}

/// A constant tangent-space normal map tilted along the map's x by `slope`.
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

/// A checker of `cells`² cells over one repeat, nearest filtered, sRGB.
fn checker(cells: u32) -> TextureData {
    let n = 32;
    let texels = (0..n * n)
        .flat_map(|i| {
            let (x, y) = (i % n * cells / n, i / n * cells / n);
            if (x + y) % 2 == 0 {
                [230, 200, 40, 255]
            } else {
                [20, 60, 160, 255]
            }
        })
        .collect();
    TextureData {
        width: n,
        height: n,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![texels],
        sampler: Sampler {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Sampler::default()
        },
    }
}

/// A 4 m plane with every vertex's masks `mask` (and UVs across it).
fn plane(mask: [u8; 4]) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(4.0)));
    mesh.uvs = mesh
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / 4.0 + 0.5)
        .collect();
    mesh.surface_mask = vec![mask; mesh.positions.len()];
    mesh
}

fn instance(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn render(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &World,
    scene: &Scene,
    instances: &[Instance],
) -> Vec<u8> {
    gpu.render(viewport, world, scene, instances).unwrap().rgba
}

fn centre(frame: &[u8]) -> [u8; 4] {
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    frame[i..i + 4].try_into().unwrap()
}

fn close(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= tolerance)
}

/// The library of asset-tooling's layered limestone kit in solid colours: limestone, moss and
/// soil, and the kit's blend (its descriptor's `blend` and `SURFACE_WEATHERING`): moss by a
/// threshold on G, soil by R, moss again by B (grass), the cavity by A.
struct Library {
    colors: [[u8; 3]; 3],
    limestone: SurfaceLayer,
    moss: SurfaceLayer,
    soil: SurfaceLayer,
}

const CAVITY: Vec3 = Vec3::new(0.18, 0.17, 0.16);
/// `SURFACE_WEATHERING`: light, medium, heavy (moss threshold, cavity strength).
const WEATHERING: [(f32, f32); 3] = [(0.6, 0.6), (0.25, 1.0), (0.0, 1.4)];

fn library(world: &mut World) -> Library {
    let colors = [[178, 172, 160], [70, 96, 38], [110, 84, 60]];
    let [limestone, moss, soil] =
        colors.map(|c| SurfaceLayer::new(world.add_texture(&solid(c)), 2.0));
    Library {
        colors,
        limestone,
        moss,
        soil,
    }
}

fn limestone(lib: &Library, (moss, cavity): (f32, f32)) -> LayeredSurface {
    LayeredSurface {
        overlays: [
            Some(Overlay {
                layer: lib.moss,
                cover: Cover {
                    threshold: Some(Threshold {
                        start: moss,
                        width: 0.3,
                    }),
                    amount: 0.9,
                    ..Cover::mask(Channel::G)
                },
            }),
            Some(Overlay {
                layer: lib.soil,
                cover: Cover::mask(Channel::R),
            }),
            Some(Overlay {
                layer: lib.moss,
                cover: Cover::mask(Channel::B),
            }),
        ],
        cavity: Some(Cavity {
            mask: Channel::A,
            strength: cavity,
            color: CAVITY,
        }),
        ..LayeredSurface::new(lib.limestone)
    }
}

/// asset-tooling's reference blend (`src/browser/surface-trial.ts`, `layeredMaterial`) as it
/// writes it: a chain of mixes, then the cavity.
fn reference_blend(colors: [Vec3; 3], mask: Vec4, (moss, cavity): (f32, f32)) -> Vec3 {
    let smoothstep = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let [limestone, moss_color, soil] = colors;
    let mut s = limestone;
    s = s.lerp(moss_color, smoothstep(moss, moss + 0.3, mask.y) * 0.9);
    s = s.lerp(soil, mask.x);
    s = s.lerp(moss_color, mask.z);
    s * Vec3::ONE.lerp(CAVITY, (cavity * mask.w).clamp(0.0, 1.0))
}

fn masks() -> Vec<[u8; 4]> {
    let mut out = Vec::new();
    for r in [0, 90, 255] {
        for g in [0, 120, 200, 255] {
            for b in [0, 160] {
                for a in [0, 100, 255] {
                    out.push([r, g, b, a]);
                }
            }
        }
    }
    out
}

fn unit(mask: [u8; 4]) -> Vec4 {
    Vec4::from_array(mask.map(|c| f32::from(c) / 255.0))
}

#[test]
fn reference_matches_asset_toolings_blend() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = lib.colors.map(|c| Vec3::from_array(c.map(srgb_to_linear)));
    for weathering in WEATHERING {
        let surface = limestone(&lib, weathering);
        for mask in masks() {
            let m = unit(mask);
            let shares = surface.shares(m, Vec3::Y);
            assert!(
                (shares.shares.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "{mask:?}: {shares:?}"
            );
            let ours = shares.color([colors[0], colors[1], colors[2], colors[1]], CAVITY);
            let theirs = reference_blend(colors, m, weathering);
            assert!(
                (ours - theirs).abs().max_element() < 1e-5,
                "{weathering:?} {mask:?}: {ours} against {theirs}"
            );
        }
    }
}

/// The committed cases three-lighting's `layerShares` is checked against: the limestone blend
/// at each weathering, and a cover with slope and aspect terms, over masks and normals.
/// `LAYERED_FIXTURE=write` rewrites it after a deliberate change.
#[test]
fn shares_fixture() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let normals = [
        Vec3::Y,
        Vec3::new(0.6, 0.8, 0.0),
        Vec3::new(0.0, 0.3, -0.954),
        Vec3::new(-0.8, 0.0, 0.6),
    ];
    let terrain = LayeredSurface {
        overlays: [
            Some(Overlay {
                layer: lib.soil,
                cover: Cover {
                    slope: Some(Slope {
                        facing: 0.7,
                        softness: 0.15,
                    }),
                    ..Cover::mask(Channel::R)
                },
            }),
            None,
            Some(Overlay {
                layer: lib.moss,
                cover: Cover {
                    mask: None,
                    threshold: None,
                    amount: 0.8,
                    slope: None,
                    aspect: Some(Aspect {
                        direction: Vec2::new(0.0, -1.0),
                        facing: 0.3,
                        softness: 0.2,
                    }),
                },
            }),
        ],
        ..LayeredSurface::new(lib.limestone)
    };
    let mut cases = Vec::new();
    let surfaces = WEATHERING
        .iter()
        .map(|w| ("limestone", limestone(&lib, *w), *w))
        .chain([("terrain", terrain, (0.0, 0.0))]);
    for (name, surface, weathering) in surfaces {
        // The masks alone decide the limestone blend; the terrain's terms follow the normal.
        let normals = if name == "limestone" {
            &normals[..1]
        } else {
            &normals[..]
        };
        let masks = masks()
            .into_iter()
            .filter(|m| name == "limestone" || m[3] == 0);
        for mask in masks {
            for &n in normals {
                let n = n.normalize();
                let s = surface.shares(unit(mask), n);
                cases.push(format!(
                    "{{\"surface\":\"{name}\",\"weathering\":[{},{}],\"mask\":[{},{},{},{}],\"normal\":[{},{},{}],\"shares\":[{},{},{},{}],\"cavity\":{}}}",
                    weathering.0,
                    weathering.1,
                    mask[0],
                    mask[1],
                    mask[2],
                    mask[3],
                    n.x,
                    n.y,
                    n.z,
                    s.shares[0],
                    s.shares[1],
                    s.shares[2],
                    s.shares[3],
                    s.cavity
                ));
            }
        }
    }
    let json = format!("{{\"cases\":[\n{}\n]}}\n", cases.join(",\n"));
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/layered/shares.json"
    );
    if std::env::var("LAYERED_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
        std::fs::write(path, &json).unwrap();
    }
    let committed = std::fs::read_to_string(path).expect("the committed fixture");
    assert!(
        committed == json,
        "the shares differ from tests/fixtures/layered/shares.json (LAYERED_FIXTURE=write)"
    );
}

/// An unlit layered plane draws, at its centre, what an unlit plane of the reference's colour
/// draws: by vertex masks at each weathering, and by a mask texture.
#[test]
fn gpu_blend_matches_the_reference() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = lib.colors.map(|c| Vec3::from_array(c.map(srgb_to_linear)));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let plain = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4.0))));
    let unlit = |layered| StandardMaterial {
        unlit: true,
        layered,
        ..StandardMaterial::default()
    };
    let mut check = |world: &mut World, mesh: MeshId, surface: LayeredSurface, mask: [u8; 4]| {
        let shares = surface.shares(unit(mask), Vec3::Y);
        let expected = shares.color([colors[0], colors[1], colors[2], colors[1]], CAVITY);
        let ours = world.add_material(&unlit(Some(surface)));
        let reference = world.add_material(&StandardMaterial {
            base_color: expected.extend(1.0),
            ..unlit(None)
        });
        let a = centre(&render(
            &gpu,
            &mut viewport,
            world,
            &above(),
            &[instance(mesh, ours, Mat4::IDENTITY)],
        ));
        let b = centre(&render(
            &gpu,
            &mut viewport,
            world,
            &above(),
            &[instance(plain, reference, Mat4::IDENTITY)],
        ));
        assert!(close(a, b, 2), "{mask:?}: {a:?} against {b:?}");
    };
    for weathering in WEATHERING {
        for mask in [
            [0, 0, 0, 0],
            [0, 220, 0, 0],
            [90, 160, 0, 120],
            [0, 255, 160, 255],
        ] {
            let mesh = world.add_mesh(&plane(mask));
            check(&mut world, mesh, limestone(&lib, weathering), mask);
        }
    }
    // The same masks from a texture on a mesh without them.
    let mask = [90, 200, 40, 180];
    let texture = world.add_texture(&TextureData {
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![mask.repeat(16)],
        ..solid([0; 3])
    });
    let mesh = world.add_mesh(&plane([0; 4]));
    let surface = LayeredSurface {
        masks: LayerMasks::Texture,
        ..limestone(&lib, WEATHERING[1])
    };
    let shares = surface.shares(unit(mask), Vec3::Y);
    let expected = shares.color([colors[0], colors[1], colors[2], colors[1]], CAVITY);
    let ours = world.add_material(&StandardMaterial {
        surface_mask_texture: Some(texture),
        ..unlit(Some(surface))
    });
    let reference = world.add_material(&StandardMaterial {
        base_color: expected.extend(1.0),
        ..unlit(None)
    });
    let a = centre(&render(
        &gpu,
        &mut viewport,
        &world,
        &above(),
        &[instance(mesh, ours, Mat4::IDENTITY)],
    ));
    let b = centre(&render(
        &gpu,
        &mut viewport,
        &world,
        &above(),
        &[instance(plain, reference, Mat4::IDENTITY)],
    ));
    assert!(close(a, b, 2), "mask texture: {a:?} against {b:?}");
}

/// Slope and aspect terms by the world normal: a plane turned towards −z by 70° takes an
/// aspect-covered layer facing −z and loses a slope-covered one; level, the reverse.
#[test]
fn gpu_slope_and_aspect_follow_the_world_normal() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = lib.colors.map(|c| Vec3::from_array(c.map(srgb_to_linear)));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let plain = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4.0))));
    let mesh = world.add_mesh(&plane([255, 0, 0, 0]));
    let surface = LayeredSurface {
        overlays: [
            Some(Overlay {
                layer: lib.soil,
                cover: Cover {
                    slope: Some(Slope {
                        facing: 0.7,
                        softness: 0.1,
                    }),
                    ..Cover::mask(Channel::R)
                },
            }),
            Some(Overlay {
                layer: lib.moss,
                cover: Cover {
                    mask: None,
                    threshold: None,
                    amount: 1.0,
                    slope: None,
                    aspect: Some(Aspect {
                        direction: Vec2::new(0.0, -1.0),
                        facing: 0.5,
                        softness: 0.1,
                    }),
                },
            }),
            None,
        ],
        ..LayeredSurface::new(lib.limestone)
    };
    let material = world.add_material(&StandardMaterial {
        unlit: true,
        layered: Some(surface),
        ..StandardMaterial::default()
    });
    for angle in [0.0f32, -70.0, -40.0] {
        let turn = Mat4::from_rotation_x(angle.to_radians());
        let normal = turn.transform_vector3(Vec3::Y);
        let eye = normal * 3.0 + Vec3::new(0.0, 0.001, 0.0);
        let s = scene(eye, Vec3::ZERO);
        let shares = surface.shares(unit([255, 0, 0, 0]), normal);
        let expected = shares.color([colors[0], colors[2], colors[1], Vec3::ZERO], Vec3::ONE);
        let reference = world.add_material(&StandardMaterial {
            base_color: expected.extend(1.0),
            unlit: true,
            ..StandardMaterial::default()
        });
        let a = centre(&render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[instance(mesh, material, turn)],
        ));
        let b = centre(&render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[instance(plain, reference, turn)],
        ));
        assert!(close(a, b, 2), "{angle}°: {a:?} against {b:?} ({shares:?})");
    }
}

/// In the instance's frame the layers move with it: moved together with the camera, the frame
/// is the same; in the world's they stay put, so the frame changes.
#[test]
fn gpu_projection_frames() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let pattern = world.add_texture(&checker(4));
    let mesh = world.add_mesh(&plane([0; 4]));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let shift = Vec3::new(0.37, 0.0, 0.21);
    for (projection, same) in [
        (LayerProjection::Object, true),
        (LayerProjection::World, false),
    ] {
        let material = world.add_material(&StandardMaterial {
            unlit: true,
            layered: Some(LayeredSurface {
                projection,
                ..LayeredSurface::new(SurfaceLayer::new(pattern, 1.0))
            }),
            ..StandardMaterial::default()
        });
        let a = render(
            &gpu,
            &mut viewport,
            &world,
            &above(),
            &[instance(mesh, material, Mat4::IDENTITY)],
        );
        let moved = scene(Vec3::new(0.0, 3.0, 0.001) + shift, shift);
        let b = render(
            &gpu,
            &mut viewport,
            &world,
            &moved,
            &[instance(mesh, material, Mat4::from_translation(shift))],
        );
        let differing = a
            .chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| !close((*p).try_into().unwrap(), (*q).try_into().unwrap(), 2))
            .count();
        let share = differing as f32 / (SIZE * SIZE) as f32;
        if same {
            assert!(share < 0.02, "{projection:?}: {share} of the pixels moved");
        } else {
            assert!(
                share > 0.2,
                "{projection:?}: only {share} of the pixels moved"
            );
        }
    }
}

/// The mean of the frame's green channel.
fn brightness(frame: &[u8]) -> f32 {
    frame.chunks(4).map(|p| f32::from(p[1])).sum::<f32>() / (SIZE * SIZE) as f32
}

/// A layer's normal map tilts the shading normal along its projection, in either frame and on
/// an overlay: towards the sun (from +x) brighter, away darker, than the flat layer.
#[test]
fn gpu_layer_normals_tilt_the_surface() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let grey = world.add_texture(&solid([150, 150, 150]));
    let towards = world.add_texture(&tilted(0.6));
    let away = world.add_texture(&tilted(-0.6));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    for (projection, overlay, turned) in [
        (LayerProjection::Object, false, false),
        (LayerProjection::World, false, false),
        (LayerProjection::Object, true, false),
        // The instance turned half round: its frame's +x faces the world's −x.
        (LayerProjection::Object, false, true),
    ] {
        let mut frames = Vec::new();
        for normal in [None, Some(towards), Some(away)] {
            let layer = SurfaceLayer {
                normal,
                ..SurfaceLayer::new(grey, 1.0)
            };
            let flat = SurfaceLayer::new(grey, 1.0);
            let surface = if overlay {
                // The base flat, the overlay all over it.
                LayeredSurface {
                    overlays: [
                        None,
                        Some(Overlay {
                            layer,
                            cover: Cover::mask(Channel::G),
                        }),
                        None,
                    ],
                    projection,
                    ..LayeredSurface::new(flat)
                }
            } else {
                LayeredSurface {
                    projection,
                    ..LayeredSurface::new(layer)
                }
            };
            let mesh = world.add_mesh(&plane([0, 255, 0, 0]));
            let material = world.add_material(&StandardMaterial {
                layered: Some(surface),
                ..StandardMaterial::default()
            });
            let turn = if turned {
                Mat4::from_rotation_y(std::f32::consts::PI)
            } else {
                Mat4::IDENTITY
            };
            frames.push(brightness(&render(
                &gpu,
                &mut viewport,
                &world,
                &above(),
                &[instance(mesh, material, turn)],
            )));
        }
        let [flat, towards, away] = frames[..] else {
            unreachable!()
        };
        let (bright, dark) = if turned {
            (away, towards)
        } else {
            (towards, away)
        };
        assert!(
            bright > flat + 5.0 && dark < flat - 5.0,
            "{projection:?}, overlay {overlay}, turned {turned}: {flat} flat, {bright} towards, {dark} away"
        );
    }
}

/// A layered surface draws under the SSAO prepass (its normal), temporal anti-aliasing (the
/// motion variant) and with a detail normal (which takes the third overlay's normal slot).
#[test]
fn gpu_draws_with_ssao_taa_and_detail() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    let lib = library(&mut world);
    let detail = world.add_texture(&tilted(0.3));
    let mesh = world.add_mesh(&plane([90, 200, 160, 120]));
    let surface = limestone(&lib, WEATHERING[1]);
    let plain = world.add_material(&StandardMaterial {
        layered: Some(surface),
        ..StandardMaterial::default()
    });
    let detailed = world.add_material(&StandardMaterial {
        layered: Some(surface),
        detail_normal: Some(DetailNormal::new(detail, 4.0)),
        moss: Some(Moss::FOREST),
        ..StandardMaterial::default()
    });
    let mut msaa = Viewport::new(renderer, SIZE, SIZE);
    let mut ssao = Viewport::new(renderer, SIZE, SIZE);
    ssao.set_ambient_occlusion(renderer, Some(AmbientOcclusion::default()))
        .expect("SSAO");
    let mut taa = Viewport::new(renderer, SIZE, SIZE);
    taa.set_msaa(renderer, Msaa::Off);
    taa.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    let base = render(
        &gpu,
        &mut msaa,
        &world,
        &above(),
        &[instance(mesh, plain, Mat4::IDENTITY)],
    );
    for (name, viewport, material) in [
        ("SSAO", &mut ssao, plain),
        ("TAA", &mut taa, plain),
        ("detail", &mut msaa, detailed),
    ] {
        let frame = render(
            &gpu,
            viewport,
            &world,
            &above(),
            &[instance(mesh, material, Mat4::IDENTITY)],
        );
        let (a, b) = (brightness(&base), brightness(&frame));
        assert!(b > 10.0, "{name}: black ({b})");
        if name == "detail" {
            assert!(
                (a - b).abs() > 1.0,
                "{name}: the detail changed nothing ({a})"
            );
        } else {
            assert!((a - b).abs() < 6.0, "{name}: {b} against {a}");
        }
    }
}

#[path = "layered_surface/timing.rs"]
mod timing;
