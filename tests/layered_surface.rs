//! Layered surfaces (#393, #549): the CPU reference of the blend's weights is asset-tooling's
//! reference blend for its layered limestone kit and is what three-lighting computes (the
//! committed fixture `tests/fixtures/layered/shares.json`, with an eight-layer surface); on the
//! GPU a layered surface draws the colour the reference blends from its layers' colours, by
//! vertex masks (both streams, eight layers), mask textures (both), slope and aspect; a mesh
//! without the second mask reads it as zero; its layers stick to the instance in its frame and
//! to the world in the world's; their normal maps tilt the shading normal without UVs or
//! tangents, the third overlay's beside a detail normal (#399); it draws under the SSAO prepass,
//! temporal anti-aliasing and a detail normal; and its layers take hex tiling (#550, `hex.rs`).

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

#[path = "layered_surface/hex.rs"]
mod hex;
#[path = "layered_surface/shader_timing.rs"]
mod shader_timing;

const SIZE: u32 = 48;

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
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

/// `list`, then no more overlays.
fn overlays<const N: usize>(list: [Option<Overlay>; N]) -> [Option<Overlay>; MAX_OVERLAYS] {
    let mut out = [None; MAX_OVERLAYS];
    out[..N].copy_from_slice(&list);
    out
}

/// The library of asset-tooling's layered limestone kit in solid colours: limestone, moss and
/// soil (layers 0, 1 and 2 of its colour array), and the kit's blend (its descriptor's `blend`
/// and `SURFACE_WEATHERING`): moss by a threshold on G, soil by R, moss again by B (grass), the
/// cavity by A.
struct Library {
    colors: [[u8; 3]; 3],
    library: LayerLibrary,
    limestone: SurfaceLayer,
    moss: SurfaceLayer,
    soil: SurfaceLayer,
}

const CAVITY: Vec3 = Vec3::new(0.18, 0.17, 0.16);
/// `SURFACE_WEATHERING`: light, medium, heavy (moss threshold, cavity strength).
const WEATHERING: [(f32, f32); 3] = [(0.6, 0.6), (0.25, 1.0), (0.0, 1.4)];

fn library(world: &mut World) -> Library {
    let colors = [[178, 172, 160], [70, 96, 38], [110, 84, 60]];
    Library {
        colors,
        library: LayerLibrary {
            colors: world.add_texture_array(&colors.map(solid)),
            normals: None,
        },
        limestone: SurfaceLayer::new(0, 2.0),
        moss: SurfaceLayer::new(1, 2.0),
        soil: SurfaceLayer::new(2, 2.0),
    }
}

fn limestone(lib: &Library, (moss, cavity): (f32, f32)) -> LayeredSurface {
    LayeredSurface {
        overlays: overlays([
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
        ]),
        cavity: Some(Cavity {
            mask: LayerChannel::A,
            strength: cavity,
            color: CAVITY,
        }),
        ..LayeredSurface::new(lib.library, lib.limestone)
    }
}

/// The eight layers' colours (sRGB), layer `k` of [`eight`]'s colour array.
const EIGHT: [[u8; 3]; 8] = [
    [178, 172, 160],
    [70, 96, 38],
    [110, 84, 60],
    [200, 60, 40],
    [40, 70, 200],
    [220, 200, 60],
    [60, 180, 170],
    [150, 60, 160],
];

/// Eight layers (the fixture's and three-lighting's `eight`): the base, then layer `k` by
/// G (through a threshold), R, B, R1 (and a slope), G1, B1 (and an aspect), A1 (at most 0.7);
/// the cavity by A.
fn eight(library: LayerLibrary) -> LayeredSurface {
    let layer = |k| SurfaceLayer::new(k, 2.0);
    let channels = [
        LayerChannel::G,
        LayerChannel::R,
        LayerChannel::B,
        LayerChannel::R1,
        LayerChannel::G1,
        LayerChannel::B1,
        LayerChannel::A1,
    ];
    let mut s = LayeredSurface {
        cavity: Some(Cavity {
            mask: LayerChannel::A,
            strength: 1.0,
            color: CAVITY,
        }),
        ..LayeredSurface::new(library, layer(0))
    };
    for (k, mask) in channels.into_iter().enumerate() {
        let mut cover = Cover::mask(mask);
        match k {
            0 => {
                cover.threshold = Some(Threshold {
                    start: 0.25,
                    width: 0.3,
                });
                cover.amount = 0.9;
            }
            3 => {
                cover.slope = Some(Slope {
                    facing: 0.5,
                    softness: 0.2,
                })
            }
            5 => {
                cover.aspect = Some(Aspect {
                    direction: Vec2::new(1.0, 0.0),
                    facing: 0.2,
                    softness: 0.3,
                })
            }
            6 => cover.amount = 0.7,
            _ => {}
        }
        s = s.with(Overlay {
            layer: layer(k as u32 + 1),
            cover,
        });
    }
    s
}

fn eight_library(world: &mut World) -> LayerLibrary {
    LayerLibrary {
        colors: world.add_texture_array(&EIGHT.map(solid)),
        normals: None,
    }
}

fn linear(colors: &[[u8; 3]]) -> Vec<Vec3> {
    colors
        .iter()
        .map(|c| Vec3::from_array(c.map(srgb_to_linear)))
        .collect()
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

/// The eight-layer cases' masks: first and second.
fn eight_masks() -> Vec<[[u8; 4]; 2]> {
    let mut out = Vec::new();
    for first in [[0, 0, 0, 0], [90, 200, 0, 100], [255, 120, 160, 255]] {
        for r in [0, 200] {
            for g in [0, 150] {
                for b in [0, 255] {
                    for a in [0, 100, 255] {
                        out.push([first, [r, g, b, a]]);
                    }
                }
            }
        }
    }
    out
}

fn unit(mask: [u8; 4]) -> Vec4 {
    Vec4::from_array(mask.map(|c| f32::from(c) / 255.0))
}

/// The first mask alone (the second zero).
fn first(mask: [u8; 4]) -> [Vec4; 2] {
    [unit(mask), Vec4::ZERO]
}

#[test]
fn reference_matches_asset_toolings_blend() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = linear(&lib.colors);
    // In the shares' order: the grass overlay is the moss.
    let colors = [colors[0], colors[1], colors[2], colors[1]];
    for weathering in WEATHERING {
        let surface = limestone(&lib, weathering);
        for mask in masks() {
            let m = unit(mask);
            let shares = surface.shares([m, Vec4::ZERO], Vec3::Y);
            assert!(
                (shares.shares.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "{mask:?}: {shares:?}"
            );
            let ours = shares.color(&colors, CAVITY);
            let theirs = reference_blend([colors[0], colors[1], colors[2]], m, weathering);
            assert!(
                (ours - theirs).abs().max_element() < 1e-5,
                "{weathering:?} {mask:?}: {ours} against {theirs}"
            );
        }
    }
    // Eight layers sum to one too, and the second mask's channels cover as the first's do.
    let surface = eight(lib.library);
    for [a, b] in eight_masks() {
        let s = surface.shares([unit(a), unit(b)], Vec3::Y);
        assert!((s.shares.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{s:?}");
    }
    let s = surface.shares([Vec4::ZERO, Vec4::new(0.0, 0.0, 0.0, 1.0)], Vec3::Y);
    let want = [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7];
    assert!(
        s.shares.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6),
        "A1 alone: {s:?}"
    );
}

/// The committed cases three-lighting's `layerShares` is checked against: the limestone blend
/// at each weathering, a cover with slope and aspect terms, and eight layers over both masks,
/// over masks and normals. `LAYERED_FIXTURE=write` rewrites it after a deliberate change.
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
        overlays: overlays([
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
        ]),
        ..LayeredSurface::new(lib.library, lib.limestone)
    };
    let mut cases = Vec::new();
    let surfaces = WEATHERING
        .iter()
        .map(|w| ("limestone", limestone(&lib, *w), *w))
        .chain([
            ("terrain", terrain, (0.0, 0.0)),
            ("eight", eight(lib.library), (0.0, 0.0)),
        ]);
    let list = |v: &[f32]| v.iter().map(f32::to_string).collect::<Vec<_>>().join(",");
    for (name, surface, weathering) in surfaces {
        // The masks alone decide the limestone blend; the others' terms follow the normal.
        let normals = if name == "limestone" {
            &normals[..1]
        } else {
            &normals[..]
        };
        let masks: Vec<[[u8; 4]; 2]> = if name == "eight" {
            eight_masks()
        } else {
            masks()
                .into_iter()
                .filter(|m| name == "limestone" || m[3] == 0)
                .map(|m| [m, [0; 4]])
                .collect()
        };
        for [a, b] in masks {
            for &n in normals {
                let n = n.normalize();
                let s = surface.shares([unit(a), unit(b)], n);
                let mask: Vec<f32> = a.iter().chain(&b).map(|&c| f32::from(c)).collect();
                cases.push(format!(
                    "{{\"surface\":\"{name}\",\"weathering\":[{},{}],\"mask\":[{}],\"normal\":[{},{},{}],\"shares\":[{}],\"cavity\":{}}}",
                    weathering.0,
                    weathering.1,
                    list(&mask),
                    n.x,
                    n.y,
                    n.z,
                    list(&s.shares),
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

/// The centre of an unlit `mesh` drawn with `surface` against an unlit plane of the colour the
/// reference blends from `colors` at `masks`, looking down.
#[allow(clippy::too_many_arguments)]
fn check_unlit(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &mut World,
    mesh: MeshId,
    material: StandardMaterial,
    colors: &[Vec3],
    masks: [Vec4; 2],
    what: &str,
) {
    let surface = material.layered.expect("a layered material");
    let expected = surface.shares(masks, Vec3::Y).color(colors, CAVITY);
    let plain = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4.0))));
    let ours = world.add_material(&StandardMaterial {
        unlit: true,
        ..material
    });
    let reference = world.add_material(&StandardMaterial {
        base_color: expected.extend(1.0),
        unlit: true,
        ..StandardMaterial::default()
    });
    let a = centre(&render(
        gpu,
        viewport,
        world,
        &above(),
        &[instance(mesh, ours, Mat4::IDENTITY)],
    ));
    let b = centre(&render(
        gpu,
        viewport,
        world,
        &above(),
        &[instance(plain, reference, Mat4::IDENTITY)],
    ));
    assert!(close(a, b, 2), "{what}: {a:?} against {b:?}");
}

fn layered(surface: LayeredSurface) -> StandardMaterial {
    StandardMaterial {
        layered: Some(surface),
        ..StandardMaterial::default()
    }
}

/// An unlit layered plane draws, at its centre, what an unlit plane of the reference's colour
/// draws: by vertex masks at each weathering, and by a mask texture.
#[test]
fn gpu_blend_matches_the_reference() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = linear(&lib.colors);
    let colors = [colors[0], colors[1], colors[2], colors[1]];
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    for weathering in WEATHERING {
        for mask in [
            [0, 0, 0, 0],
            [0, 220, 0, 0],
            [90, 160, 0, 120],
            [0, 255, 160, 255],
        ] {
            let mesh = world.add_mesh(&plane(mask));
            let material = layered(limestone(&lib, weathering));
            let what = format!("{weathering:?} {mask:?}");
            check_unlit(
                &gpu,
                &mut viewport,
                &mut world,
                mesh,
                material,
                &colors,
                first(mask),
                &what,
            );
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
    let material = StandardMaterial {
        surface_mask_texture: Some(texture),
        ..layered(LayeredSurface {
            masks: LayerMasks::Texture { second: None },
            ..limestone(&lib, WEATHERING[1])
        })
    };
    check_unlit(
        &gpu,
        &mut viewport,
        &mut world,
        mesh,
        material,
        &colors,
        first(mask),
        "mask texture",
    );
}

/// Eight layers (#549) blend as the reference does: by both vertex masks; on a mesh without the
/// second mask stream, whose second mask reads zero (not the first mask's bytes); and by two
/// mask textures. A four-layer surface on a mesh with a second stream draws as without.
#[test]
fn gpu_eight_layers_match_the_reference() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let library = eight_library(&mut world);
    let colors = linear(&EIGHT);
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let surface = eight(library);
    let (a, b) = ([77, 89, 77, 60], [77, 77, 255, 102]);
    let shares = surface.shares([unit(a), unit(b)], Vec3::Y);
    assert!(
        shares.shares.iter().all(|&s| s > 0.03),
        "every layer shows: {shares:?}"
    );
    for (what, second, read) in [
        ("both masks", Some(b), b),
        ("no second stream", None, [0; 4]),
        ("a second stream of zeros", Some([0; 4]), [0; 4]),
    ] {
        let mut mesh = plane(a);
        if let Some(second) = second {
            mesh.surface_mask_1 = vec![second; mesh.positions.len()];
        }
        let mesh = world.add_mesh(&mesh);
        check_unlit(
            &gpu,
            &mut viewport,
            &mut world,
            mesh,
            layered(surface),
            &colors,
            [unit(a), unit(read)],
            what,
        );
    }
    // Two mask textures.
    let mask_texture = |world: &mut World, mask: [u8; 4]| {
        world.add_texture(&TextureData {
            format: wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![mask.repeat(16)],
            ..solid([0; 3])
        })
    };
    let (ta, tb) = (mask_texture(&mut world, a), mask_texture(&mut world, b));
    let mesh = world.add_mesh(&plane([0; 4]));
    for (what, second, read) in [
        ("two mask textures", Some(tb), b),
        ("no second texture", None, [0; 4]),
    ] {
        let material = StandardMaterial {
            surface_mask_texture: Some(ta),
            ..layered(LayeredSurface {
                masks: LayerMasks::Texture { second },
                ..surface
            })
        };
        check_unlit(
            &gpu,
            &mut viewport,
            &mut world,
            mesh,
            material,
            &colors,
            [unit(a), unit(read)],
            what,
        );
    }
    // Four layers of the same library on a mesh with a second stream.
    let four = LayeredSurface {
        overlays: overlays([
            surface.overlays[0],
            surface.overlays[1],
            surface.overlays[2],
        ]),
        ..surface
    };
    let mut mesh = plane(a);
    mesh.surface_mask_1 = vec![[255; 4]; mesh.positions.len()];
    let mesh = world.add_mesh(&mesh);
    check_unlit(
        &gpu,
        &mut viewport,
        &mut world,
        mesh,
        layered(four),
        &colors,
        [unit(a), Vec4::ONE],
        "four layers over a second stream",
    );
}

/// Slope and aspect terms by the world normal: a plane turned towards −z by 70° takes an
/// aspect-covered layer facing −z and loses a slope-covered one; level, the reverse.
#[test]
fn gpu_slope_and_aspect_follow_the_world_normal() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let lib = library(&mut world);
    let colors = linear(&lib.colors);
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let plain = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4.0))));
    let mesh = world.add_mesh(&plane([255, 0, 0, 0]));
    let surface = LayeredSurface {
        overlays: overlays([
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
        ]),
        ..LayeredSurface::new(lib.library, lib.limestone)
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
        let shares = surface.shares(first([255, 0, 0, 0]), normal);
        let expected = shares.color(&[colors[0], colors[2], colors[1]], Vec3::ONE);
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
    let pattern = LayerLibrary {
        colors: world.add_texture_array(&[checker(4)]),
        normals: None,
    };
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
                ..LayeredSurface::new(pattern, SurfaceLayer::new(0, 1.0))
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

/// A layer's normal map tilts the shading normal along its projection, in either frame, on an
/// overlay and on the last of seven: towards the sun (from +x) brighter, away darker, than the
/// flat layer.
#[test]
fn gpu_layer_normals_tilt_the_surface() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let library = LayerLibrary {
        colors: world.add_texture_array(&[solid([150, 150, 150])]),
        normals: Some(world.add_texture_array(&[tilted(0.6), tilted(-0.6)])),
    };
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    for (projection, overlay, turned) in [
        (LayerProjection::Object, None, false),
        (LayerProjection::World, None, false),
        (LayerProjection::Object, Some(1), false),
        (LayerProjection::World, Some(6), false),
        // The instance turned half round: its frame's +x faces the world's −x.
        (LayerProjection::Object, None, true),
    ] {
        let mut frames = Vec::new();
        for normal in [None, Some(0), Some(1)] {
            let layer = SurfaceLayer {
                normal,
                ..SurfaceLayer::new(0, 1.0)
            };
            let flat = SurfaceLayer::new(0, 1.0);
            let surface = match overlay {
                // The base flat, the overlay all over it.
                Some(k) => {
                    let mut surface = LayeredSurface {
                        projection,
                        ..LayeredSurface::new(library, flat)
                    };
                    surface.overlays[k] = Some(Overlay {
                        layer,
                        cover: Cover::mask(Channel::G),
                    });
                    surface
                }
                None => LayeredSurface {
                    projection,
                    ..LayeredSurface::new(library, layer)
                },
            };
            let mesh = world.add_mesh(&plane([0, 255, 0, 0]));
            let material = world.add_material(&layered(surface));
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
            "{projection:?}, overlay {overlay:?}, turned {turned}: {flat} flat, {bright} towards, {dark} away"
        );
    }
}

/// The third overlay's normal map and a detail normal both shade (#399; three-lighting's
/// `layered.test.js` checks the same on WebGL 2): the overlay tilted towards the sun and the
/// detail away from it, each moves the frame from the flat one its own way, and together they
/// draw neither alone.
#[test]
fn gpu_third_overlay_normal_and_detail_normal_both_shade() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let library = LayerLibrary {
        colors: world.add_texture_array(&[solid([150, 150, 150])]),
        normals: Some(world.add_texture_array(&[tilted(0.6)])),
    };
    let detail = world.add_texture(&tilted(-0.8));
    let mesh = world.add_mesh(&plane([0, 255, 0, 0]));
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut frame = |overlay_normal: bool, detail_normal: bool| {
        let flat = SurfaceLayer::new(0, 1.0);
        let mut surface = LayeredSurface::new(library, flat);
        // Overlays 1 and 2 cover nothing (R and B are zero); the third covers all (G).
        surface.overlays[0] = Some(Overlay {
            layer: flat,
            cover: Cover::mask(Channel::R),
        });
        surface.overlays[1] = Some(Overlay {
            layer: flat,
            cover: Cover::mask(Channel::B),
        });
        surface.overlays[2] = Some(Overlay {
            layer: SurfaceLayer {
                normal: overlay_normal.then_some(0),
                ..flat
            },
            cover: Cover::mask(Channel::G),
        });
        let material = StandardMaterial {
            detail_normal: detail_normal.then(|| DetailNormal::new(detail, 1.0)),
            ..layered(surface)
        };
        let r = material.features().unwrap();
        assert_eq!(r.fallbacks().count(), 0);
        let material = world.add_material(&material);
        brightness(&render(
            &gpu,
            &mut viewport,
            &world,
            &above(),
            &[instance(mesh, material, Mat4::IDENTITY)],
        ))
    };
    let flat = frame(false, false);
    let overlay = frame(true, false);
    let detail = frame(false, true);
    let both = frame(true, true);
    let what = format!("{flat} flat, {overlay} overlay, {detail} detail, {both} both");
    assert!(overlay > flat + 5.0, "{what}");
    assert!(detail < flat - 2.0, "{what}");
    assert!(both < overlay - 2.0 && both > detail + 2.0, "{what}");
}

/// A layered surface draws under the SSAO prepass (its normal), temporal anti-aliasing (the
/// motion variant) and with a detail normal (in its own slot, beside the layers' normal maps),
/// with four layers and with eight over both mask streams.
#[test]
fn gpu_draws_with_ssao_taa_and_detail() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    let lib = library(&mut world);
    let detail = world.add_texture(&tilted(0.3));
    let mut eight_mesh = plane([77, 89, 77, 60]);
    eight_mesh.surface_mask_1 = vec![[77, 77, 255, 102]; eight_mesh.positions.len()];
    let eight_library = eight_library(&mut world);
    for (mesh, surface) in [
        (plane([90, 200, 160, 120]), limestone(&lib, WEATHERING[1])),
        (eight_mesh, eight(eight_library)),
    ] {
        let mesh = world.add_mesh(&mesh);
        let plain = world.add_material(&layered(surface));
        let detailed = world.add_material(&StandardMaterial {
            detail_normal: Some(DetailNormal::new(detail, 4.0)),
            moss: Some(Moss::FOREST),
            ..layered(surface)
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
}

#[path = "layered_surface/timing.rs"]
mod timing;
