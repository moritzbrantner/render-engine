//! Hex tiling per layer (#550): a hex-tiled layer draws what a material sampled with #263's hex
//! tiling draws from the same texture (colour, height weights, rotations, triplanar, normal
//! maps); a world-projected one is continuous across instances, an instance-projected one moves
//! with its instance; hex-tiled layers blend by their shares like plain ones, up to the eighth;
//! and layers without it keep their frames.

use super::*;

/// Frames of this size: wide enough for a few dozen lattice cells.
const HEX_SIZE: u32 = 96;
/// Metres per repeat: about five repeats across the view from 3 m.
const TILE: f32 = 0.3;

/// Blocky noise, `size`² texels of 2² blocks, with a box-filtered mip chain: sRGB colour (alpha
/// random, the height in asset-tooling's encoding), or a tangent-space normal map.
pub(super) fn noise(size: u32, seed: u32, normal: bool) -> TextureData {
    let hash = |mut v: u32| {
        v ^= v >> 16;
        v = v.wrapping_mul(0x7feb_352d);
        v ^= v >> 15;
        v = v.wrapping_mul(0x846c_a68b);
        v ^ (v >> 16)
    };
    let mut level: Vec<u8> = (0..size * size)
        .flat_map(|i| {
            let h = hash((i % size / 2) * 7919 + (i / size / 2) * 104_729 + seed * 31);
            let byte = |shift: u32| ((h >> shift) & 255) as u8;
            if normal {
                let slope = |b: u8| (f32::from(b) / 255.0 - 0.5) * 0.9;
                let n = Vec3::new(slope(byte(0)), slope(byte(8)), 1.0).normalize() * 0.5 + 0.5;
                [n.x, n.y, n.z, 1.0].map(|c| (c * 255.0).round() as u8)
            } else {
                [byte(0), byte(8), byte(16), byte(24)]
            }
        })
        .collect();
    let mut levels = vec![level.clone()];
    let mut s = size;
    while s > 1 {
        let n = s / 2;
        let at =
            |level: &[u8], x: u32, y: u32, c: u32| u32::from(level[((y * s + x) * 4 + c) as usize]);
        let next: Vec<u8> = (0..n * n * 4)
            .map(|i| {
                let (p, c) = (i / 4, i % 4);
                let (x, y) = (p % n * 2, p / n * 2);
                let sum = at(&level, x, y, c)
                    + at(&level, x + 1, y, c)
                    + at(&level, x, y + 1, c)
                    + at(&level, x + 1, y + 1, c);
                ((sum + 2) / 4) as u8
            })
            .collect();
        levels.push(next.clone());
        level = next;
        s = n;
    }
    TextureData {
        width: size,
        height: size,
        format: if normal {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            wgpu::TextureFormat::Rgba8UnormSrgb
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// A 4 m plane whose vertex normals are `normal` (a tilted surface on flat geometry, so every
/// projection's footprint stays on screen), masks zero.
fn tilted_plane(normal: Vec3) -> MeshData {
    let mut mesh = plane([0; 4]);
    mesh.normals.fill(normal.normalize());
    mesh
}

/// The largest channel difference between two frames' RGB, and how many pixels differ by more
/// than 2.
fn compare(a: &[u8], b: &[u8]) -> (u8, usize) {
    let mut worst = 0;
    let mut differing = 0;
    for (p, q) in a.chunks(4).zip(b.chunks(4)) {
        let d = (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap();
        worst = worst.max(d);
        differing += usize::from(d > 2);
    }
    (worst, differing)
}

pub(super) fn hexed(layer: SurfaceLayer, hex: HexTiling) -> SurfaceLayer {
    SurfaceLayer {
        stochastic: Stochastic::Hex(hex),
        ..layer
    }
}

/// The hex tilings the tests read: the defaults; height weights, flipped copies, a seed and
/// every copy kept; offsets only, a finer lattice and a coarse skip.
fn tilings() -> [(&'static str, HexTiling); 3] {
    [
        ("default", HexTiling::default()),
        (
            "height, flip",
            HexTiling {
                weight: HexWeight::HeightAlpha,
                rotation: HexRotation::Flip,
                seed: 0x5eed,
                skip_below: 0.0,
                ..HexTiling::default()
            },
        ),
        (
            "offsets, fine",
            HexTiling {
                rotation: HexRotation::None,
                scale: 0.6,
                exponent: 4.0,
                contrast: 0.7,
                skip_below: 0.05,
                seed: 9,
                weight: HexWeight::Luminance,
            },
        ),
    ]
}

/// A world-projected hex-tiled layer draws the frame a material sampled with the same hex
/// tiling in the world (#263) draws: planar on flat ground and triplanar on a slope, unlit and
/// lit with the layer's normal map, the two ports of one lattice, hash, weighting and rotation.
#[test]
fn gpu_hex_layer_draws_as_a_hex_sampled_material() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), HEX_SIZE, HEX_SIZE);
    let (color, normal) = (noise(64, 1, false), noise(32, 2, true));
    let library = LayerLibrary {
        colors: world.add_texture_array(std::slice::from_ref(&color)),
        normals: Some(world.add_texture_array(std::slice::from_ref(&normal))),
    };
    let (base_color, normal_map) = (world.add_texture(&color), world.add_texture(&normal));
    let flat = world.add_mesh(&tilted_plane(Vec3::Y));
    let slope = world.add_mesh(&tilted_plane(Vec3::new(0.6, 1.0, 0.35)));
    let mut checked = 0;
    for (name, hex) in tilings() {
        for (mesh, mapping, shape) in [
            (
                flat,
                Mapping::WorldPlanar {
                    up: Axis::Y,
                    metres_per_tile: TILE,
                },
                "planar",
            ),
            (
                slope,
                Mapping::Triplanar {
                    metres_per_tile: TILE,
                    sharpness: 4.0,
                    skip_below: 0.05,
                },
                "triplanar",
            ),
        ] {
            for lit in [false, true] {
                let layer = SurfaceLayer {
                    normal: lit.then_some(0),
                    ..SurfaceLayer::new(0, TILE)
                };
                let ours = world.add_material(&StandardMaterial {
                    unlit: !lit,
                    layered: Some(LayeredSurface {
                        projection: LayerProjection::World,
                        sharpness: 4.0,
                        skip_below: 0.05,
                        ..LayeredSurface::new(library, hexed(layer, hex))
                    }),
                    ..StandardMaterial::default()
                });
                let reference = world.add_material(&StandardMaterial {
                    unlit: !lit,
                    base_color_texture: Some(base_color),
                    normal_map_texture: lit.then_some(normal_map),
                    perceptual_roughness: layer.perceptual_roughness,
                    sampling: Some(Sampling {
                        mapping,
                        stochastic: Stochastic::Hex(hex),
                        macro_variation: MacroVariation::None,
                    }),
                    ..StandardMaterial::default()
                });
                let draw = |world: &World, viewport: &mut Viewport, material| {
                    render(
                        &gpu,
                        viewport,
                        world,
                        &above(),
                        &[instance(mesh, material, Mat4::IDENTITY)],
                    )
                };
                let a = draw(&world, &mut viewport, ours);
                let b = draw(&world, &mut viewport, reference);
                let (worst, differing) = compare(&a, &b);
                assert!(
                    worst <= 3 && differing == 0,
                    "{name}, {shape}, lit {lit}: up to {worst} apart, {differing} pixels by more than 2"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 12);
}

/// Hex tiling is keyed in the layer's projection space: a world-projected hex-tiled layer over
/// four 2 m pieces draws what it draws over one 4 m plane (continuous across instances and
/// chunks), and one projected in the instance's frame moves with its instance while one in the
/// world's stays put. Hex tiling changes the frame of a plain layer.
#[test]
fn gpu_hex_layers_follow_their_projection_space() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), HEX_SIZE, HEX_SIZE);
    let library = LayerLibrary {
        colors: world.add_texture_array(&[noise(64, 3, false)]),
        normals: None,
    };
    let whole = world.add_mesh(&plane([0; 4]));
    let mut piece = MeshData::shape(Shape::Plane(Vec2::splat(2.0)));
    piece.surface_mask = vec![[0; 4]; piece.positions.len()];
    let piece = world.add_mesh(&piece);
    let material = |world: &mut World, projection, stochastic| {
        world.add_material(&StandardMaterial {
            unlit: true,
            layered: Some(LayeredSurface {
                projection,
                ..LayeredSurface::new(
                    library,
                    SurfaceLayer {
                        stochastic,
                        ..SurfaceLayer::new(0, TILE)
                    },
                )
            }),
            ..StandardMaterial::default()
        })
    };
    let hex = Stochastic::Hex(HexTiling::default());
    let world_hex = material(&mut world, LayerProjection::World, hex);
    let one = render(
        &gpu,
        &mut viewport,
        &world,
        &above(),
        &[instance(whole, world_hex, Mat4::IDENTITY)],
    );
    let pieces: Vec<_> = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .map(|(x, z)| {
            instance(
                piece,
                world_hex,
                Mat4::from_translation(Vec3::new(x, 0.0, z)),
            )
        })
        .into();
    let four = render(&gpu, &mut viewport, &world, &above(), &pieces);
    // Pieces meet on edges: a pixel or two there may rasterize differently (none on an RTX 3060
    // Ti; three-lighting on SwiftShader 2 of 9216); a lattice keyed per piece changes most.
    let (worst, differing) = compare(&one, &four);
    assert!(
        (differing as f32) < 0.002 * (HEX_SIZE * HEX_SIZE) as f32,
        "four pieces: {differing} pixels differ (up to {worst})"
    );
    let world_plain = material(&mut world, LayerProjection::World, Stochastic::None);
    let plain = render(
        &gpu,
        &mut viewport,
        &world,
        &above(),
        &[instance(whole, world_plain, Mat4::IDENTITY)],
    );
    let (_, changed) = compare(&one, &plain);
    assert!(
        changed > (HEX_SIZE * HEX_SIZE / 2) as usize,
        "hex tiling changed only {changed} pixels"
    );
    // A moved instance under a camera moved with it.
    let shift = Vec3::new(0.37, 0.0, 0.21);
    let moved = scene(Vec3::new(0.0, 3.0, 0.001) + shift, shift);
    for (projection, same) in [
        (LayerProjection::Object, true),
        (LayerProjection::World, false),
    ] {
        let m = material(&mut world, projection, hex);
        let a = render(
            &gpu,
            &mut viewport,
            &world,
            &above(),
            &[instance(whole, m, Mat4::IDENTITY)],
        );
        let b = render(
            &gpu,
            &mut viewport,
            &world,
            &moved,
            &[instance(whole, m, Mat4::from_translation(shift))],
        );
        let share = compare(&a, &b).1 as f32 / (HEX_SIZE * HEX_SIZE) as f32;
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

/// Hex-tiled layers blend by their shares as plain ones do, on every layer up to the eighth
/// (solid layers read the same through any copy, so the reference blend holds), and a layer
/// without hex tiling keeps its frame: a hex-tiled overlay that covers nothing draws the frame
/// its plain twin draws, byte for byte, lit with normal maps.
#[test]
fn gpu_layers_without_hex_keep_their_frames() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut surface = eight(eight_library(&mut world));
    for (k, (_, hex)) in [0, 3, 6, 7].into_iter().zip(tilings().into_iter().cycle()) {
        let layer = if k == 0 {
            &mut surface.base
        } else {
            &mut surface.overlays[k - 1].as_mut().unwrap().layer
        };
        *layer = hexed(*layer, hex);
    }
    let (a, b) = ([77, 89, 77, 60], [77, 77, 255, 102]);
    let mut mesh = plane(a);
    mesh.surface_mask_1 = vec![b; mesh.positions.len()];
    let mesh = world.add_mesh(&mesh);
    check_unlit(
        &gpu,
        &mut viewport,
        &mut world,
        mesh,
        layered(surface),
        &linear(&EIGHT),
        [unit(a), unit(b)],
        "eight layers, four hex tiled",
    );
    // A plain base under an overlay by R, where R is zero: plain or hex tiled, the frame is the
    // base's.
    let library = LayerLibrary {
        colors: world.add_texture_array(&[noise(64, 4, false), noise(64, 5, false)]),
        normals: Some(world.add_texture_array(&[noise(32, 6, true), noise(32, 7, true)])),
    };
    let base = SurfaceLayer {
        normal: Some(0),
        ..SurfaceLayer::new(0, TILE)
    };
    let over = SurfaceLayer {
        normal: Some(1),
        ..SurfaceLayer::new(1, 0.7 * TILE)
    };
    let mesh = world.add_mesh(&tilted_plane(Vec3::new(0.3, 1.0, -0.2)));
    let mut viewport = Viewport::new(gpu.renderer(), HEX_SIZE, HEX_SIZE);
    let mut frames = Vec::new();
    for overlay in [over, hexed(over, HexTiling::default())] {
        for projection in [LayerProjection::World, LayerProjection::Object] {
            let material = world.add_material(&layered(
                LayeredSurface {
                    projection,
                    ..LayeredSurface::new(library, base)
                }
                .with(Overlay {
                    layer: overlay,
                    cover: Cover::mask(Channel::R),
                }),
            ));
            let turned = Mat4::from_rotation_y(0.5);
            frames.push(render(
                &gpu,
                &mut viewport,
                &world,
                &above(),
                &[instance(mesh, material, turned)],
            ));
        }
    }
    assert!(
        frames[0] == frames[2] && frames[1] == frames[3],
        "a hex-tiled overlay that covers nothing changed the frame"
    );
    assert!(frames[0] != frames[1]);
}
