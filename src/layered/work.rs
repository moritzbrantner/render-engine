//! CPU preparation and per-sample work of layered materials.
use super::*;
use crate::{headless::Headless, material::TextureData, world::World};
use std::{cell::Cell, hint::black_box, time::Instant};

thread_local! {
    pub(super) static OWNED_LISTS: Cell<usize> = const { Cell::new(0) };
    pub(super) static COVERS: Cell<usize> = const { Cell::new(0) };
    pub(super) static SMOOTHSTEPS: Cell<usize> = const { Cell::new(0) };
}

/// A world and a library of two colour layers and one normal layer.
fn textures() -> (World, LayerLibrary) {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let texel = |format| TextureData {
        width: 1,
        height: 1,
        format,
        levels: vec![vec![255; 4]],
        sampler: Default::default(),
    };
    let library = LayerLibrary {
        colors: world.add_texture_array(&[
            texel(wgpu::TextureFormat::Rgba8UnormSrgb),
            texel(wgpu::TextureFormat::Rgba8UnormSrgb),
        ]),
        normals: Some(world.add_texture(&texel(wgpu::TextureFormat::Rgba8Unorm))),
    };
    (world, library)
}

/// The base and, in each overlay whose bit `slots` sets, the same overlay with every term.
fn surface(library: LayerLibrary, slots: usize) -> LayeredSurface {
    let mut surface = LayeredSurface::new(library, SurfaceLayer::new(0, 2.0));
    let overlay = Overlay {
        layer: SurfaceLayer::new(1, 0.5),
        cover: Cover {
            threshold: Some(Threshold {
                start: 0.2,
                width: 0.4,
            }),
            slope: Some(Slope {
                facing: 0.5,
                softness: 0.25,
            }),
            aspect: Some(Aspect {
                direction: Vec2::new(3.0, 4.0),
                facing: 0.0,
                softness: 0.3,
            }),
            ..Cover::mask(Channel::R)
        },
    };
    for (i, slot) in surface.overlays.iter_mut().enumerate() {
        if slots & (1 << i) != 0 {
            *slot = Some(overlay);
        }
    }
    surface
}

/// Holes keep their own slot. Equal layers read the earliest match, including the base.
#[test]
fn packed_slots_follow_first_equal_layer() {
    let (_world, library) = textures();
    let mut surface = surface(library, 0x7f);
    let overlay = surface.overlays[0].unwrap();
    let kinds_of = [
        None,
        Some(surface.base),
        Some(overlay.layer),
        Some(SurfaceLayer {
            normal: Some(0),
            ..overlay.layer
        }),
    ];
    // Base-4 digits select the seven overlay slots independently: every layout of the first
    // four, and the rest from a fixed pattern.
    for layout in 0..4u32.pow(4) {
        let mut kinds = [1; MAX_LAYERS];
        for (i, slot) in surface.overlays.iter_mut().enumerate() {
            let digits = layout | 0b10_01_11 << 8;
            let kind = (digits >> (2 * i)) as usize & 3;
            kinds[i + 1] = kind;
            *slot = kinds_of[kind].map(|layer| Overlay { layer, ..overlay });
        }
        let packed = uniform(&surface);
        let layers = surface.layers();
        for (i, &kind) in kinds.iter().enumerate() {
            let expected = if kind == 0 {
                i
            } else {
                kinds.iter().position(|&k| k == kind).unwrap()
            };
            assert_eq!(layers[i], kinds_of[kind]);
            assert_eq!(
                (packed.mode[3] >> (3 * i)) & 7,
                expected as u32,
                "{kinds:?}"
            );
        }
    }
}

/// Bits and codes for all seven overlays, the second mask's channels and the array layers.
#[test]
fn seven_overlays_pack_their_terms_channels_and_layers() {
    let (_world, library) = textures();
    let channels = [
        LayerChannel::G,
        LayerChannel::R,
        LayerChannel::B,
        LayerChannel::R1,
        LayerChannel::G1,
        LayerChannel::B1,
        LayerChannel::A1,
    ];
    let mut surface = LayeredSurface {
        cavity: Some(Cavity {
            mask: LayerChannel::A1,
            strength: 1.0,
            color: Vec3::splat(0.2),
        }),
        ..LayeredSurface::new(
            library,
            SurfaceLayer {
                normal: Some(3),
                ..SurfaceLayer::new(0, 2.0)
            },
        )
    };
    for (k, &c) in channels.iter().enumerate() {
        surface = surface.with(Overlay {
            layer: SurfaceLayer::new(k as u32 + 1, 1.0 + k as f32),
            cover: Cover {
                slope: (k == 3).then_some(Slope {
                    facing: 0.5,
                    softness: 0.2,
                }),
                ..Cover::mask(c)
            },
        });
    }
    assert!(surface.reads_second_mask());
    let u = uniform(&surface);
    use bits::*;
    assert_eq!(u.mode[0], CAVITY | SECOND_MASK | NORMAL | (0x7f * OVERLAY));
    assert_eq!(u.mode[1], 0x0876_5312 | 8 << CAVITY_CHANNEL_SHIFT);
    assert_eq!(u.mode[2], SLOPE << 3);
    assert_eq!(u.mode[3], UNALIASED);
    assert_eq!(u.index[0], [3 << 16, 1, 2, 3]);
    assert_eq!(u.index[1], [4, 5, 6, 7]);
    assert_eq!(u.layers[7].x, 1.0 / 7.0);
    // Without a normal array no layer reads a normal map.
    surface.library.normals = None;
    assert_eq!(uniform(&surface).mode[0] & (0xff * NORMAL), 0);
    // An eighth overlay does not fit.
    let full = std::panic::catch_unwind(|| surface.with(surface.overlays[0].unwrap()));
    assert!(full.is_err());
}

/// Hex tiling (#550) packs per layer: its bit, height weight and rotation, its clamped lattice
/// parameters and its seed; plain layers pack nothing, and a hex-tiled layer is not read as its
/// plain twin.
#[test]
fn hex_tiling_packs_per_layer() {
    use crate::material::{HexRotation, HexTiling, HexWeight};
    let (_world, library) = textures();
    let plain = SurfaceLayer::new(1, 1.0);
    let hexed = |h: HexTiling| SurfaceLayer {
        stochastic: Stochastic::Hex(h),
        ..plain
    };
    let mut surface = LayeredSurface::new(library, hexed(HexTiling::default()))
        .with(Overlay {
            layer: plain,
            cover: Cover::mask(Channel::R),
        })
        .with(Overlay {
            layer: hexed(HexTiling {
                scale: 0.0,
                rotation: HexRotation::Flip,
                weight: HexWeight::HeightAlpha,
                exponent: 100.0,
                contrast: 1.0,
                skip_below: 0.5,
                seed: 0xdead_beef,
            }),
            cover: Cover::mask(LayerChannel::A1),
        })
        .with(Overlay {
            layer: plain,
            cover: Cover::mask(Channel::G),
        });
    surface.overlays[6] = Some(Overlay {
        layer: hexed(HexTiling {
            rotation: HexRotation::None,
            seed: 7,
            ..HexTiling::default()
        }),
        cover: Cover::mask(Channel::B),
    });
    let u = uniform(&surface);
    use bits::*;
    assert_eq!(u.hex_mode[0], HEX | HEX << 2 | HEX << 7 | HEIGHT_ALPHA << 2);
    assert_eq!(u.hex_mode[1], 1 << 4 | 2 << 14);
    assert_eq!(u.hex[0], Vec4::new(1.0, 7.0, 0.6, 1e-3));
    assert_eq!(u.hex[1], Vec4::ZERO);
    assert_eq!(u.hex[2], Vec4::new(1e-3, 64.0, 0.99, 0.3));
    assert_eq!(u.seed, [[0, 0, 0xdead_beef, 0], [0, 0, 0, 7]]);
    // Layer 3 is layer 1, plain; the base is hex tiled, so not their alias.
    assert_eq!(u.mode[3], UNALIASED & !(7 << 9) | 1 << 9);
    // Without hex tiling nothing is packed.
    let flat = uniform(&LayeredSurface::new(library, plain));
    assert_eq!((flat.hex_mode, flat.seed), ([0; 4], [[0; 4]; 2]));
    assert!(flat.hex.iter().all(|v| *v == Vec4::ZERO));
}

#[test]
fn layered_work() {
    let (mut world, library) = textures();
    for samples in [8, 64, 512] {
        let mut counts = Vec::new();
        let mut allocations = 0;
        OWNED_LISTS.set(0);
        for (slots, aliases) in [(0, UNALIASED), (4, UNALIASED), (0x7f, 0o11111110)] {
            let surface = surface(library, slots);
            let prep = allocation_counter::measure(|| {
                assert_eq!(uniform(black_box(&surface)).mode[3], aliases);
            });
            let material = crate::material::StandardMaterial {
                layered: Some(surface),
                ..Default::default()
            };
            let id = world.add_material(&material);
            for _ in 0..samples {
                world.set_material(id, &material);
            }
            world.remove_material(id);
            COVERS.set(0);
            SMOOTHSTEPS.set(0);
            let blend = allocation_counter::measure(|| {
                for i in 0..samples {
                    let mask = Vec4::splat(i as f32 / samples as f32);
                    let shares = surface.shares([mask, mask], Vec3::new(0.6, 0.8, 0.0));
                    assert!((shares.shares.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                }
            });
            allocations += prep.count_total + blend.count_total;
            counts.push((COVERS.get(), SMOOTHSTEPS.get()));
        }
        assert_eq!(
            counts,
            [(0, 0), (samples, 3 * samples), (7 * samples, 21 * samples)]
        );
        assert_eq!(allocations, 0);
        crate::work_evidence::record(
            "native-layer-blend",
            serde_json::json!({"samples": samples}),
            serde_json::json!({
                "owned_layer_lists": OWNED_LISTS.get(), "base_covers": counts[0].0, "base_smoothsteps": counts[0].1,
                "sparse_covers": counts[1].0, "sparse_smoothsteps": counts[1].1,
                "full_covers": counts[2].0, "full_smoothsteps": counts[2].1, "allocations": allocations,
            }),
        );
        assert_eq!(OWNED_LISTS.get(), 0);
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_layer_preparation() {
    let (_world, library) = textures();
    for slots in [0, 4, 7, 0x7f] {
        let prepared = surface(library, slots);
        for phase in ["construct", "uniform"] {
            let mut timings = Vec::new();
            for batch in 0..17 {
                let start = Instant::now();
                for _ in 0..8192 {
                    if phase == "construct" {
                        black_box(surface(black_box(library), black_box(slots)));
                    } else {
                        black_box(uniform(black_box(&prepared)));
                    }
                }
                if batch >= 2 {
                    timings.push(start.elapsed());
                }
            }
            timings.sort_unstable();
            println!(
                "slots={slots} {phase}_ns={:.2}",
                timings[7].as_secs_f64() * 1e9 / 8192.
            );
        }
    }
}
