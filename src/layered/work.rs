//! CPU preparation and per-sample work of layered materials.
use super::*;
use crate::{headless::Headless, material::TextureData, world::World};
use std::{cell::Cell, hint::black_box, time::Instant};

thread_local! {
    pub(super) static OWNED_LISTS: Cell<usize> = const { Cell::new(0) };
    pub(super) static COVERS: Cell<usize> = const { Cell::new(0) };
    pub(super) static SMOOTHSTEPS: Cell<usize> = const { Cell::new(0) };
}

fn textures() -> (World, [TextureId; 2]) {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let ids = std::array::from_fn(|_| {
        world.add_texture(&TextureData {
            width: 1,
            height: 1,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            levels: vec![vec![255; 4]],
            sampler: Default::default(),
        })
    });
    (world, ids)
}

fn surface([base, overlay]: [TextureId; 2], slots: usize) -> LayeredSurface {
    let mut surface = LayeredSurface::new(SurfaceLayer::new(base, 2.0));
    let overlay = Overlay {
        layer: SurfaceLayer::new(overlay, 0.5),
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
    let (_world, handles) = textures();
    let mut surface = surface(handles, 7);
    let overlay = surface.overlays[0].unwrap();
    let library = [
        None,
        Some(surface.base),
        Some(overlay.layer),
        Some(SurfaceLayer {
            normal: Some(handles[0]),
            ..overlay.layer
        }),
    ];
    for layout in 0..64 {
        // Base-4 digits select the three overlay slots independently.
        let mut kinds = [1; 4];
        for (i, slot) in surface.overlays.iter_mut().enumerate() {
            let kind = (layout >> (2 * i)) & 3;
            kinds[i + 1] = kind;
            *slot = library[kind].map(|layer| Overlay { layer, ..overlay });
        }
        let packed = uniform(&surface, true);
        let layers = surface.layers();
        for (i, &kind) in kinds.iter().enumerate() {
            let expected = if kind == 0 {
                i
            } else {
                kinds.iter().position(|&k| k == kind).unwrap()
            };
            assert_eq!(layers[i], library[kind]);
            assert_eq!(
                (packed.mode[2] >> (2 * i)) & 3,
                expected as u32,
                "{kinds:?}"
            );
        }
    }
}

#[test]
fn layered_work() {
    let (mut world, handles) = textures();
    for samples in [8, 64, 512] {
        let mut counts = Vec::new();
        let mut allocations = 0;
        OWNED_LISTS.set(0);
        for (slots, aliases) in [(0, 0xe4), (4, 0xe4), (7, 0x54)] {
            let surface = surface(handles, slots);
            let prep = allocation_counter::measure(|| {
                assert_eq!(uniform(black_box(&surface), true).mode[2], aliases);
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
                    let shares = surface.shares(mask, Vec3::new(0.6, 0.8, 0.0));
                    assert!((shares.shares.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                }
            });
            allocations += prep.count_total + blend.count_total;
            counts.push((COVERS.get(), SMOOTHSTEPS.get()));
        }
        assert_eq!(
            counts,
            [(0, 0), (samples, 3 * samples), (3 * samples, 9 * samples)]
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
    let (_world, handles) = textures();
    for slots in [0, 4, 7] {
        let prepared = surface(handles, slots);
        for phase in ["construct", "uniform"] {
            let mut timings = Vec::new();
            for batch in 0..17 {
                let start = Instant::now();
                for _ in 0..8192 {
                    if phase == "construct" {
                        black_box(surface(black_box(handles), black_box(slots)));
                    } else {
                        black_box(uniform(black_box(&prepared), true));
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
