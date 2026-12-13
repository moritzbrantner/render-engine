use super::hex::{hexed, noise};
use super::*;

/// Resident 768px plane, every layer covering half of what is below it: the base layer alone,
/// four layers (distinct, and with the last the same as the second), and eight over both mask
/// streams (#549). Each layer reads its colour and the shared normal map. Four layers hex tiled
/// (#550), of these solid layers and of a ground library the size of worldgen's (1024² colour
/// and 512² normal noise per layer, mipmapped), each without and with hex tiling.
#[test]
#[ignore = "hardware GPU timing; run under scripts/gpu-timing.sh"]
fn time_layered_shader_frames() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 768, 768);
    let s = above();
    let library = LayerLibrary {
        colors: world.add_texture_array(&EIGHT.map(solid)),
        normals: Some(world.add_texture_array(&[tilted(0.6)])),
    };
    let layer = |k| SurfaceLayer {
        normal: Some(0),
        ..SurfaceLayer::new(k, 1.0)
    };
    let base = LayeredSurface::new(
        library,
        SurfaceLayer {
            normal: None,
            ..layer(0)
        },
    );
    let channels = [
        LayerChannel::R,
        LayerChannel::G,
        LayerChannel::B,
        LayerChannel::A,
        LayerChannel::R1,
        LayerChannel::G1,
        LayerChannel::B1,
    ];
    let with = |overlays: usize| {
        let mut surface = LayeredSurface::new(library, layer(0));
        for (k, &channel) in channels[..overlays].iter().enumerate() {
            surface = surface.with(Overlay {
                layer: layer(k as u32 + 1),
                cover: Cover::mask(channel),
            });
        }
        surface
    };
    let four = with(3);
    let mut shared = four;
    shared.overlays[2].as_mut().unwrap().layer = layer(1);
    let eight = with(7);
    let hex_all = |mut s: LayeredSurface| {
        s.base = hexed(s.base, HexTiling::default());
        for o in s.overlays.iter_mut().flatten() {
            o.layer = hexed(o.layer, HexTiling::default());
        }
        s
    };
    let ground_library = LayerLibrary {
        colors: world.add_texture_array(&[0, 1, 2, 3].map(|k| noise(1024, 10 + k, false))),
        normals: Some(world.add_texture_array(&[0, 1, 2, 3].map(|k| noise(512, 20 + k, true)))),
    };
    let ground_layer = |k| SurfaceLayer {
        normal: Some(k),
        ..SurfaceLayer::new(k, 1.0)
    };
    let mut ground = LayeredSurface::new(ground_library, ground_layer(0));
    for (k, &channel) in channels[..3].iter().enumerate() {
        ground = ground.with(Overlay {
            layer: ground_layer(k as u32 + 1),
            cover: Cover::mask(channel),
        });
    }
    for axes in [1, 3] {
        let mut mesh = plane([128; 4]);
        mesh.normals.fill(if axes == 1 {
            Vec3::Y
        } else {
            Vec3::ONE.normalize()
        });
        let plain = world.add_mesh(&mesh);
        mesh.surface_mask_1 = vec![[128; 4]; mesh.positions.len()];
        let masked = world.add_mesh(&mesh);
        for (case, surface, mesh) in [
            ("base", base, plain),
            ("four", four, plain),
            ("four-shared", shared, plain),
            ("four-second-stream", four, masked),
            ("eight", eight, masked),
            ("four-hex", hex_all(four), plain),
            ("ground-four", ground, plain),
            ("ground-four-hex", hex_all(ground), plain),
        ] {
            let material = world.add_material(&StandardMaterial {
                layered: Some(surface),
                ..Default::default()
            });
            let instances = [instance(mesh, material, Mat4::IDENTITY)];
            let frame = render(&gpu, &mut viewport, &world, &s, &instances);
            assert!(frame.as_chunks::<4>().0.iter().any(|p| p[0] > 4));
            let mut times = gpu
                .gpu_frame_times(&mut viewport, &mut world, &s, &instances, 100, None)
                .unwrap()
                .total;
            times.sort_by(f64::total_cmp);
            println!(
                "axes={axes} material={case} gpu_ms={:.5}",
                times[times.len() / 2]
            );
        }
    }
}
