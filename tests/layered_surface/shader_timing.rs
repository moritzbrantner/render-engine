use super::*;

/// Resident 768px plane. Distinct and shared bindings have identical texture contents.
#[test]
#[ignore = "hardware GPU timing; run under scripts/gpu-timing.sh"]
fn time_layered_shader_frames() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 768, 768);
    let s = above();
    let normal = world.add_texture(&tilted(0.6));
    let layers =
        [[160, 160, 160], [70, 96, 38], [110, 84, 60], [70, 96, 38]].map(|rgb| SurfaceLayer {
            normal: Some(normal),
            ..SurfaceLayer::new(world.add_texture(&solid(rgb)), 1.0)
        });
    let base = LayeredSurface::new(SurfaceLayer {
        normal: None,
        ..layers[0]
    });
    let mut full = LayeredSurface::new(layers[0]);
    for (i, channel) in [Channel::R, Channel::G, Channel::B].into_iter().enumerate() {
        full.overlays[i] = Some(Overlay {
            layer: layers[i + 1],
            cover: Cover::mask(channel),
        });
    }
    let mut shared = full;
    shared.overlays[2].as_mut().unwrap().layer = layers[1];
    for axes in [1, 3] {
        let mut mesh = plane([128; 4]);
        mesh.normals.fill(if axes == 1 {
            Vec3::Y
        } else {
            Vec3::ONE.normalize()
        });
        let mesh = world.add_mesh(&mesh);
        let mut distinct_image = None;
        for (case, surface) in [("base", base), ("distinct", full), ("shared", shared)] {
            let material = world.add_material(&StandardMaterial {
                layered: Some(surface),
                ..Default::default()
            });
            let instances = [instance(mesh, material, Mat4::IDENTITY)];
            let frame = render(&gpu, &mut viewport, &world, &s, &instances);
            assert!(frame.as_chunks::<4>().0.iter().any(|p| p[0] > 4));
            if case == "distinct" {
                distinct_image = Some(frame);
            } else if case == "shared" {
                assert!(
                    frame
                        .iter()
                        .zip(distinct_image.as_ref().unwrap())
                        .all(|(a, b)| a.abs_diff(*b) <= 2)
                );
            }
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
