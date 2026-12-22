use super::*;
use render_engine::material::Sampler;
use std::time::Instant;

fn rgba_atlas(side: u32, mipmaps: bool) -> TextureData {
    let count = if mipmaps { side.ilog2() + 1 } else { 1 };
    TextureData {
        width: side,
        height: side,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: (0..count)
            .map(|level| vec![127; ((side >> level).pow(2) * 4) as usize])
            .collect(),
        sampler: Sampler::default(),
    }
}

/// CPU time and Rust heap bytes while encoding an upload. Texture generation,
/// removal, submission and waiting for the GPU take place outside the measured call.
#[test]
#[ignore = "release texture upload benchmark"]
fn time_texture_uploads() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    println!("side mips median_add_us median_rust_heap_bytes median_patch_us");
    for side in [64, 512, 2048] {
        for mipmaps in [false, true] {
            let texture = rgba_atlas(side, mipmaps);
            let mut add = Vec::new();
            let mut heap = Vec::new();
            let mut patch = Vec::new();
            for frame in 0..23 {
                let mut id = None;
                let start = Instant::now();
                let allocation = allocation_counter::measure(|| {
                    id = Some(world.add_texture(&texture));
                });
                let elapsed = start.elapsed();
                let id = id.unwrap();
                let start = Instant::now();
                world.write_texture(id, (side - 8, side - 8), (8, 8), &[255; 256]);
                if frame >= 4 {
                    patch.push(start.elapsed());
                    add.push(elapsed);
                    heap.push(allocation.bytes_total);
                }
                gpu.queue.submit([]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                world.remove_texture(id);
            }
            add.sort_unstable();
            heap.sort_unstable();
            patch.sort_unstable();
            println!(
                "{side} {} {:.2} {} {:.2}",
                texture.levels.len(),
                add[9].as_secs_f64() * 1e6,
                heap[9],
                patch[9].as_secs_f64() * 1e6
            );
        }
    }
}

#[test]
fn compressed_region_updates_preserve_other_blocks_and_mips() {
    use glam::{Vec2, Vec4};
    let gpu = Headless::new().unwrap();
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return;
    }
    // A solid BC1 block selects its first RGB565 endpoint at every texel.
    let block = |rgb: u16| {
        let [lo, hi] = rgb.to_le_bytes();
        [lo, hi, 0, 0, 0, 0, 0, 0]
    };
    let red = block(0xf800);
    let green = block(0x07e0);
    let blue = block(0x001f);
    let white = block(0xffff);
    let mut world = World::new(gpu.renderer());
    let id = world.add_texture(&TextureData {
        width: 16,
        height: 8,
        format: wgpu::TextureFormat::Bc1RgbaUnorm,
        levels: vec![
            red.repeat(8),
            blue.repeat(2),
            green.to_vec(),
            white.to_vec(),
            blue.to_vec(),
        ],
        sampler: Sampler {
            min_filter: wgpu::FilterMode::Nearest,
            mag_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        },
    });
    for (origin, size) in [((2, 0), (4, 4)), ((0, 0), (4, 2))] {
        assert_invalid_write(&mut world, id, origin, size, &red);
    }
    let before = world.work();
    world.write_texture(id, (8, 0), (8, 8), &[green, white, blue, green].concat());
    assert_eq!((world.work() - before).upload_bytes, 32);
    let mut view = Viewport::new(gpu.renderer(), 40, 40);
    let mut scene = scene(Lights::None);
    for (y, width, height) in [(0, 32, 16), (18, 8, 4), (24, 4, 2), (28, 2, 1), (32, 1, 1)] {
        scene.overlay.push(
            OverlayQuad::new(
                Vec2::new(0.0, y as f32),
                Vec2::new(width as f32, height as f32),
                Vec4::ONE,
            )
            .with_image(OverlayImage::whole(id)),
        );
    }
    let frame = gpu.render(&mut view, &world, &scene, &[]).unwrap();
    for (x, y, color) in [
        (4, 4, [255, 0, 0]),
        (20, 4, [0, 255, 0]),
        (28, 4, [255, 255, 255]),
        (20, 12, [0, 0, 255]),
        (28, 12, [0, 255, 0]),
        (3, 19, [0, 0, 255]),
        (1, 25, [0, 255, 0]),
        (1, 28, [255, 255, 255]),
        (0, 32, [0, 0, 255]),
    ] {
        let i = (y * frame.width as usize + x) * 4;
        assert_eq!(frame.rgba[i..i + 3], color, "pixel ({x},{y})");
    }
}

#[test]
fn atlas_upload_work_follows_the_written_region() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    for side in [64, 256, 1024] {
        let atlas = rgba_atlas(side, false);
        let before = world.work();
        let id = world.add_texture(&atlas);
        assert_eq!(
            (world.work() - before).upload_bytes,
            u64::from(side).pow(2) * 4
        );
        world.add_material(&StandardMaterial {
            base_color_texture: Some(id),
            ..Default::default()
        });
        for texels in [1u32, 16, 64] {
            let before = world.work();
            world.write_texture(id, (side, side), (0, 0), &[]);
            assert_eq!(world.work(), before);
            world.write_texture(
                id,
                (side - texels, side - 1),
                (texels, 1),
                &vec![255; texels as usize * 4],
            );
            let delta = world.work() - before;
            assert_eq!(delta.upload_bytes, u64::from(texels) * 4);
            assert_eq!(delta.texture_uploads, 0);
            assert_eq!(delta.material_builds, 0);
            record(
                "texture-region",
                json!({"atlas_texels":side*side,"patch_texels":texels}),
                json!({"write_bytes":delta.upload_bytes,"texture_uploads":delta.texture_uploads,"material_builds":delta.material_builds}),
            );
        }
        gpu.queue.submit([]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
}

/// Compare with a direct wgpu upload of the same pixels on the same backend. This
/// leaves backend-owned staging out of the limit on extra Rust heap allocations.
#[test]
fn material_upload_borrows_the_mip_payloads() {
    use wgpu::util::DeviceExt;

    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    for side in [64, 256, 1024] {
        for levels in [1, 4] {
            let mut atlas = rgba_atlas(side, true);
            atlas.levels.truncate(levels);
            let packed = atlas.levels.concat();
            let descriptor = wgpu::TextureDescriptor {
                label: Some("material texture"),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: atlas.format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            };
            // Warm both paths and reuse the world slot. Fresh registry growth or
            // pending staging buffers otherwise make each measurement start differently.
            let mut extra = 0;
            for _ in 0..2 {
                let mut texture = None;
                let direct = allocation_counter::measure(|| {
                    texture = Some(gpu.device.create_texture_with_data(
                        &gpu.queue,
                        &descriptor,
                        wgpu::util::TextureDataOrder::MipMajor,
                        &packed,
                    ));
                });
                gpu.queue.submit([]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                drop(texture);

                let mut id = None;
                let world_heap = allocation_counter::measure(|| {
                    id = Some(world.add_texture(&atlas));
                });
                gpu.queue.submit([]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                world.remove_texture(id.unwrap());
                extra = world_heap.bytes_total.saturating_sub(direct.bytes_total);
            }
            assert!(
                extra <= 16 * 1024,
                "{side}×{side}, {levels} mips: {extra} extra heap bytes"
            );
            record(
                "texture-upload",
                json!({"texels":side*side,"levels":levels}),
                json!({"extra_heap_bytes":extra}),
            );
        }
    }
}

fn assert_invalid_write(
    world: &mut World,
    id: render_engine::world::TextureId,
    origin: (u32, u32),
    size: (u32, u32),
    pixels: &[u8],
) {
    let before = world.work();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            world.write_texture(id, origin, size, pixels);
        }))
        .is_err()
    );
    assert_eq!(world.work(), before);
}

#[test]
fn invalid_texture_regions_leave_work_unchanged() {
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let id = world.add_texture(&rgba_atlas(8, false));
    for (origin, size, bytes) in [
        ((u32::MAX, 0), (2, 1), 8),
        ((0, u32::MAX), (1, 2), 8),
        ((7, 7), (2, 1), 8),
        ((0, 0), (2, 1), 4),
        ((8, 0), (0, 8), 4),
    ] {
        assert_invalid_write(&mut world, id, origin, size, &vec![0; bytes]);
    }
}

/// Joining an array's layers takes the joined bytes, and no copy of a layer beside them.
#[test]
fn array_layers_join_without_spare_copies() {
    for layers in [2, 4, 16] {
        for side in [16, 64, 256] {
            let maps = vec![rgba_atlas(side, true); layers];
            let joined: u64 = maps
                .iter()
                .flat_map(|m| &m.levels)
                .map(|l| l.len() as u64)
                .sum();
            // What a mirrored world stages beside them: level 0 of every layer.
            let staged = layers as u64 * u64::from(side * side * 4);
            let mut world = World::mirrored();
            let heap = allocation_counter::measure(|| {
                world.add_texture_array(&maps);
            });
            let extra = heap.bytes_total.saturating_sub(joined + staged);
            record(
                "texture-array-join",
                json!({ "layers": layers, "texels": side * side }),
                json!({ "extra_heap_bytes": extra }),
            );
            assert!(
                extra <= 16 * 1024,
                "{layers} layers of {side}²: {extra} extra heap bytes"
            );
        }
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_texture_array_join() {
    println!("layers side best_ms");
    for (layers, side) in [(8, 256), (8, 1024), (8, 2048)] {
        let maps = vec![rgba_atlas(side, true); layers];
        let best = (0..12)
            .map(|_| {
                let mut world = World::mirrored();
                let start = Instant::now();
                world.add_texture_array(&maps);
                start.elapsed()
            })
            .min()
            .unwrap();
        println!("{layers} {side} {:.2}", best.as_secs_f64() * 1e3);
    }
}
