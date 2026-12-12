//! GPU data uploads whose destination must not be mapped at creation. Browser WebGPU
//! implementations can reject mapped destination buffers even for small resources: SwiftShader
//! fails `mappedAtCreation` after many small allocations (#116), so every buffer the engine
//! fills from consumer or load-time data goes through [`buffer`].

/// Creates an unmapped destination buffer and transfers its initial contents through the queue.
/// The size is padded to `COPY_BUFFER_ALIGNMENT` (the padding is zero), so any byte slice works
/// with `write_buffer`.
pub(crate) fn buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = padded(contents.len() as u64);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if size == contents.len() as u64 {
        if !contents.is_empty() {
            queue.write_buffer(&buffer, 0, contents);
        }
    } else {
        let mut bytes = contents.to_vec();
        bytes.resize(size as usize, 0);
        queue.write_buffer(&buffer, 0, &bytes);
    }
    buffer
}

/// Writes tightly packed block rows of one mip or subregion, including its array layers.
pub(crate) fn write_texture_blocks(
    queue: &wgpu::Queue,
    dest: wgpu::TexelCopyTextureInfo<'_>,
    extent: wgpu::Extent3d,
    pixels: &[u8],
) -> u64 {
    if extent.width == 0 || extent.height == 0 {
        assert!(pixels.is_empty(), "pixels for an empty texture region");
        return 0;
    }
    let format = dest.texture.format();
    let (bw, bh) = format.block_dimensions();
    assert!(
        dest.origin.x.is_multiple_of(bw)
            && dest.origin.y.is_multiple_of(bh)
            && extent.width.is_multiple_of(bw)
            && extent.height.is_multiple_of(bh),
        "texture region must be aligned to {bw}×{bh} blocks of {format:?}"
    );
    let block_bytes = format
        .block_copy_size(None)
        .expect("a texture format with a copy size");
    let row_bytes = (extent.width / bw) * block_bytes;
    let rows = extent.height / bh;
    let bytes = u64::from(row_bytes) * u64::from(rows) * u64::from(extent.depth_or_array_layers);
    assert_eq!(
        pixels.len() as u64,
        bytes,
        "pixels for {extent:?} of {format:?}"
    );
    queue.write_texture(
        dest,
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(rows),
        },
        extent,
    );
    bytes
}

/// Upload one packed slice per mip. For a cube, the slice holds all six faces in order.
pub(crate) fn texture_levels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    descriptor: &wgpu::TextureDescriptor<'_>,
    levels: &[Vec<u8>],
) -> (wgpu::Texture, u64) {
    let texture = device.create_texture(descriptor);
    let mut bytes = 0;
    for (mip, pixels) in levels.iter().enumerate() {
        let mip_level = mip as u32;
        // The last compressed mips still occupy at least one full block.
        let extent = descriptor
            .size
            .mip_level_size(mip_level, descriptor.dimension)
            .physical_size(descriptor.format);
        bytes += write_texture_blocks(
            queue,
            wgpu::TexelCopyTextureInfo {
                mip_level,
                ..texture.as_image_copy()
            },
            extent,
            pixels,
        );
    }
    (texture, bytes)
}

fn padded(len: u64) -> u64 {
    len.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
}

#[cfg(test)]
mod tests {
    #[test]
    fn packed_cube_mips_preserve_each_face_and_row() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let levels: Vec<Vec<u8>> = [5u8, 2, 1]
            .into_iter()
            .enumerate()
            .map(|(mip, side)| {
                (0..6)
                    .flat_map(|face| {
                        (0..side)
                            .flat_map(move |y| (0..side).flat_map(move |x| [face, mip as u8, y, x]))
                    })
                    .collect()
            })
            .collect();
        let size = wgpu::Extent3d {
            width: 5,
            height: 5,
            depth_or_array_layers: 6,
        };
        let (texture, bytes) = super::texture_levels(
            &gpu.device,
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("cube face readback"),
                size,
                mip_level_count: 3,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            &levels,
        );
        assert_eq!(bytes, (25 + 4 + 1) * 6 * 4);
        for (mip, expected) in levels.iter().enumerate() {
            let extent = size.mip_level_size(mip as u32, wgpu::TextureDimension::D2);
            let stride = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cube mip readback"),
                size: u64::from(stride * extent.height * 6),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    mip_level: mip as u32,
                    ..texture.as_image_copy()
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: Some(extent.height),
                    },
                },
                extent,
            );
            gpu.queue.submit([encoder.finish()]);
            let padded = gpu.read(readback.slice(..)).unwrap();
            let row_len = extent.width as usize * 4;
            for (row, want) in padded
                .chunks_exact(stride as usize)
                .zip(expected.chunks_exact(row_len))
            {
                assert_eq!(&row[..row_len], want, "mip {mip}");
            }
        }
    }

    #[test]
    fn sizes_pad_to_the_copy_alignment() {
        assert_eq!(super::padded(0), 0);
        assert_eq!(super::padded(1), 4);
        assert_eq!(super::padded(4), 4);
        assert_eq!(super::padded(5952), 5952);
        assert_eq!(super::padded(5953), 5956);
    }
}
