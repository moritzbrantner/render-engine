//! GPU data uploads whose destination must not be mapped at creation. Browser WebGPU
//! implementations can reject mapped destination buffers even for small resources: SwiftShader
//! fails `mappedAtCreation` after many small allocations (#116), so every buffer the engine
//! fills from consumer or load-time data goes through [`buffer`].

/// Pack disjoint edits into one mapped-at-creation transfer. On browser WebGPU
/// even one large queue.writeBuffer can block on IPC (#586). Keep the original
/// destination ranges, including any clean gaps too wide to bridge.
#[must_use = "finish the batch before drawing"]
pub(crate) struct BufferWrites<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    stage: bool,
    bytes: Vec<u8>,
    copies: Vec<(&'a wgpu::Buffer, u64, u64)>,
}

impl<'a> BufferWrites<'a> {
    /// Estimate before merging nearby edits. A mesh's streams can collectively
    /// exceed the limit for one staging buffer, even if each slab fits.
    pub(crate) fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue, bytes: usize) -> Self {
        let stage = cfg!(target_arch = "wasm32")
            && bytes >= 8192
            && bytes as u64 <= device.limits().max_buffer_size;
        Self {
            device,
            queue,
            stage,
            bytes: Vec::new(),
            copies: Vec::new(),
        }
    }

    pub(crate) fn write(&mut self, target: &'a wgpu::Buffer, offset: u64, bytes: &[u8]) {
        if self.stage {
            self.bytes.extend_from_slice(bytes);
            self.copies.push((target, offset, bytes.len() as u64));
        } else {
            self.queue.write_buffer(target, offset, bytes);
        }
    }

    /// Whether this submission allocated a temporary buffer.
    pub(crate) fn finish(self) -> bool {
        if self.bytes.is_empty() {
            return false;
        }
        let device = self.device;
        // Every range below is a buffer copy, already aligned to COPY_BUFFER_ALIGNMENT.
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staged buffer writes"),
            size: self.bytes.len() as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        fill_staging(&staging, &self.bytes);
        staging.unmap();
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut source = 0;
        for (target, destination, size) in self.copies {
            encoder.copy_buffer_to_buffer(&staging, source, target, destination, size);
            source += size;
        }
        self.queue.submit([encoder.finish()]);
        true
    }
}

/// Fill the entire fresh mapping before any views or GPU copies use it.
fn fill_staging(buffer: &wgpu::Buffer, bytes: &[u8]) {
    // wgpu's mutable web mapping first copies the mapped bytes into WASM, then
    // writes them back on drop. Write once to the browser's own range instead (#621).
    #[cfg(target_arch = "wasm32")]
    if let Some(web) = buffer.as_webgpu() {
        let range = web.get_mapped_range().expect("fresh staging buffer");
        js_sys::Uint8Array::new(&range).copy_from(bytes);
        return;
    }
    buffer
        .get_mapped_range_mut(..)
        .expect("fresh staging buffer")
        .copy_from_slice(bytes);
}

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

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn staged_buffer_runs_preserve_gaps_and_transfer_order() {
    use wgpu::util::DeviceExt;
    let gpu = crate::headless::Headless::new().unwrap();
    let target = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("instance transfer readback"),
            contents: &[9; 256],
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
    let other = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("second stream"),
            contents: &[7; 32],
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
    let staged = || BufferWrites {
        stage: true,
        ..BufferWrites::new(&gpu.device, &gpu.queue, 0)
    };
    let mut batch = staged();
    batch.write(&target, 0, &[1; 16]);
    batch.write(&other, 16, &[8; 16]);
    batch.write(&target, 128, &[2; 32]);
    batch.write(&target, 240, &[3; 16]);
    assert!(batch.finish());
    assert_eq!(
        gpu.read(other.slice(..)).unwrap(),
        [[7; 16], [8; 16]].concat()
    );
    let mut expected = [9; 256];
    expected[..16].fill(1);
    expected[128..160].fill(2);
    expected[240..].fill(3);
    assert_eq!(gpu.read(target.slice(..)).unwrap(), expected);

    let mut next = staged();
    next.write(&target, 128, &[4; 16]);
    assert!(next.finish());
    expected[128..144].fill(4);
    assert_eq!(gpu.read(target.slice(..)).unwrap(), expected);
}
