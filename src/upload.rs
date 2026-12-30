//! GPU data uploads whose destination must not be mapped at creation. Browser WebGPU
//! implementations can reject mapped destination buffers even for small resources: SwiftShader
//! fails `mappedAtCreation` after many small allocations (#116), so every buffer the engine
//! fills from consumer or load-time data goes through [`buffer`].

use std::borrow::Cow;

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
        let stage = stages(device, bytes as u64);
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
        fill_staging(&staging, [(0, self.bytes.as_slice())]);
        staging.unmap();
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut source = 0;
        for (target, destination, size) in self.copies {
            encoder.copy_buffer_to_buffer(&staging, source, target, destination, size);
            source += size;
        }
        self.queue.submit([encoder.finish()]);
        // As with texture levels, release the temporary allocation after submission.
        // Dropping the WebGPU handle alone leaves it to the browser's GC.
        staging.destroy();
        true
    }
}

/// Fills a fresh mapping with each part's bytes at its offset, before any views or GPU copies use
/// it.
fn fill_staging<'a>(buffer: &wgpu::Buffer, parts: impl IntoIterator<Item = (u64, &'a [u8])>) {
    // wgpu's mutable web mapping first copies the mapped bytes into WASM, then
    // writes them back on drop. Write once to the browser's own range instead (#621).
    #[cfg(target_arch = "wasm32")]
    if let Some(web) = buffer.as_webgpu() {
        let range = web.get_mapped_range().expect("fresh staging buffer");
        let range = js_sys::Uint8Array::new(&range);
        for (at, bytes) in parts {
            range
                .subarray(at as u32, (at + bytes.len() as u64) as u32)
                .copy_from(bytes);
        }
        return;
    }
    let mut mapped = buffer
        .get_mapped_range_mut(..)
        .expect("fresh staging buffer");
    for (at, bytes) in parts {
        mapped
            .slice(at as usize..at as usize + bytes.len())
            .copy_from_slice(bytes);
    }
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

/// Texture bytes handed to the queue before they are submitted ([`Unsubmitted`]).
const SUBMIT_BYTES: u64 = 32 << 20;

/// Texture writes the queue holds. Natively wgpu copies each into upload memory, scarce on some cards
/// (`renderer::memory_hints`), and keeps it until a submission after them is done: a game that loaded
/// its kits before its first frame held all of them there at once. This submits them as they come and
/// waits for the ones before, so two lots at most are held. A browser stages its own.
#[derive(Default)]
pub(crate) struct Unsubmitted {
    bytes: u64,
    last: Option<wgpu::SubmissionIndex>,
}

impl Unsubmitted {
    /// `bytes` more were written to `queue`.
    pub(crate) fn wrote(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: u64) {
        self.bytes += bytes;
        if cfg!(target_arch = "wasm32") || self.bytes < SUBMIT_BYTES {
            return;
        }
        self.bytes = 0;
        if let Some(before) = self.last.replace(queue.submit([])) {
            // A lost device's error comes with the next use of it.
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: Some(before),
                timeout: None,
            });
        }
    }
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
    let Blocks {
        row_bytes,
        rows,
        bytes,
    } = blocks(format, extent, pixels);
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

/// How the packed `pixels` of a region of `extent` lie in memory; an error in the caller when they
/// do not fill it.
struct Blocks {
    row_bytes: u32,
    /// Block rows an image (a layer or a cube's face).
    rows: u32,
    bytes: u64,
}

fn blocks(format: wgpu::TextureFormat, extent: wgpu::Extent3d, pixels: &[u8]) -> Blocks {
    let (bw, bh) = format.block_dimensions();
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
    Blocks {
        row_bytes,
        rows,
        bytes,
    }
}

/// Upload one packed slice per mip. For a cube, the slice holds all six faces in order.
pub(crate) fn texture_levels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    descriptor: &wgpu::TextureDescriptor<'_>,
    levels: &[Vec<u8>],
) -> (wgpu::Texture, u64) {
    levels_by(device, queue, descriptor, levels, |bytes| {
        stages(device, bytes)
    })
}

/// [`texture_levels`], staged when `stage` says so for the bytes that takes.
fn levels_by(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    descriptor: &wgpu::TextureDescriptor<'_>,
    levels: &[Vec<u8>],
    stage: impl Fn(u64) -> bool,
) -> (wgpu::Texture, u64) {
    let texture = device.create_texture(descriptor);
    let format = descriptor.format;
    let mips: Vec<_> = levels
        .iter()
        .enumerate()
        .map(|(mip, pixels)| {
            // The last compressed mips still occupy at least one full block.
            let extent = descriptor
                .size
                .mip_level_size(mip as u32, descriptor.dimension)
                .physical_size(format);
            (extent, blocks(format, extent, pixels))
        })
        .collect();
    let dest = |mip: usize| wgpu::TexelCopyTextureInfo {
        mip_level: mip as u32,
        ..texture.as_image_copy()
    };
    let bytes = mips.iter().map(|(_, b)| b.bytes).sum();
    let staged: u64 = mips.iter().map(|(_, b)| staged_bytes(b)).sum();
    if stage(staged) {
        stage_levels(device, queue, levels, &mips, staged, &dest);
    } else {
        for (mip, (pixels, (extent, _))) in levels.iter().zip(&mips).enumerate() {
            write_texture_blocks(queue, dest(mip), *extent, pixels);
        }
    }
    (texture, bytes)
}

/// Whether an upload of `bytes` goes through a buffer mapped at creation. On browser WebGPU a
/// queue write waits while the browser's GPU process is busy, as it is through a page's start
/// (compiling pipelines): worldgen spent 283 ms inside its texture writes, 85 staged. Writing is
/// as fast as long as it is not.
fn stages(device: &wgpu::Device, bytes: u64) -> bool {
    cfg!(target_arch = "wasm32") && (8192..=device.limits().max_buffer_size).contains(&bytes)
}

/// A mip's bytes in a staging buffer: a copy's rows start 256 bytes apart.
fn staged_bytes(b: &Blocks) -> u64 {
    let images = b.bytes / (u64::from(b.row_bytes) * u64::from(b.rows)).max(1);
    u64::from(
        b.row_bytes
            .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
    ) * u64::from(b.rows)
        * images
}

/// Every mip through one staging buffer of `size` bytes.
fn stage_levels<'t>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    levels: &[Vec<u8>],
    mips: &[(wgpu::Extent3d, Blocks)],
    size: u64,
    dest: &dyn Fn(usize) -> wgpu::TexelCopyTextureInfo<'t>,
) {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staged texture levels"),
        size,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut parts = Vec::with_capacity(levels.len());
    let mut offset = 0;
    for (mip, (pixels, (extent, b))) in levels.iter().zip(mips).enumerate() {
        let stride = b
            .row_bytes
            .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        // The large mips' rows are aligned as they are; only the small ones are copied apart.
        let bytes = if stride == b.row_bytes {
            Cow::Borrowed(pixels.as_slice())
        } else {
            let mut apart = vec![0; staged_bytes(b) as usize];
            for (to, row) in apart
                .chunks_exact_mut(stride as usize)
                .zip(pixels.chunks_exact(b.row_bytes as usize))
            {
                to[..row.len()].copy_from_slice(row);
            }
            Cow::Owned(apart)
        };
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(b.rows),
                },
            },
            dest(mip),
            *extent,
        );
        parts.push((offset, bytes));
        offset += staged_bytes(b);
    }
    fill_staging(&staging, parts.iter().map(|(at, bytes)| (*at, &**bytes)));
    staging.unmap();
    queue.submit([encoder.finish()]);
    // Its memory is the browser's until the garbage collector comes by; a kit has a hundred.
    staging.destroy();
}

fn padded(len: u64) -> u64 {
    len.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
}

#[cfg(test)]
mod tests {
    /// Kits loaded before the first frame hold no more upload memory than two submissions' worth and
    /// the texture that fills the next, however many there are.
    #[test]
    fn textures_added_before_a_frame_do_not_pile_up_in_upload_memory() {
        use crate::material::{Sampler, TextureData};
        const SIDE: u32 = 2048;
        const TEXTURE: u64 = 4 * (SIDE * SIDE) as u64;
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let mut world = crate::world::World::new(gpu.renderer());
        let texture = TextureData {
            width: SIDE,
            height: SIDE,
            format: wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![vec![127; TEXTURE as usize]],
            sampler: Sampler::default(),
        };
        let held = || {
            let report = gpu.device.generate_allocator_report()?;
            Some(
                report
                    .allocations
                    .iter()
                    .filter(|a| a.name.contains("Staging"))
                    .map(|a| a.size)
                    .sum::<u64>(),
            )
        };
        if held().is_none() {
            eprintln!("skipped: the backend reports no allocations");
            return;
        }
        let mut most = 0;
        for _ in 0..12 {
            world.add_texture(&texture);
            most = most.max(held().expect("reported before"));
        }
        assert!(most > 0, "the uploads are staged");
        assert!(
            most <= 2 * super::SUBMIT_BYTES + TEXTURE,
            "{} MiB held",
            most >> 20
        );
    }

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

    /// Every texel of `texture`'s `mip`, rows and layers packed.
    fn read_mip(gpu: &crate::headless::Headless, texture: &wgpu::Texture, mip: u32) -> Vec<u8> {
        let format = texture.format();
        let extent = texture
            .size()
            .mip_level_size(mip, texture.dimension())
            .physical_size(format);
        let (bw, bh) = format.block_dimensions();
        let row = extent.width / bw * format.block_copy_size(None).unwrap();
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = extent.height / bh;
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mip readback"),
            size: u64::from(stride * rows * extent.depth_or_array_layers),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level: mip,
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(rows),
                },
            },
            extent,
        );
        gpu.queue.submit([encoder.finish()]);
        let padded = gpu.read(readback.slice(..)).unwrap();
        padded
            .chunks_exact(stride as usize)
            .flat_map(|r| r[..row as usize].to_vec())
            .collect()
    }

    /// Staged, as browsers upload, and written, as native builds do, a texture holds the same
    /// texels: rows that need padding apart and rows that do not, blocks, layers and faces.
    #[test]
    fn staged_levels_hold_what_written_ones_do() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let bc = gpu
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        use wgpu::TextureFormat as F;
        for (format, width, height, layers) in [
            (F::Rgba8Unorm, 256, 64, 1),
            (F::Rgba8UnormSrgb, 100, 37, 3),
            (F::Rgba16Float, 32, 32, 6),
            (F::Rgb9e5Ufloat, 5, 5, 6),
            (F::Bc7RgbaUnorm, 512, 128, 1),
            (F::Bc7RgbaUnormSrgb, 68, 12, 4),
        ] {
            if format.is_compressed() && !bc {
                continue;
            }
            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            };
            let count = size.max_mips(wgpu::TextureDimension::D2);
            let descriptor = wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            };
            let (bw, bh) = format.block_dimensions();
            let block = format.block_copy_size(None).unwrap();
            let levels: Vec<Vec<u8>> = (0..count)
                .map(|mip| {
                    let e = size
                        .mip_level_size(mip, wgpu::TextureDimension::D2)
                        .physical_size(format);
                    let bytes = (e.width / bw) * (e.height / bh) * block * layers;
                    // Finite half floats too: no byte of an exponent all ones.
                    (0..bytes)
                        .map(|i| ((i * 31 + mip * 7) % 120) as u8)
                        .collect()
                })
                .collect();
            let [staged, written] = [true, false].map(|stage| {
                super::levels_by(&gpu.device, &gpu.queue, &descriptor, &levels, |_| stage)
            });
            assert_eq!(staged.1, written.1);
            for (mip, level) in levels.iter().enumerate() {
                let what = format!("{format:?} {width}×{height}×{layers} mip {mip}");
                assert!(read_mip(&gpu, &staged.0, mip as u32) == *level, "{what}");
                assert!(read_mip(&gpu, &written.0, mip as u32) == *level, "{what}");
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
