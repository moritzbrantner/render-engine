//! Shared vertex and index buffers for a world's meshes (#197; Bevy's `MeshAllocator` slabs).
//! Meshes share slabs, a set of buffers per vertex stream plus one for indices, each mesh a
//! range of vertices and of indices in one. Consecutive draws of different meshes in a slab then
//! bind its buffers once, not per draw. Unskinned, skinned (a stream more), compact meshes
//! (narrower streams, #165), meshes with a second UV set (a stream more, #337) and meshes with a
//! second surface mask (a stream more, #549) share slabs of their own kind (#221). A slab grows
//! by doubling, new buffers with the old contents copied over on the GPU, up to a limit; a kind
//! whose slabs are all full opens another. Only a mesh too large for a slab gets one of its own.

use crate::free_ranges::FreeRanges;
use crate::world::{SkinVertex, SurfaceVertex};
use glam::Vec3;
use wgpu::util::DeviceExt;

/// Where a mesh lives: its slab, and its first vertex and index there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub slab: u32,
    pub base_vertex: u32,
    pub first_index: u32,
}

/// The vertex streams a slab holds (#221, #165, #337, #549).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum VertexKind {
    /// Positions, normals and the surface stream.
    Plain,
    /// Those and the joints and weights.
    Skinned,
    /// Quantized positions, the normal and colour in one stream, and a constant surface stream
    /// (`crate::compact`).
    Compact,
    /// [`VertexKind::Plain`]'s streams and the second UV set (#337).
    PlainUv1,
    /// [`VertexKind::Skinned`]'s streams and the second UV set.
    SkinnedUv1,
    /// [`VertexKind::Plain`]'s streams and the second surface mask (#549).
    PlainMask1,
    /// [`VertexKind::Skinned`]'s streams and the second surface mask.
    SkinnedMask1,
    /// [`VertexKind::PlainUv1`]'s streams and the second surface mask.
    PlainUv1Mask1,
    /// [`VertexKind::SkinnedUv1`]'s streams and the second surface mask.
    SkinnedUv1Mask1,
}

impl VertexKind {
    /// Every kind, in the order of their `as usize`.
    pub(crate) const ALL: [Self; 9] = [
        Self::Plain,
        Self::Skinned,
        Self::Compact,
        Self::PlainUv1,
        Self::SkinnedUv1,
        Self::PlainMask1,
        Self::SkinnedMask1,
        Self::PlainUv1Mask1,
        Self::SkinnedUv1Mask1,
    ];
    /// How many kinds there are: pipeline variants are indexed by kind.
    pub(crate) const COUNT: usize = Self::ALL.len();

    /// The kind at `index` (its `as usize`), for pipeline variants indexed by kind.
    pub(crate) fn from_index(index: usize) -> Self {
        Self::ALL[index]
    }

    /// The kind of a mesh's streams: compact ones have neither a skin, a second UV set nor a
    /// second surface mask.
    pub(crate) fn of(skinned: bool, compact: bool, uv1: bool, mask1: bool) -> Self {
        match (skinned, compact, uv1, mask1) {
            (_, true, _, _) => Self::Compact,
            (false, false, false, false) => Self::Plain,
            (true, false, false, false) => Self::Skinned,
            (false, false, true, false) => Self::PlainUv1,
            (true, false, true, false) => Self::SkinnedUv1,
            (false, false, false, true) => Self::PlainMask1,
            (true, false, false, true) => Self::SkinnedMask1,
            (false, false, true, true) => Self::PlainUv1Mask1,
            (true, false, true, true) => Self::SkinnedUv1Mask1,
        }
    }

    /// Whether it has the joints and weights.
    pub(crate) fn skinned(self) -> bool {
        matches!(
            self,
            Self::Skinned | Self::SkinnedUv1 | Self::SkinnedMask1 | Self::SkinnedUv1Mask1
        )
    }

    /// Whether it has the second UV set's stream.
    pub(crate) fn uv1(self) -> bool {
        matches!(
            self,
            Self::PlainUv1 | Self::SkinnedUv1 | Self::PlainUv1Mask1 | Self::SkinnedUv1Mask1
        )
    }

    /// Whether it has the second surface mask's stream (#549).
    pub(crate) fn mask1(self) -> bool {
        matches!(
            self,
            Self::PlainMask1 | Self::SkinnedMask1 | Self::PlainUv1Mask1 | Self::SkinnedUv1Mask1
        )
    }

    /// The kind without the second surface mask: shadow casters never read it, so a mesh with
    /// one casts with the pipelines of one without (its stream bound or not).
    pub(crate) fn without_mask1(self) -> Self {
        Self::of(self.skinned(), self == Self::Compact, self.uv1(), false)
    }

    /// The kind without the second UV set and the second surface mask: an opaque caster's shadow
    /// streams (positions, and joints and weights) are the same for all, so they share
    /// pipelines.
    pub(crate) fn without_uv1(self) -> Self {
        Self::of(self.skinned(), self == Self::Compact, false, false)
    }

    /// Bytes a vertex takes in the position, normal and surface streams.
    pub(crate) fn strides(self) -> [u64; 3] {
        match self {
            Self::Compact => [COMPACT_POSITION, COMPACT_NORMAL, 0],
            _ => [POSITION, POSITION, SURFACE],
        }
    }
}

/// One set of vertex streams and indices.
pub(crate) struct Slab {
    pub positions: wgpu::Buffer,
    pub normals: wgpu::Buffer,
    pub surface: wgpu::Buffer,
    /// Skinned meshes' slabs only.
    pub skin: Option<wgpu::Buffer>,
    /// The second UV set's stream (#337): only slabs of meshes that have one.
    pub uv1: Option<wgpu::Buffer>,
    /// The second surface mask's stream (#549): only slabs of meshes that have one.
    pub mask1: Option<wgpu::Buffer>,
    pub kind: VertexKind,
    /// 16-bit indices (a compact mesh of at most 65 536 vertices, #165) or 32-bit.
    pub index_format: wgpu::IndexFormat,
    pub indices: wgpu::Buffer,
    /// Whether meshes share it (else it holds one mesh, too large to share).
    shared: bool,
    vertex_capacity: u32,
    index_capacity: u32,
    free_vertices: FreeRanges,
    free_indices: FreeRanges,
}

const POSITION: u64 = size_of::<Vec3>() as u64;
const SURFACE: u64 = size_of::<SurfaceVertex>() as u64;
const SKIN: u64 = size_of::<SkinVertex>() as u64;
const UV1: u64 = size_of::<glam::Vec2>() as u64;
const MASK1: u64 = size_of::<[u8; 4]>() as u64;
const INDEX: u64 = size_of::<u32>() as u64;
const INDEX16: u64 = size_of::<u16>() as u64;
const COMPACT_POSITION: u64 = 8;
const COMPACT_NORMAL: u64 = 8;

/// A shared slab's first size, and its largest: the surface stream (the widest) stays within
/// 88 MB, the indices within 64 MB, or the device's buffer limit when smaller.
const FIRST_VERTICES: u32 = 4096;
const FIRST_INDICES: u32 = 16_384;
const MAX_VERTICES: u32 = 1 << 21;
const MAX_INDICES: u32 = 1 << 24;

impl Slab {
    fn new(
        device: &wgpu::Device,
        vertices: u32,
        indices: u32,
        kind: VertexKind,
        index16: bool,
        shared: bool,
    ) -> Self {
        let usage = |u| u | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label, bytes: u64, u| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                // A zero-sized buffer cannot be bound.
                size: bytes.max(wgpu::COPY_BUFFER_ALIGNMENT),
                usage: usage(u),
                mapped_at_creation: false,
            })
        };
        let (v, vertex) = (u64::from(vertices), wgpu::BufferUsages::VERTEX);
        let [position, normal, surface] = kind.strides();
        Self {
            positions: buffer("mesh positions", v * position, vertex),
            normals: buffer("mesh normals", v * normal, vertex),
            surface: if kind == VertexKind::Compact {
                // Read at stride 0: every vertex's uv, tangent and wind weights zero, as a full
                // mesh's without them.
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh constant surface"),
                    contents: &[0; crate::world::streams::CONSTANT_SURFACE_BYTES],
                    usage: usage(vertex),
                })
            } else {
                buffer("mesh surface", v * surface, vertex)
            },
            skin: kind
                .skinned()
                .then(|| buffer("mesh skin", v * SKIN, vertex)),
            uv1: kind.uv1().then(|| buffer("mesh uv1", v * UV1, vertex)),
            mask1: kind
                .mask1()
                .then(|| buffer("mesh surface mask 1", v * MASK1, vertex)),
            kind,
            index_format: if index16 {
                wgpu::IndexFormat::Uint16
            } else {
                wgpu::IndexFormat::Uint32
            },
            indices: buffer(
                "mesh indices",
                u64::from(indices) * if index16 { INDEX16 } else { INDEX },
                wgpu::BufferUsages::INDEX,
            ),
            shared,
            vertex_capacity: vertices,
            index_capacity: indices,
            free_vertices: FreeRanges::new(vertices),
            free_indices: FreeRanges::new(indices),
        }
    }
}

impl Slab {
    /// Takes room for a mesh in this slab (slot `at`), or nothing when either range is full.
    fn take(&mut self, at: u32, vertices: u32, indices: u32) -> Option<Placement> {
        let base_vertex = self.free_vertices.take(vertices)?;
        let Some(first_index) = self.free_indices.take(indices) else {
            self.free_vertices.give(base_vertex..base_vertex + vertices);
            return None;
        };
        Some(Placement {
            slab: at,
            base_vertex,
            first_index,
        })
    }
}

/// A world's slabs: the shared ones of each kind and the meshes' own.
pub(crate) struct MeshPool {
    slabs: Vec<Option<Slab>>,
    /// Slots of removed slabs, to reuse.
    vacant: Vec<u32>,
    /// The shared slabs of each [`VertexKind`], in the order they were opened, and last the
    /// compact ones with 16-bit indices.
    shared: [Vec<u32>; VertexKind::COUNT + 1],
    /// A shared slab's largest vertex and index counts.
    max_vertices: u32,
    max_indices: u32,
    /// Times a shared slab grew.
    pub growths: u64,
}

impl Default for MeshPool {
    fn default() -> Self {
        Self::with_limits(MAX_VERTICES, MAX_INDICES)
    }
}

impl MeshPool {
    /// A pool whose shared slabs hold at most `max_vertices` and `max_indices` (or the device's
    /// buffer limit when smaller).
    pub(crate) fn with_limits(max_vertices: u32, max_indices: u32) -> Self {
        Self {
            slabs: Vec::new(),
            vacant: Vec::new(),
            shared: Default::default(),
            max_vertices,
            max_indices,
            growths: 0,
        }
    }

    pub fn slab(&self, slab: u32) -> &Slab {
        self.slabs[slab as usize].as_ref().expect("a live slab")
    }

    /// Places a mesh of `vertices` and `indices` in a shared slab of its kind: the first with
    /// room, else the last one grown, else a new one. A mesh too large for a shared slab gets
    /// one of its own.
    pub fn place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: u32,
        indices: u32,
        kind: VertexKind,
        index16: bool,
    ) -> Placement {
        // 16-bit ranges stay even, so every write starts and ends on 4 bytes.
        let indices = if index16 {
            indices.next_multiple_of(2)
        } else {
            indices
        };
        let max_bytes = device.limits().max_buffer_size;
        let max_vertices = self.max_vertices.min((max_bytes / SURFACE) as u32);
        let max_indices = self.max_indices.min((max_bytes / INDEX) as u32);
        if vertices > max_vertices || indices > max_indices {
            let slab = Slab::new(device, vertices, indices, kind, index16, false);
            let at = self.insert(slab);
            let slab = self.slabs[at as usize].as_mut().expect("just inserted");
            slab.free_vertices.take(vertices);
            slab.free_indices.take(indices);
            return Placement {
                slab: at,
                base_vertex: 0,
                first_index: 0,
            };
        }
        // Shared slabs per vertex kind, and the compact meshes with 16-bit indices apart.
        let shared = if index16 {
            VertexKind::COUNT
        } else {
            kind as usize
        };
        for &at in &self.shared[shared] {
            if let Some(placement) = self.slabs[at as usize]
                .as_mut()
                .expect("a live slab")
                .take(at, vertices, indices)
            {
                return placement;
            }
        }
        // None has room: grow the last one, or open another.
        let last = self.shared[shared].last().copied();
        let grown = last.and_then(|at| {
            let slab = self.slab(at);
            Some((
                at,
                grow(slab.vertex_capacity, vertices, max_vertices)?,
                grow(slab.index_capacity, indices, max_indices)?,
            ))
        });
        let at = match grown {
            Some((at, v, i)) => {
                self.grow_shared(device, queue, at, v, i);
                at
            }
            None => {
                let slab = Slab::new(
                    device,
                    FIRST_VERTICES.max(vertices),
                    FIRST_INDICES.max(indices),
                    kind,
                    index16,
                    true,
                );
                let at = self.insert(slab);
                self.shared[shared].push(at);
                at
            }
        };
        self.slabs[at as usize]
            .as_mut()
            .expect("a live slab")
            .take(at, vertices, indices)
            .expect("grown or new to fit")
    }

    /// Puts a slab into a slot.
    fn insert(&mut self, slab: Slab) -> u32 {
        match self.vacant.pop() {
            Some(i) => {
                self.slabs[i as usize] = Some(slab);
                i
            }
            None => {
                self.slabs.push(Some(slab));
                self.slabs.len() as u32 - 1
            }
        }
    }

    /// Replaces a shared slab's buffers with larger ones, its contents copied over.
    fn grow_shared(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        at: u32,
        vertices: u32,
        indices: u32,
    ) {
        let old = self.slabs[at as usize].take().expect("a live slab");
        let index16 = old.index_format == wgpu::IndexFormat::Uint16;
        let mut new = Slab::new(device, vertices, indices, old.kind, index16, true);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("grow mesh slab"),
        });
        for (from, to) in [
            (Some(&old.positions), Some(&new.positions)),
            (Some(&old.normals), Some(&new.normals)),
            (Some(&old.surface), Some(&new.surface)),
            (old.skin.as_ref(), new.skin.as_ref()),
            (old.uv1.as_ref(), new.uv1.as_ref()),
            (old.mask1.as_ref(), new.mask1.as_ref()),
            (Some(&old.indices), Some(&new.indices)),
        ] {
            if let (Some(from), Some(to)) = (from, to) {
                encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size());
            }
        }
        // Writes still queued into the old buffers land before this copy (`write_buffer` runs
        // at the start of the next submission).
        queue.submit([encoder.finish()]);
        new.free_vertices = old.free_vertices;
        new.free_vertices.give(old.vertex_capacity..vertices);
        new.free_indices = old.free_indices;
        new.free_indices.give(old.index_capacity..indices);
        self.slabs[at as usize] = Some(new);
        self.growths += 1;
    }

    /// Frees a mesh's ranges (its whole slab when it has its own).
    pub fn free(&mut self, at: Placement, vertices: u32, indices: u32) {
        let slab = self.slabs[at.slab as usize].as_mut().expect("a live slab");
        let indices = if slab.index_format == wgpu::IndexFormat::Uint16 {
            indices.next_multiple_of(2)
        } else {
            indices
        };
        if !slab.shared {
            self.slabs[at.slab as usize] = None;
            self.vacant.push(at.slab);
            return;
        }
        slab.free_vertices
            .give(at.base_vertex..at.base_vertex + vertices);
        slab.free_indices
            .give(at.first_index..at.first_index + indices);
    }

    /// The slabs in use: shared ones of unskinned and of skinned meshes, and the meshes' own.
    #[cfg(test)]
    fn slab_counts(&self) -> [usize; 3] {
        let live = self.slabs.iter().flatten().count();
        let shared = self.shared.each_ref().map(Vec::len);
        [shared[0], shared[1], live - shared.iter().sum::<usize>()]
    }

    /// One upload for the populated streams. Empty indices leave the topology
    /// unchanged for a pose update. Returns the actual padded index byte count.
    pub fn write(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        at: Placement,
        bytes: VertexBytes<'_>,
        indices: &[u32],
    ) -> u64 {
        let VertexBytes {
            positions,
            normals,
            surface,
            skin,
            uv1,
            mask1,
        } = bytes;
        let slab = self.slab(at.slab);
        let base = u64::from(at.base_vertex);
        let [position, normal, surface_stride] = slab.kind.strides();
        let streams = [
            (Some(&slab.positions), position, positions),
            (Some(&slab.normals), normal, normals),
            (Some(&slab.surface), surface_stride, surface),
            (slab.skin.as_ref(), SKIN, skin),
            (slab.uv1.as_ref(), UV1, uv1),
            (slab.mask1.as_ref(), MASK1, mask1),
        ];
        let size = streams
            .iter()
            .filter_map(|(_, _, bytes)| *bytes)
            .map(<[u8]>::len)
            .sum::<usize>()
            + size_of_val(indices);
        let mut batch = crate::upload::BufferWrites::new(device, queue, size);
        for (buffer, stride, bytes) in streams {
            if let (Some(buffer), Some(bytes)) = (buffer, bytes)
                && !bytes.is_empty()
            {
                batch.write(buffer, base * stride, bytes);
            }
        }
        let index_bytes = if indices.is_empty() {
            0
        } else if slab.index_format == wgpu::IndexFormat::Uint16 {
            // Padded to an even count, as `place` reserved.
            let mut narrow: Vec<u16> = indices
                .iter()
                .map(|&i| u16::try_from(i).expect("a 16-bit index"))
                .collect();
            if narrow.len() % 2 == 1 {
                narrow.push(0);
            }
            batch.write(
                &slab.indices,
                u64::from(at.first_index) * INDEX16,
                bytemuck::cast_slice(&narrow),
            );
            std::mem::size_of_val(narrow.as_slice()) as u64
        } else {
            batch.write(
                &slab.indices,
                u64::from(at.first_index) * INDEX,
                bytemuck::cast_slice(indices),
            );
            size_of_val(indices) as u64
        };
        batch.finish();
        index_bytes
    }
}

/// A mesh's bytes per vertex stream for [`MeshPool::write`]; `None` leaves a stream as it
/// is.
#[derive(Clone, Copy, Default)]
pub(crate) struct VertexBytes<'a> {
    pub positions: Option<&'a [u8]>,
    pub normals: Option<&'a [u8]>,
    pub surface: Option<&'a [u8]>,
    pub skin: Option<&'a [u8]>,
    /// The second UV set's (#337).
    pub uv1: Option<&'a [u8]>,
    /// The second surface mask's (#549).
    pub mask1: Option<&'a [u8]>,
}

/// The capacity after growing from `capacity` for `need` more: doubled (at least enough),
/// `None` beyond `max`.
fn grow(capacity: u32, need: u32, max: u32) -> Option<u32> {
    let wanted = capacity
        .saturating_mul(2)
        .max(capacity.saturating_add(need));
    (capacity.saturating_add(need) <= max).then(|| wanted.min(max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_doubles_up_to_the_limit() {
        assert_eq!(grow(4096, 10, 1 << 21), Some(8192));
        assert_eq!(grow(4096, 10_000, 1 << 21), Some(14_096));
        assert_eq!(grow(1 << 20, 10, 1 << 21), Some(1 << 21));
        assert_eq!(grow(1 << 21, 1, 1 << 21), None);
    }

    /// Unskinned and skinned meshes each share slabs of their kind; a kind whose slabs are
    /// full opens another, and only a mesh too large for one gets a slab of its own.
    #[test]
    fn meshes_share_slabs_of_their_kind_and_open_another_when_full() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let (device, queue) = (gpu.renderer().device(), gpu.renderer().queue());
        // Slabs of at most 3 × 4096 vertices.
        let mut pool = MeshPool::with_limits(3 * FIRST_VERTICES, 3 * FIRST_INDICES);
        let place = |pool: &mut MeshPool, vertices, skinned| {
            let kind = if skinned {
                VertexKind::Skinned
            } else {
                VertexKind::Plain
            };
            pool.place(device, queue, vertices, 3 * vertices, kind, false)
        };
        let plain: Vec<_> = (0..4).map(|_| place(&mut pool, 1000, false)).collect();
        let skinned: Vec<_> = (0..4).map(|_| place(&mut pool, 1000, true)).collect();
        assert_eq!(pool.slab_counts(), [1, 1, 0]);
        assert!(plain.iter().all(|at| at.slab == plain[0].slab));
        assert!(skinned.iter().all(|at| at.slab == skinned[0].slab));
        assert_ne!(plain[0].slab, skinned[0].slab);
        assert!(pool.slab(skinned[0].slab).skin.is_some());
        assert!(pool.slab(plain[0].slab).skin.is_none());
        assert_eq!(
            plain.iter().map(|at| at.base_vertex).collect::<Vec<_>>(),
            [0, 1000, 2000, 3000]
        );
        // Grown to 8192 vertices, then to its limit (12 meshes), then full: a second shared slab.
        let more: Vec<_> = (0..9).map(|_| place(&mut pool, 1000, false)).collect();
        assert_eq!(pool.growths, 2);
        assert_eq!(pool.slab_counts(), [2, 1, 0]);
        assert!(more[..8].iter().all(|at| at.slab == plain[0].slab));
        assert_ne!(more[8].slab, plain[0].slab);
        // Room freed in the first one is taken first.
        pool.free(plain[1], 1000, 3000);
        assert_eq!(
            place(&mut pool, 500, false),
            Placement {
                slab: plain[0].slab,
                base_vertex: 1000,
                first_index: 3000
            }
        );
        // Too large for a shared slab: its own, freed whole.
        let large = place(&mut pool, 4 * FIRST_VERTICES, true);
        assert_eq!(pool.slab_counts(), [2, 1, 1]);
        pool.free(large, 4 * FIRST_VERTICES, 12 * FIRST_VERTICES);
        assert_eq!(pool.slab_counts(), [2, 1, 0]);
    }
}
