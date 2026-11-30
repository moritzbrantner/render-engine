//! Shared vertex and index buffers for a world's meshes (#197; Bevy's `MeshAllocator` slabs).
//! Unskinned meshes share one slab, a set of buffers per vertex stream plus one for indices,
//! each mesh a range of vertices and of indices in it. Consecutive draws of different meshes then
//! bind their buffers once, not per draw. Skinned meshes, which have a stream more, and meshes
//! too large for the shared slab get a slab of their own. The shared slab grows by doubling:
//! new buffers, the old contents copied over on the GPU.

use crate::world::{SkinVertex, SurfaceVertex};
use glam::Vec3;
use std::ops::Range;

/// Where a mesh lives: its slab, and its first vertex and index there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub slab: u32,
    pub base_vertex: u32,
    pub first_index: u32,
}

/// One set of vertex streams and indices.
pub(crate) struct Slab {
    pub positions: wgpu::Buffer,
    pub normals: wgpu::Buffer,
    pub surface: wgpu::Buffer,
    /// Skinned meshes' slabs only.
    pub skin: Option<wgpu::Buffer>,
    pub indices: wgpu::Buffer,
    vertex_capacity: u32,
    index_capacity: u32,
    free_vertices: Free,
    free_indices: Free,
}

const POSITION: u64 = size_of::<Vec3>() as u64;
const SURFACE: u64 = size_of::<SurfaceVertex>() as u64;
const SKIN: u64 = size_of::<SkinVertex>() as u64;
const INDEX: u64 = size_of::<u32>() as u64;

/// The shared slab's first size, and its largest: the surface stream (the widest) stays
/// within 80 MB, the indices within 64 MB, or the device's buffer limit when smaller.
const FIRST_VERTICES: u32 = 4096;
const FIRST_INDICES: u32 = 16_384;
const MAX_VERTICES: u32 = 1 << 21;
const MAX_INDICES: u32 = 1 << 24;

impl Slab {
    fn new(device: &wgpu::Device, vertices: u32, indices: u32, skinned: bool) -> Self {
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
        Self {
            positions: buffer("mesh positions", v * POSITION, vertex),
            normals: buffer("mesh normals", v * POSITION, vertex),
            surface: buffer("mesh surface", v * SURFACE, vertex),
            skin: skinned.then(|| buffer("mesh skin", v * SKIN, vertex)),
            indices: buffer(
                "mesh indices",
                u64::from(indices) * INDEX,
                wgpu::BufferUsages::INDEX,
            ),
            vertex_capacity: vertices,
            index_capacity: indices,
            free_vertices: Free(std::iter::once(0..vertices).collect()),
            free_indices: Free(std::iter::once(0..indices).collect()),
        }
    }
}

/// Free ranges, sorted and never touching.
struct Free(Vec<Range<u32>>);

impl Free {
    /// The first free range that fits `len`, taken from its start.
    fn take(&mut self, len: u32) -> Option<u32> {
        if len == 0 {
            return Some(0);
        }
        let i = self.0.iter().position(|r| r.len() as u32 >= len)?;
        let start = self.0[i].start;
        self.0[i].start += len;
        if self.0[i].is_empty() {
            self.0.remove(i);
        }
        Some(start)
    }

    fn give(&mut self, range: Range<u32>) {
        if range.is_empty() {
            return;
        }
        let i = self.0.partition_point(|r| r.start < range.start);
        self.0.insert(i, range);
        // Join it with its neighbours where they touch.
        if i + 1 < self.0.len() && self.0[i].end == self.0[i + 1].start {
            self.0[i].end = self.0.remove(i + 1).end;
        }
        if i > 0 && self.0[i - 1].end == self.0[i].start {
            self.0[i - 1].end = self.0.remove(i).end;
        }
    }
}

/// A world's slabs: the shared one (slot 0, once a mesh needs it) and each mesh's own.
#[derive(Default)]
pub(crate) struct MeshPool {
    slabs: Vec<Option<Slab>>,
    /// Slots of removed slabs, to reuse.
    vacant: Vec<u32>,
    /// Times the shared slab grew.
    pub growths: u64,
}

/// The slot of the shared slab.
const SHARED: u32 = 0;

impl MeshPool {
    pub fn slab(&self, slab: u32) -> &Slab {
        self.slabs[slab as usize].as_ref().expect("a live slab")
    }

    /// Places a mesh of `vertices` and `indices`: in the shared slab, grown when needed, unless
    /// it is skinned or too large for it.
    pub fn place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: u32,
        indices: u32,
        skinned: bool,
    ) -> Placement {
        let max_bytes = device.limits().max_buffer_size;
        let max_vertices = MAX_VERTICES.min((max_bytes / SURFACE) as u32);
        let max_indices = MAX_INDICES.min((max_bytes / INDEX) as u32);
        if skinned || vertices > max_vertices || indices > max_indices {
            let slab = Slab::new(device, vertices, indices, skinned);
            return self.own(slab, vertices, indices);
        }
        if self.slabs.is_empty() {
            self.slabs.push(None);
        }
        if self.slabs[SHARED as usize].is_none() {
            self.slabs[SHARED as usize] = Some(Slab::new(
                device,
                FIRST_VERTICES.max(vertices),
                FIRST_INDICES.max(indices),
                false,
            ));
        }
        loop {
            let shared = self.slabs[SHARED as usize].as_mut().expect("shared slab");
            let base_vertex = shared.free_vertices.take(vertices);
            let first_index = shared.free_indices.take(indices);
            match (base_vertex, first_index) {
                (Some(base_vertex), Some(first_index)) => {
                    return Placement {
                        slab: SHARED,
                        base_vertex,
                        first_index,
                    };
                }
                (v, i) => {
                    // Give back what fitted, then grow.
                    if let Some(v) = v {
                        shared.free_vertices.give(v..v + vertices);
                    }
                    if let Some(i) = i {
                        shared.free_indices.give(i..i + indices);
                    }
                    let grown = (
                        grow(shared.vertex_capacity, vertices, max_vertices),
                        grow(shared.index_capacity, indices, max_indices),
                    );
                    match grown {
                        (Some(v), Some(i)) => self.grow_shared(device, queue, v, i),
                        // Full for good: a slab of its own.
                        _ => {
                            let slab = Slab::new(device, vertices, indices, false);
                            return self.own(slab, vertices, indices);
                        }
                    }
                }
            }
        }
    }

    /// Puts a slab holding one mesh into a slot.
    fn own(&mut self, mut slab: Slab, vertices: u32, indices: u32) -> Placement {
        slab.free_vertices.take(vertices);
        slab.free_indices.take(indices);
        let slab_index = match self.vacant.pop() {
            Some(i) => {
                self.slabs[i as usize] = Some(slab);
                i
            }
            None => {
                // Slot 0 is the shared slab's, even before it exists.
                if self.slabs.is_empty() {
                    self.slabs.push(None);
                }
                self.slabs.push(Some(slab));
                self.slabs.len() as u32 - 1
            }
        };
        Placement {
            slab: slab_index,
            base_vertex: 0,
            first_index: 0,
        }
    }

    /// Replaces the shared slab's buffers with larger ones, its contents copied over.
    fn grow_shared(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: u32,
        indices: u32,
    ) {
        let old = self.slabs[SHARED as usize].take().expect("shared slab");
        let mut new = Slab::new(device, vertices, indices, false);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("grow mesh slab"),
        });
        for (from, to) in [
            (&old.positions, &new.positions),
            (&old.normals, &new.normals),
            (&old.surface, &new.surface),
            (&old.indices, &new.indices),
        ] {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size());
        }
        // Writes still queued into the old buffers land before this copy (`write_buffer` runs
        // at the start of the next submission).
        queue.submit([encoder.finish()]);
        new.free_vertices = old.free_vertices;
        new.free_vertices.give(old.vertex_capacity..vertices);
        new.free_indices = old.free_indices;
        new.free_indices.give(old.index_capacity..indices);
        self.slabs[SHARED as usize] = Some(new);
        self.growths += 1;
    }

    /// Frees a mesh's ranges (its whole slab when it has its own).
    pub fn free(&mut self, at: Placement, vertices: u32, indices: u32) {
        if at.slab != SHARED {
            self.slabs[at.slab as usize] = None;
            self.vacant.push(at.slab);
            return;
        }
        let shared = self.slabs[SHARED as usize].as_mut().expect("shared slab");
        shared
            .free_vertices
            .give(at.base_vertex..at.base_vertex + vertices);
        shared
            .free_indices
            .give(at.first_index..at.first_index + indices);
    }

    /// Writes vertex data from vertex `at.base_vertex + first` on (`None` leaves a stream).
    pub fn write_vertices(
        &self,
        queue: &wgpu::Queue,
        at: Placement,
        positions: Option<&[u8]>,
        normals: Option<&[u8]>,
        surface: Option<&[u8]>,
        skin: Option<&[u8]>,
    ) {
        let slab = self.slab(at.slab);
        let base = u64::from(at.base_vertex);
        for (buffer, stride, bytes) in [
            (Some(&slab.positions), POSITION, positions),
            (Some(&slab.normals), POSITION, normals),
            (Some(&slab.surface), SURFACE, surface),
            (slab.skin.as_ref(), SKIN, skin),
        ] {
            if let (Some(buffer), Some(bytes)) = (buffer, bytes)
                && !bytes.is_empty()
            {
                queue.write_buffer(buffer, base * stride, bytes);
            }
        }
    }

    pub fn write_indices(&self, queue: &wgpu::Queue, at: Placement, indices: &[u32]) {
        if !indices.is_empty() {
            let slab = self.slab(at.slab);
            queue.write_buffer(
                &slab.indices,
                u64::from(at.first_index) * INDEX,
                bytemuck::cast_slice(indices),
            );
        }
    }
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
    fn free_ranges_are_taken_first_fit_and_joined_when_given_back() {
        let mut free = Free(std::iter::once(0..100).collect());
        assert_eq!(free.take(10), Some(0));
        assert_eq!(free.take(20), Some(10));
        assert_eq!(free.take(30), Some(30));
        assert_eq!(free.0, vec![60..100]);
        free.give(10..30);
        assert_eq!(free.take(50), None);
        assert_eq!(free.take(15), Some(10));
        free.give(0..10);
        free.give(30..60);
        assert_eq!(free.0, vec![0..10, 25..100]);
        free.give(10..25);
        assert_eq!(free.0, vec![0..100]);
    }

    #[test]
    fn growth_doubles_up_to_the_limit() {
        assert_eq!(grow(4096, 10, 1 << 21), Some(8192));
        assert_eq!(grow(4096, 10_000, 1 << 21), Some(14_096));
        assert_eq!(grow(1 << 20, 10, 1 << 21), Some(1 << 21));
        assert_eq!(grow(1 << 21, 1, 1 << 21), None);
    }
}
