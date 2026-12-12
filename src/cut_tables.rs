//! The cluster hierarchies of a [`World`]'s cluster meshes as the GPU reads them (#195): every
//! mesh's groups in one storage buffer and its clusters in another, so one compute pass selects
//! and culls the cuts of all cluster mesh instances (`renderer/gpu_cut.rs`).
//!
//! [`World`]: crate::world::World

use crate::virtual_geometry::{ClusterRow, ClusterTable, GroupRow, TableRows};
use bytemuck::Pod;
use std::ops::Range;

/// Where each mesh's run of rows lies: a removed mesh's run is reused.
#[derive(Default)]
struct Runs {
    free: Vec<Range<u32>>,
    len: u32,
}

impl Runs {
    /// The first free run that holds `count` rows, else the end.
    fn add(&mut self, count: u32) -> Range<u32> {
        let start = match self.free.iter().position(|f| f.end - f.start >= count) {
            Some(i) => {
                let start = self.free[i].start;
                self.free[i].start += count;
                if self.free[i].is_empty() {
                    self.free.remove(i);
                }
                start
            }
            None => {
                self.len += count;
                self.len - count
            }
        };
        start..start + count
    }

    /// Frees `rows`, joined with the free runs on either side.
    fn remove(&mut self, rows: Range<u32>) {
        if rows.is_empty() {
            return;
        }
        let mut joined = rows;
        self.free.retain(|f| {
            let touches = f.end == joined.start || f.start == joined.end;
            if touches {
                joined = joined.start.min(f.start)..joined.end.max(f.end);
            }
            !touches
        });
        if joined.end == self.len {
            // The next hierarchy can extend this run even if it is larger than the removed one.
            self.len = joined.start;
        } else {
            self.free.push(joined);
        }
    }
}

/// Rows of one kind for every mesh, each mesh's in one run.
struct Rows<T> {
    rows: Vec<T>,
    runs: Runs,
    buffer: wgpu::Buffer,
    label: &'static str,
}

impl<T: Pod> Rows<T> {
    fn buffer(device: &wgpu::Device, label: &str, rows: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (rows.max(1) * size_of::<T>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self {
            rows: Vec::new(),
            runs: Runs::default(),
            buffer: Self::buffer(device, label, 1),
            label,
        }
    }

    /// Places and uploads `rows`. Returns where they are, and whether the buffer was replaced
    /// by a larger one, and how many bytes the queue wrote.
    fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rows: &[T],
    ) -> (Range<u32>, bool, u64) {
        let at = self.runs.add(rows.len() as u32);
        self.rows.resize(self.runs.len as usize, T::zeroed());
        self.rows[at.start as usize..at.end as usize].copy_from_slice(rows);
        let grown = size_of_val(self.rows.as_slice()) as u64 > self.buffer.size();
        let (offset, upload) = if grown {
            let capacity = self.rows.len().next_power_of_two();
            self.buffer = Self::buffer(device, self.label, capacity);
            (0, self.rows.as_slice())
        } else {
            (u64::from(at.start) * size_of::<T>() as u64, rows)
        };
        let bytes = bytemuck::cast_slice(upload);
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, offset, bytes);
        }
        (at, grown, bytes.len() as u64)
    }
}

/// The group and cluster tables of every cluster mesh in a world.
pub(crate) struct CutTables {
    groups: Rows<GroupRow>,
    clusters: Rows<ClusterRow>,
    /// Counts the buffers' replacements, so a viewport knows when to bind them again.
    generation: u64,
}

impl CutTables {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            groups: Rows::new(device, "cluster groups"),
            clusters: Rows::new(device, "clusters"),
            generation: 0,
        }
    }

    /// Uploads a hierarchy's rows. Returns where they are and the bytes written.
    pub(crate) fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        table: &ClusterTable,
    ) -> (TableRows, u64) {
        let (groups, clusters) = table.gpu_rows();
        let (groups, grown_groups, group_bytes) = self.groups.add(device, queue, &groups);
        let (clusters, grown_clusters, cluster_bytes) = self.clusters.add(device, queue, &clusters);
        self.generation += u64::from(grown_groups || grown_clusters);
        (TableRows { groups, clusters }, group_bytes + cluster_bytes)
    }

    /// Frees a removed mesh's rows for the next one.
    pub(crate) fn remove(&mut self, rows: &TableRows) {
        self.groups.runs.remove(rows.groups.clone());
        self.clusters.runs.remove(rows.clusters.clone());
    }

    pub(crate) fn groups(&self) -> &wgpu::Buffer {
        &self.groups.buffer
    }

    pub(crate) fn clusters(&self) -> &wgpu::Buffer {
        &self.clusters.buffer
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::Runs;

    #[test]
    fn coalescing_the_tail_keeps_live_and_interior_runs_in_place() {
        let mut runs = Runs::default();
        let [first, hole, middle, left, right] = std::array::from_fn(|_| runs.add(3));
        runs.remove(hole.clone());
        runs.remove(left);
        runs.remove(right);
        assert_eq!(runs.add(7), middle.end..middle.end + 7);
        assert_eq!(runs.add(3), hole);
        assert_eq!(first, 0..3);
    }

    #[test]
    fn a_removed_run_is_reused_and_joins_its_neighbours() {
        let mut runs = Runs::default();
        let (a, b, c) = (runs.add(4), runs.add(4), runs.add(4));
        assert_eq!((a.clone(), b.clone(), c.clone()), (0..4, 4..8, 8..12));
        runs.remove(b);
        // A smaller mesh takes the start of the gap, a larger one the end of the table.
        assert_eq!(runs.add(3), 4..7);
        assert_eq!(runs.add(2), 12..14);
        // Neighbouring gaps join into one a larger mesh fits.
        runs.remove(a);
        runs.remove(4..7);
        assert_eq!((runs.free.len(), runs.free[0].clone()), (1, 0..8));
        assert_eq!(runs.add(8), 0..8);
        assert!(runs.free.is_empty());
    }
}
