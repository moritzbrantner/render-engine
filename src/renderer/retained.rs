//! A viewport's copy of its world's retained instances (render-engine#95; Bevy's retained
//! render world, where a mesh entity's render data persists and only changed entities are
//! extracted again).
//!
//! The instance buffer's first rows mirror the world's instance slots, one row per slot. Each
//! `prepare` derives again only the slots edited since the last one (and those whose mesh or
//! material changed). Static instances are culled by grid cell
//! (#183), the others one by one: blended instances are ordered by depth and skinned ones posed
//! every frame, as on the listed path. Every structure here changes by the edited instances
//! alone: an added, removed or moved instance joins or leaves its cell, its draw and its list,
//! and nothing is re-sorted whole. Only after many edits is the grid rebuilt, to tighten the
//! cells' bounds, which edits only grow.

use super::{
    gpu::InstanceData,
    grid::{Caster, Grid, Member, NO_CELL},
    prepare::{derive_instance, group_order},
    viewport::{DrawKey, Growable, Phase, PrepareWork},
};
use crate::{
    cull::Obb,
    world::{MaterialId, MeshId, ShadowCasting, World},
};
use bytemuck::Zeroable;
use std::collections::HashMap;

/// Whether an instance belongs in a grid cell: static (its box changes only when it is edited)
/// and in a draw sorted by pipeline, material and mesh. Skinned instances are boxed and blended
/// ones sorted each frame; one with a shadow proxy casts in another draw than its own.
fn gridded(key: &DrawKey, shadow: &ShadowCasting) -> bool {
    !key.vertex.skinned() && !key.phase.sorted() && !shadow.has_proxy() && !key.virtual_mesh
}

/// How an instance with `key` casts: as it asks, except water, which never casts (#200).
pub(super) fn casting(key: &DrawKey, shadow: ShadowCasting) -> ShadowCasting {
    if key.phase == Phase::Water {
        ShadowCasting::NONE
    } else {
        shadow
    }
}

fn caster(radius: f32, shadow: &ShadowCasting) -> Caster {
    Caster {
        radius,
        cascades: shadow.cascades(),
        local: shadow.casts,
    }
}

/// Bridge small clean gaps to reduce queue writes without uploading a whole sparse world.
const MERGE_GAP: usize = 16;

/// The grid is rebuilt tight once this many instances left a cell since it was last built,
/// beyond half of those in cells: a removed or moved instance leaves its cell's bounds as
/// large as they were, which only costs straddled cells, never a wrong result.
const CHURN_SLACK: usize = 1024;

/// One draw (pipeline, material and mesh) of the retained instances in grid cells.
#[derive(Clone, Copy, Debug)]
pub(super) struct RetainedDraw {
    /// Its first instance's key.
    pub(super) key: DrawKey,
    /// Its instances, over every cell; a draw whose instances all left stays, empty, until
    /// the grid is rebuilt.
    pub(super) count: u32,
}

#[derive(Default)]
pub(super) struct RetainedInstances {
    /// The world (its id) and its tick this copy was derived at; `None` before the first sync.
    synced: Option<(u64, u64)>,
    /// Under temporal anti-aliasing (#356): the slots whose instance moved since the moves were
    /// last taken, each with the matrix it had (as its row held it). Only the same instance
    /// moves (#398): a slot's new occupant (another generation) is born where it stands, and
    /// an edit of its mesh or material alone moves nothing.
    moves: Option<Vec<(u32, glam::Mat4)>>,
    /// Per slot: the instance's key (`view_z` unset), `None` for an empty slot.
    keys: Vec<Option<DrawKey>>,
    /// Per slot: the generation of the instance its row was derived from (#398).
    generations: Vec<u32>,
    /// Per slot: the instance's row as written to the GPU (zeroed for an empty slot, so the
    /// GPU culling pass skips it).
    pub(super) data: Vec<InstanceData>,
    /// Per slot: the instance's box (skinned instances: boxed each frame).
    pub(super) obbs: Vec<Obb>,
    /// Per slot: the box's half diagonal (`Obb::radius`), for `SunShadows::min_caster_texels`.
    pub(super) radii: Vec<f32>,
    /// Per slot: how the instance casts shadows.
    pub(super) shadows: Vec<ShadowCasting>,
    /// Per slot: its grid cell ([`NO_CELL`] for none), its position among the cell's members
    /// and its draw in `draws`.
    cells: Vec<u32>,
    positions: Vec<u32>,
    slot_draws: Vec<u32>,
    /// The static instances by cell, each with its draw in `draws`.
    pub(super) grid: Grid,
    /// The draws of the instances in `grid`, by id (a member's `draw`), as they were added.
    pub(super) draws: Vec<RetainedDraw>,
    /// The draws' ids in draw order.
    pub(super) draw_order: Vec<u32>,
    draw_ids: HashMap<(Phase, usize, MaterialId, MeshId), u32>,
    /// The other opaque and alpha-masked instances' keys (skinned or large), in draw order.
    pub(super) loose: Vec<DrawKey>,
    /// Blended instances' slots, ordered by depth each frame.
    pub(super) blended: Vec<u32>,
    /// Skinned instances' slots, posed and boxed each frame.
    pub(super) skinned: Vec<u32>,
    /// Water instances' slots, whose planes the water reflections choose from (#271).
    pub(super) water: Vec<u32>,
    /// Instances that left a cell since the grid was built.
    churn: usize,
    /// Instances placed in a cell, draw or list since `take_regrouped`.
    regrouped: u32,
    /// Slots whose GPU row is stale.
    pub(super) dirty: Vec<u32>,
    /// Every row is stale (another world, or a new instance buffer).
    all_dirty: bool,
}

/// Pack disjoint edits into one mapped-at-creation transfer. On browser WebGPU
/// even one large queue.writeBuffer can block on IPC (#586). Keep the original
/// destination ranges, including any clean gaps too wide to bridge.
#[derive(Default)]
struct InstanceTransfer {
    bytes: Vec<u8>,
    copies: Vec<(u64, u64)>,
}

impl InstanceTransfer {
    fn push(&mut self, offset: u64, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
        self.copies.push((offset, bytes.len() as u64));
    }

    fn submit(&self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::Buffer) {
        use wgpu::util::DeviceExt;
        let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("instance edits"),
            contents: &self.bytes,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut source = 0;
        for &(destination, size) in &self.copies {
            encoder.copy_buffer_to_buffer(&staging, source, target, destination, size);
            source += size;
        }
        queue.submit([encoder.finish()]);
    }
}

impl RetainedInstances {
    /// Rows of the instance buffer the retained instances take: one per world slot.
    pub(super) fn rows(&self) -> u32 {
        self.keys.len() as u32
    }

    /// A live slot's key.
    pub(super) fn key(&self, slot: u32) -> DrawKey {
        self.keys[slot as usize].expect("a live slot")
    }

    /// Retained instances drawn.
    pub(super) fn count(&self) -> u32 {
        (self.grid.len() + self.loose.len() + self.blended.len()) as u32
    }

    /// Instances placed in a cell, draw or list since the last call: the added ones, those
    /// that changed cell or draw, and all of them when the grid was rebuilt.
    pub(super) fn take_regrouped(&mut self) -> u32 {
        std::mem::take(&mut self.regrouped)
    }

    /// Derives what the world changed since the last sync.
    /// Records the slots whose model matrix changes from now on (`true`), or stops (#356).
    pub(super) fn track_moves(&mut self, on: bool) {
        if on != self.moves.is_some() {
            self.moves = on.then(Vec::new);
        }
    }

    /// The slots that moved since the last call, each with its model matrix before.
    pub(super) fn take_moves(&mut self) -> Vec<(u32, glam::Mat4)> {
        self.moves.as_mut().map(std::mem::take).unwrap_or_default()
    }

    pub(super) fn sync(&mut self, world: &World, work: &mut PrepareWork) {
        let since = match self.synced {
            Some((id, tick)) if id == world.id() => {
                if tick == world.tick() {
                    return;
                }
                tick
            }
            _ => {
                // A new world: nothing moved from where it was.
                let moves = self.moves.take().map(|_| Vec::new());
                *self = Self {
                    all_dirty: true,
                    moves,
                    ..Self::default()
                };
                0
            }
        };
        let slots = world.instance_slot_count();
        self.keys.resize(slots, None);
        self.generations.resize(slots, 0);
        self.data.resize(slots, InstanceData::zeroed());
        self.obbs.resize(slots, Obb::default());
        self.radii.resize(slots, 0.0);
        self.shadows.resize(slots, ShadowCasting::ALL);
        self.cells.resize(slots, NO_CELL);
        self.positions.resize(slots, 0);
        self.slot_draws.resize(slots, 0);
        let start = self.dirty.len();
        if let Some(recent) = world.recent_instance_slots(since) {
            self.dirty.extend(recent);
            // Match a full scan's slot order even after removal, reuse or repeated edits.
            self.dirty[start..].sort_unstable();
            work.retained_slots_examined += (self.dirty.len() - start) as u32;
        } else {
            // First sync, a mesh/material edit, or a viewport behind the journal.
            let content = world.content_tick() > since;
            for slot in 0..slots as u32 {
                let (instance, tick) = world.instance_slot(slot);
                let edited = tick > since;
                let stale = edited
                    || instance.is_some_and(|(i, _)| {
                        content
                            && (world.mesh(i.mesh).changed > since
                                || world.material(i.material).changed > since)
                    });
                if stale {
                    self.dirty.push(slot);
                }
            }
            work.retained_slots_examined += slots as u32;
        }
        for i in start..self.dirty.len() {
            let slot = self.dirty[i];
            if i > start && slot == self.dirty[i - 1] {
                continue;
            }
            let (instance, tick) = world.instance_slot(slot);
            let edited = tick > since;
            let old = self.keys[slot as usize];
            match instance {
                None => {
                    self.leave(slot);
                    self.keys[slot as usize] = None;
                    self.data[slot as usize] = InstanceData::zeroed();
                }
                Some((i, generation)) => {
                    // Skinned instances get their joints and box each frame.
                    let (key, obb, data) = derive_instance(world, i, slot, None);
                    let radius = obb.radius();
                    let cell = if gridded(&key, &i.shadow) {
                        // Grows the cell it belongs in (creating it).
                        self.grid.insert(&obb, caster(radius, &i.shadow))
                    } else {
                        NO_CELL
                    };
                    // The same instance (#398), edited, that moved (#356).
                    let same = old.is_some() && self.generations[slot as usize] == generation;
                    let before = self.data[slot as usize].world_from_local;
                    if let Some(moves) = &mut self.moves
                        && same
                        && edited
                        && before != data.world_from_local
                    {
                        moves.push((slot, before));
                    }
                    self.generations[slot as usize] = generation;
                    // `loose` holds copies of its keys: one whose mesh lost its cluster
                    // hierarchy (`set_mesh`) is listed again.
                    let stays = old
                        .is_some_and(|a| a.same_draw(&key) && a.virtual_mesh == key.virtual_mesh)
                        && cell == self.cells[slot as usize];
                    if !stays {
                        self.leave(slot);
                    }
                    self.keys[slot as usize] = Some(key);
                    self.obbs[slot as usize] = obb;
                    self.radii[slot as usize] = radius;
                    self.shadows[slot as usize] = casting(&key, i.shadow);
                    self.data[slot as usize] = data;
                    if !stays {
                        self.join(slot, cell);
                    }
                }
            }
        }
        self.synced = Some((world.id(), world.tick()));
        if self.churn > self.grid.len() / 2 + CHURN_SLACK {
            self.rebuild();
        }
    }

    /// Takes a live slot out of its cell, draw and lists (nothing for an empty slot).
    fn leave(&mut self, slot: u32) {
        let s = slot as usize;
        let Some(key) = self.keys[s] else { return };
        let cell = self.cells[s];
        if cell != NO_CELL {
            if let Some(moved) = self.grid.remove(cell, self.positions[s]) {
                self.positions[moved.slot as usize] = self.positions[s];
            }
            self.draws[self.slot_draws[s] as usize].count -= 1;
            self.cells[s] = NO_CELL;
            self.churn += 1;
        } else if key.phase.sorted() {
            self.blended.retain(|&b| b != slot);
        } else {
            let at = self
                .loose
                .binary_search_by(|k| k.draw_order(&key))
                .expect("a loose key is listed");
            self.loose.remove(at);
        }
        if key.vertex.skinned() {
            self.skinned.retain(|&b| b != slot);
        }
        if key.phase == Phase::Water {
            self.water.retain(|&b| b != slot);
        }
    }

    /// Puts a live slot (its key set) into `cell` (as `Grid::insert` returned it, or
    /// [`NO_CELL`]), its draw and its lists.
    fn join(&mut self, slot: u32, cell: u32) {
        let key = self.key(slot);
        self.regrouped += 1;
        if cell != NO_CELL {
            self.join_cell(slot, cell, &key);
        } else if !key.phase.sorted() {
            let at = self.loose.partition_point(|k| k.draw_order(&key).is_lt());
            self.loose.insert(at, key);
        }
        self.list_pass_slot(slot, &key);
    }

    fn join_cell(&mut self, slot: u32, cell: u32, key: &DrawKey) {
        let s = slot as usize;
        let draw = self.draw_id(key);
        self.draws[draw as usize].count += 1;
        self.cells[s] = cell;
        self.slot_draws[s] = draw;
        self.positions[s] = self.grid.push(cell, Member { draw, slot });
    }

    /// Adds the slot to the blending, skinning and water lists it participates in.
    /// These lists follow slot order after a rebuild.
    fn list_pass_slot(&mut self, slot: u32, key: &DrawKey) -> bool {
        let blended = key.phase.sorted();
        let skinned = key.vertex.skinned();
        let water = key.phase == Phase::Water;
        if blended {
            self.blended.push(slot);
        }
        if skinned {
            self.skinned.push(slot);
        }
        if water {
            self.water.push(slot);
        }
        blended || skinned || water
    }

    /// The id of `key`'s draw among those in cells, added in draw order when new.
    fn draw_id(&mut self, key: &DrawKey) -> u32 {
        let group = (key.phase, key.face, key.material, key.mesh);
        if let Some(&id) = self.draw_ids.get(&group) {
            // `set_mesh` may have changed the mesh's vertex streams since the draw was added;
            // every instance of the mesh is derived again in the same sync, so the draw's
            // pipelines follow the first of them to come back.
            self.draws[id as usize].key.vertex = key.vertex;
            return id;
        }
        let id = self.draws.len() as u32;
        self.draws.push(RetainedDraw {
            key: *key,
            count: 0,
        });
        self.draw_ids.insert(group, id);
        let draws = &self.draws;
        let at = self
            .draw_order
            .partition_point(|&d| group_order(&draws[d as usize].key, key).is_lt());
        self.draw_order.insert(at, id);
        id
    }

    /// Tightens the grid and drops empty draws. The loose draw list is already up to
    /// date and sorted; it does not depend on the grid's cell or draw IDs.
    fn rebuild(&mut self) {
        self.grid.clear();
        self.draws.clear();
        self.draw_order.clear();
        self.draw_ids.clear();
        let rebuild_pass_lists =
            !(self.blended.is_empty() && self.skinned.is_empty() && self.water.is_empty());
        self.blended.clear();
        self.skinned.clear();
        self.water.clear();
        self.churn = 0;
        for i in 0..self.cells.len() {
            // sync has already moved edited boxes to their current cell or loose draw.
            // Rebuilding tightens cell bounds and renumbers cells; membership stays valid.
            let in_grid = self.cells[i] != NO_CELL;
            if !in_grid && !rebuild_pass_lists {
                continue;
            }
            let Some(key) = self.keys[i] else { continue };
            let slot = i as u32;
            if in_grid {
                let caster = caster(self.radii[i], &self.shadows[i]);
                let cell = self.grid.insert(&self.obbs[i], caster);
                self.join_cell(slot, cell, &key);
            }
            let listed = rebuild_pass_lists && self.list_pass_slot(slot, &key);
            self.regrouped += u32::from(in_grid || listed);
        }
    }

    /// Sets a row's GPU culling row (`flags.w`), marking it stale when it changes.
    pub(super) fn set_gpu_row(&mut self, slot: u32, row_plus_one: u32) {
        let flags = &mut self.data[slot as usize].flags;
        if flags.w != row_plus_one {
            flags.w = row_plus_one;
            self.dirty.push(slot);
        }
    }

    /// Batches adjacent dirty rows, including the listed tail. Wide clean gaps stay on the GPU.
    pub(super) fn upload(
        &mut self,
        buffer: &Growable,
        replaced: bool,
        listed: &[InstanceData],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        work: &mut PrepareWork,
    ) -> u32 {
        // A handful of edits costs less as direct writes. Only stage substantial
        // changes, keeping native frames and static views allocation-free.
        let stage = cfg!(target_arch = "wasm32")
            && (self.dirty.len() + listed.len()) * size_of::<InstanceData>() >= 8192;
        let mut transfer = InstanceTransfer::default();
        let mut write = |start: usize, rows: &[InstanceData]| {
            let bytes: &[u8] = bytemuck::cast_slice(rows);
            let offset = (start * size_of::<InstanceData>()) as u64;
            if stage {
                transfer.push(offset, bytes);
            } else {
                queue.write_buffer(&buffer.buffer, offset, bytes);
            }
            work.upload_bytes += bytes.len() as u64;
            work.instance_uploads += 1;
        };
        let retained_len = self.data.len();
        let mut last: Option<std::ops::Range<usize>> = None;
        let written = if std::mem::take(&mut self.all_dirty) || replaced {
            if retained_len > 0 {
                last = Some(0..retained_len);
            }
            retained_len
        } else {
            self.dirty.sort_unstable();
            self.dirty.dedup();
            for &slot in &self.dirty {
                let slot = slot as usize;
                if let Some(run) = &mut last {
                    if slot <= run.end + MERGE_GAP {
                        run.end = slot + 1;
                        continue;
                    }
                    write(run.start, &self.data[run.clone()]);
                }
                last = Some(slot..slot + 1);
            }
            self.dirty.len()
        };
        self.dirty.clear();

        if let Some(run) = last
            .as_ref()
            .filter(|run| !listed.is_empty() && retained_len - run.end <= MERGE_GAP)
        {
            self.data.extend_from_slice(listed);
            write(run.start, &self.data[run.start..]);
            self.data.truncate(retained_len);
        } else {
            if let Some(run) = last {
                write(run.start, &self.data[run]);
            }
            if !listed.is_empty() {
                write(retained_len, listed);
            }
        }
        if !transfer.bytes.is_empty() {
            transfer.submit(device, queue, &buffer.buffer);
            work.allocations += 1;
        }
        written as u32
    }

    /// CPU memory this copy holds.
    pub(super) fn memory(&self) -> u64 {
        (self.keys.capacity() * size_of::<Option<DrawKey>>()
            + self.data.capacity() * size_of::<InstanceData>()
            + self.obbs.capacity() * size_of::<Obb>()
            + self.radii.capacity() * size_of::<f32>()
            + self.shadows.capacity() * size_of::<ShadowCasting>()
            + self.grid.memory() as usize
            + (self.cells.capacity() + self.positions.capacity() + self.slot_draws.capacity())
                * size_of::<u32>()
            + self.draw_order.capacity() * size_of::<u32>()
            + self.draw_ids.capacity() * (size_of::<(Phase, usize, MaterialId, MeshId)>() + 4)
            + self.draws.capacity() * size_of::<RetainedDraw>()
            + self.loose.capacity() * size_of::<DrawKey>()
            + self.blended.capacity() * size_of::<u32>()
            + self.skinned.capacity() * size_of::<u32>()
            + self.water.capacity() * size_of::<u32>()
            + self.dirty.capacity() * size_of::<u32>()) as u64
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn staged_instance_runs_preserve_gaps_and_transfer_order() {
    use wgpu::util::DeviceExt;
    let gpu = crate::headless::Headless::new().unwrap();
    let target = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("instance transfer readback"),
            contents: &[9; 256],
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
    let mut batch = InstanceTransfer::default();
    batch.push(0, &[1; 16]);
    batch.push(128, &[2; 32]);
    batch.push(240, &[3; 16]);
    batch.submit(&gpu.device, &gpu.queue, &target);
    let mut expected = [9; 256];
    expected[..16].fill(1);
    expected[128..160].fill(2);
    expected[240..].fill(3);
    assert_eq!(gpu.read(target.slice(..)).unwrap(), expected);

    let mut next = InstanceTransfer::default();
    next.push(128, &[4; 16]);
    next.submit(&gpu.device, &gpu.queue, &target);
    expected[128..144].fill(4);
    assert_eq!(gpu.read(target.slice(..)).unwrap(), expected);
}
