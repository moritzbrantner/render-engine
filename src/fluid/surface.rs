//! [`LiquidSurface`]: droplets in, meshes of a [`World`] out, a chunk at a time.

use super::Blob;
use super::field::{CELLS, Drop, Film, Mesher, Patch};
use crate::{
    mesh::MeshData,
    world::{Appearance, Instance, InstanceId, MaterialId, MeshId, ShadowCasting, World},
};
use glam::{IVec3, Mat4, Vec3};
use std::collections::BTreeMap;

/// How a [`LiquidSurface`] draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidSurfaceConfig {
    /// The grid's cell, metres: the finest detail of the surface. About the diameter of the
    /// droplets, or a little less; half of it costs four times the triangles and eight times
    /// the field.
    pub cell: f32,
    /// Seconds of its flight a droplet in the air is drawn out over.
    pub streak: f32,
    /// Longest a droplet is drawn out, over its diameter.
    pub longest: f32,
    /// Most chunks of film already drawn that one update meshes again; the ones left longest go
    /// first, the others keep their mesh until their turn. Liquid in the air and chunks a film
    /// has just reached are always meshed.
    pub films: u32,
}

impl Default for LiquidSurfaceConfig {
    fn default() -> Self {
        Self {
            cell: 0.035,
            streak: 1.0 / 60.0,
            longest: 2.2,
            films: 32,
        }
    }
}

/// What the last [`LiquidSurface::update`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceWork {
    /// Chunks of the grid with liquid in them, those meshed again, and films that changed but
    /// wait for their turn ([`LiquidSurfaceConfig::films`]).
    pub chunks: u32,
    pub rebuilt: u32,
    pub waiting: u32,
    /// Triangles drawn.
    pub triangles: u32,
}

/// Films first, so that a jet in front of the puddle it feeds is drawn over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Layer {
    Film,
    /// Drops that touch, joined in the grid, and drops on their own. Few and small bodies: they
    /// share a mesh over [`WIDE`] chunks along each axis, for the draws and uploads.
    Air,
}

const WIDE: i32 = 4;

/// A chunk of one layer, by its place in the grid.
type Key = (Layer, [i32; 3]);
/// A droplet, by its index, in a chunk.
type Placed = (Key, u32);

#[derive(Clone, Copy, Debug)]
struct Chunk {
    /// Of all that lies in it, so an unchanged one keeps its mesh.
    signature: u64,
    /// The update it was meshed in.
    meshed: u64,
    /// Not drawn when the liquid in it has no surface there.
    drawn: Option<(MeshId, InstanceId)>,
    triangles: u32,
}

/// The surface of one liquid: the droplets of a simulation joined into one body, films on what
/// they lie on and jets and drops in the air.
///
/// [`update`](Self::update) it with every droplet after each simulation step. The surface is
/// meshed on the CPU in chunks of a sparse grid, each a retained mesh and instance of the
/// [`World`]; a chunk whose droplets rest costs nothing but the comparison. Works on a mirrored
/// world too.
///
/// Its material is a [`WaterMaterial`](crate::material::WaterMaterial) with `vertex_inputs` and
/// `vertex_thickness` on: [`WaterMaterial::liquid`](crate::material::WaterMaterial::liquid).
/// Liquids that look different take a surface each.
pub struct LiquidSurface {
    config: LiquidSurfaceConfig,
    material: MaterialId,
    chunks: BTreeMap<Key, Chunk>,
    mesher: Mesher,
    work: SurfaceWork,
    // Kept for their room.
    drops: Vec<Drop>,
    films: Vec<Film>,
    /// Which droplet lies in which chunk, with [`OUTER`] or [`ALONE`].
    placed: Vec<Placed>,
    patch: Patch,
    updates: u64,
    /// The grid's chunks within one of [`Layer::Air`].
    inner: Vec<Placed>,
}

/// In [`LiquidSurface::placed`]: a film that weighs in there, but whose own top lies in no cell of
/// the chunk. A chunk with none but these has no surface.
const OUTER: u32 = 1 << 31;
/// A drop that touches no other.
const ALONE: u32 = 1 << 31;

impl LiquidSurface {
    /// An empty surface drawn with `material`.
    ///
    /// # Panics
    ///
    /// On a cell that is no positive length.
    pub fn new(material: MaterialId, config: LiquidSurfaceConfig) -> Self {
        assert!(
            config.cell.is_finite() && config.cell > 0.0,
            "a liquid surface's cell must be a positive length"
        );
        Self {
            config,
            material,
            chunks: BTreeMap::new(),
            mesher: Mesher::new(config.cell),
            work: SurfaceWork::default(),
            drops: Vec::new(),
            films: Vec::new(),
            placed: Vec::new(),
            patch: Patch::default(),
            updates: 0,
            inner: Vec::new(),
        }
    }

    pub fn work(&self) -> SurfaceWork {
        self.work
    }

    /// Draws the liquid as `blobs` have it now, in place of what it drew before. Droplets with a
    /// position or size that is no number are left out.
    pub fn update(&mut self, world: &mut World, blobs: &[Blob]) {
        self.read(blobs);
        self.place();
        self.placed.sort_unstable();
        // Films without `OUTER` sort first.
        let mut chunk = (None, false);
        self.placed.retain(|&(key, index)| {
            if chunk.0 != Some(key) {
                chunk = (Some(key), key.0 != Layer::Film || index & OUTER == 0);
            }
            chunk.1
        });
        let placed = std::mem::take(&mut self.placed);
        self.work = SurfaceWork::default();
        self.updates += 1;
        // Chunks the liquid left.
        let mut held = placed.iter().map(|p| p.0).peekable();
        self.chunks.retain(|key, chunk| {
            while held.peek().is_some_and(|k| k < key) {
                held.next();
            }
            let stays = held.peek() == Some(key);
            if !stays {
                drop_mesh(world, chunk);
            }
            stays
        });
        // Films that changed, by the update they were meshed in.
        let mut stale: Vec<(u64, u64, &[Placed])> = Vec::new();
        for members in placed.chunk_by(|a, b| a.0 == b.0) {
            let key = members[0].0;
            let signature = self.signature(members);
            self.work.chunks += 1;
            match self.chunks.get(&key) {
                Some(chunk) if chunk.signature == signature => {}
                Some(chunk) if key.0 == Layer::Film => {
                    stale.push((chunk.meshed, signature, members));
                }
                _ => self.mesh(world, members, signature),
            }
        }
        stale.sort_unstable_by_key(|s| (s.0, s.2[0].0));
        let now = stale.len().min(self.config.films as usize);
        for &(_, signature, members) in &stale[..now] {
            self.mesh(world, members, signature);
        }
        self.work.waiting = (stale.len() - now) as u32;
        self.work.triangles = self.chunks.values().map(|c| c.triangles).sum();
        self.placed = placed;
    }

    /// Takes everything it drew out of the world.
    pub fn clear(&mut self, world: &mut World) {
        for chunk in self.chunks.values_mut() {
            drop_mesh(world, chunk);
        }
        self.chunks.clear();
        self.work = SurfaceWork::default();
    }

    /// Sorts the droplets into drops and films, on a raster fine enough not to be seen: what
    /// creeps by less costs no new mesh.
    fn read(&mut self, blobs: &[Blob]) {
        let cell = self.config.cell;
        let step = cell / 32.0;
        let snap = |v: Vec3| (v / step).round() * step;
        self.drops.clear();
        self.films.clear();
        for b in blobs {
            let sound = b.position.is_finite() && b.velocity.is_finite() && b.radius.is_finite();
            if !sound || b.radius <= 0.0 {
                continue;
            }
            let foam = (b.foam.clamp(0.0, 1.0) * 32.0).round() / 32.0;
            match b.lying {
                Some(l) => {
                    let sound = l.point.is_finite() && l.depth.is_finite();
                    let Some(normal) = l.normal.try_normalize().filter(|_| sound) else {
                        continue;
                    };
                    let depth = ((l.depth / step).round() * step).max(0.25 * step);
                    // Droplets of this volume standing this deep are √(volume / depth) apart.
                    let volume = 4.0 / 3.0 * std::f32::consts::PI * b.radius.powi(3);
                    let apart = (volume / l.depth.max(0.05 * cell)).sqrt();
                    // Along a wall the foot of the droplet, not a point somewhere on the wall.
                    let point = b.position - normal * (b.position - l.point).dot(normal);
                    self.films.push(Film {
                        point: snap(point),
                        normal: (normal * 256.0).round().normalize_or(normal),
                        depth,
                        reach: (((1.6 * apart) / step).round() * step)
                            .clamp(1.5 * cell, 12.0 * cell),
                        foam,
                    });
                }
                None => {
                    let speed = b.velocity.length();
                    let stretch = 1.0 + speed * self.config.streak / (2.0 * b.radius);
                    self.drops.push(Drop {
                        centre: snap(b.position),
                        radius: b.radius,
                        along: b.velocity.try_normalize().unwrap_or(Vec3::Y),
                        stretch: stretch.clamp(1.0, self.config.longest.max(1.0)),
                        foam,
                    });
                }
            }
        }
    }

    /// Lists every droplet under every chunk whose nodes it weighs in at.
    fn place(&mut self) {
        let cell = self.config.cell;
        self.placed.clear();
        for (i, f) in self.films.iter().enumerate() {
            // Its top, from the floor up to its depth, and the cells whose quads reach there.
            let flat = f.extent(0.0) - f.normal.abs() * f.depth;
            let (a, b) = (f.point, f.point + f.normal * f.depth);
            let first = ((a.min(b) - flat) / cell).floor().as_ivec3();
            let last = ((a.max(b) + flat) / cell).floor().as_ivec3() + IVec3::ONE;
            let n = IVec3::splat(CELLS);
            let (first, last) = (first.div_euclid(n), last.div_euclid(n));
            let from = self.placed.len();
            let place = (Layer::Film, i as u32);
            spread(&mut self.placed, place, (f.point, f.extent(cell)), cell, 1);
            for (key, index) in &mut self.placed[from..] {
                let at = IVec3::from_array(key.1);
                if at.cmplt(first).any() || at.cmpgt(last).any() {
                    *index |= OUTER;
                }
            }
        }
        // Drops by the coarse cell they are in, to find those that touch.
        let widest = self.drops.iter().map(|d| d.radius).fold(0.0, f32::max);
        let size = (3.2 * widest * self.config.longest.max(1.0)).max(cell);
        let room = |d: &Drop| (d.centre / size).floor().as_ivec3();
        let mut rooms: Vec<([i32; 3], u32)> = (self.drops.iter().enumerate())
            .map(|(i, d)| (room(d).to_array(), i as u32))
            .collect();
        rooms.sort_unstable();
        for (i, d) in self.drops.iter().enumerate() {
            let here = room(d);
            let touches = (0..27).any(|k| {
                let at = here + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
                let from = rooms.partition_point(|r| r.0 < at.to_array());
                (rooms[from..].iter().take_while(|r| r.0 == at.to_array())).any(|&(_, j)| {
                    let other = &self.drops[j as usize];
                    let reach = 0.8 * (d.radius * d.stretch + other.radius * other.stretch) * 2.0;
                    j as usize != i && d.centre.distance_squared(other.centre) < reach * reach
                })
            });
            let index = i as u32 | if touches { 0 } else { ALONE };
            if touches {
                let kernel = (d.centre, d.extent(cell));
                let place = (Layer::Air, index);
                spread(&mut self.placed, place, kernel, cell, WIDE);
            } else {
                // Drawn whole by the chunk its centre is in.
                let at = (d.centre / (cell * (CELLS * WIDE) as f32)).floor();
                (self.placed).push(((Layer::Air, at.as_ivec3().to_array()), index));
            }
        }
    }

    fn signature(&self, members: &[Placed]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut eat = |values: [f32; 3]| {
            for v in values {
                hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3);
                hash ^= hash >> 29;
            }
        };
        for &((layer, _), index) in members {
            let i = (index & !(OUTER | ALONE)) as usize;
            match layer {
                Layer::Film => {
                    let f = &self.films[i];
                    eat(f.point.to_array());
                    eat(f.normal.to_array());
                    eat([f.depth, f.reach, f.foam]);
                }
                Layer::Air => {
                    let d = &self.drops[i];
                    eat(d.centre.to_array());
                    eat((d.along * d.stretch).to_array());
                    eat([d.radius, d.foam, (index & ALONE != 0) as u8 as f32]);
                }
            }
        }
        hash
    }

    fn mesh(&mut self, world: &mut World, members: &[Placed], signature: u64) {
        let key = members[0].0;
        self.work.rebuilt += 1;
        let (layer, at) = (key.0, IVec3::from_array(key.1));
        self.patch.clear();
        let origin;
        match layer {
            Layer::Film => {
                let films = || (members.iter()).map(|&(_, i)| &self.films[(i & !OUTER) as usize]);
                // Water surfaces draw from back to front by their origin: with its origin in
                // what it lies on, a film draws before the liquid in front of it.
                let size = CELLS as f32 * self.config.cell;
                let out: Vec3 = films().map(|f| f.normal).sum();
                origin = (at.as_vec3() + 0.5) * size - out.normalize_or_zero() * size;
                self.mesher.films(at, films(), origin, &mut self.patch);
            }
            Layer::Air => {
                // Among the drops, not somewhere in a chunk metres wide.
                let drop = |i: u32| &self.drops[(i & !ALONE) as usize];
                let sum: Vec3 = members.iter().map(|&(_, i)| drop(i).centre).sum();
                origin = sum / members.len() as f32;
                let cell = self.config.cell;
                self.inner.clear();
                for &(_, i) in members {
                    if i & ALONE != 0 {
                        self.patch.drop(drop(i), origin);
                    } else {
                        let kernel = (drop(i).centre, drop(i).extent(cell));
                        spread(&mut self.inner, (layer, i), kernel, cell, 1);
                    }
                }
                let own = |c: [i32; 3]| IVec3::from_array(c).div_euclid(IVec3::splat(WIDE)) == at;
                self.inner.retain(|((_, chunk), _)| own(*chunk));
                self.inner.sort_unstable();
                for chunk in self.inner.chunk_by(|a, b| a.0 == b.0) {
                    let drops = chunk.iter().map(|&(_, i)| drop(i));
                    let at = IVec3::from_array(chunk[0].0.1);
                    (self.mesher).drops(at, drops, origin, &mut self.patch);
                }
            }
        }
        let triangles = self.patch.indices.len() as u32 / 3;
        let mut chunk = Chunk {
            signature,
            meshed: self.updates,
            drawn: self.chunks.get(&key).and_then(|c| c.drawn),
            triangles,
        };
        if triangles == 0 {
            drop_mesh(world, &mut chunk);
            self.chunks.insert(key, chunk);
            return;
        }
        let patch = &mut self.patch;
        let mesh = MeshData {
            positions: std::mem::take(&mut patch.positions),
            normals: std::mem::take(&mut patch.normals),
            colors: std::mem::take(&mut patch.colors),
            indices: std::mem::take(&mut patch.indices),
            ..MeshData::default()
        };
        let instance = |mesh| Instance {
            mesh,
            material: self.material,
            world_from_local: Mat4::from_translation(origin),
            skin: None,
            shadow: ShadowCasting::NONE,
            appearance: Appearance::default(),
            previous_world_from_local: None,
        };
        match chunk.drawn {
            Some((id, placed)) => {
                world.set_mesh(id, &mesh);
                world.set_instance(placed, instance(id));
            }
            None => {
                let id = world.add_mesh(&mesh);
                chunk.drawn = Some((id, world.add_instance(instance(id))));
            }
        }
        // Give the room back.
        *patch = Patch {
            positions: mesh.positions,
            normals: mesh.normals,
            colors: mesh.colors,
            indices: mesh.indices,
        };
        self.chunks.insert(key, chunk);
    }
}

/// Lists a droplet under every chunk, `wide` of the grid's along each axis, with a node within
/// `extent` of `centre`.
fn spread(
    placed: &mut Vec<Placed>,
    (layer, index): (Layer, u32),
    (centre, extent): (Vec3, Vec3),
    cell: f32,
    wide: i32,
) {
    // A chunk holds `CELLS + 2` nodes, from the one before its first cell.
    let lo = ((centre - extent) / cell).ceil().as_ivec3();
    let hi = ((centre + extent) / cell).floor().as_ivec3();
    let n = IVec3::splat(CELLS * wide);
    let from = (lo - IVec3::ONE).div_euclid(n);
    let to = (hi + IVec3::ONE).div_euclid(n);
    for z in from.z..=to.z {
        for y in from.y..=to.y {
            for x in from.x..=to.x {
                placed.push(((layer, [x, y, z]), index));
            }
        }
    }
}

fn drop_mesh(world: &mut World, chunk: &mut Chunk) {
    if let Some((mesh, instance)) = chunk.drawn.take() {
        world.remove_instance(instance);
        world.remove_mesh(mesh);
    }
}

#[cfg(test)]
mod tests {
    use super::super::Lying;
    use super::*;
    use crate::material::WaterMaterial;

    /// No chunk left out has a surface: as many triangles as from every chunk around.
    #[test]
    fn chunks_left_out_have_no_surface() {
        for (normal, lift) in [
            (Vec3::Y, 0.0),
            (Vec3::Y, 0.55),
            (Vec3::Y, 0.565),
            (-Vec3::Y, 0.0),
            (Vec3::X, 0.0),
            (Vec3::new(0.4, 1.0, -0.3).normalize(), 0.1),
        ] {
            let (u, w) = normal.any_orthonormal_pair();
            let blobs: Vec<Blob> = (0..100)
                .map(|i| {
                    let at = u * (0.11 * (i % 10) as f32 - 0.5) + w * (0.11 * (i / 10) as f32);
                    let point = at + Vec3::Y * lift;
                    Blob {
                        position: point + normal * 0.031,
                        radius: 0.031,
                        velocity: Vec3::ZERO,
                        lying: Some(Lying {
                            point,
                            normal,
                            depth: 0.01,
                        }),
                        foam: 0.0,
                    }
                })
                .collect();
            let mut world = World::mirrored();
            let material = world.add_water_material(&WaterMaterial::liquid());
            let mut surface = LiquidSurface::new(material, LiquidSurfaceConfig::default());
            surface.update(&mut world, &blobs);
            let mut patch = Patch::default();
            let mut chunks = 0;
            for i in 0..512 {
                let at = IVec3::new(i % 8, i / 8 % 8, i / 64) - 4;
                let films = surface.films.iter();
                surface.mesher.films(at, films, Vec3::ZERO, &mut patch);
                chunks += 1;
            }
            assert!(surface.work().chunks < chunks / 8);
            assert_eq!(
                surface.work().triangles as usize,
                patch.indices.len() / 3,
                "{normal} {lift}"
            );
            assert!(surface.work().triangles > 1000);
        }
    }
}
