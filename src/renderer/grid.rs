//! A uniform grid over a world's retained instances, so a view takes or drops whole cells and
//! tests one by one only the instances of the cells it straddles (#183).
//!
//! Every static retained instance (not skinned, not blended, no larger than half a cell from
//! its centre) belongs to the cell its box's centre lies in. A cell lists its instances with
//! their retained draw, and keeps the box around their boxes, the box around their centres and
//! the range of their sizes. Its tests are conservative in the right direction: a cell a view
//! takes holds only instances [`Frustum::intersects`] keeps, a cell it drops only instances it
//! drops, and anything closer than a margin to a plane straddles. So a view keeps exactly the
//! instances it keeps when it tests each one, and a view's work is its cells, the instances it
//! keeps and those in the cells along its edges, not every instance.
//!
//! Members join and leave their cells one by one as instances are added, removed or moved
//! (`RetainedInstances`); a cell's bounds only grow meanwhile, which keeps them conservative,
//! and the grid is rebuilt tight only after about half its members have left a cell.

use crate::cull::{Frustum, Obb};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

/// A cell's edge in metres (measured on the Greyhaven-sized scene of `scale_frame`: 16 m
/// prepared faster than 8 m or 32 m).
pub(super) const CELL: f32 = 16.0;
/// An instance in no cell, tested on its own: skinned, blended, large or listed.
pub(super) const NO_CELL: u32 = u32::MAX;

/// What a view is, for the instances' [`ShadowCasting`](crate::world::ShadowCasting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewKind {
    Camera,
    /// Sun cascade `n`, 0 the nearest.
    Cascade(u32),
    /// A spot map or point-light face.
    Local,
}

/// Where a cell lies against a view, a light's range or a size limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    /// Every instance in it is dropped.
    Out,
    /// Every instance in it is kept.
    In,
    /// Its instances are tested one by one.
    Straddle,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Cell {
    /// The box around its instances' boxes.
    min: Vec3,
    max: Vec3,
    /// The box around its instances' centres.
    centre_min: Vec3,
    centre_max: Vec3,
    /// Its instances' largest extent from their centre in any direction (the sum of the box's
    /// axes, which bounds `Obb`'s support in every direction).
    reach: f32,
    /// The smallest and largest half diagonal among its instances (`Obb::radius`).
    min_radius: f32,
    max_radius: f32,
    /// The fewest and most sun cascades its instances cast into (`ShadowCasting`).
    min_cascades: u8,
    max_cascades: u8,
    /// Whether some or all of its instances cast into spot and point views.
    any_local: bool,
    all_local: bool,
}

/// What a cell keeps of an instance besides its box: its size and the shadow views it casts
/// into.
#[derive(Clone, Copy, Debug)]
pub(super) struct Caster {
    pub(super) radius: f32,
    pub(super) cascades: u8,
    pub(super) local: bool,
}

impl Cell {
    fn new(obb: &Obb, caster: Caster) -> Self {
        let (min, max) = obb.bounds();
        let centre = obb.centre();
        Self {
            min,
            max,
            centre_min: centre,
            centre_max: centre,
            reach: obb.reach(),
            min_radius: caster.radius,
            max_radius: caster.radius,
            min_cascades: caster.cascades,
            max_cascades: caster.cascades,
            any_local: caster.local,
            all_local: caster.local,
        }
    }

    fn grow(&mut self, obb: &Obb, caster: Caster) {
        let (min, max) = obb.bounds();
        let centre = obb.centre();
        self.min = self.min.min(min);
        self.max = self.max.max(max);
        self.centre_min = self.centre_min.min(centre);
        self.centre_max = self.centre_max.max(centre);
        self.reach = self.reach.max(obb.reach());
        self.min_radius = self.min_radius.min(caster.radius);
        self.max_radius = self.max_radius.max(caster.radius);
        self.min_cascades = self.min_cascades.min(caster.cascades);
        self.max_cascades = self.max_cascades.max(caster.cascades);
        self.any_local |= caster.local;
        self.all_local &= caster.local;
    }

    /// Against `frustum`'s half spaces: out when the whole box is behind one plane, in when it
    /// is in front of all, by a margin either way.
    pub(super) fn frustum_side(&self, frustum: &Frustum) -> Side {
        let centre = 0.5 * (self.min + self.max);
        let half = 0.5 * (self.max - self.min);
        let mut inside = true;
        for p in frustum.planes() {
            let n = p.truncate();
            let d = n.dot(centre) + p.w;
            let r = n.abs().dot(half);
            let margin = margin(d.abs() + r);
            if d + r < -margin {
                return Side::Out;
            }
            inside &= d - r > margin;
        }
        if inside { Side::In } else { Side::Straddle }
    }

    /// Against a light's range (`Obb::intersects_sphere`): in when every centre lies inside it,
    /// out when no box can reach it.
    pub(super) fn sphere_side(&self, centre: Vec3, radius: f32) -> Side {
        let nearest = (centre - centre.clamp(self.centre_min, self.centre_max)).length();
        let farthest = (centre - self.centre_min)
            .abs()
            .max((centre - self.centre_max).abs())
            .length();
        let margin = margin(farthest + radius);
        if nearest > radius + self.reach + margin {
            Side::Out
        } else if farthest < radius - margin {
            Side::In
        } else {
            Side::Straddle
        }
    }

    /// Against shadow view `view` (`ShadowCasting`): out when none of its instances casts into
    /// it, in when all do. The camera takes every instance.
    pub(super) fn casting_side(&self, view: ViewKind) -> Side {
        let (none, all) = match view {
            ViewKind::Camera => return Side::In,
            ViewKind::Cascade(c) => (
                u32::from(self.max_cascades) <= c,
                u32::from(self.min_cascades) > c,
            ),
            ViewKind::Local => (!self.any_local, self.all_local),
        };
        if none {
            Side::Out
        } else if all {
            Side::In
        } else {
            Side::Straddle
        }
    }

    /// Against a smallest caster (`SunShadows::min_caster_texels`; 0 keeps every size): out when
    /// all its instances are too small, in when none is.
    pub(super) fn size_side(&self, min_radius: f32) -> Side {
        if min_radius <= 0.0 || self.min_radius >= min_radius {
            Side::In
        } else if self.max_radius < min_radius {
            Side::Out
        } else {
            Side::Straddle
        }
    }
}

/// How far from a plane or sphere a cell must stay to be taken or dropped whole: well above
/// the rounding of the instances' own tests at that distance.
fn margin(scale: f32) -> f32 {
    1e-4 + 1e-5 * scale
}

/// A retained instance in a cell: its slot and its retained draw.
#[derive(Clone, Copy, Debug)]
pub(super) struct Member {
    pub(super) draw: u32,
    pub(super) slot: u32,
}

#[derive(Default)]
pub(super) struct Grid {
    index: HashMap<IVec3, u32>,
    pub(super) cells: Vec<Cell>,
    /// Per cell, its members (in no particular order).
    members: Vec<Vec<Member>>,
    /// Members over all cells.
    len: usize,
}

impl Grid {
    pub(super) fn clear(&mut self) {
        self.index.clear();
        self.cells.clear();
        self.members.clear();
        self.len = 0;
    }

    /// The cell `obb` (of half diagonal `radius`) belongs to, created or grown to hold it;
    /// [`NO_CELL`] for a box that reaches more than half a cell from its centre.
    pub(super) fn insert(&mut self, obb: &Obb, caster: Caster) -> u32 {
        if obb.reach() > 0.5 * CELL {
            return NO_CELL;
        }
        let at = (obb.centre() / CELL).floor().as_ivec3();
        match self.index.get(&at) {
            Some(&cell) => {
                self.cells[cell as usize].grow(obb, caster);
                cell
            }
            None => {
                let cell = self.cells.len() as u32;
                self.index.insert(at, cell);
                self.cells.push(Cell::new(obb, caster));
                self.members.push(Vec::new());
                cell
            }
        }
    }

    /// Adds `member` to `cell` (as [`Self::insert`] returned it); returns its position there.
    pub(super) fn push(&mut self, cell: u32, member: Member) -> u32 {
        let members = &mut self.members[cell as usize];
        members.push(member);
        self.len += 1;
        members.len() as u32 - 1
    }

    /// Takes the member at `position` out of `cell`; returns the member moved into its place,
    /// if any (its position is now `position`).
    pub(super) fn remove(&mut self, cell: u32, position: u32) -> Option<Member> {
        let members = &mut self.members[cell as usize];
        members.swap_remove(position as usize);
        self.len -= 1;
        members.get(position as usize).copied()
    }

    /// Cell `cell`'s members.
    pub(super) fn members(&self, cell: usize) -> &[Member] {
        &self.members[cell]
    }

    /// Every member, cell after cell.
    pub(super) fn all_members(&self) -> impl Iterator<Item = &Member> {
        self.members.iter().flatten()
    }

    /// Members over all cells.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn memory(&self) -> u64 {
        (self.index.capacity() * (size_of::<IVec3>() + size_of::<u32>())
            + self.cells.capacity() * size_of::<Cell>()
            + self.members.capacity() * size_of::<Vec<Member>>()
            + self.members.iter().map(Vec::capacity).sum::<usize>() * size_of::<Member>())
            as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cull::Aabb;
    use crate::renderer::{look_at, perspective_infinite_reverse};
    use glam::Mat4;

    fn caster(obb: &Obb) -> Caster {
        Caster {
            radius: obb.radius(),
            cascades: 4,
            local: true,
        }
    }

    fn cube(at: Vec3, half: f32) -> Obb {
        let aabb = Aabb::from_points(&[Vec3::splat(-half), Vec3::splat(half)]);
        Obb::new(aabb, Mat4::from_translation(at))
    }

    /// Every cell's verdict agrees with testing each of its instances, near the planes too.
    #[test]
    fn a_cell_taken_or_dropped_whole_agrees_with_each_instance() {
        let clip =
            perspective_infinite_reverse(1.0, 1.5, 0.1) * look_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let frustum = Frustum::camera(clip);
        let light = (Vec3::new(5.0, 1.0, -10.0), 20.0);
        let mut grid = Grid::default();
        let mut members: Vec<(u32, Obb)> = Vec::new();
        for x in -40..40 {
            for z in -40..10 {
                let obb = cube(Vec3::new(x as f32 * 1.7, 0.3, z as f32 * 1.9), 0.4);
                members.push((grid.insert(&obb, caster(&obb)), obb));
            }
        }
        let (mut whole, mut straddled) = (0, 0);
        for (i, cell) in grid.cells.iter().enumerate() {
            let side = cell.frustum_side(&frustum);
            let sphere = cell.sphere_side(light.0, light.1);
            for (_, obb) in members.iter().filter(|(c, _)| *c == i as u32) {
                match side {
                    Side::In => assert!(frustum.intersects(obb)),
                    Side::Out => assert!(!frustum.intersects(obb)),
                    Side::Straddle => {}
                }
                match sphere {
                    Side::In => assert!(obb.intersects_sphere(light.0, light.1)),
                    Side::Out => assert!(!obb.intersects_sphere(light.0, light.1)),
                    Side::Straddle => {}
                }
            }
            if side == Side::Straddle {
                straddled += 1;
            } else {
                whole += 1;
            }
        }
        assert!(whole > straddled, "{whole} whole, {straddled} straddled");
    }

    #[test]
    fn a_box_reaching_past_half_a_cell_is_in_none() {
        let mut grid = Grid::default();
        let large = cube(Vec3::ZERO, CELL);
        assert_eq!(grid.insert(&large, caster(&large)), NO_CELL);
        assert!(grid.cells.is_empty());
        let [a, b, c] = [
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(2.0, 0.0, 3.0),
            Vec3::new(-2.0, 0.0, 3.0),
        ]
        .map(|at| cube(at, 1.0));
        let first = grid.insert(&a, caster(&a));
        assert_eq!(grid.insert(&b, caster(&b)), first);
        let other = grid.insert(&c, caster(&c));
        assert_ne!(other, first);
        let member = |slot| Member { draw: 0, slot };
        for (cell, slot) in [(first, 0), (other, 2), (first, 1)] {
            grid.push(cell, member(slot));
        }
        let slots = |grid: &Grid, cell: u32| -> Vec<u32> {
            grid.members(cell as usize).iter().map(|m| m.slot).collect()
        };
        assert_eq!(
            (slots(&grid, first), slots(&grid, other)),
            (vec![0, 1], vec![2])
        );
        // Taking out the first moves the last into its place.
        assert_eq!(grid.remove(first, 0).map(|m| m.slot), Some(1));
        assert_eq!((slots(&grid, first), grid.len()), (vec![1], 2));
        assert!(grid.remove(first, 0).is_none());
    }
}
