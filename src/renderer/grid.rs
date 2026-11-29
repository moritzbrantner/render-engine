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
//! The grid and its member lists are rebuilt (tight) whenever the retained draw order is;
//! between rebuilds an edited instance that stays in its cell grows the cell's bounds, which
//! keeps them conservative.

use crate::cull::{Frustum, Obb};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

/// A cell's edge in metres (measured on the Greyhaven-sized scene of `scale_frame`: 16 m
/// prepared faster than 8 m or 32 m).
pub(super) const CELL: f32 = 16.0;
/// An instance in no cell, tested on its own: skinned, blended, large or listed.
pub(super) const NO_CELL: u32 = u32::MAX;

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
}

impl Cell {
    fn new(obb: &Obb, radius: f32) -> Self {
        let (min, max) = obb.bounds();
        let centre = obb.centre();
        Self {
            min,
            max,
            centre_min: centre,
            centre_max: centre,
            reach: obb.reach(),
            min_radius: radius,
            max_radius: radius,
        }
    }

    fn grow(&mut self, obb: &Obb, radius: f32) {
        let (min, max) = obb.bounds();
        let centre = obb.centre();
        self.min = self.min.min(min);
        self.max = self.max.max(max);
        self.centre_min = self.centre_min.min(centre);
        self.centre_max = self.centre_max.max(centre);
        self.reach = self.reach.max(obb.reach());
        self.min_radius = self.min_radius.min(radius);
        self.max_radius = self.max_radius.max(radius);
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
    /// Cell `c`'s members are `members[starts[c]..starts[c + 1]]`, in draw order.
    starts: Vec<u32>,
    members: Vec<Member>,
}

impl Grid {
    pub(super) fn clear(&mut self) {
        self.index.clear();
        self.cells.clear();
        self.starts.clear();
        self.members.clear();
    }

    /// The cell `obb` (of half diagonal `radius`) belongs to, created or grown to hold it;
    /// [`NO_CELL`] for a box that reaches more than half a cell from its centre.
    pub(super) fn insert(&mut self, obb: &Obb, radius: f32) -> u32 {
        if obb.reach() > 0.5 * CELL {
            return NO_CELL;
        }
        let at = (obb.centre() / CELL).floor().as_ivec3();
        match self.index.get(&at) {
            Some(&cell) => {
                self.cells[cell as usize].grow(obb, radius);
                cell
            }
            None => {
                let cell = self.cells.len() as u32;
                self.index.insert(at, cell);
                self.cells.push(Cell::new(obb, radius));
                cell
            }
        }
    }

    /// Lists each cell's members: `(cell, member)` in draw order, the cells as [`Self::insert`]
    /// returned them.
    pub(super) fn set_members(&mut self, members: &[(u32, Member)]) {
        self.starts.clear();
        self.starts.resize(self.cells.len() + 1, 0);
        for &(cell, _) in members {
            self.starts[cell as usize + 1] += 1;
        }
        for c in 0..self.cells.len() {
            self.starts[c + 1] += self.starts[c];
        }
        let mut next = self.starts.clone();
        self.members.clear();
        self.members
            .resize(members.len(), Member { draw: 0, slot: 0 });
        for &(cell, member) in members {
            let at = &mut next[cell as usize];
            self.members[*at as usize] = member;
            *at += 1;
        }
    }

    /// Cell `cell`'s members, in draw order.
    pub(super) fn members(&self, cell: usize) -> &[Member] {
        &self.members[self.starts[cell] as usize..self.starts[cell + 1] as usize]
    }

    /// Every member, cell after cell.
    pub(super) fn all_members(&self) -> &[Member] {
        &self.members
    }

    pub(super) fn memory(&self) -> u64 {
        (self.index.capacity() * (size_of::<IVec3>() + size_of::<u32>())
            + self.cells.capacity() * size_of::<Cell>()
            + self.starts.capacity() * size_of::<u32>()
            + self.members.capacity() * size_of::<Member>()) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cull::Aabb;
    use crate::renderer::{look_at, perspective_infinite_reverse};
    use glam::Mat4;

    fn cube(at: Vec3, half: f32) -> Obb {
        let aabb = Aabb::from_points(&[Vec3::splat(-half), Vec3::splat(half)]);
        Obb::new(aabb, Mat4::from_translation(at))
    }

    /// Every cell's verdict agrees with testing each of its instances, near the planes too.
    #[test]
    fn a_cell_taken_or_dropped_whole_agrees_with_each_instance() {
        let clip = perspective_infinite_reverse(1.0, 1.5, 0.1) * look_at(Vec3::ZERO, Vec3::NEG_Z);
        let frustum = Frustum::camera(clip);
        let light = (Vec3::new(5.0, 1.0, -10.0), 20.0);
        let mut grid = Grid::default();
        let mut members: Vec<(u32, Obb)> = Vec::new();
        for x in -40..40 {
            for z in -40..10 {
                let obb = cube(Vec3::new(x as f32 * 1.7, 0.3, z as f32 * 1.9), 0.4);
                members.push((grid.insert(&obb, obb.radius()), obb));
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
        assert_eq!(grid.insert(&large, large.radius()), NO_CELL);
        assert!(grid.cells.is_empty());
        let [a, b, c] = [
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(2.0, 0.0, 3.0),
            Vec3::new(-2.0, 0.0, 3.0),
        ]
        .map(|at| cube(at, 1.0));
        let first = grid.insert(&a, a.radius());
        assert_eq!(grid.insert(&b, b.radius()), first);
        let other = grid.insert(&c, c.radius());
        assert_ne!(other, first);
        let member = |slot| Member { draw: 0, slot };
        grid.set_members(&[(first, member(0)), (other, member(2)), (first, member(1))]);
        let slots = |cell: u32| -> Vec<u32> {
            grid.members(cell as usize).iter().map(|m| m.slot).collect()
        };
        assert_eq!((slots(first), slots(other)), (vec![0, 1], vec![2]));
    }
}
