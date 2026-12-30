//! The liquid as a scalar field on a grid (above 0 inside) and the surface at 0 (surface nets:
//! one vertex in each cell the surface crosses, one quad across each grid edge it crosses).

use glam::{IVec3, Vec3, Vec4};

/// Cells of a chunk along each axis.
pub(super) const CELLS: i32 = 16;
/// Grid nodes of a chunk along each axis: its cells' and one cell before them, whose vertices
/// the quads on its lower faces join.
const NODES: usize = CELLS as usize + 2;
const NODE_COUNT: usize = NODES * NODES * NODES;

/// The film's cover (summed weights) at its edge, and how much more brings it to full depth.
const FILM_EDGE: f32 = 0.5;
const FILM_RISE: f32 = 0.6;

/// Liquid in the air.
#[derive(Clone, Copy, Debug)]
pub(super) struct Drop {
    pub centre: Vec3,
    pub radius: f32,
    /// Unit way it is drawn out along, and by how much (1 for a ball).
    pub along: Vec3,
    pub stretch: f32,
    pub foam: f32,
}

/// Liquid lying on a surface.
#[derive(Clone, Copy, Debug)]
pub(super) struct Film {
    pub point: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    /// How far along the surface it spreads its weight.
    pub reach: f32,
    pub foam: f32,
}

impl Drop {
    /// Its radius in the grid: cells cut the corners off a body only a few of them wide, so it
    /// goes in larger by what they take.
    fn meshed(&self, cell: f32) -> f32 {
        self.radius + 0.22 * cell
    }
    /// Half the size of the box its kernel fills.
    pub fn extent(&self, cell: f32) -> Vec3 {
        let across = 2.0 * self.meshed(cell) / self.stretch.sqrt();
        let along = 2.0 * self.meshed(cell) * self.stretch;
        // The box of an ellipsoid of revolution.
        let a = self.along * self.along;
        (a * along * along + (Vec3::ONE - a).max(Vec3::ZERO) * across * across).map(f32::sqrt)
    }
}

impl Film {
    /// How far off the surface it weighs in.
    fn band(&self, cell: f32) -> f32 {
        self.depth + 1.8 * cell
    }
    pub fn extent(&self, cell: f32) -> Vec3 {
        let n = self.normal.abs();
        (Vec3::ONE - n * n).max(Vec3::ZERO).map(f32::sqrt) * self.reach + n * self.band(cell)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Node {
    weight: f32,
    /// Film: weighted height over the surface and depth. Drops: weighted thickness.
    height: f32,
    depth: f32,
    foam: f32,
}

/// The surface's triangles, in metres from the grid's origin of the call.
#[derive(Clone, Debug, Default)]
pub(super) struct Patch {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// `WaterMaterial`'s vertex inputs: current, foam, thickness, 0 for a film and 1 in the air.
    pub colors: Vec<Vec4>,
    pub indices: Vec<u32>,
}

impl Patch {
    pub fn clear(&mut self) {
        self.positions.clear();
        self.normals.clear();
        self.colors.clear();
        self.indices.clear();
    }

    /// A drop on its own, as an ellipsoid: rounder than the grid would draw it.
    pub fn drop(&mut self, drop: &Drop, origin: Vec3) {
        const RINGS: u32 = 5;
        const SECTORS: u32 = 8;
        let first = self.positions.len() as u32;
        let (x, z) = drop.along.any_orthonormal_pair();
        let across = drop.radius / drop.stretch.sqrt();
        let along = drop.radius * drop.stretch;
        let mut vertex = |polar: f32, turn: f32| {
            let (s, c) = polar.sin_cos();
            let side = x * turn.cos() + z * turn.sin();
            self.positions
                .push(drop.centre - origin + side * (s * across) + drop.along * (c * along));
            self.normals
                .push((side * (s / across) + drop.along * (c / along)).normalize());
            self.colors
                .push(Vec4::new(1.0, drop.foam, 2.0 * across, 1.0));
        };
        use std::f32::consts::{PI, TAU};
        vertex(0.0, 0.0);
        for ring in 1..RINGS {
            for sector in 0..SECTORS {
                vertex(
                    PI * ring as f32 / RINGS as f32,
                    TAU * sector as f32 / SECTORS as f32,
                );
            }
        }
        vertex(PI, 0.0);
        let at = |ring: u32, sector: u32| match ring {
            0 => first,
            RINGS => first + 1 + (RINGS - 1) * SECTORS,
            _ => first + 1 + (ring - 1) * SECTORS + sector % SECTORS,
        };
        for ring in 0..RINGS {
            for s in 0..SECTORS {
                let (a, b) = (at(ring, s), at(ring, s + 1));
                let (c, d) = (at(ring + 1, s), at(ring + 1, s + 1));
                if ring > 0 {
                    self.indices.extend([a, d, b]);
                }
                if ring + 1 < RINGS {
                    self.indices.extend([a, c, d]);
                }
            }
        }
    }
}

/// Room to mesh one chunk, kept between chunks.
pub(super) struct Mesher {
    cell: f32,
    nodes: Vec<Node>,
    /// The field's value at each node; `None` where no liquid weighs in.
    values: Vec<Option<f32>>,
    /// Per cell, its vertex.
    vertices: Vec<u32>,
    /// The box of nodes liquid weighs in at, first and last; the rest are as `clear` left them.
    lo: IVec3,
    hi: IVec3,
}

fn node_index(at: [usize; 3]) -> usize {
    (at[2] * NODES + at[1]) * NODES + at[0]
}

const NO_VERTEX: u32 = u32::MAX;

impl Mesher {
    pub fn new(cell: f32) -> Self {
        Self {
            cell,
            nodes: vec![Node::default(); NODE_COUNT],
            values: vec![None; NODE_COUNT],
            vertices: vec![NO_VERTEX; NODE_COUNT],
            lo: IVec3::MAX,
            hi: IVec3::MIN,
        }
    }

    /// Empties the nodes the last chunk touched and one around them, which its surface read.
    fn clear(&mut self) {
        for (z, y) in self.rows() {
            let row =
                node_index([self.lo.x as usize, y, z])..=node_index([self.hi.x as usize, y, z]);
            self.nodes[row.clone()].fill(Node::default());
            self.values[row.clone()].fill(None);
            self.vertices[row].fill(NO_VERTEX);
        }
        (self.lo, self.hi) = (IVec3::MAX, IVec3::MIN);
    }

    /// The rows along x of the box, by z and y.
    fn rows(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let (lo, hi) = (self.lo, self.hi);
        (lo.z..=hi.z).flat_map(move |z| (lo.y..=hi.y).map(move |y| (z as usize, y as usize)))
    }

    /// Works out the value at each node of the box, grown by `margin` nodes.
    fn evaluate(&mut self, margin: i32, value: impl Fn(&mut Node) -> Option<f32>) {
        if self.lo.cmpgt(self.hi).any() {
            return;
        }
        self.lo = (self.lo - margin).max(IVec3::ZERO);
        self.hi = (self.hi + margin).min(IVec3::splat(NODES as i32 - 1));
        for (z, y) in self.rows() {
            for x in self.lo.x..=self.hi.x {
                let i = node_index([x as usize, y, z]);
                self.values[i] = value(&mut self.nodes[i]);
            }
        }
    }

    /// Calls `add` for every node of the chunk whose first node is `first` within `extent` of
    /// `centre`, with the way from the centre to it.
    fn visit(
        &mut self,
        first: IVec3,
        centre: Vec3,
        extent: Vec3,
        mut add: impl FnMut(&mut Node, Vec3),
    ) {
        let cell = self.cell;
        let lo = ((centre - extent) / cell).ceil().as_ivec3() - first;
        let hi = ((centre + extent) / cell).floor().as_ivec3() - first;
        let (lo, hi) = (lo.max(IVec3::ZERO), hi.min(IVec3::splat(NODES as i32 - 1)));
        if lo.cmpgt(hi).any() {
            return;
        }
        (self.lo, self.hi) = (self.lo.min(lo), self.hi.max(hi));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let at = (first + IVec3::new(x, y, z)).as_vec3() * cell;
                    let index = node_index([x as usize, y as usize, z as usize]);
                    add(&mut self.nodes[index], at - centre);
                }
            }
        }
    }

    /// Appends the surface of drops that touch, in the chunk's cells.
    pub fn drops<'a>(
        &mut self,
        chunk: IVec3,
        drops: impl Iterator<Item = &'a Drop>,
        origin: Vec3,
        out: &mut Patch,
    ) {
        self.clear();
        let first = chunk * CELLS - IVec3::ONE;
        for d in drops {
            let radius = d.meshed(self.cell);
            let (across, along) = (d.stretch / radius.powi(2), (radius * d.stretch).powi(-2));
            let thick = 2.0 * d.radius / d.stretch.sqrt();
            self.visit(first, d.centre, d.extent(self.cell), |node, way| {
                let l = way.dot(d.along);
                // Squared distance over the reach, twice the radius.
                let q = 0.25 * ((way.length_squared() - l * l).max(0.0) * across + l * l * along);
                if q < 1.0 {
                    let w = (1.0 - q).powi(3);
                    node.weight += w;
                    node.depth += w * thick;
                    node.foam += w * d.foam;
                }
            });
        }
        self.evaluate(1, |node| {
            if node.weight == 0.0 {
                return Some(-0.5);
            }
            // A node no drop reaches is air, never a hole in the field. The weight is turned back
            // into the distance a lone drop has it at, which grows evenly from node to node: read
            // off the weight itself, a surface between two nodes would lie too far in.
            let q = (1.0 - node.weight.cbrt()).max(0.0).sqrt();
            node.depth /= node.weight;
            node.foam /= node.weight;
            Some(0.5 - q)
        });
        self.surface(first, origin, false, out);
    }

    /// Appends the top of the films, in the chunk's cells.
    pub fn films<'a>(
        &mut self,
        chunk: IVec3,
        films: impl Iterator<Item = &'a Film>,
        origin: Vec3,
        out: &mut Patch,
    ) {
        self.clear();
        let first = chunk * CELLS - IVec3::ONE;
        let cell = self.cell;
        for f in films {
            let band = f.band(cell);
            self.visit(first, f.point, f.extent(cell), |node, way| {
                let height = way.dot(f.normal);
                let off = height / band;
                let t = (way.length_squared() - height * height).max(0.0) / (f.reach * f.reach);
                if t < 1.0 && off.abs() < 1.0 {
                    // Off the surface it fades slowly, so two floors do not pull at each other.
                    let w = (1.0 - t).powi(2) * (1.0 - off.powi(4));
                    node.weight += w;
                    node.height += w * height;
                    node.depth += w * f.depth;
                    node.foam += w * f.foam;
                }
            });
        }
        self.evaluate(0, |node| {
            (node.weight > 1e-4).then(|| {
                node.foam /= node.weight;
                // Rounded at the edge like a drop's, and falling below the surface past it, which
                // hides it: the edge drawn is where it meets the floor.
                let depth = node.depth / node.weight;
                let over = (node.weight - FILM_EDGE) / FILM_RISE;
                node.depth = if over >= 0.0 {
                    let over = over.min(1.0);
                    depth * (over * (2.0 - over)).sqrt()
                } else {
                    over * (2.0 * depth).max(cell)
                };
                node.depth - node.height / node.weight
            })
        });
        self.surface(first, origin, true, out);
    }

    /// Surface nets over `values`; a cell with an empty corner has no surface.
    fn surface(&mut self, first: IVec3, origin: Vec3, film: bool, out: &mut Patch) {
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let corner = |i: usize| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
        if self.lo.cmpge(self.hi).any() {
            return;
        }
        let [x0, y0, z0] = self.lo.to_array().map(|v| v as usize);
        let [x1, y1, z1] = self.hi.to_array().map(|v| v as usize);
        for z in z0..z1 {
            for y in y0..y1 {
                for x in x0..x1 {
                    let index =
                        |i: usize| node_index([x + (i & 1), y + (i >> 1 & 1), z + (i >> 2)]);
                    let mut v = [0.0; 8];
                    let mut inside = 0;
                    let mut whole = true;
                    for (i, v) in v.iter_mut().enumerate() {
                        match self.values[index(i)] {
                            Some(value) => {
                                *v = value;
                                inside += usize::from(value > 0.0);
                            }
                            None => whole = false,
                        }
                    }
                    if !whole || inside == 0 || inside == 8 {
                        continue;
                    }
                    let (mut at, mut depth, mut foam, mut crossings) = (Vec3::ZERO, 0.0, 0.0, 0.0);
                    for (a, b) in EDGES {
                        if (v[a] > 0.0) == (v[b] > 0.0) {
                            continue;
                        }
                        let t = v[a] / (v[a] - v[b]);
                        let (na, nb) = (self.nodes[index(a)], self.nodes[index(b)]);
                        at += corner(a).lerp(corner(b), t);
                        depth += na.depth + (nb.depth - na.depth) * t;
                        foam += na.foam + (nb.foam - na.foam) * t;
                        crossings += 1.0;
                    }
                    let at = at / crossings;
                    // The trilinear field's gradient there, which points into the liquid.
                    let mut into = Vec3::ZERO;
                    for (i, v) in v.iter().enumerate() {
                        let c = corner(i);
                        let share = Vec3::ONE - c + (2.0 * c - Vec3::ONE) * at;
                        let sign = 2.0 * c - Vec3::ONE;
                        into += *v
                            * sign
                            * Vec3::new(share.y * share.z, share.x * share.z, share.x * share.y);
                    }
                    self.vertices[node_index([x, y, z])] = out.positions.len() as u32;
                    let node = (first + IVec3::new(x as i32, y as i32, z as i32)).as_vec3();
                    out.positions.push((node + at) * self.cell - origin);
                    out.normals.push((-into).normalize_or(Vec3::Y));
                    out.colors.push(Vec4::new(
                        1.0,
                        (foam / crossings).clamp(0.0, 1.0),
                        depth / crossings,
                        f32::from(u8::from(!film)),
                    ));
                }
            }
        }
        // A quad across each crossed edge that starts in the chunk's own cells, joining the four
        // cells around it.
        for z in z0.max(1)..=z1.min(NODES - 2) {
            for y in y0.max(1)..=y1.min(NODES - 2) {
                for x in x0.max(1)..=x1.min(NODES - 2) {
                    let here = [x, y, z];
                    let Some(a) = self.values[node_index(here)] else {
                        continue;
                    };
                    for axis in 0..3 {
                        let mut next = here;
                        next[axis] += 1;
                        let Some(b) = self.values[node_index(next)] else {
                            continue;
                        };
                        if (a > 0.0) == (b > 0.0) {
                            continue;
                        }
                        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                        let cell = |du: usize, dw: usize| {
                            let mut c = here;
                            c[u] -= du;
                            c[w] -= dw;
                            self.vertices[node_index(c)]
                        };
                        let quad = [cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)];
                        if quad.contains(&NO_VERTEX) {
                            continue;
                        }
                        // The part of a film under the floor.
                        let under = |v: &u32| out.colors[*v as usize].z <= 0.0;
                        if film && quad.iter().all(under) {
                            continue;
                        }
                        let [p, q, r, s] = quad;
                        // Seen from outside, counter-clockwise.
                        if a > 0.0 {
                            out.indices.extend([p, q, r, p, r, s]);
                        } else {
                            out.indices.extend([p, r, q, p, s, r]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const CELL: f32 = 0.035;

    fn drop(centre: Vec3) -> Drop {
        Drop {
            centre,
            radius: 0.031,
            along: Vec3::Y,
            stretch: 1.0,
            foam: 0.0,
        }
    }

    /// Joins vertices at the same place and returns the triangles' corners.
    fn welded(patch: &Patch) -> Vec<[usize; 3]> {
        let mut ids: HashMap<[i32; 3], usize> = HashMap::new();
        let id: Vec<usize> = patch
            .positions
            .iter()
            .map(|p| {
                let key = (*p * 1e5).round().as_ivec3().to_array();
                let next = ids.len();
                *ids.entry(key).or_insert(next)
            })
            .collect();
        patch
            .indices
            .chunks(3)
            .map(|t| [0, 1, 2].map(|k| id[t[k] as usize]))
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect()
    }

    /// Every edge is walked once each way: no hole, no triangle the wrong way round.
    fn assert_closed(patch: &Patch) {
        let mut edges: HashMap<(usize, usize), i32> = HashMap::new();
        for t in welded(patch) {
            for k in 0..3 {
                *edges.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(!edges.is_empty());
        for (&(a, b), &n) in &edges {
            assert_eq!(edges.get(&(b, a)), Some(&n), "an open edge");
        }
    }

    fn volume(patch: &Patch) -> f32 {
        patch
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| patch.positions[t[k] as usize]);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn a_drop_on_its_own_is_an_ellipsoid_of_its_volume() {
        let mut patch = Patch::default();
        let d = Drop {
            stretch: 2.0,
            along: Vec3::X,
            ..drop(Vec3::new(3.0, 1.0, 2.0))
        };
        patch.drop(&d, Vec3::new(3.0, 1.0, 2.0));
        assert_closed(&patch);
        let ball = 4.0 / 3.0 * std::f32::consts::PI * d.radius.powi(3);
        let share = volume(&patch) / ball;
        assert!((0.75..1.0).contains(&share), "{share}");
        for (p, n) in patch.positions.iter().zip(&patch.normals) {
            assert!(p.dot(*n) > 0.0, "a normal into the drop");
        }
    }

    #[test]
    fn drops_that_touch_are_one_closed_body_across_chunks() {
        // A jet along x through the seam between two chunks and a side drop at a corner.
        let drops: Vec<Drop> = (0..12)
            .map(|i| {
                drop(Vec3::new(
                    CELLS as f32 * CELL + (i as f32 - 6.0) * 0.05,
                    0.2,
                    0.21,
                ))
            })
            .collect();
        let mut mesher = Mesher::new(CELL);
        let mut patch = Patch::default();
        for x in -1..3 {
            mesher.drops(IVec3::new(x, 0, 0), drops.iter(), Vec3::ZERO, &mut patch);
        }
        assert_closed(&patch);
        // Not much more or less than the liquid in it.
        let liquid = 12.0 * 4.0 / 3.0 * std::f32::consts::PI * 0.031_f32.powi(3);
        let share = volume(&patch) / liquid;
        assert!((0.8..1.7).contains(&share), "{share}");
        for c in &patch.colors {
            assert!((c.z - 0.062).abs() < 0.01 && c.w == 1.0, "{c}");
        }
    }

    #[test]
    fn a_film_stands_as_deep_as_it_is_and_ends_in_the_floor() {
        let (depth, apart) = (0.01, 0.11);
        for normal in [Vec3::Y, Vec3::new(0.5, 1.0, 0.2).normalize(), Vec3::X] {
            let (u, w) = normal.any_orthonormal_pair();
            let films: Vec<Film> = (-3..=3)
                .flat_map(|i| (-3..=3).map(move |k| (i as f32 * apart, k as f32 * apart)))
                .map(|(a, b)| Film {
                    point: u * a + w * b,
                    normal,
                    depth,
                    reach: 1.6 * apart,
                    foam: 0.0,
                })
                .collect();
            let mut mesher = Mesher::new(CELL);
            let mut patch = Patch::default();
            for x in -2..2 {
                for y in -2..2 {
                    for z in -2..2 {
                        mesher.films(IVec3::new(x, y, z), films.iter(), Vec3::ZERO, &mut patch);
                    }
                }
            }
            assert!(!patch.indices.is_empty());
            let mut widest = 0.0_f32;
            for &i in &patch.indices {
                let (p, n, c) = (
                    patch.positions[i as usize],
                    patch.normals[i as usize],
                    patch.colors[i as usize],
                );
                let height = p.dot(normal);
                let out = (p - normal * height).length();
                assert!(height < 1.02 * depth, "{height} high");
                assert!((c.z - height).abs() < 1e-3 && c.w == 0.0);
                if p.dot(u).abs().max(p.dot(w).abs()) < 2.5 * apart {
                    assert!((height - depth).abs() < 0.1 * depth, "{height} at {out}");
                    assert!(n.dot(normal) > 0.98, "{n}");
                }
                if height > 0.0 {
                    widest = widest.max(p.dot(u).abs());
                }
            }
            // The edge lies about half a spacing past the outer droplets, a cell more at most.
            assert!((3.2..4.2).contains(&(widest / apart)), "{widest}");
        }
    }
}
