//! Grass that reacts to objects (#590): blades bend away from what moves through them, lie
//! flattened behind it and stand back up over their species' [`recovery`] time, optionally tinted
//! along the trail.
//!
//! After Jahrmann and Wimmer, *Responsive Real-Time Grass Rendering for General 3D Scenes* (I3D
//! 2017): a sphere pushes a blade's tip out of it, and a recovery force stands it up again. Our
//! blades are placed again every frame and keep no state (`grass_place.wgsl`), so the state lives
//! in a **trample map** instead of in the blades, as in the interactive grass of Horizon Zero Dawn
//! and the many "interactive grass" tutorials: a small world-space texture on a toroidal window
//! that follows the camera ([`TrampleWindow`]), stamped by the interactors every frame and aged,
//! read by the blade's vertex stage. Each texel holds
//!
//! - the push's direction on the ground (x, z): away from the interactor's axis;
//! - the crush (m): how high above the ground the interactor's underside reached there, the
//!   deepest of a pass; a blade of height `h` lies at `acos(crush / h)` from upright, so its tip
//!   stays under the interactor (the length-preserving Bezier keeps its length);
//! - the age (s) since it was last touched, which every species reads against its own
//!   [`recovery`]: the blade rises with `smoothstep(0, recovery, age)`.
//!
//! Untouched texels rest at no push, [`TRAMPLE_REST_CRUSH`] and [`TRAMPLE_REST_AGE`]. Ages advance
//! in steps of [`TRAMPLE_AGE_STEP`], exact in the map's half floats, so recovery is the same at any
//! frame rate. The interactors are spheres or capsules in world space
//! ([`World::set_grass_interactors`]); each is resolved against the grass tiles' ground under it
//! ([`TrampleContact`]) on the CPU, so the map stores heights above the ground, not world heights.
//!
//! [`stamp_texel`] and [`trample_bend`] are the CPU references of the map's stamp
//! (`grass_trample.wgsl`) and the blade's bend (`grass.wgsl`), [`TrampleField`] of the whole map;
//! three-lighting's `GrassTrample` is checked against them (`tests/fixtures/grass/trample.json`).
//!
//! [`recovery`]: crate::grass::GrassSpecies::recovery
//! [`World::set_grass_interactors`]: crate::world::World::set_grass_interactors

use glam::{IVec2, UVec2, Vec2, Vec3, Vec4};

/// The most interactors a frame stamps: the nearest to the eye whose footprint is in the window.
pub const MAX_GRASS_INTERACTORS: usize = 16;
/// The age (s) of an untouched texel: past every species' recovery.
pub const TRAMPLE_REST_AGE: f32 = 32.0;
/// The step ages advance in (s): every multiple of it up to [`TRAMPLE_REST_AGE`] is exact in a
/// half float, so ages never drift.
pub const TRAMPLE_AGE_STEP: f32 = 1.0 / 32.0;
/// The crush (m) of an untouched texel: above every blade.
pub const TRAMPLE_REST_CRUSH: f32 = 8.0;
/// The longest recovery (s) a species may have.
pub const MAX_TRAMPLE_RECOVERY: f32 = 30.0;
/// A texel touched again within this age (s) keeps the deeper of its crushes: a ball rolling over
/// it leaves the crush of its underside, not of its rear edge.
pub const TRAMPLE_MERGE_AGE: f32 = 1.0;
/// The lean (rad) at which a pushed blade fully takes the push's direction; a lighter push mixes
/// it with the blade's own tilt.
pub const TRAMPLE_TAKE_OVER: f32 = 0.6;

/// Something moving through the grass (#590): a sphere, or a capsule (a segment swept by a
/// sphere), in world space. The consumer owns where it is and sets the list every frame
/// ([`World::set_grass_interactors`](crate::world::World::set_grass_interactors)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassInteractor {
    /// The ends of its axis (m); the same point for a sphere.
    pub start: Vec3,
    pub end: Vec3,
    /// Its radius (m).
    pub radius: f32,
}

impl GrassInteractor {
    /// A sphere of `radius` around `centre`: a ball, a foot, a wheel's contact.
    pub const fn sphere(centre: Vec3, radius: f32) -> Self {
        Self {
            start: centre,
            end: centre,
            radius,
        }
    }

    /// A capsule from `start` to `end` of `radius`: a character's body, a log.
    pub const fn capsule(start: Vec3, end: Vec3, radius: f32) -> Self {
        Self { start, end, radius }
    }

    /// Its lower end: where it meets the ground first.
    fn lowest(&self) -> Vec3 {
        if self.end.y < self.start.y {
            self.end
        } else {
            self.start
        }
    }
}

/// An interactor resolved against the ground under it: its axis, its radius and the ground's
/// plane at its lower end (height and slope), which the stamp measures the crush from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrampleContact {
    pub start: Vec3,
    pub end: Vec3,
    pub radius: f32,
    /// The ground plane: its height `ground` at `at` (x, z) and its slope (dy/dx, dy/dz).
    pub at: Vec2,
    pub ground: f32,
    pub slope: Vec2,
}

impl TrampleContact {
    /// The contact as the stamp reads it (`grass_trample.wgsl`'s interactor rows): start and
    /// radius, end and ground height, the plane's point and slope.
    pub fn rows(&self) -> [Vec4; 3] {
        [
            self.start.extend(self.radius),
            self.end.extend(self.ground),
            Vec4::new(self.at.x, self.at.y, self.slope.x, self.slope.y),
        ]
    }

    /// The crush (m above the ground) and the push's unit direction at `p` (x, z), where the
    /// interactor is over `p`: its axis' point nearest `p` on the ground plane (the lower end of
    /// an upright axis) and the underside of its sphere there.
    pub fn touch(&self, p: Vec2) -> Option<(f32, Vec2)> {
        let axis = self.end - self.start;
        let flat = Vec2::new(axis.x, axis.z);
        let along = flat.length_squared();
        let t = if along > 1e-8 {
            ((p - Vec2::new(self.start.x, self.start.z)).dot(flat) / along).clamp(0.0, 1.0)
        } else if self.end.y < self.start.y {
            1.0
        } else {
            0.0
        };
        let c = self.start + axis * t;
        let off = p - Vec2::new(c.x, c.z);
        let d2 = off.length_squared();
        let r2 = self.radius * self.radius;
        if d2 >= r2 {
            return None;
        }
        let bottom = c.y - (r2 - d2).sqrt();
        let ground = self.ground + self.slope.dot(p - self.at);
        let dir = if d2 > 1e-8 {
            off / d2.sqrt()
        } else {
            Vec2::ZERO
        };
        Some(((bottom - ground).max(0.0), dir))
    }
}

/// The square of world the trample map covers this frame: `texels × texels` texels of `texel`
/// metres from texel `origin` (in texel units from world (0, 0)), about centred on the eye. A
/// world texel `w` lives in the map's slot `w mod texels` (toroidal), so the window moves without
/// moving what it holds; texels it newly covers start at rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrampleWindow {
    pub origin: IVec2,
    pub texels: u32,
    /// The texel's side as f32 bits (so the window is `Eq`).
    texel_bits: u32,
}

impl TrampleWindow {
    /// The window of `texels` texels over `extent` metres around `eye`.
    pub fn around(eye: Vec3, extent: f32, texels: u32) -> Self {
        let texel = extent / texels as f32;
        let centre = (Vec2::new(eye.x, eye.z) / texel).floor().as_ivec2();
        Self {
            origin: centre - IVec2::splat(texels as i32 / 2),
            texels,
            texel_bits: texel.to_bits(),
        }
    }

    /// A texel's side (m).
    pub fn texel(&self) -> f32 {
        f32::from_bits(self.texel_bits)
    }

    /// Its side (m).
    pub fn extent(&self) -> f32 {
        self.texel() * self.texels as f32
    }

    /// Whether world texel `w` is inside.
    pub fn contains(&self, w: IVec2) -> bool {
        let n = self.texels as i32;
        w.cmpge(self.origin).all() && w.cmplt(self.origin + IVec2::splat(n)).all()
    }

    /// The world texel the map's `slot` holds in this window.
    pub fn texel_of(&self, slot: UVec2) -> IVec2 {
        let n = self.texels as i32;
        self.origin + (slot.as_ivec2() - self.origin).rem_euclid(IVec2::splat(n))
    }

    /// The map's slot of world texel `w`.
    pub fn slot_of(&self, w: IVec2) -> UVec2 {
        w.rem_euclid(IVec2::splat(self.texels as i32)).as_uvec2()
    }

    /// The world texel's centre (x, z, m).
    pub fn centre(&self, w: IVec2) -> Vec2 {
        (w.as_vec2() + 0.5) * self.texel()
    }

    /// Its world corner (x, z of its first texel's corner, m).
    pub fn corner(&self) -> Vec2 {
        self.origin.as_vec2() * self.texel()
    }
}

/// The frame's contacts: of `interactors`, those over grass (the ground under their lower end
/// from `ground`, its height and slope; none where no tile is) that reach below `tallest` metres
/// above it and whose footprint meets `window`, nearest `eye` first, at most
/// [`MAX_GRASS_INTERACTORS`].
pub fn contacts(
    interactors: &[GrassInteractor],
    ground: impl Fn(Vec2) -> Option<(f32, Vec2)>,
    eye: Vec3,
    window: &TrampleWindow,
    tallest: f32,
) -> Vec<TrampleContact> {
    let lo = window.corner();
    let hi = lo + Vec2::splat(window.extent());
    let mut out: Vec<(f32, TrampleContact)> = interactors
        .iter()
        .filter(|i| i.radius > 0.0 && i.start.is_finite() && i.end.is_finite())
        .filter_map(|i| {
            let low = i.lowest();
            let at = Vec2::new(low.x, low.z);
            let (height, slope) = ground(at)?;
            let r = i.radius;
            let min = Vec2::new(i.start.x.min(i.end.x), i.start.z.min(i.end.z)) - r;
            let max = Vec2::new(i.start.x.max(i.end.x), i.start.z.max(i.end.z)) + r;
            if max.cmplt(lo).any() || min.cmpgt(hi).any() {
                return None;
            }
            // Its underside, against the ground across its footprint.
            let reach = slope.abs().dot(max - min);
            if low.y - r - height - reach > tallest {
                return None;
            }
            let c = TrampleContact {
                start: i.start,
                end: i.end,
                radius: r,
                at,
                ground: height,
                slope,
            };
            Some(((0.5 * (i.start + i.end) - eye).length_squared(), c))
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.truncate(MAX_GRASS_INTERACTORS);
    out.into_iter().map(|(_, c)| c).collect()
}

/// An untouched texel: no push, the rest crush and age.
pub const TRAMPLE_REST: Vec4 = Vec4::new(0.0, 0.0, TRAMPLE_REST_CRUSH, TRAMPLE_REST_AGE);

/// One texel's next value (the CPU reference of `grass_trample.wgsl`): `previous` aged by
/// `advance` seconds (rest where the texel is new to the window), then stamped by the deepest of
/// `contacts` over its centre `p`: its push, its crush (the deeper of the two while the texel was
/// touched within [`TRAMPLE_MERGE_AGE`]) and age 0. Rounded to half floats as the map stores it.
pub fn stamp_texel(
    previous: Option<Vec4>,
    p: Vec2,
    contacts: &[TrampleContact],
    advance: f32,
) -> Vec4 {
    let mut texel = match previous {
        Some(v) => Vec4::new(v.x, v.y, v.z, (v.w + advance).min(TRAMPLE_REST_AGE)),
        None => TRAMPLE_REST,
    };
    let mut best = TRAMPLE_REST_CRUSH;
    let mut push = None;
    for c in contacts {
        if let Some((crush, dir)) = c.touch(p)
            && crush < best
        {
            best = crush;
            push = Some(dir);
        }
    }
    if let Some(dir) = push {
        texel = if texel.w < TRAMPLE_MERGE_AGE && texel.z <= best {
            Vec4::new(texel.x, texel.y, texel.z, 0.0)
        } else {
            Vec4::new(dir.x, dir.y, best, 0.0)
        };
    }
    texel.map(round_f16)
}

/// The trample map on the CPU (the reference of the GPU's, for tests and tools): its window and
/// its texels by slot.
#[derive(Clone, Debug)]
pub struct TrampleField {
    window: Option<TrampleWindow>,
    texels: Vec<Vec4>,
}

impl TrampleField {
    /// A map of `texels × texels`, all at rest.
    pub fn new(texels: u32) -> Self {
        Self {
            window: None,
            texels: vec![TRAMPLE_REST; (texels * texels) as usize],
        }
    }

    /// One frame: the map moved to `window`, aged by `advance` and stamped by `contacts`.
    pub fn step(&mut self, window: TrampleWindow, contacts: &[TrampleContact], advance: f32) {
        let n = window.texels;
        let before = self.window.filter(|w| w.texels == n);
        for y in 0..n {
            for x in 0..n {
                let slot = UVec2::new(x, y);
                let w = window.texel_of(slot);
                let k = (y * n + x) as usize;
                let previous = before.filter(|b| b.contains(w)).map(|_| self.texels[k]);
                self.texels[k] = stamp_texel(previous, window.centre(w), contacts, advance);
            }
        }
        self.window = Some(window);
    }

    /// Its window, once stepped.
    pub fn window(&self) -> Option<TrampleWindow> {
        self.window
    }

    /// The texel in `slot`.
    pub fn texel(&self, slot: UVec2) -> Vec4 {
        let n = self.window.map_or(0, |w| w.texels);
        self.texels[(slot.y * n + slot.x) as usize]
    }

    /// The texels by slot, rows along x.
    pub fn texels(&self) -> &[Vec4] {
        &self.texels
    }
}

/// How the trample map bends a blade (the CPU reference of `grass.wgsl`'s `grass_trample_bend`):
/// the push's direction, the lean (rad from upright) it lays the blade at, how much that takes
/// over from the blade's own tilt and how flat the blade lies (0 upright to 1 flat), which darkens
/// less in the canopy and takes the trail's tint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrampleBend {
    pub dir: Vec2,
    pub lean: f32,
    pub weight: f32,
    pub flat: f32,
}

impl TrampleBend {
    /// No bend.
    pub const NONE: Self = Self {
        dir: Vec2::ZERO,
        lean: 0.0,
        weight: 0.0,
        flat: 0.0,
    };

    /// The blade's tilt (its lean and the wind's bend, rad along their direction) bent: towards
    /// the push at its lean, by its weight.
    pub fn tilt(&self, tilt: Vec2) -> Vec2 {
        if self.weight <= 0.0 {
            return tilt;
        }
        tilt.lerp(self.dir * self.lean, self.weight)
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The bend of a blade of `height` facing `facing` (unit, x, z) under the map's `sample` (push x,
/// z, crush, age) for a species recovering over `recovery` seconds: laid at `acos(crush /
/// height)` while fresh (its tip under the interactor's underside), rising as the age nears the
/// recovery; the push's direction, where the map's pushes cancel (under the axis), the blade's
/// own facing.
pub fn trample_bend(sample: Vec4, facing: Vec2, height: f32, recovery: f32) -> TrampleBend {
    let rise = smoothstep(0.0, recovery.max(TRAMPLE_AGE_STEP), sample.w);
    let lean = (sample.z.max(0.0) / height.max(1e-3))
        .clamp(0.0, 1.0)
        .acos()
        * (1.0 - rise);
    if lean <= 0.0 {
        return TrampleBend::NONE;
    }
    let push = Vec2::new(sample.x, sample.y);
    let mut dir = push + facing * (1.0 - (4.0 * push.length()).clamp(0.0, 1.0));
    dir = if dir.length_squared() > 1e-8 {
        dir.normalize()
    } else {
        facing
    };
    TrampleBend {
        dir,
        lean,
        weight: smoothstep(0.0, TRAMPLE_TAKE_OVER, lean),
        flat: lean / std::f32::consts::FRAC_PI_2,
    }
}

/// The trample map's clock: whole [`TRAMPLE_AGE_STEP`]s of the scene's time since the last frame,
/// the rest carried to the next (a clock going back, or jumping more than the rest age, advances
/// by the rest age at most).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TrampleClock {
    last: Option<f32>,
    carry: f32,
}

impl TrampleClock {
    /// The advance (s, a whole number of steps) from the last call's `time` to this one's.
    pub fn advance(&mut self, time: f32) -> f32 {
        let dt = self.last.map_or(0.0, |last| time - last);
        self.last = Some(time);
        self.carry = (self.carry + dt.max(0.0)).min(TRAMPLE_REST_AGE);
        let steps = (self.carry / TRAMPLE_AGE_STEP).floor();
        self.carry -= steps * TRAMPLE_AGE_STEP;
        steps * TRAMPLE_AGE_STEP
    }
}

/// `x` rounded to the nearest half float (ties to even), as the map stores it.
pub fn round_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// The IEEE half nearest `x` (ties to even).
pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let round = |value: u32, rem: u32, halfway: u32| {
        if rem > halfway || (rem == halfway && value & 1 == 1) {
            value + 1
        } else {
            value
        }
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        return sign | round(half, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    // A carry out of the mantissa steps the exponent, as it should.
    sign | round(((e as u32) << 10) | (mant >> 13), mant & 0x1fff, 0x1000) as u16
}

/// An IEEE half's value.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let mantissa = f32::from(h & 0x3ff);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(radius: f32, centre: Vec3) -> TrampleContact {
        TrampleContact {
            start: centre,
            end: centre,
            radius,
            at: Vec2::new(centre.x, centre.z),
            ground: 0.0,
            slope: Vec2::ZERO,
        }
    }

    #[test]
    fn halves_round_as_the_gpu_stores_them() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(1.0 + 1.0 / 4096.0), 1.0);
        assert_eq!(round_f16(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(round_f16(-0.333_333), -0.333_251_95);
        assert_eq!(round_f16(TRAMPLE_REST_CRUSH), TRAMPLE_REST_CRUSH);
        // Every age step is exact up to the rest age.
        for k in 0..=1024 {
            let age = k as f32 * TRAMPLE_AGE_STEP;
            assert_eq!(round_f16(age), age);
        }
    }

    #[test]
    fn a_sphere_crushes_under_its_underside_and_pushes_away_from_its_axis() {
        let c = flat(0.5, Vec3::new(0.0, 0.5, 0.0));
        let (crush, dir) = c.touch(Vec2::ZERO).unwrap();
        assert!(crush.abs() < 1e-6 && dir == Vec2::ZERO);
        let (crush, dir) = c.touch(Vec2::new(0.3, 0.0)).unwrap();
        assert!((crush - 0.1).abs() < 1e-6, "{crush}");
        assert_eq!(dir, Vec2::X);
        assert!(c.touch(Vec2::new(0.5, 0.0)).is_none());
        // On a slope the crush is measured from the plane under it.
        let tilted = TrampleContact {
            slope: Vec2::new(0.5, 0.0),
            ..c
        };
        let (crush, _) = tilted.touch(Vec2::new(-0.3, 0.0)).unwrap();
        assert!((crush - 0.25).abs() < 1e-6, "{crush}");
    }

    #[test]
    fn an_upright_capsule_stands_on_its_lower_end_and_a_lying_one_along_its_axis() {
        let upright = TrampleContact {
            start: Vec3::new(0.0, 1.5, 0.0),
            end: Vec3::new(0.0, 0.3, 0.0),
            ..flat(0.3, Vec3::ZERO)
        };
        assert!(upright.touch(Vec2::ZERO).unwrap().0.abs() < 1e-6);
        let log = TrampleContact {
            start: Vec3::new(-2.0, 0.3, 0.0),
            end: Vec3::new(2.0, 0.3, 0.0),
            ..flat(0.3, Vec3::ZERO)
        };
        let (crush, dir) = log.touch(Vec2::new(1.5, 0.2)).unwrap();
        assert!((crush - (0.3 - (0.09f32 - 0.04).sqrt())).abs() < 1e-6);
        assert_eq!(dir, Vec2::Y);
    }

    #[test]
    fn the_window_wraps_and_new_texels_start_at_rest() {
        let a = TrampleWindow::around(Vec3::new(0.1, 0.0, 0.1), 4.0, 8);
        let b = TrampleWindow::around(Vec3::new(0.6, 0.0, 0.1), 4.0, 8);
        assert_eq!(a.origin, IVec2::new(-4, -4));
        assert_eq!(b.origin, IVec2::new(-3, -4));
        for y in 0..8 {
            for x in 0..8 {
                let s = UVec2::new(x, y);
                assert_eq!(b.slot_of(b.texel_of(s)), s);
                assert!(b.contains(b.texel_of(s)));
            }
        }
        let mut field = TrampleField::new(8);
        let ball = flat(0.6, Vec3::new(-1.6, 0.6, 0.0));
        field.step(a, &[ball], 0.0);
        let w = IVec2::new(-4, 0);
        assert!(field.texel(a.slot_of(w)).z < 1.0);
        // The window moves on by a texel: texel -4 leaves, and texel 4 in its slot is new.
        field.step(b, &[], 0.5);
        assert_eq!(field.texel(b.slot_of(IVec2::new(4, 0))), TRAMPLE_REST);
        let kept = field.texel(b.slot_of(IVec2::new(-3, 0)));
        assert!(kept.z < 1.0 && kept.w == 0.5, "{kept}");
    }

    #[test]
    fn a_pass_keeps_its_deepest_crush_and_ages_from_its_last_touch() {
        let p = Vec2::new(0.0, 0.0);
        let mut texel = None;
        // A ball rolling along x over p: its front edge, its centre, its rear edge.
        for x in [-0.4, -0.2, 0.0, 0.2, 0.4] {
            texel = Some(stamp_texel(
                texel,
                p,
                &[flat(0.5, Vec3::new(x, 0.5, 0.0))],
                0.125,
            ));
        }
        let t = texel.unwrap();
        assert!(t.z < 1e-3 && t.w == 0.0, "{t}");
        // Long after, a lighter touch replaces it.
        let old = Vec4::new(0.0, 0.0, 0.0, 5.0);
        let t = stamp_texel(
            Some(old),
            Vec2::new(0.4, 0.0),
            &[flat(0.5, Vec3::new(0.0, 0.5, 0.0))],
            0.0,
        );
        assert!(t.z > 0.15 && t.w == 0.0 && t.x == 1.0, "{t}");
        // Ages stop at rest.
        let t = stamp_texel(Some(Vec4::new(0.0, 0.0, 0.0, 31.99)), p, &[], 1.0);
        assert_eq!(t.w, TRAMPLE_REST_AGE);
    }

    #[test]
    fn a_crushed_blade_lies_down_and_stands_up_over_its_recovery() {
        let facing = Vec2::Y;
        let push = Vec4::new(1.0, 0.0, 0.0, 0.0);
        let fresh = trample_bend(push, facing, 0.5, 4.0);
        assert!((fresh.lean - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!(fresh.weight, 1.0);
        assert_eq!(fresh.dir, Vec2::X);
        assert_eq!(fresh.tilt(Vec2::new(0.0, 0.3)), Vec2::new(fresh.lean, 0.0));
        // Half crushed: the tip at the underside, a half of the height.
        let half = trample_bend(Vec4::new(1.0, 0.0, 0.25, 0.0), facing, 0.5, 4.0);
        assert!((half.lean - std::f32::consts::FRAC_PI_3).abs() < 1e-5);
        // Rising monotonically, upright at the recovery and after.
        let mut last = fresh.lean;
        for k in 1..=40 {
            let b = trample_bend(Vec4::new(1.0, 0.0, 0.0, k as f32 * 0.1), facing, 0.5, 4.0);
            assert!(b.lean <= last);
            last = b.lean;
        }
        assert_eq!(
            trample_bend(push.with_w(4.0), facing, 0.5, 4.0),
            TrampleBend::NONE
        );
        assert_eq!(
            trample_bend(TRAMPLE_REST, facing, 0.5, 4.0),
            TrampleBend::NONE
        );
        assert_eq!(
            TrampleBend::NONE.tilt(Vec2::new(0.2, 0.1)),
            Vec2::new(0.2, 0.1)
        );
        // Under the axis the pushes cancel: the blade lies along its own facing.
        let under = trample_bend(Vec4::new(0.0, 0.0, 0.0, 0.0), facing, 0.5, 4.0);
        assert_eq!(under.dir, facing);
    }

    #[test]
    fn the_clock_advances_in_whole_steps_and_carries_the_rest() {
        let mut clock = TrampleClock::default();
        assert_eq!(clock.advance(10.0), 0.0);
        let mut total = 0.0;
        for k in 1..=60 {
            total += clock.advance(10.0 + k as f32 / 60.0);
        }
        assert!((total - 1.0).abs() <= TRAMPLE_AGE_STEP, "{total}");
        assert_eq!(total % TRAMPLE_AGE_STEP, 0.0);
        assert_eq!(clock.advance(5.0), 0.0);
        assert_eq!(clock.advance(1000.0), TRAMPLE_REST_AGE);
    }

    #[test]
    fn contacts_keep_the_nearest_over_grass_that_reach_into_it() {
        let window = TrampleWindow::around(Vec3::ZERO, 16.0, 64);
        let ground = |p: Vec2| (p.x < 100.0).then_some((0.0, Vec2::ZERO));
        let mut list: Vec<_> = (0..20)
            .map(|k| GrassInteractor::sphere(Vec3::new(k as f32 * 0.3, 0.4, 0.0), 0.5))
            .collect();
        list.push(GrassInteractor::sphere(Vec3::new(0.0, 5.0, 0.0), 0.5));
        list.push(GrassInteractor::sphere(Vec3::new(50.0, 0.4, 0.0), 0.5));
        list.push(GrassInteractor::sphere(Vec3::new(150.0, 0.4, 0.0), 0.5));
        let c = contacts(&list, ground, Vec3::ZERO, &window, 1.0);
        assert_eq!(c.len(), MAX_GRASS_INTERACTORS);
        assert_eq!(c[0].start, Vec3::new(0.0, 0.4, 0.0));
        assert!(c.iter().all(|c| c.start.x < 8.0 && c.start.y < 1.0));
    }
}
