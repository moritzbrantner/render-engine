//! Cloud shadows (#374): broad, slowly drifting shade from a cloud layer the scene does not
//! draw, for large outdoor views. One tileable, low-frequency coverage field over a horizontal
//! layer `height` metres up drifts with `velocity` on `Scene::time`; each lit point looks it up
//! where the line towards the sun crosses the layer, and the sun's direct light there loses up to
//! `shade` of itself under a cloud. Only the sun's direct light: the sky, ambient and environment
//! light, the moon and the point and spot lights stay as they are.
//!
//! A shadow-only prototype, not a physically complete sky: the sky draws no clouds (its
//! atmosphere stays clear), the coverage takes nothing from the sky's light, and the height fog's
//! sun glow, its light shafts and the distance fog's sun inscattering stay clear too.
//!
//! The field is three octaves of value noise over integer-hashed lattices (`lowbias32`) that
//! repeat every [`PERIOD`] cells of `scale` metres, so the same field is the same at any distance
//! from the origin and at any time, the finer octaves drifting a little faster and across the
//! wind so the clouds change shape as they go. It costs about 150 ALU per shaded fragment (no
//! texture, no pass, no draw). [`visibility`] is the reference `lit.wgsl` and three-lighting
//! compute.

use glam::{Vec2, Vec3, Vec4, Vec4Swizzles};

/// Cells of the coarsest octave after which the field repeats (finer octaves repeat after as
/// many metres): it tiles every `PERIOD × scale` metres.
pub const PERIOD: u32 = 32;

/// Below this sine of the sun's elevation (about 11.5°), the projection onto the layer takes the
/// sun as this high: shade stays bounded and continuous at sunrise and sunset instead of
/// stretching out to the horizon.
pub const MIN_SUN_HEIGHT: f32 = 0.2;

/// The shade fades out over the last metres below the layer; at and above it there is none.
pub const FADE_BELOW: f32 = 100.0;

/// Each octave's weight, drift (a factor of `velocity` and a turn, radians) and salt.
const OCTAVES: [(f32, f32, f32, u32); 3] = [
    (0.55, 1.0, 0.0, 0x2c1b_3c6d),
    (0.30, 1.25, 0.35, 0x297a_2d39),
    (0.15, 1.6, -0.5, 0x632b_e5ab),
];

/// The contrast the summed octaves are stretched by around 0.5 (sums of value noise bunch up
/// around their mean), so `coverage` spans clear to overcast.
const CONTRAST: f32 = 1.8;

/// Moving cloud shadows, per viewport (`Viewport::set_cloud_shadows`). `None` (the default)
/// leaves frames byte-identical to a build without them, as does `coverage` or `shade` 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudShadows {
    /// The cloud layer's height (m, world y). Surfaces at and above it take no shade.
    pub height: f32,
    /// About how far apart clouds are (m): the coarsest octave's lattice spacing. The field
    /// repeats every [`PERIOD`] × `scale` metres.
    pub scale: f32,
    /// How much of the sky the clouds cover, 0 clear to 1 overcast.
    pub coverage: f32,
    /// How soft the clouds' edges are, in the field's units: 0.05 crisp, 0.5 very soft.
    pub softness: f32,
    /// The share of the sun's direct light the thickest cloud takes, 0 to 1.
    pub shade: f32,
    /// How fast the clouds drift (m/s, world x and z); the consumer may follow its wind.
    pub velocity: Vec2,
}

impl Default for CloudShadows {
    /// Fair-weather cumulus: a layer 1200 m up, clouds about 600 m apart covering about half of
    /// the sky with soft edges, taking up to 70 % of the sun, drifting at 8 m/s.
    fn default() -> Self {
        Self {
            height: 1200.0,
            scale: 600.0,
            coverage: 0.5,
            softness: 0.2,
            shade: 0.7,
            velocity: Vec2::new(7.0, 4.0),
        }
    }
}

/// The frame's cloud shadows as `lit.wgsl` reads them: x height, y 1 / scale, z shade, w 1 when
/// on; x the coverage's bias, y 1 / softness, z the clamped coverage; then each octave's drift (in coarsest-octave cells,
/// wrapped into the period): octaves 0 and 1, then 2.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FrameFields {
    pub(crate) params: Vec4,
    pub(crate) cover: Vec4,
    pub(crate) drift: [Vec4; 2],
}

/// [`FrameFields`] at `time` (s); zero (off) without clouds, coverage or shade.
pub(crate) fn frame_fields(clouds: Option<&CloudShadows>, time: f32) -> FrameFields {
    let Some(c) = clouds.filter(|c| c.coverage > 0.0 && c.shade > 0.0) else {
        return FrameFields::default();
    };
    let scale = c.scale.max(1.0);
    let softness = c.softness.max(1e-3);
    let coverage = c.coverage.min(1.0);
    // The field moves downwind: a point looks up the pattern `velocity × time` upwind of it.
    // The drift in f64 and wrapped into the period, so it keeps its precision at any time.
    let period = f64::from(PERIOD);
    let drift = OCTAVES.map(|(_, speed, turn, _)| {
        let v = Vec2::from_angle(turn).rotate(c.velocity) * speed;
        let cells =
            |v: f32| (-f64::from(v) * f64::from(time) / f64::from(scale)).rem_euclid(period) as f32;
        Vec2::new(cells(v.x), cells(v.y))
    });
    FrameFields {
        params: Vec4::new(c.height, 1.0 / scale, c.shade.min(1.0), 1.0),
        cover: Vec4::new(
            coverage * (1.0 + softness) - 1.0,
            1.0 / softness,
            coverage,
            0.0,
        ),
        drift: [
            Vec4::new(drift[0].x, drift[0].y, drift[1].x, drift[1].y),
            Vec4::new(drift[2].x, drift[2].y, 0.0, 0.0),
        ],
    }
}

fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A lattice cell's number in [0, 1), the lattice repeating every `mask + 1` cells.
fn hash(x: i32, y: i32, mask: u32, salt: u32) -> f32 {
    let id = (y as u32 & mask) * (mask + 1) + (x as u32 & mask);
    (crate::material::roof_wear::lowbias32(id ^ salt) >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Value noise in [0, 1] with a cubic fade: `lit.wgsl`'s `cloud_noise`.
fn noise(q: Vec2, mask: u32, salt: u32) -> f32 {
    let i = q.floor();
    let (x, y) = (i.x as i32, i.y as i32);
    let f = q - i;
    let w = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let a = hash(x, y, mask, salt);
    let b = hash(x + 1, y, mask, salt);
    let c = hash(x, y + 1, mask, salt);
    let d = hash(x + 1, y + 1, mask, salt);
    let bottom = a + (b - a) * w.x;
    let top = c + (d - c) * w.x;
    bottom + (top - bottom) * w.y
}

/// How thick the cloud is over the layer point `q` (in coarsest-octave cells): `lit.wgsl`'s
/// `cloud_cover_at`.
fn cover_at(f: &FrameFields, q: Vec2) -> f32 {
    if f.cover.z == 1.0 {
        return 1.0;
    }
    let drift = [f.drift[0].xy(), f.drift[0].zw(), f.drift[1].xy()];
    let mut n = 0.0;
    for (k, &(weight, _, _, salt)) in OCTAVES.iter().enumerate() {
        let mask = (PERIOD << k) - 1;
        n += weight * noise((q + drift[k]) * (1 << k) as f32, mask, salt);
    }
    let n = (0.5 + CONTRAST * (n - 0.5)).clamp(0.0, 1.0);
    smoothstep01((n + f.cover.x) * f.cover.y)
}

/// How thick the cloud is over the layer point `p` (world x, z, m) at `time` (s): 0 clear sky,
/// 1 the thickest cloud. 0 everywhere without coverage.
pub fn cover(clouds: &CloudShadows, p: Vec2, time: f32) -> f32 {
    let f = frame_fields(Some(clouds), time);
    if f.params.w <= 0.0 {
        return 0.0;
    }
    cover_at(&f, p * f.params.y)
}

/// The share of the sun's direct light that reaches `world` (m) through the clouds at `time` (s),
/// the sun towards `to_sun` (a unit vector): 1 in clear sky down to `1 − shade` under the
/// thickest cloud. The reference of `lit.wgsl`'s `cloud_shadow` and three-lighting's
/// `cloudShadowVisibility`; 1 everywhere without coverage or shade.
pub fn visibility(clouds: &CloudShadows, world: Vec3, to_sun: Vec3, time: f32) -> f32 {
    let rise = clouds.height - world.y;
    if rise <= 0.0 {
        return 1.0;
    }
    let f = frame_fields(Some(clouds), time);
    if f.params.w <= 0.0 {
        return 1.0;
    }
    let along = Vec2::new(to_sun.x, to_sun.z) * (rise / to_sun.y.max(MIN_SUN_HEIGHT));
    let q = (Vec2::new(world.x, world.z) + along) * f.params.y;
    1.0 - f.params.z * cover_at(&f, q) * (rise / FADE_BELOW).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SUN: Vec3 = Vec3::new(0.3, 0.9, 0.2);

    fn sun() -> Vec3 {
        SUN.normalize()
    }

    #[test]
    fn deterministic_and_bounded() {
        let c = CloudShadows::default();
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for i in 0..2000 {
            let p = Vec3::new(i as f32 * 7.3 - 5000.0, (i % 17) as f32, i as f32 * -3.1);
            let v = visibility(&c, p, sun(), 37.5);
            assert_eq!(v.to_bits(), visibility(&c, p, sun(), 37.5).to_bits());
            assert!((1.0 - c.shade..=1.0).contains(&v), "{v}");
            lo = lo.min(v);
            hi = hi.max(v);
        }
        // Both clear sky and full cloud along the line.
        assert_eq!(hi, 1.0);
        assert!(lo < 1.0 - 0.95 * c.shade, "{lo}");
    }

    #[test]
    fn off_without_coverage_or_shade() {
        for c in [
            CloudShadows {
                coverage: 0.0,
                ..CloudShadows::default()
            },
            CloudShadows {
                shade: 0.0,
                ..CloudShadows::default()
            },
        ] {
            assert_eq!(frame_fields(Some(&c), 3.0), FrameFields::default());
            for i in 0..200 {
                let p = Vec3::new(i as f32 * 41.0, 0.0, i as f32 * -13.0);
                assert_eq!(visibility(&c, p, sun(), i as f32), 1.0);
            }
        }
        assert_eq!(frame_fields(None, 3.0), FrameFields::default());
    }

    #[test]
    fn overcast_shades_everywhere_alike() {
        let c = CloudShadows {
            coverage: 1.0,
            ..CloudShadows::default()
        };
        for i in 0..200 {
            let p = Vec3::new(i as f32 * 41.0, 0.0, i as f32 * -13.0);
            assert_eq!(visibility(&c, p, sun(), i as f32), 1.0 - c.shade);
        }
    }

    #[test]
    fn coverage_is_the_share_of_shaded_ground() {
        let shaded = |coverage: f32| {
            let c = CloudShadows {
                coverage,
                ..CloudShadows::default()
            };
            let n = 100;
            let mut count = 0;
            for i in 0..n {
                for j in 0..n {
                    let p = Vec2::new(i as f32, j as f32) * 97.0;
                    count += u32::from(cover(&c, p, 0.0) > 0.5);
                }
            }
            count as f32 / (n * n) as f32
        };
        let shares: Vec<f32> = [0.1, 0.3, 0.5, 0.7, 0.9].map(shaded).to_vec();
        assert!(shares.windows(2).all(|w| w[0] < w[1]), "{shares:?}");
        assert!(shares[0] < 0.08 && shares[4] > 0.92, "{shares:?}");
        assert!((0.3..0.7).contains(&shares[2]), "{shares:?}");
    }

    /// The field is continuous: no step anywhere along a long line (terrain tiles' edges, the
    /// lattice's cells and the period's seams included), and it repeats every period.
    #[test]
    fn continuous_across_tiles_and_periodic() {
        let c = CloudShadows::default();
        let tile = PERIOD as f32 * c.scale;
        // Along a line a little longer than the period, through the origin and the period's
        // seam: each quarter-metre step changes the cover by at most the field's steepest slope
        // (each octave's fade at most 1.5 per cell, stretched, then the edge's smoothstep).
        let dir = Vec2::new(1.0, 0.37).normalize();
        let step = 0.25;
        let slope = 1.5 / c.softness * CONTRAST * 1.5 * (0.55 + 2.0 * 0.3 + 4.0 * 0.15) / c.scale;
        let bound = 1.01 * slope * step + 1e-5;
        let start = Vec2::new(-130.0, 7.0);
        let mut previous = cover(&c, start, 5.0);
        let mut largest = 0.0f32;
        for i in 1..((tile * 1.1 / step) as usize) {
            let v = cover(&c, start + dir * (i as f32 * step), 5.0);
            largest = largest.max((v - previous).abs());
            assert!(
                (v - previous).abs() <= bound,
                "step {i}: {v} after {previous}"
            );
            previous = v;
        }
        assert!(
            largest > 0.1 * bound,
            "the line crosses cloud edges: {largest}"
        );
        for i in 0..100 {
            let p = Vec2::new(i as f32 * 31.0, i as f32 * 17.0);
            let a = cover(&c, p, 2.0);
            assert!((a - cover(&c, p + Vec2::new(tile, -tile), 2.0)).abs() < 1e-3);
        }
    }

    /// The shade drifts smoothly with the clouds' velocity: a little later it has moved
    /// `velocity × dt` downwind, and it changes slowly in between.
    #[test]
    fn drifts_with_the_velocity() {
        let c = CloudShadows::default();
        let row = |offset: Vec2, t: f32| -> Vec<f32> {
            (0..400)
                .map(|i| cover(&c, Vec2::new(i as f32 * 5.0, 300.0) + offset, t))
                .collect()
        };
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>();
        let now = row(Vec2::ZERO, 100.0);
        let later = row(c.velocity * 10.0, 110.0);
        let still = row(Vec2::ZERO, 110.0);
        assert!(diff(&later, &now) < 0.5 * diff(&still, &now));
        // A frame later (60 Hz), nothing jumps.
        let next = row(Vec2::ZERO, 100.0 + 1.0 / 60.0);
        assert!(now.iter().zip(&next).all(|(a, b)| (a - b).abs() < 0.01));
        // Long into a session the drift keeps its precision.
        let late = cover(&c, Vec2::new(10.0, 20.0), 1.0e6);
        let late_next = cover(&c, Vec2::new(10.0, 20.0), 1.0e6 + 1.0 / 60.0);
        assert!((late - late_next).abs() < 0.01);
    }

    /// The point under the cloud is where the line towards the sun meets the layer; a low sun
    /// stays bounded; at and above the layer nothing is shaded.
    #[test]
    fn projects_towards_the_sun() {
        let c = CloudShadows::default();
        let to_sun = sun();
        let ground = Vec3::new(120.0, 4.0, -60.0);
        let rise = c.height - ground.y;
        let layer = ground + to_sun * (rise / to_sun.y);
        let want = 1.0 - c.shade * cover(&c, Vec2::new(layer.x, layer.z), 9.0);
        assert!((visibility(&c, ground, to_sun, 9.0) - want).abs() < 1e-4);
        // Grass and the ground under it, a few centimetres apart, share their shade.
        let blade = ground + Vec3::new(0.0, 0.3, 0.0);
        assert!((visibility(&c, blade, to_sun, 9.0) - want).abs() < 2e-3);
        // A sun on the horizon or under it projects no further than one at MIN_SUN_HEIGHT.
        let low = Vec3::new(1.0, 0.0, 0.0);
        let clamped = 1.0
            - c.shade
                * cover(
                    &c,
                    Vec2::new(ground.x + rise / MIN_SUN_HEIGHT, ground.z),
                    9.0,
                );
        assert!((visibility(&c, ground, low, 9.0) - clamped).abs() < 1e-4);
        assert!(visibility(&c, ground, Vec3::new(1.0, -0.1, 0.0).normalize(), 9.0).is_finite());
        assert_eq!(
            visibility(&c, Vec3::new(0.0, c.height + 5.0, 0.0), to_sun, 9.0),
            1.0
        );
    }

    /// The values three-lighting's `cloud-shadows.test.js` checks its port against.
    #[test]
    fn the_reference_matches_three_lightings() {
        let c = CloudShadows::default();
        let to_sun = Vec3::new(0.3, 0.8, -0.2).normalize();
        let got = [
            visibility(&c, Vec3::new(-448.0, 3.0, -44.0), to_sun, 47.0),
            visibility(&c, Vec3::new(-60.0, 3.0, 120.0), to_sun, 47.0),
            visibility(&c, Vec3::new(716.0, 3.0, 448.0), to_sun, 47.0),
            visibility(&c, Vec3::new(1395.0, 3.0, 735.0), to_sun, 47.0),
        ];
        let want = [0.863_303, 0.456_489, 0.821_68, 0.351_311];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{got:?}");
        }
    }
}
