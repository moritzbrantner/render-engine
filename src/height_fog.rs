//! Height fog and mist volumes (#279): fog whose density falls off with height above a base
//! level, plus local mist (boxes and spheres) for valley and forest-floor mist. Both are
//! integrated analytically along each lit fragment's view ray, so they cost a few ALU per
//! fragment on every quality profile, and blend over the fragment before the distance fog
//! ([`Fog`](crate::scene::Fog)) and the sky's aerial perspective.
//!
//! Bevy has no height fog (its `DistanceFog` falls off with distance only and its
//! `VolumetricFog` ray-marches), so this extends the engine's fog rather than porting one. The
//! colour and sun glow follow `DistanceFog`'s conventions: the colour is blended into the
//! exposed HDR colour as it is, and the sun glow adds `directional_light_color` times the exposed
//! sun light, shaped by `max(dot(view, to_sun), 0)^exponent` and the sun's shadow at the
//! fragment, so mist glows towards the sun.
//!
//! [`optical_depth`] is the reference `lit.wgsl` and three-lighting compute.

use glam::{Vec3, Vec4};

/// How many [`MistVolume`]s a frame shades; later ones are left out.
pub const MAX_MIST_VOLUMES: usize = 8;

/// Fog that thickens towards the ground, per viewport (`Viewport::set_height_fog`). `None` (the
/// default) leaves frames byte-identical to a build without it.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightFog {
    /// Linear RGB fog colour, blended into the exposed colour as it is (like
    /// [`Fog::color`](crate::scene::Fog::color)).
    pub color: Vec3,
    /// Extinction at and below `base_height` (1/m): the fog hides an object `3 / density` metres
    /// away at 95 %. 0 leaves only the mist volumes.
    pub density: f32,
    /// The level (m) below which the fog is at its full density.
    pub base_height: f32,
    /// How fast the density falls off above `base_height` (1/m): `density × e^(-falloff · h)` at
    /// `h` metres above it. 0 keeps it uniform.
    pub falloff: f32,
    /// Sun glow: `rgb × a` times the exposed sun colour joins the fog colour where the view looks
    /// towards the sun, attenuated by the sun's shadow at the fragment (like
    /// [`Fog::directional_light_color`](crate::scene::Fog::directional_light_color)). `a = 0`
    /// turns it off.
    pub directional_light_color: Vec4,
    /// Sharpness of the sun glow: `max(dot(view, to_sun), 0)^exponent`.
    pub directional_light_exponent: f32,
    /// Local mist in the fog's colour, at most [`MAX_MIST_VOLUMES`].
    pub volumes: Vec<MistVolume>,
    /// With [`LightShafts`] on (`Viewport::set_light_shafts`), how far (m) along each view ray
    /// the sun glow is ray-marched through the sun's shadows; beyond it the glow stays analytic.
    pub shaft_distance: f32,
}

impl Default for HeightFog {
    /// Light ground fog: grey-blue, 0.02/m at and below 0 m, halving every 7 m above, with a warm
    /// sun glow, shafts marched over 60 m.
    fn default() -> Self {
        Self {
            color: Vec3::new(0.35, 0.4, 0.45),
            density: 0.02,
            base_height: 0.0,
            falloff: 0.1,
            directional_light_color: Vec4::new(1.0, 0.9, 0.7, 0.5),
            directional_light_exponent: 8.0,
            volumes: Vec::new(),
            shaft_distance: 60.0,
        }
    }
}

/// Volumetric light shafts (#279) through the [`HeightFog`]'s sun glow, per viewport
/// (`Viewport::set_light_shafts`): the glow is ray-marched through the sun's shadow cascades
/// over the first [`HeightFog::shaft_distance`] metres of each view ray, so leaves, trunks and
/// walls cut the light into shafts. Off, the glow takes the sun's shadow at the fragment only.
/// The quality profiles set it: off on low, half resolution on medium, full on high.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LightShafts {
    /// The analytic glow alone (the default).
    #[default]
    Off,
    /// Marched at half the render resolution per axis, 24 steps a ray, and upsampled by depth.
    Half,
    /// Marched at the render resolution, 32 steps a ray.
    Full,
}

impl LightShafts {
    /// Steps along each ray.
    pub fn steps(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Half => 24,
            Self::Full => 32,
        }
    }

    /// Render pixels per marched texel, per axis.
    pub fn scale(self) -> u32 {
        match self {
            Self::Off | Self::Full => 1,
            Self::Half => 2,
        }
    }

    /// Its name in `quality-profiles.json`: `off`, `half` or `full`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Half => "half",
            Self::Full => "full",
        }
    }
}

/// The fog's extinction (1/m) at `p`: the layer plus every mist volume, the density field the
/// light shafts march and [`optical_depth`] integrates (a soft box's ramp is linear here, two
/// steps there).
pub fn density(fog: &HeightFog, p: Vec3) -> f32 {
    let mut d = fog.density * (-fog.falloff * (p.y - fog.base_height).max(0.0)).exp();
    for v in fog.volumes.iter().take(MAX_MIST_VOLUMES) {
        d += match v.shape {
            MistShape::Sphere { center, radius } => {
                v.density * (1.0 - (p - center).length_squared() / (radius * radius)).max(0.0)
            }
            MistShape::Box {
                min,
                max,
                falloff,
                edge,
            } => {
                let inside = (p - min).min(max - p).min_element();
                if inside <= 0.0 {
                    continue;
                }
                let ramp = if edge > 0.0 {
                    (inside / edge).min(1.0)
                } else {
                    1.0
                };
                v.density * ramp * (-falloff * (p.y - min.y)).exp()
            }
        };
    }
    d
}

/// A patch of mist: a [`MistShape`] filled with fog of its own density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MistVolume {
    pub shape: MistShape,
    /// Extinction (1/m) where the mist is thickest.
    pub density: f32,
}

/// How a viewport's fogged surfaces integrate the [`MistVolume`]s (#301,
/// `Viewport::set_mist_evaluation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MistEvaluation {
    /// Once per frame into a grid: per tile of an even split of the view (72 down, as many
    /// across as keeps them square: about 15 px at 1080p), the volumes' optical depth along the
    /// tile's centre ray at 64 distances from the eye (quadratic between the nearest and
    /// farthest volume), computed analytically as [`PerFragment`](Self::PerFragment) does; each
    /// fogged fragment of the main view interpolates it, so its cost no longer grows with the
    /// volumes or the overdraw. Exact at the slices and tile centres, interpolated between them.
    /// Water reflections integrate per fragment.
    #[default]
    Grid,
    /// Each fogged fragment integrates every volume along its own ray (the reference, and
    /// three-lighting's WebGL 2 port).
    PerFragment,
}

/// The bounds a viewpoint at `eye` sees the mist `volumes` within: the nearest and farthest
/// distance (m) of any volume's bounding sphere, 0 inside one; `None` without volumes.
pub(crate) fn mist_distances(volumes: &[MistVolume], eye: Vec3) -> Option<(f32, f32)> {
    let spheres = volumes
        .iter()
        .take(MAX_MIST_VOLUMES)
        .map(|v| match v.shape {
            MistShape::Sphere { center, radius } => (center, radius),
            MistShape::Box { min, max, .. } => ((min + max) * 0.5, (max - min).length() * 0.5),
        });
    spheres.fold(None, |range, (center, radius)| {
        let d = center.distance(eye);
        let (near, far) = ((d - radius).max(0.0), d + radius);
        Some(range.map_or((near, far), |(n, f): (f32, f32)| (n.min(near), f.max(far))))
    })
}

/// Where a [`MistVolume`] is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MistShape {
    /// An axis-aligned box: valley mist. The density falls off with height above its floor
    /// (`density × e^(-falloff · h)`) and ramps up over `edge` metres inside each face.
    Box {
        min: Vec3,
        max: Vec3,
        /// 1/m; 0 keeps the box uniform.
        falloff: f32,
        /// How far (m) the mist fades in from each face; 0 for hard faces.
        edge: f32,
    },
    /// A sphere, thickest at its centre and thinning to nothing at its surface
    /// (`density × (1 − r² / radius²)`): a patch of forest-floor mist.
    Sphere { center: Vec3, radius: f32 },
}

impl HeightFog {
    /// Uniform fog `density` below `base_height`, falling off by `falloff` above, in `color`.
    pub fn new(color: Vec3, density: f32, base_height: f32, falloff: f32) -> Self {
        Self {
            color,
            density,
            base_height,
            falloff,
            directional_light_color: Vec4::ZERO,
            ..Self::default()
        }
    }

    /// The same fog with `volume` added.
    #[must_use]
    pub fn with_volume(mut self, volume: MistVolume) -> Self {
        self.volumes.push(volume);
        self
    }

    /// The same fog glowing in `color` (rgb × a) towards the sun, `exponent` sharp.
    #[must_use]
    pub fn with_sun_glow(mut self, color: Vec4, exponent: f32) -> Self {
        self.directional_light_color = color;
        self.directional_light_exponent = exponent;
        self
    }
}

/// `∫ e^(-k·h) dt` over a straight path of `length` metres from height `h0` to `h1` (both above
/// the base, so `h ≥ 0`): exact, and stable where the path is nearly level.
fn exponential_height_integral(k: f32, h0: f32, h1: f32, length: f32) -> f32 {
    let x = k * (h1 - h0);
    if x.abs() < 1e-3 {
        length * (-k * 0.5 * (h0 + h1)).exp()
    } else {
        length * ((-k * h0).exp() - (-k * h1).exp()) / x
    }
}

/// The optical depth of the height layer over the path from `a` to `b` (`length` metres).
fn layer_depth(density: f32, base: f32, falloff: f32, a: Vec3, b: Vec3, length: f32) -> f32 {
    let h0 = a.y - base;
    let h1 = b.y - base;
    if h0 <= 0.0 && h1 <= 0.0 {
        return density * length;
    }
    let (below, above, lo, hi) = if h0 < 0.0 {
        let f = h0 / (h0 - h1);
        (length * f, length * (1.0 - f), 0.0, h1)
    } else if h1 < 0.0 {
        let f = h0 / (h0 - h1);
        (length * (1.0 - f), length * f, h0, 0.0)
    } else {
        (0.0, length, h0, h1)
    };
    density * (below + exponential_height_integral(falloff, lo, hi, above))
}

/// Where the ray `origin + t · dir` is inside the box, as `(t0, t1)` clipped to `[0, length]`.
fn slab(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3, length: f32) -> Option<(f32, f32)> {
    let tiny = Vec3::splat(1e-8);
    let inv = Vec3::select(dir.abs().cmplt(tiny), tiny, dir).recip();
    let a = (min - origin) * inv;
    let b = (max - origin) * inv;
    let t0 = a.min(b).max_element().max(0.0);
    let t1 = a.max(b).min_element().min(length);
    (t1 > t0).then_some((t0, t1))
}

/// A mist volume's optical depth over the first `length` metres of the ray `origin + t · dir`
/// (`dir` a unit vector).
fn volume_depth(volume: &MistVolume, origin: Vec3, dir: Vec3, length: f32) -> f32 {
    match volume.shape {
        MistShape::Sphere { center, radius } => {
            let tc = (center - origin).dot(dir);
            let b2 = (center - origin).length_squared() - tc * tc;
            let w2 = radius * radius - b2;
            if w2 <= 0.0 {
                return 0.0;
            }
            let w = w2.sqrt();
            let s0 = (0.0f32).max(tc - w) - tc;
            let s1 = length.min(tc + w) - tc;
            if s1 <= s0 {
                return 0.0;
            }
            let r2 = radius * radius;
            volume.density
                * ((1.0 - b2 / r2) * (s1 - s0) - (s1 * s1 * s1 - s0 * s0 * s0) / (3.0 * r2))
        }
        MistShape::Box {
            min,
            max,
            falloff,
            edge,
        } => {
            // A linear ramp over `edge` inside each face, as the mean of two nested boxes.
            let steps = if edge > 0.0 { 2 } else { 1 };
            let mut sum = 0.0;
            for i in 0..steps {
                let inset = if edge > 0.0 {
                    edge * (i as f32 + 0.5) / steps as f32
                } else {
                    0.0
                };
                let lo = min + inset;
                let hi = max - inset;
                if lo.cmpge(hi).any() {
                    break;
                }
                let Some((t0, t1)) = slab(origin, dir, lo, hi, length) else {
                    break;
                };
                let a = origin + dir * t0;
                let b = origin + dir * t1;
                sum += exponential_height_integral(falloff, a.y - min.y, b.y - min.y, t1 - t0);
            }
            volume.density * sum / steps as f32
        }
    }
}

/// The fog's optical depth along the view ray from `eye` to `world`, over its first `distance`
/// metres: the height layer plus every mist volume. `lit.wgsl` and three-lighting compute the
/// same.
pub fn optical_depth(fog: &HeightFog, eye: Vec3, world: Vec3, distance: f32) -> f32 {
    let to = world - eye;
    let full = to.length();
    if full <= 0.0 {
        return 0.0;
    }
    let dir = to / full;
    let length = distance.min(full);
    let end = eye + dir * length;
    let mut depth = layer_depth(fog.density, fog.base_height, fog.falloff, eye, end, length);
    for v in fog.volumes.iter().take(MAX_MIST_VOLUMES) {
        depth += volume_depth(v, eye, dir, length);
    }
    depth
}

/// How much of `world`'s colour reaches `eye` through the fog: `e^-optical_depth`.
pub fn transmittance(fog: &HeightFog, eye: Vec3, world: Vec3) -> f32 {
    (-optical_depth(fog, eye, world, f32::INFINITY)).exp()
}

/// The frame uniform's height fog fields: colour and density; base, falloff, sun-glow exponent
/// and 1 when on; sun-glow colour; the volume count; and three vec4s per volume.
pub(crate) struct FrameFields {
    pub color: Vec4,
    pub params: Vec4,
    pub glow: Vec4,
    pub count: u32,
    pub volumes: [Vec4; 3 * MAX_MIST_VOLUMES],
}

pub(crate) fn frame_fields(fog: Option<&HeightFog>) -> FrameFields {
    let mut f = FrameFields {
        color: Vec4::ZERO,
        params: Vec4::ZERO,
        glow: Vec4::ZERO,
        count: 0,
        volumes: [Vec4::ZERO; 3 * MAX_MIST_VOLUMES],
    };
    let Some(fog) = fog else {
        return f;
    };
    f.color = fog.color.extend(fog.density.max(0.0));
    f.params = Vec4::new(
        fog.base_height,
        fog.falloff.max(0.0),
        fog.directional_light_exponent,
        1.0,
    );
    f.glow = fog.directional_light_color;
    for (i, v) in fog.volumes.iter().take(MAX_MIST_VOLUMES).enumerate() {
        let (a, b, c) = match v.shape {
            // w of the second: 0 a box, 1 a sphere.
            MistShape::Box {
                min,
                max,
                falloff,
                edge,
            } => (
                min.extend(v.density),
                max.extend(0.0),
                Vec4::new(falloff.max(0.0), edge.max(0.0), 0.0, 0.0),
            ),
            MistShape::Sphere { center, radius } => (
                center.extend(v.density),
                Vec4::new(radius, 0.0, 0.0, 1.0),
                Vec4::ZERO,
            ),
        };
        f.volumes[3 * i] = a;
        f.volumes[3 * i + 1] = b;
        f.volumes[3 * i + 2] = c;
        f.count = i as u32 + 1;
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The optical depth by the midpoint rule over many steps.
    fn marched(fog: &HeightFog, eye: Vec3, world: Vec3) -> f32 {
        let n = 20_000;
        let length = (world - eye).length();
        let dt = length / n as f32;
        let mut sum = 0.0f64;
        for i in 0..n {
            let p = eye + (world - eye) * ((i as f32 + 0.5) / n as f32);
            sum += f64::from(density(fog, p) * dt);
        }
        sum as f32
    }

    #[test]
    fn the_layer_matches_a_fine_march_above_below_and_across_the_base() {
        let fog = HeightFog::new(Vec3::ONE, 0.05, 2.0, 0.3);
        for (eye, world) in [
            (Vec3::new(0.0, 1.0, 0.0), Vec3::new(30.0, 0.5, 4.0)),
            (Vec3::new(0.0, 1.0, 0.0), Vec3::new(40.0, 12.0, -3.0)),
            (Vec3::new(0.0, 15.0, 0.0), Vec3::new(25.0, -1.0, 10.0)),
            (Vec3::new(0.0, 6.0, 0.0), Vec3::new(50.0, 6.0, 0.0)),
            (Vec3::new(0.0, 6.0, 0.0), Vec3::new(50.0, 6.001, 0.0)),
        ] {
            let exact = optical_depth(&fog, eye, world, f32::INFINITY);
            let reference = marched(&fog, eye, world);
            assert!(
                (exact - reference).abs() < 1e-3 * reference.max(1.0),
                "{exact} vs {reference}"
            );
        }
    }

    #[test]
    fn volumes_match_a_fine_march() {
        let fog = HeightFog::new(Vec3::ONE, 0.0, 0.0, 0.0)
            .with_volume(MistVolume {
                shape: MistShape::Sphere {
                    center: Vec3::new(10.0, 1.0, 0.5),
                    radius: 4.0,
                },
                density: 0.3,
            })
            .with_volume(MistVolume {
                shape: MistShape::Box {
                    min: Vec3::new(14.0, -1.0, -6.0),
                    max: Vec3::new(30.0, 3.0, 6.0),
                    falloff: 0.5,
                    edge: 0.0,
                },
                density: 0.2,
            });
        for (eye, world) in [
            (Vec3::new(0.0, 1.5, 0.0), Vec3::new(40.0, 0.0, 1.0)),
            (Vec3::new(10.0, 1.0, 0.0), Vec3::new(12.0, 1.0, 0.0)),
            (Vec3::new(20.0, 10.0, 0.0), Vec3::new(22.0, 0.0, 1.0)),
        ] {
            let exact = optical_depth(&fog, eye, world, f32::INFINITY);
            let reference = marched(&fog, eye, world);
            assert!(
                (exact - reference).abs() < 2e-3 * reference.max(1.0),
                "{exact} vs {reference}"
            );
        }
    }

    #[test]
    fn a_soft_box_ramps_close_to_linear() {
        let fog = HeightFog::new(Vec3::ONE, 0.0, 0.0, 0.0).with_volume(MistVolume {
            shape: MistShape::Box {
                min: Vec3::new(10.0, -5.0, -5.0),
                max: Vec3::new(30.0, 5.0, 5.0),
                falloff: 0.0,
                edge: 4.0,
            },
            density: 0.1,
        });
        let eye = Vec3::ZERO;
        let world = Vec3::new(40.0, 0.0, 0.0);
        let exact = optical_depth(&fog, eye, world, f32::INFINITY);
        let reference = marched(&fog, eye, world);
        // Two nested boxes approximate the ramp; the depth through the whole box is exact.
        assert!((exact - reference).abs() < 1e-3, "{exact} vs {reference}");
        // Halfway through the first face's ramp the nested boxes are within a step of it.
        let half = Vec3::new(12.0, 0.0, 0.0);
        let near = optical_depth(&fog, eye, half, f32::INFINITY);
        assert!((near - marched(&fog, eye, half)).abs() < 0.03, "{near}");
    }

    /// The same rays three-lighting's `height-fog.test.js` checks `heightFogOpticalDepth` on.
    #[test]
    fn the_reference_matches_three_lightings() {
        let misty = HeightFog::new(Vec3::new(0.7, 0.75, 0.8), 0.03, 2.0, 0.3)
            .with_volume(MistVolume {
                shape: MistShape::Sphere {
                    center: Vec3::new(0.5, 4.0, -6.0),
                    radius: 3.0,
                },
                density: 0.25,
            })
            .with_volume(MistVolume {
                shape: MistShape::Box {
                    min: Vec3::new(-10.0, -1.0, -20.0),
                    max: Vec3::new(10.0, 2.5, -10.0),
                    falloff: 0.5,
                    edge: 1.5,
                },
                density: 0.2,
            });
        let depth = |eye, world, distance| optical_depth(&misty, eye, world, distance);
        let inf = f32::INFINITY;
        assert!(
            (depth(Vec3::new(0.0, 12.0, 0.0), Vec3::new(0.0, 0.0, -15.0), inf) - 0.606_946).abs()
                < 1e-4
        );
        assert!(
            (depth(Vec3::new(0.0, 1.0, 3.0), Vec3::new(2.0, 0.5, -30.0), 20.0) - 1.120_247).abs()
                < 1e-4
        );
        let layer = HeightFog {
            volumes: Vec::new(),
            ..misty.clone()
        };
        let level = optical_depth(
            &layer,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, -30.0),
            inf,
        );
        assert!((level - 0.9).abs() < 1e-5);
    }

    #[test]
    fn distance_cuts_the_ray_and_no_fog_is_clear() {
        let fog = HeightFog::new(Vec3::ONE, 0.1, 0.0, 0.0);
        let eye = Vec3::new(0.0, -1.0, 0.0);
        let world = Vec3::new(20.0, -1.0, 0.0);
        assert!((optical_depth(&fog, eye, world, 5.0) - 0.5).abs() < 1e-5);
        assert!((transmittance(&fog, eye, world) - (-2.0f32).exp()).abs() < 1e-5);
        let none = HeightFog::new(Vec3::ONE, 0.0, 0.0, 0.0);
        assert_eq!(transmittance(&none, eye, world), 1.0);
        assert_eq!(frame_fields(None).params.w, 0.0);
    }
}
