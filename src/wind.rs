//! Foliage wind (#273): vertex animation for trees, bushes and grass, in the vertex stage of
//! every pass that draws a material (lit, shadow maps, the SSAO depth and normal prepass and the
//! water reflections), so shadows and occlusion move with the leaves.
//!
//! A viewport's [`Wind`] (`Viewport::set_wind`) gives the direction, strength and gusts; a
//! material's [`FoliageWind`] (`StandardMaterial::wind`) how its plant responds: a main bend of
//! the whole plant from its origin, growing with height, then branch and leaf motion weighted
//! per vertex. [`displace`] is the reference both `lit.wgsl` and three-lighting compute; the
//! clock is `Scene::time`.

use glam::{Vec2, Vec3, Vec4};

/// The scene's wind, per viewport. `None` (the default) draws every material still, frames
/// byte-identical to a build without wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    /// Where it blows to, on the ground plane (x, z); normalised by the engine.
    pub direction: Vec2,
    /// 0 calm, 1 a fresh breeze: scales every material's response.
    pub strength: f32,
    /// How much stronger a full gust blows, as a factor of `strength` (0 none).
    pub gust_strength: f32,
    /// About how far across a gust is (m): the scale of the gust field ([`gust`]).
    pub gust_spacing: f32,
    /// How fast gusts travel along `direction` (m/s).
    pub gust_speed: f32,
}

impl Default for Wind {
    /// A light breeze along +x: strength 0.5, gusts about 25 m across, 0.6 stronger, at 6 m/s.
    fn default() -> Self {
        Self {
            direction: Vec2::X,
            strength: 0.5,
            gust_strength: 0.6,
            gust_spacing: 25.0,
            gust_speed: 6.0,
        }
    }
}

/// Where a material reads its branch and leaf weights from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindWeights {
    /// From the height over the instance's origin, as the main bend: grass and simple cards,
    /// no authoring needed.
    #[default]
    Height,
    /// From the vertex colour (`COLOR_0`): red the branch weight, green the leaf flutter weight,
    /// blue a phase offset (0 to 1) that desynchronises branches. The colour is then data and no
    /// longer tints the base colour; its alpha still does.
    VertexColor,
    /// From their own vertex attribute, `_WIND` ([`MeshData::wind`], #312): the branch weight,
    /// the leaf flutter weight and the phase offset as [`WindWeights::VertexColor`] reads them, so
    /// `COLOR_0` keeps tinting. A mesh without it moves on the main bend alone.
    ///
    /// [`MeshData::wind`]: crate::mesh::MeshData::wind
    Attribute,
}

/// The vertex attributes a [`WindWeights`] reads its weights from, as the shaders see them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindAttributes {
    /// `COLOR_0`, linear RGBA ([`WindWeights::VertexColor`]).
    pub color: Vec4,
    /// `_WIND`, each byte over 255 ([`WindWeights::Attribute`]).
    pub wind: Vec4,
}

impl Default for WindAttributes {
    /// A mesh with neither: white, and no weights.
    fn default() -> Self {
        Self {
            color: Vec4::ONE,
            wind: Vec4::ZERO,
        }
    }
}

impl WindAttributes {
    /// A vertex with colour `color` and no `_WIND`.
    pub fn color(color: Vec4) -> Self {
        Self {
            color,
            ..Self::default()
        }
    }

    /// A vertex with `_WIND` `wind`, as [`MeshData::wind`](crate::mesh::MeshData::wind) stores
    /// it, and no colour.
    pub fn wind(wind: [u8; 4]) -> Self {
        Self {
            wind: Vec4::from_array(wind.map(f32::from)) / 255.0,
            ..Self::default()
        }
    }
}

/// How a material's plants move in the [`Wind`] (all amplitudes in metres at strength 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageWind {
    /// The main bend: how far the plant's top leans with the wind. The plant bends from its
    /// instance's origin, by `(height over the origin / height)²`, keeping each vertex's
    /// distance from the origin.
    pub sway: f32,
    /// The plant's height (m): where the main bend is full. Above it the bend stays full.
    pub height: f32,
    /// Branch motion: a mid-frequency bob, up and down and along the wind.
    pub branch: f32,
    /// Leaf flutter: a fast motion along the vertex normal.
    pub flutter: f32,
    pub weights: WindWeights,
}

impl FoliageWind {
    /// Grass and small plants `height` metres tall: their tips lean a fifth of their height and
    /// flutter a little; branch and flutter weights grow with height.
    pub fn grass(height: f32) -> Self {
        Self {
            sway: 0.2 * height,
            height,
            branch: 0.0,
            flutter: 0.02 * height,
            weights: WindWeights::Height,
        }
    }

    /// A tree `height` metres tall whose `_WIND` attribute carries the branch and leaf weights
    /// ([`WindWeights::Attribute`]): a slow trunk sway, branches bobbing a few centimetres,
    /// leaves fluttering.
    pub fn tree(height: f32) -> Self {
        Self {
            sway: 0.02 * height,
            height,
            branch: 0.08,
            flutter: 0.03,
            weights: WindWeights::Attribute,
        }
    }

    /// The flutter of leaf and needle cards ([`FoliageWind::leaves`]).
    pub const LEAF_FLUTTER: f32 = 0.03;

    /// A tree or bush from asset-tooling's kits, `height` metres tall (#347; the vegetation
    /// benchmark's and worldgen's forests): its top leans 1.8 % of its height, its branches bob
    /// 5 cm, and with `_WIND` weights ([`WindWeights::Attribute`]) whatever carries a leaf
    /// weight flutters. By height the trunk would flutter too, so nothing does: the cards take
    /// [`FoliageWind::leaves`].
    pub fn plant(height: f32, weights: WindWeights) -> Self {
        Self {
            sway: 0.018 * height,
            height,
            branch: 0.05,
            flutter: if weights == WindWeights::Attribute {
                Self::LEAF_FLUTTER
            } else {
                0.0
            },
            weights,
        }
    }

    /// The same wind on a plant's leaf or needle cards: they flutter ([`Self::LEAF_FLUTTER`]).
    pub fn leaves(self) -> Self {
        Self {
            flutter: Self::LEAF_FLUTTER,
            ..self
        }
    }
}

const TAU: f32 = std::f32::consts::TAU;

/// The frame's wind as `lit.wgsl` reads it: x, z of the unit direction, strength, gust strength;
/// gust spacing, gust speed. Zero without wind (or calm).
pub(crate) fn frame_fields(wind: Option<Wind>) -> (Vec4, Vec4) {
    match wind.filter(|w| w.strength > 0.0) {
        Some(w) => {
            let d = w.direction.normalize_or(Vec2::X);
            (
                Vec4::new(d.x, d.y, w.strength, w.gust_strength.max(0.0)),
                Vec4::new(w.gust_spacing.max(0.01), w.gust_speed, 0.0, 0.0),
            )
        }
        None => (Vec4::ZERO, Vec4::ZERO),
    }
}

/// The material's response as `lit.wgsl` reads it: sway, height, branch, flutter.
pub(crate) fn material_fields(f: &FoliageWind) -> Vec4 {
    Vec4::new(f.sway, f.height.max(0.01), f.branch, f.flutter)
}

/// Where a vertex at `world` (m) is drawn at `time` (s), on a plant whose instance origin is at
/// `origin`, with world normal `normal` and the attributes its weights may come from: the
/// reference of `lit.wgsl`'s `wind_displace` and three-lighting's `windDisplace`.
pub fn displace(
    wind: &Wind,
    plant: &FoliageWind,
    time: f32,
    world: Vec3,
    origin: Vec3,
    normal: Vec3,
    attributes: WindAttributes,
) -> Vec3 {
    let (frame, gust) = frame_fields(Some(*wind));
    if frame.z <= 0.0 {
        return world;
    }
    let m = material_fields(plant);
    let dir = Vec3::new(frame.x, 0.0, frame.y);
    // Each plant's own phase, from its origin; gusts travel downwind ([`gust`]).
    let phase = (origin.x * 0.1031 + origin.z * 0.1137).rem_euclid(1.0) * TAU;
    let g = gust_at(
        Vec2::new(origin.x, origin.z),
        time,
        Vec2::new(frame.x, frame.y),
        gust.x,
        gust.y,
    );
    let strength = frame.z * (1.0 + frame.w * g);

    let h = ((world.y - origin.y).max(0.0) / m.y).min(1.0);
    let (branch_w, flutter_w, offset) = match plant.weights {
        WindWeights::Height => (h, h, 0.0),
        WindWeights::VertexColor => {
            let c = attributes.color;
            (c.x, c.y, c.z * TAU)
        }
        WindWeights::Attribute => {
            let w = attributes.wind;
            (w.x, w.y, w.z * TAU)
        }
    };

    // The main bend: a steady lean plus a slow sway, keeping the distance from the origin.
    let lean = m.x * strength * (0.75 + 0.25 * (time * 1.3 + phase).sin()) * h * h;
    let rest = world - origin;
    let bent = rest + dir * lean;
    let length = bent.length();
    let mut p = if length > 0.0 {
        origin + bent * (rest.length() / length)
    } else {
        world
    };
    // Branches bob up and down and along the wind; leaves flutter along their normal. The phase
    // runs smoothly through space, so shared vertices move together.
    let b = phase + offset + (world.x + world.y + world.z) * 0.7;
    p += (dir * 0.5 + Vec3::Y) * (m.z * strength * branch_w * (time * 3.1 + b).sin());
    p += normal * (m.w * strength * flutter_w * (time * 9.7 + 2.3 * b).sin());
    p
}

/// Value noise in [0, 1] over a hashed lattice with a quintic fade: `lit.wgsl`'s `wind_noise`,
/// shared by the gusts and the grass placement (`grass.rs`).
pub(crate) fn noise(p: Vec2, salt: u32) -> f32 {
    use crate::material::sampling::hash3;
    use glam::IVec2;
    let i = IVec2::new(p.x.floor() as i32, p.y.floor() as i32);
    let f = p - p.floor();
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash3(i, salt).x;
    let b = hash3(i + IVec2::new(1, 0), salt).x;
    let c = hash3(i + IVec2::new(0, 1), salt).x;
    let d = hash3(i + IVec2::new(1, 1), salt).x;
    let bottom = a + (b - a) * w.x;
    let top = c + (d - c) * w.x;
    bottom + (top - bottom) * w.y
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `lit.wgsl`'s `wind_gust_at`: the gust at `p` (world x, z) at `time`, 0 calm to 1, for a unit
/// direction `dir`, gusts about `spacing` metres across travelling at `speed`.
fn gust_at(p: Vec2, time: f32, dir: Vec2, spacing: f32, speed: f32) -> f32 {
    let side = Vec2::new(-dir.y, dir.x);
    let travel = speed * time;
    let q = (p - dir * travel) / spacing;
    let r = (p - dir * (1.3 * travel) - side * (0.35 * travel)) / (0.45 * spacing);
    let n = 0.62 * noise(q, 0x68bc_21eb) + 0.38 * noise(r + Vec2::new(31.7, 17.3), 0x02e5_be93);
    smoothstep(0.42, 0.72, n)
}

/// How gusty the wind is at `p` (world x, z) at `time` (s): 0 calm to 1 a full gust, which blows
/// `1 + gust_strength` times `strength`. Two octaves of value noise drifting downwind, so gusts
/// are patches about [`Wind::gust_spacing`] across that travel at [`Wind::gust_speed`] and change
/// shape as they go: the reference of `lit.wgsl`'s `wind_gust_at` and three-lighting's
/// `windGust`. Zero without wind.
pub fn gust(wind: &Wind, p: Vec2, time: f32) -> f32 {
    let (frame, gust) = frame_fields(Some(*wind));
    if frame.z <= 0.0 {
        return 0.0;
    }
    gust_at(p, time, Vec2::new(frame.x, frame.y), gust.x, gust.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gusts_are_local_patches_that_travel_downwind() {
        let wind = Wind::default();
        // Over a 200 m line across the wind, some ground is calm and some gusts.
        let samples: Vec<f32> = (0..400)
            .map(|i| gust(&wind, Vec2::new(0.0, i as f32 * 0.5), 3.0))
            .collect();
        let calm = samples.iter().filter(|&&g| g < 0.05).count();
        let gusting = samples.iter().filter(|&&g| g > 0.5).count();
        assert!(calm > 40 && gusting > 20, "calm {calm}, gusting {gusting}");
        // The field moves downwind at about the gust speed: the pattern at x one second later
        // matches the pattern `speed` metres upwind now better than where it was.
        let at = |x: f32, t: f32| {
            (0..200)
                .map(|i| gust(&wind, Vec2::new(x, i as f32), t))
                .collect::<Vec<_>>()
        };
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>();
        let later = at(wind.gust_speed, 1.0);
        assert!(diff(&later, &at(0.0, 0.0)) < diff(&later, &at(wind.gust_speed, 0.0)));
    }

    #[test]
    fn calm_has_no_gusts() {
        let calm = Wind {
            strength: 0.0,
            ..Wind::default()
        };
        assert_eq!(gust(&calm, Vec2::new(3.0, 4.0), 1.0), 0.0);
    }
}
