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
    /// How much stronger a gust front blows, as a factor of `strength` (0 none).
    pub gust_strength: f32,
    /// The distance between gust fronts (m).
    pub gust_spacing: f32,
    /// How fast gust fronts travel along `direction` (m/s).
    pub gust_speed: f32,
}

impl Default for Wind {
    /// A light breeze along +x: strength 0.5, gusts 0.6 stronger every 25 m at 6 m/s.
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

    /// A tree `height` metres tall whose vertex colours carry the branch and leaf weights
    /// ([`WindWeights::VertexColor`]): a slow trunk sway, branches bobbing a few centimetres,
    /// leaves fluttering.
    pub fn tree(height: f32) -> Self {
        Self {
            sway: 0.02 * height,
            height,
            branch: 0.08,
            flutter: 0.03,
            weights: WindWeights::VertexColor,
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
/// `origin`, with world normal `normal` and vertex colour `color`: the reference of `lit.wgsl`'s
/// `wind_displace` and three-lighting's `windDisplace`.
pub fn displace(
    wind: &Wind,
    plant: &FoliageWind,
    time: f32,
    world: Vec3,
    origin: Vec3,
    normal: Vec3,
    color: Vec4,
) -> Vec3 {
    let (frame, gust) = frame_fields(Some(*wind));
    if frame.z <= 0.0 {
        return world;
    }
    let m = material_fields(plant);
    let dir = Vec3::new(frame.x, 0.0, frame.y);
    // Each plant's own phase, from its origin; gust fronts travel along the wind.
    let phase = (origin.x * 0.1031 + origin.z * 0.1137).rem_euclid(1.0) * TAU;
    let along = origin.x * frame.x + origin.z * frame.y;
    let g = 0.5 + 0.5 * ((along - time * gust.y) * (TAU / gust.x)).sin();
    let strength = frame.z * (1.0 + frame.w * g * g);

    let h = ((world.y - origin.y).max(0.0) / m.y).min(1.0);
    let (branch_w, flutter_w, offset) = match plant.weights {
        WindWeights::Height => (h, h, 0.0),
        WindWeights::VertexColor => (color.x, color.y, color.z * TAU),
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
