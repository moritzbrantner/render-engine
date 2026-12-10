//! Material treatments that depend on how a kit is built. The ones that do not are
//! render-engine's own `StandardMaterial` constructors: `foliage_card`, `bark` and
//! `baked_level` (#347).

use crate::{Files, Kit, Model};
use render_engine::{
    glam::Vec3,
    material::{AlphaMode, DetailNormal, FoliageVolume, StandardMaterial, Translucency},
    wind::{FoliageWind, WindWeights},
    world::TextureId,
};

/// Detail repeats per UV unit on the tree kits' bark (`greyhaven-trees`, `greyhaven-pines`):
/// their 2 × 2 bark atlas has 1024 px cells of 480 px inside 16 px gutters, and a whole number
/// of repeats per cell (7) wraps round a branch without a seam, as the bark does. A cell spans a
/// branch's circumference, so on an oak's trunk (2.9 m round) a repeat is 0.41 m, near the
/// `surface-detail` set's 0.5 m.
pub const BARK_DETAIL_REPEATS: f32 = 7.0 / (480.0 / 1024.0);

/// What a tree's or bush's foliage treatment depends on beyond its kit material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plant {
    /// Its height (m): where its wind's main bend is full.
    pub height: f32,
    /// Where its branch and leaf weights come from: the kits' `_WIND`, else its height.
    pub weights: WindWeights,
    /// Its crown volume (render-engine #342), `None` without.
    pub crown: Option<FoliageVolume>,
}

/// Whether a material is a cut-out card (leaves, needles, grass).
fn card(material: &StandardMaterial) -> bool {
    matches!(
        material.alpha_mode,
        AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage
    )
}

impl Plant {
    /// A plant `full_detail` tall (at least 0.5 m), its weights from `level`'s `_WIND` where it
    /// has them, without a crown volume.
    pub fn of(full_detail: &Model, level: &Model) -> Self {
        Self {
            height: full_detail.max.y.max(0.5),
            weights: if level.wind_weights() {
                WindWeights::Attribute
            } else {
                WindWeights::Height
            },
            crown: None,
        }
    }

    /// The same with the crown `key`'s descriptor declares (asset-tooling#1023), else one
    /// inscribed in the box of `full_detail`'s cards (the nature kit's bushes declare none),
    /// as the vegetation benchmark gives its plants theirs (#342). `None` without cards.
    pub fn with_crown<F: Files>(self, kit: &Kit<F>, key: &str, full_detail: &Model) -> Self {
        let declared = kit
            .piece(key)
            .and_then(|p| p.crown())
            .map(|c| FoliageVolume::crown(c.center, c.radii));
        let fitted = full_detail
            .parts
            .iter()
            .filter(|p| card(&p.standard))
            .map(|p| (p.min, p.max))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .map(|(min, max)| FoliageVolume::from_bounds(min, max));
        Self {
            crown: declared.or(fitted),
            ..self
        }
    }
}

/// A tree kit's material with render-engine's foliage treatment, as the vegetation benchmark
/// draws the kits: leaf and needle cards ([`AlphaMode::Mask`]) as
/// [`StandardMaterial::foliage_card`] fluttering in the plant's wind, everything else as
/// [`StandardMaterial::bark`] with `bark`, the `surface-detail` set's bark map (at
/// [`BARK_DETAIL_REPEATS`]), up close; `None` on a far level beyond the detail's fade. With the
/// plant's crown (#342) the cards and the far levels' hulls take its normals, shade, sheen and
/// rim, the bark inside (`bark` given) its shade alone. An octahedral impostor (render-engine #388) takes
/// the crown and the cards' translucency and alpha to coverage, and sways whole.
pub fn foliage(
    material: &StandardMaterial,
    plant: &Plant,
    bark: Option<TextureId>,
) -> StandardMaterial {
    let wind = FoliageWind::plant(plant.height, plant.weights);
    if material.impostor.is_some() {
        // An octahedral impostor (render-engine #388): the plant's crown and translucency (per
        // texel from its map), cut out with alpha to coverage like the cards it stands in for,
        // swaying whole on the wind's main bend.
        return StandardMaterial {
            alpha_mode: AlphaMode::AlphaToCoverage,
            translucency: Some(Translucency::FOLIAGE),
            foliage_volume: plant.crown,
            wind: Some(FoliageWind {
                branch: 0.0,
                flutter: 0.0,
                ..wind
            }),
            ..*material
        };
    }
    if card(material) {
        return StandardMaterial {
            foliage_volume: plant.crown,
            ..material.foliage_card(Some(wind.leaves()))
        };
    }
    let inside = plant
        .crown
        .filter(|_| bark.is_some())
        .map(|c| FoliageVolume {
            near_share: 0.0,
            far_share: 0.0,
            sheen: Vec3::ZERO,
            ..c
        });
    StandardMaterial {
        foliage_volume: inside.or(plant.crown),
        ..material.bark(
            Some(wind),
            bark.map(|t| DetailNormal::bark(t, BARK_DETAIL_REPEATS)),
        )
    }
}
