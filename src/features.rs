//! Material feature resolution (#399): which of a lit material's features compose, which fall
//! back (dropped, with the feature that displaced them), and which combinations are rejected.
//!
//! A [`StandardMaterial`](crate::material::StandardMaterial) asks for features
//! ([`StandardMaterial::requested_features`](crate::material::StandardMaterial::requested_features));
//! [`resolve`] decides once, when the material is added or set, what the lit pass, its prepasses
//! and its binding plan use ([`ResolvedFeatures::active`]) and why the rest is not used
//! ([`ResolvedFeatures::fallback`]). The world keeps the active set with the material, so no draw
//! decides again. three-lighting's `resolveFeatures` makes the same decisions; both are checked
//! against the shared cases in `tests/fixtures/material-features.json`.
//!
//! The rules ([`IMPLIES`], [`CONFLICTS`], [`REQUIRES`], [`REJECTS`]) are applied in that order,
//! each list in its own order, so the first cause found is the one reported.

use std::fmt;

/// A material feature whose composition with others is decided by [`resolve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    /// `unlit`: the base colour as it is, no shading.
    Unlit,
    /// Cut out: `AlphaMode::Mask` or `AlphaMode::AlphaToCoverage` (and every impostor).
    CutOut,
    /// A tangent-space normal map (`normal_map_texture` in
    /// [`NormalMapSpace::Tangent`](crate::material::NormalMapSpace::Tangent)).
    NormalMap,
    /// An object-space normal map (`normal_map_texture` in
    /// [`NormalMapSpace::Object`](crate::material::NormalMapSpace::Object), #329): the mesh's own
    /// normal, which a layered surface's layers build on (#609).
    ObjectNormalMap,
    /// An occlusion map (`occlusion_texture`).
    OcclusionMap,
    /// A layered surface (`layered`, #393).
    Layered,
    /// The layered surface's masks from the mesh's `_SURFACE_MASK` stream
    /// ([`LayerMasks::Attribute`](crate::layered::LayerMasks::Attribute)).
    LayeredAttributeMasks,
    /// An octahedral impostor (`impostor`, #388).
    Impostor,
    /// A detail normal of positive strength (#314).
    DetailNormal,
    /// Moss of positive amount (#314).
    Moss,
    /// Wetness of positive amount (#314).
    Wetness,
    /// Wear (#215).
    Wear,
    /// Non-plain sampling (#263): world mapping, hex tiling or macro variation.
    Sampling,
    /// Parallax mapping (`depth_map`, #362).
    Parallax,
    /// The edge-on card fade (#299).
    CardFade,
    /// Baked occlusion's micro-shadowing and specular occlusion (#373).
    BakedOcclusion,
    /// The crown's volume (#342).
    FoliageVolume,
    /// Wind weights from the mesh's `_WIND` stream
    /// ([`WindWeights::Attribute`](crate::wind::WindWeights::Attribute), #312).
    WindAttribute,
}

impl Feature {
    /// Every feature, in declaration order.
    pub const ALL: [Feature; 18] = [
        Feature::Unlit,
        Feature::CutOut,
        Feature::NormalMap,
        Feature::ObjectNormalMap,
        Feature::OcclusionMap,
        Feature::Layered,
        Feature::LayeredAttributeMasks,
        Feature::Impostor,
        Feature::DetailNormal,
        Feature::Moss,
        Feature::Wetness,
        Feature::Wear,
        Feature::Sampling,
        Feature::Parallax,
        Feature::CardFade,
        Feature::BakedOcclusion,
        Feature::FoliageVolume,
        Feature::WindAttribute,
    ];

    /// Its name in three-lighting and the shared fixture (camel case).
    pub const fn name(self) -> &'static str {
        match self {
            Feature::Unlit => "unlit",
            Feature::CutOut => "cutOut",
            Feature::NormalMap => "normalMap",
            Feature::ObjectNormalMap => "objectNormalMap",
            Feature::OcclusionMap => "occlusionMap",
            Feature::Layered => "layered",
            Feature::LayeredAttributeMasks => "layeredAttributeMasks",
            Feature::Impostor => "impostor",
            Feature::DetailNormal => "detailNormal",
            Feature::Moss => "moss",
            Feature::Wetness => "wetness",
            Feature::Wear => "wear",
            Feature::Sampling => "sampling",
            Feature::Parallax => "parallax",
            Feature::CardFade => "cardFade",
            Feature::BakedOcclusion => "bakedOcclusion",
            Feature::FoliageVolume => "foliageVolume",
            Feature::WindAttribute => "windAttribute",
        }
    }

    /// The feature named `name` ([`Feature::name`]).
    pub fn from_name(name: &str) -> Option<Feature> {
        Feature::ALL.into_iter().find(|f| f.name() == name)
    }

    const fn bit(self) -> u32 {
        1 << self as u32
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A set of [`Feature`]s.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FeatureSet(u32);

impl FeatureSet {
    pub const EMPTY: FeatureSet = FeatureSet(0);

    pub const fn contains(self, feature: Feature) -> bool {
        self.0 & feature.bit() != 0
    }

    pub fn insert(&mut self, feature: Feature) {
        self.0 |= feature.bit();
    }

    pub fn remove(&mut self, feature: Feature) {
        self.0 &= !feature.bit();
    }

    /// `self` with `feature` when `on`.
    #[must_use]
    pub const fn with(self, feature: Feature, on: bool) -> FeatureSet {
        if on {
            FeatureSet(self.0 | feature.bit())
        } else {
            self
        }
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Its features in [`Feature::ALL`]'s order.
    pub fn iter(self) -> impl Iterator<Item = Feature> {
        Feature::ALL.into_iter().filter(move |f| self.contains(*f))
    }
}

impl FromIterator<Feature> for FeatureSet {
    fn from_iter<I: IntoIterator<Item = Feature>>(iter: I) -> Self {
        let mut s = FeatureSet::EMPTY;
        for f in iter {
            s.insert(f);
        }
        s
    }
}

impl fmt::Debug for FeatureSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// Why an asked-for feature is not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cause {
    /// Displaced by this active feature.
    ConflictsWith(Feature),
    /// Needs this feature, which is not active.
    Requires(Feature),
}

/// What [`resolve`] decided: the features in use, and for each asked-for one that is not, why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolvedFeatures {
    /// The features the material is drawn with (asked for, plus those an active one implies).
    pub active: FeatureSet,
    causes: [Option<Cause>; Feature::ALL.len()],
}

impl ResolvedFeatures {
    /// Why `feature` falls back (`None`: active, or not asked for).
    pub fn fallback(&self, feature: Feature) -> Option<Cause> {
        self.causes[feature as usize]
    }

    /// The features that fall back, with their causes, in [`Feature::ALL`]'s order.
    pub fn fallbacks(&self) -> impl Iterator<Item = (Feature, Cause)> + '_ {
        Feature::ALL
            .into_iter()
            .filter_map(|f| self.fallback(f).map(|c| (f, c)))
    }
}

/// Two features a material may not ask for together: authored content would be lost either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatureConflict(pub Feature, pub Feature);

impl fmt::Display for FeatureConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a material cannot have both {} and {}", self.0, self.1)
    }
}

impl std::error::Error for FeatureConflict {}

/// An active feature brings the other with it: an impostor always cuts out.
pub const IMPLIES: [(Feature, Feature); 1] = [(Feature::Impostor, Feature::CutOut)];

/// The first falls back while the second is active: an impostor's atlas takes the texture slots
/// a layered surface would; its card always faces the camera (no card fade); a layered surface
/// reads its layers in place of the material's own maps, wear, sampling and parallax, but builds
/// them on an object-space normal map (#609), the mesh's own normal; an unlit
/// material is not shaded, so nothing that changes its shading normal or light applies.
pub const CONFLICTS: [(Feature, Feature); 12] = [
    (Feature::Layered, Feature::Impostor),
    (Feature::CardFade, Feature::Impostor),
    (Feature::NormalMap, Feature::Layered),
    (Feature::OcclusionMap, Feature::Layered),
    (Feature::Wear, Feature::Layered),
    (Feature::Sampling, Feature::Layered),
    (Feature::Parallax, Feature::Layered),
    (Feature::DetailNormal, Feature::Unlit),
    (Feature::Moss, Feature::Unlit),
    (Feature::Wetness, Feature::Unlit),
    (Feature::FoliageVolume, Feature::Unlit),
    (Feature::BakedOcclusion, Feature::Unlit),
];

/// The first falls back unless the second is active.
pub const REQUIRES: [(Feature, Feature); 3] = [
    (Feature::CardFade, Feature::CutOut),
    (Feature::BakedOcclusion, Feature::OcclusionMap),
    (Feature::LayeredAttributeMasks, Feature::Layered),
];

/// Never both active: native meshes carry the wind weights and the layered masks in the same
/// four bytes of a vertex (`MeshData::wind`, `MeshData::surface_mask`).
pub const REJECTS: [(Feature, Feature); 1] =
    [(Feature::WindAttribute, Feature::LayeredAttributeMasks)];

/// Resolves the features a material asks for (see the [module](self)).
pub fn resolve(requested: FeatureSet) -> Result<ResolvedFeatures, FeatureConflict> {
    let mut r = ResolvedFeatures {
        active: requested,
        causes: [None; Feature::ALL.len()],
    };
    for (a, b) in IMPLIES {
        if r.active.contains(a) {
            r.active.insert(b);
        }
    }
    for (a, b) in CONFLICTS {
        if r.active.contains(a) && r.active.contains(b) {
            r.active.remove(a);
            r.causes[a as usize] = Some(Cause::ConflictsWith(b));
        }
    }
    for (a, b) in REQUIRES {
        if r.active.contains(a) && !r.active.contains(b) {
            r.active.remove(a);
            r.causes[a as usize] = Some(Cause::Requires(b));
        }
    }
    for (a, b) in REJECTS {
        if r.active.contains(a) && r.active.contains(b) {
            return Err(FeatureConflict(a, b));
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for (k, f) in Feature::ALL.into_iter().enumerate() {
            assert_eq!(f as usize, k);
            assert_eq!(Feature::from_name(f.name()), Some(f));
        }
    }

    #[test]
    fn plain_material_resolves_to_itself() {
        let s = FeatureSet::EMPTY
            .with(Feature::NormalMap, true)
            .with(Feature::CutOut, true)
            .with(Feature::CardFade, true);
        let r = resolve(s).unwrap();
        assert_eq!(r.active, s);
        assert_eq!(r.fallbacks().count(), 0);
    }
}
