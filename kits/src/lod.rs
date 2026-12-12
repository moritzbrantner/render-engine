//! A piece's levels of detail as its kit declares them (asset-tooling's
//! `docs/levels-of-detail.md`): the bounding sphere, each level's variant, triangles and
//! `minScreenSize`, the tiers that draw it (`kit-lod-chain-v1`'s `lodChain`, else the older
//! `lods`), the piece's maximum distance, and each level's baked variant (`<variant>.baked`,
//! asset-tooling#1024) where the kit ships one.
//!
//! The rule (`projected-bounding-sphere-height-fraction`): on a tier, walk the levels that list
//! it, finest first, and draw the first whose `minScreenSize × minScreenSizeScale` is at most
//! the projected size, `radius × instance scale / (distance × tan(fov_y / 2))`. So a level ends
//! at `radius × scale / (minScreenSize × minScreenSizeScale × tan(fov_y / 2))`: its
//! `referenceMaxDistance` on the high tier at the 60° reference.

#[cfg(test)]
mod work;

use render_engine::glam::Vec3;
use serde_json::Value as Json;

/// asset-tooling's hardware tiers (`LOD_TIERS`): what a chain is sized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tier {
    /// An RTX 3060 Ti-class GPU at 1080p, 60 fps.
    High,
    /// A GTX 1660-class GPU at 1080p, 60 fps.
    Mid,
    /// A Radeon 680M-class integrated GPU at 720p, 30 fps.
    Low,
}

impl Tier {
    pub const ALL: [Self; 3] = [Self::High, Self::Mid, Self::Low];

    pub fn name(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Mid => "mid",
            Self::Low => "low",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == name)
    }
}

/// The descriptor's LOD policy: each tier's `minScreenSizeScale` and resolution, and the field of
/// view `referenceMaxDistance` is stated at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodPolicy {
    /// `minScreenSizeScale` per [`Tier`] (high, mid, low): a tier switches to coarser levels
    /// that much sooner.
    pub scale: [f32; 3],
    /// The resolution per tier.
    pub resolution: [[u32; 2]; 3],
    /// The vertical field of view (radians) the reference distances are for.
    pub reference_fov_y: f32,
}

impl Default for LodPolicy {
    /// asset-tooling's `LOD_TIERS` at its 60° reference.
    fn default() -> Self {
        Self {
            scale: [1.0, 1.5, 2.0],
            resolution: [[1920, 1080], [1920, 1080], [1280, 720]],
            reference_fov_y: 60f32.to_radians(),
        }
    }
}

impl LodPolicy {
    /// From a descriptor's `lodPolicy` (or, for the older kits, its `lodSelection`), the
    /// defaults where it says nothing.
    pub(crate) fn from_descriptor(descriptor: &Json) -> Self {
        let mut out = Self::default();
        let policy = if descriptor["lodPolicy"].is_object() {
            &descriptor["lodPolicy"]
        } else {
            &descriptor["lodSelection"]
        };
        if let Some(fov) = policy["referenceFovYDegrees"].as_f64() {
            out.reference_fov_y = (fov as f32).to_radians();
        }
        for (i, tier) in Tier::ALL.into_iter().enumerate() {
            let t = &policy["tiers"][tier.name()];
            if let Some(s) = t["minScreenSizeScale"].as_f64() {
                out.scale[i] = s as f32;
            }
            if let (Some(w), Some(h)) = (t["resolution"][0].as_u64(), t["resolution"][1].as_u64()) {
                out.resolution[i] = [w as u32, h as u32];
            }
        }
        out
    }

    pub fn scale(&self, tier: Tier) -> f32 {
        self.scale[tier as usize]
    }

    pub fn resolution(&self, tier: Tier) -> [u32; 2] {
        self.resolution[tier as usize]
    }
}

/// How an instance is seen: on which tier, at what vertical field of view (radians), at what
/// instance scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodView {
    pub tier: Tier,
    pub fov_y: f32,
    pub scale: f32,
}

impl LodView {
    /// An unscaled instance on `tier` at the policy's reference field of view.
    pub fn reference(policy: &LodPolicy, tier: Tier) -> Self {
        Self {
            tier,
            fov_y: policy.reference_fov_y,
            scale: 1.0,
        }
    }
}

/// One level of a chain.
#[derive(Clone, Debug, PartialEq)]
pub struct LodLevel {
    /// `lod0`, `lod1`, … or `impostor`.
    pub level: String,
    /// The manifest variant that draws it (`default`, `lod1`, …).
    pub variant: String,
    /// Its baked variant (`lod2.baked`): the same mesh on unique UVs with maps baked from full
    /// detail, its normal map in object space. `None` where the kit ships none.
    pub baked: Option<String>,
    pub triangles: Option<u32>,
    /// The projected size (bounding-sphere diameter over viewport height) down to which it is
    /// drawn; 0 on the last level.
    pub min_screen_size: f32,
    /// Where it ends for an unscaled instance at the reference field of view on the high tier
    /// (`None`: never).
    pub reference_max_distance: Option<f32>,
    /// Whether the high, mid and low tiers draw it.
    pub tiers: [bool; 3],
    /// Its silhouette's overlap with LOD0's at its switch, as the kit measured it.
    pub silhouette_iou: Option<f32>,
}

impl LodLevel {
    /// Distance at which this level reaches its screen-size threshold.
    fn switch_distance(&self, projected_radius: f32, threshold_scale: f32) -> f32 {
        let threshold = self.min_screen_size * threshold_scale;
        if threshold > 0.0 {
            projected_radius / threshold
        } else {
            f32::INFINITY
        }
    }
}

/// A piece's levels of detail.
#[derive(Clone, Debug, PartialEq)]
pub struct LodChain {
    /// Its bounding sphere in its own frame.
    pub center: Vec3,
    pub radius: f32,
    /// Finest first.
    pub levels: Vec<LodLevel>,
    /// The scatter rule: not drawn beyond this distance (m), whatever its scale or the field of
    /// view.
    pub max_distance: Option<f32>,
    pub policy: LodPolicy,
}

fn f32_of(v: &Json) -> Option<f32> {
    v.as_f64().map(|v| v as f32)
}

impl LodChain {
    /// From a descriptor entry: its `lodChain`, else its `lods`; `has(variant)` says which
    /// variants the manifest ships, for baked levels the entry does not list.
    pub(crate) fn from_piece(
        piece: &Json,
        policy: LodPolicy,
        has: impl Fn(&str) -> bool,
    ) -> Option<Self> {
        let (chain, tiered) = if piece["lodChain"]["levels"].is_array() {
            (&piece["lodChain"], true)
        } else if piece["lods"]["levels"].is_array() {
            (&piece["lods"], false)
        } else {
            return None;
        };
        let sphere = &chain["boundingSphere"];
        let center = Vec3::new(
            f32_of(&sphere["center"][0])?,
            f32_of(&sphere["center"][1])?,
            f32_of(&sphere["center"][2])?,
        );
        let radius = f32_of(&sphere["radius"])?;
        let source_levels = chain["levels"].as_array()?;
        let baked_rows = piece["lodBake"]["levels"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let mut baked_variants = std::collections::HashMap::with_capacity(baked_rows.len());
        for row in baked_rows {
            #[cfg(test)]
            work::BAKED_ROWS.set(work::BAKED_ROWS.get() + 1);
            if let Some(level) = row["level"].as_str() {
                // A missing or unshipped variant on the first match uses the conventional name.
                baked_variants.entry(level).or_insert(row);
            }
        }
        let mut levels = Vec::with_capacity(source_levels.len());
        for l in source_levels {
            let variant = l["variant"].as_str()?.to_owned();
            let level = l["level"].as_str().map_or_else(
                || {
                    if variant == "default" {
                        "lod0".to_owned()
                    } else {
                        variant.clone()
                    }
                },
                str::to_owned,
            );
            let baked = baked_variants
                .get(level.as_str())
                .and_then(|row| row["variant"].as_str())
                .filter(|v| has(v))
                .map(str::to_owned)
                .or_else(|| {
                    let v = format!("{variant}.baked");
                    has(&v).then_some(v)
                });
            let tiers = if tiered {
                let listed = l["tiers"].as_array();
                Tier::ALL.map(|t| listed.is_none_or(|a| a.iter().any(|n| n == t.name())))
            } else {
                [true; 3]
            };
            levels.push(LodLevel {
                level,
                variant,
                baked,
                triangles: l["triangles"].as_u64().map(|t| t as u32),
                min_screen_size: f32_of(&l["minScreenSize"]).unwrap_or(0.0),
                reference_max_distance: f32_of(&l["referenceMaxDistance"]),
                tiers,
                silhouette_iou: f32_of(&l["silhouette"]["iou"]),
            });
        }
        (!levels.is_empty()).then_some(Self {
            center,
            radius,
            levels,
            max_distance: f32_of(&piece["maxDistance"]),
            policy,
        })
    }

    /// The projected size the rule compares at `distance` (m): bounding-sphere diameter over
    /// viewport height.
    pub fn screen_size(&self, distance: f32, view: LodView) -> f32 {
        self.projected_radius(view) / distance.max(1e-6)
    }

    fn projected_radius(&self, view: LodView) -> f32 {
        #[cfg(test)]
        work::PROJECTIONS.set(work::PROJECTIONS.get() + 1);
        self.radius * view.scale / (view.fov_y * 0.5).tan()
    }

    /// The levels `tier` draws, finest first (indices into [`LodChain::levels`]).
    pub fn tier_levels(&self, tier: Tier) -> Vec<usize> {
        self.eligible(tier).collect()
    }

    fn eligible(&self, tier: Tier) -> impl Iterator<Item = usize> {
        (0..self.levels.len()).filter(move |&i| {
            #[cfg(test)]
            work::TIER_VISITS.set(work::TIER_VISITS.get() + 1);
            self.levels[i].tiers[tier as usize]
        })
    }

    /// The level drawn at `distance`, `None` beyond the maximum distance.
    pub fn select(&self, distance: f32, view: LodView) -> Option<usize> {
        if self.max_distance.is_some_and(|m| distance > m) {
            return None;
        }
        let projected_radius = self.projected_radius(view);
        let threshold_scale = self.policy.scale(view.tier);
        let mut last = None;
        for i in self.eligible(view.tier) {
            if distance <= self.levels[i].switch_distance(projected_radius, threshold_scale) {
                return Some(i);
            }
            last = Some(i);
        }
        last
    }

    /// Where level `level` ends on `view`'s tier (m): the distance its projected size falls to
    /// its `minScreenSize × minScreenSizeScale`, capped by the maximum distance. The tier's
    /// last eligible level extends to the maximum distance, or infinity if uncapped.
    pub fn end(&self, level: usize, view: LodView) -> f32 {
        let last = self.levels[level].tiers[view.tier as usize]
            && !self.levels[level + 1..]
                .iter()
                .any(|l| l.tiers[view.tier as usize]);
        let limit = self.max_distance.unwrap_or(f32::INFINITY);
        if last {
            return limit;
        }
        limit.min(
            self.levels[level]
                .switch_distance(self.projected_radius(view), self.policy.scale(view.tier)),
        )
    }

    /// Where each of the tier's levels ends, finest first: `(level, end)` (m). A consumer that
    /// switches by distance hands over at these.
    pub fn switches(&self, view: LodView) -> Vec<(usize, f32)> {
        let limit = self.max_distance.unwrap_or(f32::INFINITY);
        let projected_radius = self.projected_radius(view);
        let threshold_scale = self.policy.scale(view.tier);
        let mut eligible = self.eligible(view.tier);
        let Some(mut previous) = eligible.next() else {
            return Vec::new();
        };
        let mut switches = Vec::new();
        for next in eligible {
            let end =
                limit.min(self.levels[previous].switch_distance(projected_radius, threshold_scale));
            switches.push((previous, end));
            previous = next;
        }
        switches.push((previous, limit));
        switches
    }

    /// Where `level` starts to be drawn on `view`'s tier (m): where the tier's level before it
    /// ends, 0 for the tier's first; `None` if the tier never draws it.
    pub fn start(&self, level: usize, view: LodView) -> Option<f32> {
        if !self.levels.get(level)?.tiers[view.tier as usize] {
            return None;
        }
        let previous = self.levels[..level]
            .iter()
            .rposition(|l| l.tiers[view.tier as usize]);
        Some(previous.map_or(0.0, |i| self.end(i, view)))
    }
}
