//! The main pass's multisampling per viewport (#356, Bevy's `Msaa`): 4× by default, or off, as
//! temporal anti-aliasing usually wants it. Every pipeline that draws into the main pass, and
//! every one that reads its depth, comes in a variant per [`MainTargets`], compiled by the first
//! viewport that renders into them.

use std::sync::OnceLock;

use super::SAMPLE_COUNT;

/// The main pass's multisample anti-aliasing (Bevy's `Msaa`): [`Msaa::Sample4`] by default;
/// [`Msaa::Off`] draws one sample per pixel, the configuration temporal anti-aliasing
/// (`Viewport::set_temporal_anti_aliasing`) is measured best with, as Bevy requires it.
/// Without multisampling, alpha-to-coverage materials cut out at their cutoff (stochastically
/// under temporal anti-aliasing, so it averages their edges).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Msaa {
    Off,
    #[default]
    Sample4,
}

impl Msaa {
    /// Samples per pixel.
    pub fn samples(self) -> u32 {
        match self {
            Msaa::Off => 1,
            Msaa::Sample4 => SAMPLE_COUNT,
        }
    }
}

/// What the main pass renders into: its samples per pixel and whether its opaque part also
/// writes motion vectors (temporal anti-aliasing, #356).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MainTargets {
    pub(crate) samples: u32,
    pub(crate) motion: bool,
}

impl MainTargets {
    /// 4× MSAA without motion vectors: every viewport's until it asks for another.
    pub(crate) const DEFAULT: Self = Self {
        samples: SAMPLE_COUNT,
        motion: false,
    };

    /// Its slot in a [`PerTargets`].
    fn slot(self) -> usize {
        usize::from(self.samples == 1) * 2 + usize::from(self.motion)
    }

    /// Whether the main pass is multisampled.
    pub(crate) fn multisampled(self) -> bool {
        self.samples > 1
    }
}

/// One `T` per [`MainTargets`], each built on first use.
pub(crate) struct PerTargets<T>([OnceLock<T>; 4]);

impl<T> Default for PerTargets<T> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<T> PerTargets<T> {
    pub(crate) fn get(&self, targets: MainTargets, build: impl FnOnce() -> T) -> &T {
        self.0[targets.slot()].get_or_init(build)
    }

    /// The ones built so far.
    pub(crate) fn built(&self) -> impl Iterator<Item = &T> {
        self.0.iter().filter_map(OnceLock::get)
    }
}

/// `source` with the main pass's depth read single-sampled: its multisampled depth bindings
/// declared as `texture_depth_2d` and their sample counts 1. `textureLoad` takes a sample index or
/// a mip level in the same place, and every load of sample 0 loads level 0.
pub(crate) fn single_sample_source(source: &str) -> String {
    source
        .replace("texture_depth_multisampled_2d", "texture_depth_2d")
        .replace("texture_multisampled_2d<f32>", "texture_2d<f32>")
        .replace("i32(textureNumSamples(water_scene_depth))", "1")
}

/// `source` for `targets`' samples: [`single_sample_source`] without multisampling.
pub(crate) fn source_for(source: &str, samples: u32) -> String {
    if samples > 1 {
        source.to_owned()
    } else {
        single_sample_source(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_have_their_own_slots() {
        let all = [
            MainTargets::DEFAULT,
            MainTargets {
                samples: 4,
                motion: true,
            },
            MainTargets {
                samples: 1,
                motion: false,
            },
            MainTargets {
                samples: 1,
                motion: true,
            },
        ];
        let slots: std::collections::BTreeSet<usize> = all.iter().map(|t| t.slot()).collect();
        assert_eq!(slots.len(), 4);
        assert_eq!(Msaa::default().samples(), SAMPLE_COUNT);
        assert_eq!(Msaa::Off.samples(), 1);
    }

    #[test]
    fn single_sampled_water_reads_one_sample() {
        let s = single_sample_source(include_str!("../shaders/water.wgsl"));
        assert!(!s.contains("texture_depth_multisampled_2d"));
        assert!(!s.contains("textureNumSamples"));
    }
}
