//! Rendering quality profiles (#202): low, medium and high settings over the renderer's existing
//! options, resolved against what the device supports. A profile is independent of the backend:
//! the same three profiles, with the same values, drive three-lighting's WebGL 2 path
//! (`packages/three-lighting/quality.js`); both read their values from
//! `packages/three-lighting/quality-profiles.json`, which a test here keeps equal to
//! [`QualityProfile::settings`].
//!
//! [`QualityProfile::High`] is the default and changes nothing: Bevy's defaults, the frames the
//! oracle gates. Medium and low trade shadow detail for GPU time; game LOD, vegetation density
//! and other content policy stay the consumer's (D7).
//!
//! ```no_run
//! # use render_engine::{quality::QualityProfile, renderer::Renderer, scene::Scene};
//! # fn frame(renderer: &Renderer, scene: &mut Scene) {
//! let quality = QualityProfile::Medium.resolve(&renderer.capabilities());
//! for d in &quality.degradations {
//!     eprintln!("quality: {d}");
//! }
//! quality.apply(scene); // each frame, after building the scene
//! # }
//! ```

use crate::scene::{MAX_CASCADES, Scene, ShadowFilter};

/// A named set of [`QualitySettings`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QualityProfile {
    /// Integrated and older GPUs: half the cascade map size, a quarter of the point map size,
    /// two cascades, one hardware PCF tap, the far cascade redrawn every other frame, casters
    /// under 2 texels dropped.
    Low,
    /// Mid-range GPUs: full-size cascade maps, half-size point maps, three cascades, the far
    /// ones redrawn every other frame, casters under one texel dropped.
    Medium,
    /// The scene as built: the renderer's defaults (Bevy's) unless the scene sets its own.
    #[default]
    High,
}

impl QualityProfile {
    pub const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    /// Its name in `quality-profiles.json` and three-lighting: `low`, `medium` or `high`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// The profile named `name` (`low`, `medium` or `high`).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The settings it asks for, before the device's limits.
    pub fn settings(self) -> QualitySettings {
        match self {
            Self::Low => QualitySettings {
                directional_shadow_map: 1024,
                point_shadow_map: 256,
                sun_cascades: 2,
                shadow_filter: ShadowFilter::Hardware2x2,
                cascade_update_intervals: [1, 2, 2, 2],
                min_caster_texels: 2.0,
            },
            Self::Medium => QualitySettings {
                directional_shadow_map: 2048,
                point_shadow_map: 512,
                sun_cascades: 3,
                shadow_filter: ShadowFilter::Gaussian,
                cascade_update_intervals: [1, 1, 2, 2],
                min_caster_texels: 1.0,
            },
            Self::High => QualitySettings::default(),
        }
    }

    /// Its settings within `capabilities`, with what had to give.
    pub fn resolve(self, capabilities: &Capabilities) -> ResolvedQuality {
        let mut settings = self.settings();
        let mut degradations = Vec::new();
        let max = capabilities.max_texture_size;
        for (size, kind) in [
            (
                &mut settings.directional_shadow_map,
                ShadowMapKind::Directional,
            ),
            (&mut settings.point_shadow_map, ShadowMapKind::Point),
        ] {
            if *size > max {
                degradations.push(Degradation::ShadowMapSize {
                    kind,
                    asked: *size,
                    got: max,
                });
                *size = max;
            }
        }
        if !capabilities.clustered_lighting {
            degradations.push(Degradation::PerFragmentLights);
        }
        if capabilities.msaa_samples < crate::renderer::SAMPLE_COUNT {
            degradations.push(Degradation::Msaa {
                asked: crate::renderer::SAMPLE_COUNT,
                got: capabilities.msaa_samples,
            });
        }
        if !capabilities.sky {
            degradations.push(Degradation::NoSky);
        }
        ResolvedQuality {
            profile: self,
            settings,
            degradations,
            capabilities: *capabilities,
        }
    }
}

/// What a profile sets: shadow detail and cost, all existing [`Scene`] options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualitySettings {
    /// [`ShadowMapSizes::directional`](crate::scene::ShadowMapSizes::directional).
    pub directional_shadow_map: u32,
    /// [`ShadowMapSizes::point`](crate::scene::ShadowMapSizes::point).
    pub point_shadow_map: u32,
    /// [`SunShadows::num_cascades`](crate::scene::SunShadows::num_cascades), at most: a scene
    /// with fewer keeps its own.
    pub sun_cascades: usize,
    /// [`Camera::shadow_filter`](crate::scene::Camera::shadow_filter).
    pub shadow_filter: ShadowFilter,
    /// [`SunShadows::cascade_update_intervals`](crate::scene::SunShadows::cascade_update_intervals).
    pub cascade_update_intervals: [u32; MAX_CASCADES],
    /// [`SunShadows::min_caster_texels`](crate::scene::SunShadows::min_caster_texels).
    pub min_caster_texels: f32,
}

impl Default for QualitySettings {
    /// [`QualityProfile::High`]: the renderer's defaults.
    fn default() -> Self {
        let sizes = crate::scene::ShadowMapSizes::default();
        let sun = crate::scene::SunShadows::DEFAULT;
        Self {
            directional_shadow_map: sizes.directional,
            point_shadow_map: sizes.point,
            sun_cascades: sun.num_cascades,
            shadow_filter: ShadowFilter::default(),
            cascade_update_intervals: sun.cascade_update_intervals,
            min_caster_texels: sun.min_caster_texels,
        }
    }
}

impl QualitySettings {
    /// Limits a frame's scene to these: shadow maps no larger, at most `sun_cascades` cascades,
    /// each redrawn no more often and dropping casters no smaller than these ask, and the
    /// hardware filter where these ask for it. A scene already cheaper on a setting keeps its
    /// own; the scene's other values, the cascades' distances among them, stay.
    pub fn apply(&self, scene: &mut Scene) {
        let maps = &mut scene.shadow_maps;
        maps.directional = maps.directional.min(self.directional_shadow_map);
        maps.point = maps.point.min(self.point_shadow_map);
        if self.shadow_filter == ShadowFilter::Hardware2x2 {
            scene.camera.shadow_filter = ShadowFilter::Hardware2x2;
        }
        if let Some(shadows) = scene.sun.as_mut().and_then(|s| s.shadows.as_mut()) {
            shadows.num_cascades = shadows.num_cascades.min(self.sun_cascades);
            for (own, at_least) in shadows
                .cascade_update_intervals
                .iter_mut()
                .zip(self.cascade_update_intervals)
            {
                *own = (*own).max(at_least);
            }
            shadows.min_caster_texels = shadows.min_caster_texels.max(self.min_caster_texels);
        }
    }
}

impl ResolvedQuality {
    /// Applies the profile to a frame's scene, each frame after building it.
    /// [`QualityProfile::High`] keeps the scene as built, within the device's texture limit;
    /// the others limit it to their [`settings`](QualitySettings::apply).
    pub fn apply(&self, scene: &mut Scene) {
        if self.profile == QualityProfile::High {
            let maps = &mut scene.shadow_maps;
            let max = self.capabilities.max_texture_size;
            maps.directional = maps.directional.min(max);
            maps.point = maps.point.min(max);
            return;
        }
        self.settings.apply(scene);
    }
}

/// What the device offers that a profile or the renderer depends on
/// ([`Renderer::capabilities`](crate::renderer::Renderer::capabilities)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Texels per side of the largest 2D texture: shadow maps are clamped to it.
    pub max_texture_size: u32,
    /// Layers of the largest texture array: the sun cascades and spot maps share one.
    pub max_texture_array_layers: u32,
    /// MSAA samples of the main pass. The renderer always draws with
    /// [`SAMPLE_COUNT`](crate::renderer::SAMPLE_COUNT), which WebGPU guarantees for its HDR
    /// format; three-lighting reports what WebGL 2 allows for half-float targets.
    pub msaa_samples: u32,
    /// [`LightAssignment::Clustered`](crate::renderer::LightAssignment::Clustered); without it
    /// viewports fall back to per-fragment lights.
    pub clustered_lighting: bool,
    /// [`Culling::GpuIndirect`](crate::renderer::Culling::GpuIndirect), the opt-in experiment.
    pub gpu_culling: bool,
    /// [`CutSelection::Gpu`](crate::virtual_geometry::CutSelection::Gpu), the opt-in virtual
    /// geometry experiment's GPU cut (counted multi-draw: never in browsers' WebGPU).
    pub gpu_cut: bool,
    /// [`Scene::sky`] (`FLOAT32_FILTERABLE`): without it a scene must leave the sky out.
    pub sky: bool,
    /// Sun shadow depth unclipped in hardware (`DEPTH_CLIP_CONTROL`), else clamped in the shader:
    /// the same image either way.
    pub unclipped_depth: bool,
    /// GPU timestamps (`TIMESTAMP_QUERY`), for [`Headless`](crate::headless::Headless) timings.
    pub timestamps: bool,
}

/// A profile within the device's limits.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedQuality {
    pub profile: QualityProfile,
    /// What to [`apply`](QualitySettings::apply) to each frame.
    pub settings: QualitySettings,
    /// Everything that differs from what the profile asked, or from the default renderer,
    /// because the device lacks it.
    pub degradations: Vec<Degradation>,
    /// What it was resolved against.
    pub capabilities: Capabilities,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowMapKind {
    Directional,
    Point,
}

/// One way a device makes a profile give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Degradation {
    /// A shadow map clamped to the largest texture.
    ShadowMapSize {
        kind: ShadowMapKind,
        asked: u32,
        got: u32,
    },
    /// Point and spot lights assigned per fragment, not by cluster.
    PerFragmentLights,
    /// Fewer MSAA samples than the renderer's.
    Msaa { asked: u32, got: u32 },
    /// No atmosphere: [`Scene::sky`] must be `None`.
    NoSky,
}

impl std::fmt::Display for Degradation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShadowMapSize { kind, asked, got } => {
                write!(
                    f,
                    "{kind:?} shadow maps {got}² instead of {asked}² (texture limit)"
                )
            }
            Self::PerFragmentLights => {
                write!(
                    f,
                    "point and spot lights per fragment (no clustered assignment)"
                )
            }
            Self::Msaa { asked, got } => write!(f, "{got}× MSAA instead of {asked}×"),
            Self::NoSky => write!(f, "no sky (no filterable 32-bit float textures)"),
        }
    }
}

impl crate::renderer::Renderer {
    /// What this renderer's device offers ([`QualityProfile::resolve`]).
    pub fn capabilities(&self) -> Capabilities {
        let device = self.device();
        let (limits, features) = (device.limits(), device.features());
        Capabilities {
            max_texture_size: limits.max_texture_dimension_2d,
            max_texture_array_layers: limits.max_texture_array_layers,
            msaa_samples: crate::renderer::SAMPLE_COUNT,
            clustered_lighting: self.supports_clustered_lighting(),
            gpu_culling: self.supports_gpu_culling(),
            gpu_cut: self.supports_gpu_cut(),
            sky: features.contains(wgpu::Features::FLOAT32_FILTERABLE),
            unclipped_depth: features.contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Capabilities {
        Capabilities {
            max_texture_size: 8192,
            max_texture_array_layers: 256,
            msaa_samples: 4,
            clustered_lighting: true,
            gpu_culling: true,
            gpu_cut: true,
            sky: true,
            unclipped_depth: true,
            timestamps: true,
        }
    }

    #[test]
    fn high_is_the_renderer_default_and_profiles_only_lower_cost() {
        let high = QualityProfile::High.settings();
        assert_eq!(high, QualitySettings::default());
        assert_eq!(QualityProfile::default(), QualityProfile::High);
        let [low, medium] = [QualityProfile::Low, QualityProfile::Medium].map(|p| p.settings());
        for (lower, higher) in [(low, medium), (medium, high)] {
            assert!(lower.directional_shadow_map <= higher.directional_shadow_map);
            assert!(lower.point_shadow_map <= higher.point_shadow_map);
            assert!(lower.sun_cascades <= higher.sun_cascades);
            assert!(lower.min_caster_texels >= higher.min_caster_texels);
            for (l, h) in lower
                .cascade_update_intervals
                .iter()
                .zip(&higher.cascade_update_intervals)
            {
                assert!(l >= h);
            }
        }
        for p in QualityProfile::ALL {
            assert_eq!(QualityProfile::from_name(p.name()), Some(p));
            assert!((1..=MAX_CASCADES).contains(&p.settings().sun_cascades));
        }
    }

    #[test]
    fn a_full_device_resolves_every_profile_unchanged() {
        for p in QualityProfile::ALL {
            let r = p.resolve(&full());
            assert_eq!(r.settings, p.settings());
            assert!(r.degradations.is_empty(), "{p:?}: {:?}", r.degradations);
        }
    }

    #[test]
    fn a_small_device_degrades_explicitly() {
        let caps = Capabilities {
            max_texture_size: 1024,
            msaa_samples: 1,
            clustered_lighting: false,
            sky: false,
            ..full()
        };
        let r = QualityProfile::High.resolve(&caps);
        assert_eq!(r.settings.directional_shadow_map, 1024);
        assert_eq!(r.settings.point_shadow_map, 1024);
        assert_eq!(
            r.degradations,
            [
                Degradation::ShadowMapSize {
                    kind: ShadowMapKind::Directional,
                    asked: 2048,
                    got: 1024
                },
                Degradation::PerFragmentLights,
                Degradation::Msaa { asked: 4, got: 1 },
                Degradation::NoSky,
            ]
        );
        // Low already fits the texture limit.
        let low = QualityProfile::Low.resolve(&caps);
        assert_eq!(low.settings, QualityProfile::Low.settings());
        assert_eq!(low.degradations.len(), 3);
    }

    fn test_scene() -> Scene {
        use crate::scene::*;
        use glam::Vec3;
        Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 2.0, 5.0),
                target: Vec3::ZERO,
                fov_y: 1.0,
                near: 0.1,
                ev100: 13.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::default(),
            },
            clear_color: Vec3::ZERO,
            sun: Some(Sun {
                direction: Vec3::NEG_Y,
                color: Vec3::ONE,
                illuminance: 10_000.0,
                shadows: Some(SunShadows::DEFAULT),
            }),
            moon: None,
            sky: None,
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 100.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        }
    }

    #[test]
    fn apply_limits_the_scene_and_keeps_what_is_already_cheaper() {
        let mut scene = test_scene();
        QualityProfile::Low.resolve(&full()).apply(&mut scene);
        let shadows = scene.sun.unwrap().shadows.unwrap();
        assert_eq!(shadows.num_cascades, 2);
        assert_eq!(shadows.cascade_update_intervals, [1, 2, 2, 2]);
        assert_eq!(shadows.min_caster_texels, 2.0);
        assert_eq!(scene.shadow_maps.directional, 1024);
        assert_eq!(scene.shadow_maps.point, 256);
        assert_eq!(scene.camera.shadow_filter, ShadowFilter::Hardware2x2);
        // A scene cheaper than the profile keeps its own values.
        let mut cheap = test_scene();
        cheap.shadow_maps.point = 128;
        cheap.camera.shadow_filter = ShadowFilter::Hardware2x2;
        let mut own = crate::scene::SunShadows::single_cascade(50.0);
        own.cascade_update_intervals = [4, 1, 1, 1];
        own.min_caster_texels = 3.0;
        cheap.sun.as_mut().unwrap().shadows = Some(own);
        QualityProfile::Medium.resolve(&full()).apply(&mut cheap);
        let shadows = cheap.sun.unwrap().shadows.unwrap();
        assert_eq!(shadows.num_cascades, 1);
        assert_eq!(shadows.cascade_update_intervals, [4, 1, 2, 2]);
        assert_eq!(shadows.min_caster_texels, 3.0);
        assert_eq!(cheap.shadow_maps.point, 128);
        assert_eq!(cheap.camera.shadow_filter, ShadowFilter::Hardware2x2);
    }

    #[test]
    fn high_keeps_the_scene_as_built_within_the_texture_limit() {
        let mut built = test_scene();
        built.shadow_maps.directional = 4096;
        built.camera.shadow_filter = ShadowFilter::Hardware2x2;
        let before = format!("{built:?}");
        QualityProfile::High.resolve(&full()).apply(&mut built);
        assert_eq!(format!("{built:?}"), before);
        let small = Capabilities {
            max_texture_size: 2048,
            ..full()
        };
        QualityProfile::High.resolve(&small).apply(&mut built);
        assert_eq!(built.shadow_maps.directional, 2048);
    }

    /// The profiles three-lighting reads (`quality.js`) are these.
    #[test]
    fn the_shared_profiles_file_matches() {
        let json: serde_json::Value = serde_json::from_str(include_str!(
            "../packages/three-lighting/quality-profiles.json"
        ))
        .expect("valid JSON");
        for p in QualityProfile::ALL {
            let s = p.settings();
            let filter = match s.shadow_filter {
                ShadowFilter::Gaussian => "gaussian",
                ShadowFilter::Hardware2x2 => "hardware2x2",
            };
            let expected = serde_json::json!({
                "shadowMapSize": s.directional_shadow_map,
                "pointShadowMapSize": s.point_shadow_map,
                "sunCascades": s.sun_cascades,
                "shadowFilter": filter,
                "cascadeUpdateIntervals": s.cascade_update_intervals,
                "minCasterTexels": s.min_caster_texels,
            });
            assert_eq!(json[p.name()], expected, "{}", p.name());
        }
    }
}
