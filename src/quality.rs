//! Rendering quality profiles (#202): low, medium and high settings over the renderer's existing
//! options, resolved against what the device supports. A profile is independent of the backend:
//! the same three profiles, with the same values, drive three-lighting's WebGL 2 path
//! (`packages/three-lighting/src/quality.ts`); both read their values from
//! `packages/three-lighting/quality-profiles.json`, which a test here keeps equal to
//! [`QualityProfile::settings`].
//!
//! [`QualityProfile::High`] is the default and changes nothing: Bevy's defaults, the frames the
//! oracle gates. Medium and low trade shadow detail for GPU time and set explicit budgets (#204):
//! how many point and spot lights keep their shadows, and what share of their spawns the emitters
//! the consumer marks cosmetic keep. Game LOD, vegetation density and which effects are cosmetic
//! stay the consumer's (D7).
//!
//! ```no_run
//! # use render_engine::{quality::QualityProfile, renderer::{Renderer, Viewport}, scene::Scene, world::World};
//! # fn frame(renderer: &Renderer, world: &mut World, viewport: &mut Viewport, scene: &mut Scene) {
//! let quality = QualityProfile::Medium.resolve(&renderer.capabilities());
//! for d in &quality.degradations {
//!     eprintln!("quality: {d}");
//! }
//! quality.apply_particles(world); // once: the cosmetic particle budget
//! quality.apply_water(viewport); // once: the water effects
//! quality.apply_light_shafts(viewport); // once: the light shafts
//! quality.apply_cloud_shadows(viewport, None); // once: the cloud shadows, if any
//! quality.apply(scene); // each frame, after building the scene
//! # }
//! ```

use crate::{
    height_fog::LightShafts,
    material::WaterEffects,
    scene::{LightShadows, MAX_CASCADES, Scene, ShadowFilter},
    world::World,
};
use glam::Vec3;

/// A named set of [`QualitySettings`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QualityProfile {
    /// Integrated and older GPUs: half the cascade map size, a quarter of the point map size,
    /// two cascades, one hardware PCF tap, the far cascade redrawn every other frame, casters
    /// under 2 texels dropped; shadows on the nearest point light and two nearest spot lights, a
    /// quarter of the cosmetic particles.
    Low,
    /// Mid-range GPUs: full-size cascade maps, half-size point maps, three cascades, the far
    /// ones redrawn every other frame, casters under one texel dropped; shadows on the two
    /// nearest point lights and four nearest spot lights, half the cosmetic particles.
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
                max_shadowed_point_lights: Some(1),
                max_shadowed_spot_lights: Some(2),
                cosmetic_particles: 0.25,
                water: WaterEffects::NONE,
                light_shafts: LightShafts::Off,
                cloud_shadows: false,
                texture_anisotropy: 4,
            },
            Self::Medium => QualitySettings {
                directional_shadow_map: 2048,
                point_shadow_map: 512,
                sun_cascades: 3,
                shadow_filter: ShadowFilter::Gaussian,
                cascade_update_intervals: [1, 1, 2, 2],
                min_caster_texels: 1.0,
                max_shadowed_point_lights: Some(2),
                max_shadowed_spot_lights: Some(4),
                cosmetic_particles: 0.5,
                water: WaterEffects {
                    caustics: false,
                    ..WaterEffects::ALL
                },
                light_shafts: LightShafts::Half,
                cloud_shadows: true,
                texture_anisotropy: 8,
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
        for (budget, kind, max) in [
            (
                &mut settings.max_shadowed_point_lights,
                LocalLightKind::Point,
                capabilities.max_shadowed_point_lights,
            ),
            (
                &mut settings.max_shadowed_spot_lights,
                LocalLightKind::Spot,
                capabilities.max_shadowed_spot_lights,
            ),
        ] {
            // An unlimited budget meets the device's limit when applied, without a degradation:
            // that limit is the renderer's own.
            if let Some(asked) = *budget
                && asked > max
            {
                degradations.push(Degradation::ShadowedLights {
                    kind,
                    asked,
                    got: max,
                });
                *budget = Some(max);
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
        if settings.light_shafts != LightShafts::Off && !capabilities.light_shafts {
            degradations.push(Degradation::NoLightShafts);
            settings.light_shafts = LightShafts::Off;
        }
        if settings.texture_anisotropy > capabilities.max_anisotropy {
            degradations.push(Degradation::Anisotropy {
                asked: settings.texture_anisotropy,
                got: capabilities.max_anisotropy,
            });
            settings.texture_anisotropy = capabilities.max_anisotropy;
        }
        degradations.extend(
            OptionalFeature::ALL
                .into_iter()
                .filter(|&f| !capabilities.supports(f))
                .map(Degradation::Unsupported),
        );
        ResolvedQuality {
            profile: self,
            settings,
            degradations,
            capabilities: *capabilities,
        }
    }
}

/// What a profile sets: shadow detail and cost, all existing [`Scene`] options, and the budgets
/// for shadowed local lights and cosmetic particles.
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
    /// Point lights that keep their shadows
    /// ([`PointLight::shadows`](crate::scene::PointLight)), the nearest to the camera first;
    /// `None` keeps every one the device can shadow
    /// ([`Capabilities::max_shadowed_point_lights`]). Each costs six cube-face passes.
    pub max_shadowed_point_lights: Option<u32>,
    /// Spot lights that keep their shadows ([`SpotLight::shadows`](crate::scene::SpotLight)),
    /// likewise.
    pub max_shadowed_spot_lights: Option<u32>,
    /// The share of their spawns emitters marked [`cosmetic`](crate::particles::Emitter::cosmetic)
    /// keep ([`World::set_cosmetic_particle_scale`]), 0 to 1.
    pub cosmetic_particles: f32,
    /// The water effects (#229) to draw ([`Viewport::set_water_effects`](crate::renderer::Viewport::set_water_effects)):
    /// none on low (the water as before them), all but the caustics on medium, all on high.
    pub water: WaterEffects,
    /// The light shafts through the height fog's sun glow (#279,
    /// [`Viewport::set_light_shafts`](crate::renderer::Viewport::set_light_shafts)): off on low,
    /// marched at half resolution on medium, at full resolution on high. Applied with
    /// [`ResolvedQuality::apply_light_shafts`].
    pub light_shafts: LightShafts,
    /// Whether the viewport's cloud shadows (#374,
    /// [`Viewport::set_cloud_shadows`](crate::renderer::Viewport::set_cloud_shadows)) draw: off on
    /// low, on on medium and high. Applied with [`ResolvedQuality::apply_cloud_shadows`].
    pub cloud_shadows: bool,
    /// The anisotropic filtering level of material textures (#262,
    /// [`World::set_texture_anisotropy`]): 4 on low, 8 on medium, 16 on high. Unlike the other
    /// settings it changes nothing until the consumer applies it
    /// ([`ResolvedQuality::apply_textures`]); until then textures sample at 1, the frames the
    /// oracle gates.
    pub texture_anisotropy: u16,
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
            max_shadowed_point_lights: None,
            max_shadowed_spot_lights: None,
            cosmetic_particles: 1.0,
            water: WaterEffects::ALL,
            light_shafts: LightShafts::Full,
            cloud_shadows: true,
            texture_anisotropy: 16,
        }
    }
}

impl QualitySettings {
    /// Limits a frame's scene to these: shadow maps no larger, at most `sun_cascades` cascades,
    /// each redrawn no more often and dropping casters no smaller than these ask, and the
    /// hardware filter where these ask for it; beyond the shadowed-light budgets, the shadows of
    /// the lights farthest from the camera are turned off (the lights stay). A scene already
    /// cheaper on a setting keeps its own; the scene's other values, the cascades' distances
    /// among them, stay. The particle budget is the world's
    /// ([`ResolvedQuality::apply_particles`]).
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
        let eye = scene.camera.eye;
        if let Some(max) = self.max_shadowed_point_lights {
            keep_nearest_shadows(&mut scene.point_lights, max, eye);
        }
        if let Some(max) = self.max_shadowed_spot_lights {
            keep_nearest_shadows(&mut scene.spot_lights, max, eye);
        }
    }
}

impl ResolvedQuality {
    /// Applies the profile to a frame's scene, each frame after building it.
    /// [`QualityProfile::High`] keeps the scene as built, within the device's texture and
    /// shadowed-light limits; the others limit it to their [`settings`](QualitySettings::apply).
    pub fn apply(&self, scene: &mut Scene) {
        if self.profile == QualityProfile::High {
            let maps = &mut scene.shadow_maps;
            let max = self.capabilities.max_texture_size;
            maps.directional = maps.directional.min(max);
            maps.point = maps.point.min(max);
        } else {
            self.settings.apply(scene);
        }
        let eye = scene.camera.eye;
        let caps = &self.capabilities;
        keep_nearest_shadows(&mut scene.point_lights, caps.max_shadowed_point_lights, eye);
        keep_nearest_shadows(&mut scene.spot_lights, caps.max_shadowed_spot_lights, eye);
    }

    /// Sets the world's cosmetic particle budget to the profile's
    /// ([`World::set_cosmetic_particle_scale`]): once, or again after changing profile.
    pub fn apply_particles(&self, world: &mut World) {
        world.set_cosmetic_particle_scale(self.settings.cosmetic_particles);
    }

    /// Sets the viewport's water effects to the profile's ([`Viewport::set_water_effects`]): once,
    /// or again after changing profile.
    pub fn apply_water(&self, viewport: &mut crate::renderer::Viewport) {
        viewport.set_water_effects(self.settings.water);
    }

    /// Sets the viewport's light shafts to the profile's ([`Viewport::set_light_shafts`]): once,
    /// or again after changing profile.
    ///
    /// [`Viewport::set_light_shafts`]: crate::renderer::Viewport::set_light_shafts
    pub fn apply_light_shafts(&self, viewport: &mut crate::renderer::Viewport) {
        viewport.set_light_shafts(self.settings.light_shafts);
    }

    /// Sets the viewport's cloud shadows to `clouds` where the profile draws them, else none
    /// ([`Viewport::set_cloud_shadows`]): once, or again after changing profile or clouds.
    ///
    /// [`Viewport::set_cloud_shadows`]: crate::renderer::Viewport::set_cloud_shadows
    pub fn apply_cloud_shadows(
        &self,
        viewport: &mut crate::renderer::Viewport,
        clouds: Option<crate::cloud_shadows::CloudShadows>,
    ) {
        viewport.set_cloud_shadows(clouds.filter(|_| self.settings.cloud_shadows));
    }

    /// Limits a viewport's settings to the profile's, as [`apply_water`](Self::apply_water),
    /// [`apply_light_shafts`](Self::apply_light_shafts) and
    /// [`apply_cloud_shadows`](Self::apply_cloud_shadows) do one setter each: the profile's water
    /// effects and light shafts, and no cloud shadows where it draws none. For the
    /// [`ViewSettings`](crate::renderer::ViewSettings) a consumer composes once for both browser
    /// lanes (#551): each frame, or again after changing profile.
    pub fn apply_view(&self, view: &mut crate::renderer::ViewSettings) {
        view.water_effects = self.settings.water;
        view.light_shafts = self.settings.light_shafts;
        if !self.settings.cloud_shadows {
            view.cloud_shadows = None;
        }
    }

    /// Sets the world's texture anisotropy to the profile's ([`World::set_texture_anisotropy`]):
    /// once, or again after changing profile. Textures with their own
    /// [`Sampler::anisotropy_clamp`](crate::material::Sampler::anisotropy_clamp) keep it.
    pub fn apply_textures(&self, world: &mut World) {
        world.set_texture_anisotropy(self.settings.texture_anisotropy);
    }
}

/// A point or spot light, for [`keep_nearest_shadows`].
trait LocalLight {
    fn position(&self) -> Vec3;
    fn shadows(&mut self) -> &mut Option<LightShadows>;
}

impl LocalLight for crate::scene::PointLight {
    fn position(&self) -> Vec3 {
        self.position
    }
    fn shadows(&mut self) -> &mut Option<LightShadows> {
        &mut self.shadows
    }
}

impl LocalLight for crate::scene::SpotLight {
    fn position(&self) -> Vec3 {
        self.position
    }
    fn shadows(&mut self) -> &mut Option<LightShadows> {
        &mut self.shadows
    }
}

/// Keeps the shadows of the `max` shadowed lights nearest to `eye` (equally near ones in the
/// scene's order) and turns off the others'. three-lighting's `Lighting` picks the same lights.
fn keep_nearest_shadows<L: LocalLight>(lights: &mut [L], max: u32, eye: Vec3) {
    let mut shadowed: Vec<(f32, usize)> = lights
        .iter_mut()
        .enumerate()
        .filter_map(|(i, l)| {
            let d = l.position().distance_squared(eye);
            l.shadows().is_some().then_some((d, i))
        })
        .collect();
    if shadowed.len() <= max as usize {
        return;
    }
    shadowed.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, i) in &shadowed[max as usize..] {
        *lights[i].shadows() = None;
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
    /// Most point lights with shadows: six cube-array layers each. Beyond it
    /// [`ResolvedQuality::apply`] keeps the nearest, whatever the profile.
    pub max_shadowed_point_lights: u32,
    /// Most spot lights with shadows: a layer each after the sun cascades.
    pub max_shadowed_spot_lights: u32,
    /// The highest texture anisotropy, 1 (none) to 16. WebGPU and wgpu take up to 16 and clamp
    /// it to what the hardware filters, so the renderer reports 16; three-lighting reports
    /// WebGL 2's `EXT_texture_filter_anisotropic` limit.
    pub max_anisotropy: u16,
    /// [`LightShafts`] (#279): the renderer draws them; three-lighting's WebGL 2 port does not.
    pub light_shafts: bool,
    /// [`OptionalFeature::Bloom`]: not on WebGL 2.
    pub bloom: bool,
    /// [`OptionalFeature::AmbientOcclusion`]: not on WebGL 2, nor where
    /// [`Renderer::supports_ambient_occlusion`](crate::renderer::Renderer::supports_ambient_occlusion)
    /// says no.
    pub ambient_occlusion: bool,
    /// [`OptionalFeature::WaterReflections`]: not on WebGL 2.
    pub water_reflections: bool,
    /// [`OptionalFeature::Underwater`]: not on WebGL 2.
    pub underwater: bool,
    /// [`OptionalFeature::RenderScale`]: not on WebGL 2.
    pub render_scale: bool,
    /// [`OptionalFeature::Overlay`]: not on WebGL 2.
    pub overlay: bool,
}

impl Capabilities {
    /// Whether the device draws `feature`.
    pub fn supports(&self, feature: OptionalFeature) -> bool {
        match feature {
            OptionalFeature::Bloom => self.bloom,
            OptionalFeature::AmbientOcclusion => self.ambient_occlusion,
            OptionalFeature::WaterReflections => self.water_reflections,
            OptionalFeature::Underwater => self.underwater,
            OptionalFeature::RenderScale => self.render_scale,
            OptionalFeature::Overlay => self.overlay,
        }
    }
}

/// A feature the consumer turns on itself, which no profile sets and WebGL 2, the reduced browser
/// tier (`docs/webgl2-fallback.md`), does not draw. Resolving a profile lists the ones the device
/// lacks as [`Degradation::Unsupported`], so they are not silently off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionalFeature {
    /// HDR bloom (#233, [`Viewport::set_bloom`](crate::renderer::Viewport::set_bloom)).
    Bloom,
    /// Screen-space ambient occlusion (#232,
    /// [`Viewport::set_ambient_occlusion`](crate::renderer::Viewport::set_ambient_occlusion)).
    AmbientOcclusion,
    /// Local reflections on water (#228,
    /// [`Viewport::set_water_reflections`](crate::renderer::Viewport::set_water_reflections)).
    WaterReflections,
    /// The view from inside a water volume (#230,
    /// [`Viewport::set_water_volume`](crate::renderer::Viewport::set_water_volume)).
    Underwater,
    /// Dynamic render resolution (#203,
    /// [`Viewport::set_render_scale`](crate::renderer::Viewport::set_render_scale)).
    RenderScale,
    /// The HUD overlay ([`Scene::overlay`], #101): a page draws its HUD in CSS.
    Overlay,
}

impl OptionalFeature {
    /// Every one, in the order [`QualityProfile::resolve`] lists them.
    pub const ALL: [Self; 6] = [
        Self::Bloom,
        Self::AmbientOcclusion,
        Self::WaterReflections,
        Self::Underwater,
        Self::RenderScale,
        Self::Overlay,
    ];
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalLightKind {
    Point,
    Spot,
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
    /// Fewer shadowed point or spot lights than the profile's budget.
    ShadowedLights {
        kind: LocalLightKind,
        asked: u32,
        got: u32,
    },
    /// Point and spot lights assigned per fragment, not by cluster.
    PerFragmentLights,
    /// Fewer MSAA samples than the renderer's.
    Msaa { asked: u32, got: u32 },
    /// No atmosphere: [`Scene::sky`] must be `None`.
    NoSky,
    /// No light shafts (three-lighting's WebGL 2): the height fog'"'"'s glow stays analytic.
    NoLightShafts,
    /// Less texture anisotropy than the profile's.
    Anisotropy { asked: u16, got: u16 },
    /// A feature the device does not draw, whether or not the consumer turns it on.
    Unsupported(OptionalFeature),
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
            Self::ShadowedLights { kind, asked, got } => {
                write!(
                    f,
                    "{got} shadowed {kind:?} lights instead of {asked} (shadow map layers)"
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
            Self::NoLightShafts => write!(f, "no light shafts (the sun glow stays analytic)"),
            Self::Anisotropy { asked, got } => {
                write!(f, "texture anisotropy {got}× instead of {asked}×")
            }
            Self::Unsupported(feature) => f.write_str(match feature {
                OptionalFeature::Bloom => "no HDR bloom",
                OptionalFeature::AmbientOcclusion => "no screen-space ambient occlusion",
                OptionalFeature::WaterReflections => {
                    "no local water reflections (water reflects the environment only)"
                }
                OptionalFeature::Underwater => {
                    "no underwater view (water is drawn from above only)"
                }
                OptionalFeature::RenderScale => "no render scale (always the output resolution)",
                OptionalFeature::Overlay => "no HUD overlay (the page draws its HUD)",
            }),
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
            // Point maps are a cube array; spot maps follow the cascades in one 2D array.
            max_shadowed_point_lights: limits.max_texture_array_layers / 6,
            max_shadowed_spot_lights: limits
                .max_texture_array_layers
                .saturating_sub(MAX_CASCADES as u32),
            max_anisotropy: 16,
            light_shafts: true,
            bloom: true,
            ambient_occlusion: self.supports_ambient_occlusion().is_ok(),
            water_reflections: true,
            underwater: true,
            render_scale: true,
            overlay: true,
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
            max_shadowed_point_lights: 42,
            max_shadowed_spot_lights: 252,
            max_anisotropy: 16,
            light_shafts: true,
            bloom: true,
            ambient_occlusion: true,
            water_reflections: true,
            underwater: true,
            render_scale: true,
            overlay: true,
        }
    }

    /// `None` is no limit.
    fn at_most(budget: Option<u32>) -> u32 {
        budget.unwrap_or(u32::MAX)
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
            assert!(
                at_most(lower.max_shadowed_point_lights)
                    <= at_most(higher.max_shadowed_point_lights)
            );
            assert!(
                at_most(lower.max_shadowed_spot_lights) <= at_most(higher.max_shadowed_spot_lights)
            );
            assert!(lower.cosmetic_particles <= higher.cosmetic_particles);
            assert!(lower.texture_anisotropy <= higher.texture_anisotropy);
        }
        for p in QualityProfile::ALL {
            assert_eq!(QualityProfile::from_name(p.name()), Some(p));
            let s = p.settings();
            assert!((1..=MAX_CASCADES).contains(&s.sun_cascades));
            assert!((0.0..=1.0).contains(&s.cosmetic_particles));
            // Every profile keeps at least one shadowed light of each kind.
            assert!(at_most(s.max_shadowed_point_lights) >= 1);
            assert!(at_most(s.max_shadowed_spot_lights) >= 1);
        }
        assert_eq!(high.max_shadowed_point_lights, None);
        assert_eq!(high.max_shadowed_spot_lights, None);
        assert_eq!(high.cosmetic_particles, 1.0);
    }

    #[test]
    fn shadowed_light_budgets_meet_the_device_limit() {
        // WebGL 2's port: four of each.
        let caps = Capabilities {
            max_shadowed_point_lights: 4,
            max_shadowed_spot_lights: 3,
            ..full()
        };
        let medium = QualityProfile::Medium.resolve(&caps);
        assert_eq!(medium.settings.max_shadowed_point_lights, Some(2));
        assert_eq!(medium.settings.max_shadowed_spot_lights, Some(3));
        assert_eq!(
            medium.degradations,
            [Degradation::ShadowedLights {
                kind: LocalLightKind::Spot,
                asked: 4,
                got: 3
            }]
        );
        // High asks for no limit: the device's own applies without a degradation.
        let high = QualityProfile::High.resolve(&caps);
        assert_eq!(high.settings, QualitySettings::default());
        assert!(high.degradations.is_empty());
        let mut scene = lit_scene(6, 6);
        high.apply(&mut scene);
        assert_eq!(shadowed(&scene), (vec![2, 3, 4, 5], vec![3, 4, 5]));
    }

    #[test]
    fn budgets_keep_the_nearest_shadowed_lights() {
        // Lights 1 m, 2 m, … from the eye, listed farthest first; light 2 casts none.
        let mut scene = lit_scene(5, 5);
        scene.point_lights[2].shadows = None;
        scene.spot_lights[2].shadows = None;
        QualityProfile::Low.resolve(&full()).apply(&mut scene);
        assert_eq!(shadowed(&scene), (vec![4], vec![3, 4]));
        // Equally near lights keep the scene's order.
        let mut tied = lit_scene(3, 0);
        for l in &mut tied.point_lights {
            l.position = tied.camera.eye + Vec3::X;
        }
        QualityProfile::Medium.resolve(&full()).apply(&mut tied);
        assert_eq!(shadowed(&tied).0, [0, 1]);
        // High keeps them all.
        let mut all = lit_scene(5, 5);
        QualityProfile::High.resolve(&full()).apply(&mut all);
        assert_eq!(shadowed(&all), (vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4]));
    }

    #[test]
    fn particles_take_the_profile_budget() {
        for (p, scale) in [
            (QualityProfile::Low, 0.25),
            (QualityProfile::Medium, 0.5),
            (QualityProfile::High, 1.0),
        ] {
            assert_eq!(p.resolve(&full()).settings.cosmetic_particles, scale);
        }
    }

    #[test]
    fn texture_anisotropy_follows_the_profile_within_the_device() {
        for (p, level) in [
            (QualityProfile::Low, 4),
            (QualityProfile::Medium, 8),
            (QualityProfile::High, 16),
        ] {
            assert_eq!(p.resolve(&full()).settings.texture_anisotropy, level);
        }
        // WebGL 2 without `EXT_texture_filter_anisotropic`, or one that stops at 8.
        for max in [1, 8] {
            let caps = Capabilities {
                max_anisotropy: max,
                ..full()
            };
            let high = QualityProfile::High.resolve(&caps);
            assert_eq!(high.settings.texture_anisotropy, max);
            assert_eq!(
                high.degradations,
                [Degradation::Anisotropy {
                    asked: 16,
                    got: max
                }]
            );
        }
    }

    /// `points` point and `spots` spot lights with shadows, the `i`-th `points − i` (or
    /// `spots − i`) metres in front of the eye.
    fn lit_scene(points: usize, spots: usize) -> Scene {
        use crate::scene::{PointLight, SpotLight};
        let mut scene = test_scene();
        let eye = scene.camera.eye;
        scene.point_lights = (0..points)
            .map(|i| PointLight {
                position: eye - Vec3::Z * (points - i) as f32,
                shadows: Some(LightShadows::POINT),
                ..PointLight::default()
            })
            .collect();
        scene.spot_lights = (0..spots)
            .map(|i| SpotLight {
                position: eye - Vec3::Z * (spots - i) as f32,
                shadows: Some(LightShadows::SPOT),
                ..SpotLight::default()
            })
            .collect();
        scene
    }

    /// The indices of the point and spot lights that keep their shadows.
    fn shadowed(scene: &Scene) -> (Vec<usize>, Vec<usize>) {
        let on = |v: Vec<bool>| (0..v.len()).filter(|&i| v[i]).collect();
        (
            on(scene
                .point_lights
                .iter()
                .map(|l| l.shadows.is_some())
                .collect()),
            on(scene
                .spot_lights
                .iter()
                .map(|l| l.shadows.is_some())
                .collect()),
        )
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

    #[test]
    fn missing_optional_features_are_reported_on_every_profile() {
        let caps = Capabilities {
            bloom: false,
            ambient_occlusion: false,
            water_reflections: false,
            underwater: false,
            render_scale: false,
            overlay: false,
            ..full()
        };
        for p in QualityProfile::ALL {
            let r = p.resolve(&caps);
            assert_eq!(r.settings, p.settings());
            assert_eq!(
                r.degradations,
                OptionalFeature::ALL.map(Degradation::Unsupported)
            );
        }
    }

    fn test_scene() -> Scene {
        use crate::scene::*;
        use glam::Vec3;
        Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 2.0, 5.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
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
        let mut built = lit_scene(3, 3);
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

    /// The water tier as `quality-profiles.json` lists it: the effects it keeps.
    fn water_effects(w: WaterEffects) -> Vec<&'static str> {
        [
            (w.local_flow, "localFlow"),
            (w.waves, "waves"),
            (w.foam, "foam"),
            (w.caustics, "caustics"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect()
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
                "maxShadowedPointLights": s.max_shadowed_point_lights,
                "maxShadowedSpotLights": s.max_shadowed_spot_lights,
                "cosmeticParticles": s.cosmetic_particles,
                "waterEffects": water_effects(s.water),
                "lightShafts": s.light_shafts.name(),
                "cloudShadows": s.cloud_shadows,
                "textureAnisotropy": s.texture_anisotropy,
            });
            assert_eq!(json[p.name()], expected, "{}", p.name());
        }
    }
}
