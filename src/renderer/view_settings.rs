//! A viewport's settings as one value (#551): what a consumer sets per view rather than per
//! frame's [`Scene`](crate::scene::Scene), composed once for both browser lanes.
//! [`Viewport::set_view_settings`](super::Viewport::set_view_settings) applies it on a device;
//! a mirrored world hands it to three-lighting with its frame
//! ([`World::mirror_frame`](crate::world::World::mirror_frame)), which sets `Lighting`'s fields
//! and the mirror's grass field from it.

use crate::{
    cloud_shadows::CloudShadows,
    grading::ColorGrading,
    grass::GrassView,
    height_fog::{HeightFog, LightShafts},
    material::WaterEffects,
    wind::Wind,
};

/// The settings of a [`Viewport`](super::Viewport) that both browser lanes draw: each field is
/// the viewport setter of the same name. The default is a new viewport's.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewSettings {
    /// [`Viewport::set_wind`](super::Viewport::set_wind): `Lighting.wind` on WebGL 2.
    pub wind: Option<Wind>,
    /// [`Viewport::set_grass`](super::Viewport::set_grass): the mirror's `GrassField.view`
    /// (`None` hides the field).
    pub grass: Option<GrassView>,
    /// [`Viewport::set_water_effects`](super::Viewport::set_water_effects): `Lighting.waterEffects`.
    pub water_effects: WaterEffects,
    /// [`Viewport::set_height_fog`](super::Viewport::set_height_fog): `Lighting.heightFog`.
    pub height_fog: Option<HeightFog>,
    /// [`Viewport::set_cloud_shadows`](super::Viewport::set_cloud_shadows): `Lighting.cloudShadows`.
    pub cloud_shadows: Option<CloudShadows>,
    /// [`Viewport::set_light_shafts`](super::Viewport::set_light_shafts): not drawn on WebGL 2
    /// (three-lighting's height fog keeps the analytic glow).
    pub light_shafts: LightShafts,
    /// [`Viewport::set_color_grading`](super::Viewport::set_color_grading): `Lighting.colorGrading`.
    pub color_grading: ColorGrading,
    /// [`Viewport::set_deband_dither`](super::Viewport::set_deband_dither): `Lighting.debandDither`.
    pub deband_dither: bool,
}

impl Default for ViewSettings {
    /// A new viewport's: no wind, [`GrassView::HIGH`], every water effect, no height fog, cloud
    /// shadows or light shafts, the identity grading, no dither.
    fn default() -> Self {
        Self {
            wind: None,
            grass: Some(GrassView::HIGH),
            water_effects: WaterEffects::ALL,
            height_fog: None,
            cloud_shadows: None,
            light_shafts: LightShafts::Off,
            color_grading: ColorGrading::default(),
            deband_dither: false,
        }
    }
}
