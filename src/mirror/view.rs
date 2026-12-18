//! Grass and a viewport's settings as three-lighting's names (#551, slices 2 and 4):
//! `GrassSpeciesParams`, `ScatterSpeciesParams`, `GrassViewParams` and `Lighting`'s `wind`,
//! `waterEffects`, `heightFog`, `cloudShadows`, `colorGrading` and `debandDither`.

use super::json::{J, obj};
use crate::{
    cloud_shadows::CloudShadows,
    grading::{ColorGrading, ColorGradingSection},
    grass::{GrassSpecies, GrassView, ScatterSpecies},
    height_fog::{HeightFog, MistShape},
    material::WaterEffects,
    renderer::ViewSettings,
    wind::Wind,
};

pub(crate) fn grass_species(s: &GrassSpecies) -> J {
    obj! {
        "density" => s.density,
        "height" => s.height.to_vec(),
        "width" => s.width,
        "curvature" => s.curvature,
        "lean" => s.lean,
        "clumpSize" => s.clump_size,
        "clumping" => s.clumping,
        "coverClumping" => s.cover_clumping,
        "rootColor" => s.root_color,
        "tipColor" => s.tip_color,
        "dryColor" => s.dry_color,
        "dryness" => s.dryness,
        "variation" => s.variation,
        "perceptualRoughness" => s.perceptual_roughness,
        "translucency" => s.translucency,
        "rootOcclusion" => s.root_occlusion,
        "stiffness" => s.stiffness,
        "edgeNoise" => s.edge_noise,
        "broadBlades" => s.broad_blades,
        "recovery" => s.recovery,
        "trailTint" => s.trail_tint,
    }
}

/// A scatter species, its levels' parts as `[mesh, material]` page ids.
pub(crate) fn scatter_species(s: &ScatterSpecies, parts: &dyn Fn(usize) -> Vec<[u32; 2]>) -> J {
    let levels: Vec<J> = s
        .levels
        .iter()
        .enumerate()
        .map(|(l, level)| {
            let parts: Vec<J> = parts(l)
                .into_iter()
                .map(|[mesh, material]| J::Arr(vec![mesh.into(), material.into()]))
                .collect();
            obj! { "distance" => level.distance, "parts" => J::Arr(parts) }
        })
        .collect();
    obj! {
        "levels" => J::Arr(levels),
        "density" => s.density,
        "channel" => s.channel,
        "coverage" => s.coverage,
        "driftSize" => s.drift_size,
        "drifting" => s.drifting,
        "grass" => s.grass,
        "lushness" => s.lushness,
        "scale" => s.scale.to_vec(),
        "sink" => s.sink,
        "align" => s.align,
        "tilt" => s.tilt,
        "tint" => s.tint,
        "variation" => s.variation,
        "near" => s.near,
        "distance" => s.distance,
    }
}

fn grass_view(v: &GrassView) -> J {
    obj! {
        "distance" => v.distance,
        "near" => v.near,
        "density" => v.density,
        "lodDistance" => v.lod_distance,
        "maxBlades" => v.max_blades,
        "scatterDensity" => v.scatter_density,
        "maxScatter" => v.max_scatter,
        "trampleExtent" => v.trample_extent,
        "trampleTexels" => v.trample_texels,
    }
}

fn wind(w: &Wind) -> J {
    obj! {
        "direction" => w.direction,
        "strength" => w.strength,
        "gustStrength" => w.gust_strength,
        "gustSpacing" => w.gust_spacing,
        "gustSpeed" => w.gust_speed,
    }
}

fn water_effects(e: WaterEffects) -> J {
    let names = [
        (e.local_flow, "localFlow"),
        (e.waves, "waves"),
        (e.foam, "foam"),
        (e.caustics, "caustics"),
    ];
    J::Arr(
        names
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, name)| name.into())
            .collect(),
    )
}

fn height_fog(f: &HeightFog) -> J {
    let volumes: Vec<J> = f
        .volumes
        .iter()
        .map(|v| match v.shape {
            MistShape::Box {
                min,
                max,
                falloff,
                edge,
            } => obj! {
                "shape" => "box",
                "min" => min,
                "max" => max,
                "density" => v.density,
                "falloff" => falloff,
                "edge" => edge,
            },
            MistShape::Sphere { center, radius } => obj! {
                "shape" => "sphere",
                "center" => center,
                "radius" => radius,
                "density" => v.density,
            },
        })
        .collect();
    obj! {
        "color" => f.color,
        "density" => f.density,
        "baseHeight" => f.base_height,
        "falloff" => f.falloff,
        "directionalLightColor" => f.directional_light_color,
        "directionalLightExponent" => f.directional_light_exponent,
        "volumes" => J::Arr(volumes),
    }
}

fn cloud_shadows(c: &CloudShadows) -> J {
    obj! {
        "height" => c.height,
        "scale" => c.scale,
        "coverage" => c.coverage,
        "softness" => c.softness,
        "shade" => c.shade,
        "velocity" => c.velocity,
    }
}

fn section(s: &ColorGradingSection) -> J {
    obj! {
        "saturation" => s.saturation,
        "contrast" => s.contrast,
        "gamma" => s.gamma,
        "gain" => s.gain,
        "lift" => s.lift,
    }
}

/// Bevy's `ColorGrading` as `Lighting.colorGrading`.
pub(crate) fn color_grading(g: &ColorGrading) -> J {
    obj! {
        "global" => obj! {
            "exposure" => g.global.exposure,
            "temperature" => g.global.temperature,
            "tint" => g.global.tint,
            "hue" => g.global.hue,
            "postSaturation" => g.global.post_saturation,
            "midtonesRange" => g.global.midtones_range,
        },
        "shadows" => section(&g.shadows),
        "midtones" => section(&g.midtones),
        "highlights" => section(&g.highlights),
    }
}

/// A viewport's settings as the page's `applyView` takes them. Light shafts are not drawn on
/// WebGL 2 and do not cross.
pub(crate) fn view(v: &ViewSettings) -> J {
    obj! {
        "wind" => v.wind.as_ref().map(wind),
        "grass" => v.grass.as_ref().map(grass_view),
        "waterEffects" => water_effects(v.water_effects),
        "heightFog" => v.height_fog.as_ref().map(height_fog),
        "cloudShadows" => v.cloud_shadows.as_ref().map(cloud_shadows),
        "colorGrading" => color_grading(&v.color_grading),
        "debandDither" => v.deband_dither,
    }
}
