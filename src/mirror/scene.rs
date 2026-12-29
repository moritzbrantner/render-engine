//! A [`Scene`] as three-lighting's `Lighting` fields (Bevy units, the names `Lighting` uses).

use super::json::{J, obj};
use crate::scene::{FogFalloff, LightShadows, Scene, ShadowFilter, SunDisk, Tonemapping};

fn shadows(s: Option<LightShadows>) -> J {
    s.map_or(J::Null, |s| {
        obj! {
            "depthBias" => s.depth_bias,
            "normalBias" => s.normal_bias,
            "nearZ" => s.near_z,
            "soft" => s.soft,
        }
    })
}

fn disk(d: SunDisk) -> J {
    obj! { "angularSize" => d.angular_size, "intensity" => d.intensity }
}

pub(crate) fn scene(s: &Scene) -> J {
    let cam = &s.camera;
    let sun_shadows = s.sun.and_then(|sun| sun.shadows);
    obj! {
        "camera" => obj! {
            "eye" => cam.eye,
            "target" => cam.target,
            "up" => cam.up,
            "fovY" => cam.fov_y,
            "near" => cam.near,
        },
        "ev100" => cam.ev100,
        "shadowFilter" => match cam.shadow_filter {
            ShadowFilter::Gaussian => "gaussian",
            ShadowFilter::Hardware2x2 => "hardware2x2",
        },
        "tonemapping" => match cam.tonemapping {
            Tonemapping::AcesFitted => "acesFitted",
            Tonemapping::TonyMcMapface => "tonyMcMapface",
            Tonemapping::AgX => "agx",
        },
        "clearColor" => s.clear_color,
        "sun" => s.sun.map(|sun| obj! {
            "direction" => sun.direction,
            "color" => sun.color,
            "illuminance" => sun.illuminance,
            "shadows" => sun.shadows.map(|c| obj! {
                "numCascades" => c.num_cascades,
                "minDistance" => c.min_distance,
                "firstCascadeFarBound" => c.first_cascade_far_bound,
                "maxDistance" => c.max_distance,
                "overlapProportion" => c.overlap_proportion,
                "depthBias" => c.depth_bias,
                "normalBias" => c.normal_bias,
            }),
        }),
        // `SunShadows`' culling and cascade-reuse fields are `Lighting`'s own.
        "minCasterTexels" => sun_shadows.map_or(0.0, |c| c.min_caster_texels),
        "cascadeUpdateIntervals" => sun_shadows
            .map_or_else(Vec::new, |c| c.cascade_update_intervals[..c.num_cascades.min(c.cascade_update_intervals.len())].to_vec()),
        "moon" => s.moon.map(|m| obj! {
            "direction" => m.direction,
            "color" => m.color,
            "illuminance" => m.illuminance,
        }),
        "sky" => s.sky.map(|k| obj! {
            "groundAlbedo" => k.ground_albedo,
            "sunDisk" => disk(k.sun_disk),
            "moonDisk" => disk(k.moon_disk),
            "environmentIntensity" => k.environment_intensity,
        }),
        "pointLights" => s.point_lights.iter().map(|l| obj! {
            "position" => l.position,
            "color" => l.color,
            "intensity" => l.intensity,
            "range" => l.range,
            "radius" => l.radius,
            "shadows" => shadows(l.shadows),
        }).collect::<Vec<_>>(),
        "spotLights" => s.spot_lights.iter().map(|l| obj! {
            "position" => l.position,
            "direction" => l.direction,
            "color" => l.color,
            "intensity" => l.intensity,
            "range" => l.range,
            "radius" => l.radius,
            "innerAngle" => l.inner_angle,
            "outerAngle" => l.outer_angle,
            "shadows" => shadows(l.shadows),
        }).collect::<Vec<_>>(),
        "shadowMapSize" => s.shadow_maps.directional,
        "pointShadowMapSize" => s.shadow_maps.point,
        "ambient" => obj! { "color" => s.ambient.color, "brightness" => s.ambient.brightness },
        // The cube maps are the page's (`loadCubemap`); the intensity is the scene's.
        "environment" => s.environment.as_ref().map(|e| obj! { "intensity" => e.intensity }),
        "fog" => s.fog.map(|f| obj! {
            "color" => f.color,
            "directionalLightColor" => f.directional_light_color,
            "directionalLightExponent" => f.directional_light_exponent,
            "falloff" => match f.falloff {
                FogFalloff::Linear { start, end } => obj! { "type" => "linear", "start" => start, "end" => end },
                FogFalloff::Exponential { density } => obj! { "type" => "exponential", "density" => density },
                FogFalloff::ExponentialSquared { density } => {
                    obj! { "type" => "exponentialSquared", "density" => density }
                }
                FogFalloff::Atmospheric { extinction, inscattering } => obj! {
                    "type" => "atmospheric",
                    "extinction" => extinction,
                    "inscattering" => inscattering,
                },
            },
        }),
        "time" => s.time,
    }
}
