//! The virtual geometry example's scene (#165), shared by the native `virtual_geometry`
//! example and the browser's `cut_bench` (`web/cut/`): its material, its terrain instance's
//! transform, its sun and its three viewpoints, so both draw the same frames.

use glam::{Mat4, Vec3, Vec4};
use render_engine::{material::StandardMaterial, scene::*};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;

pub fn material() -> StandardMaterial {
    StandardMaterial {
        base_color: Vec4::new(0.42, 0.38, 0.33, 1.0),
        perceptual_roughness: 0.85,
        ..StandardMaterial::default()
    }
}

/// Heights five times the builder's: rugged relief, 0 to 60 m. (The cut takes the largest axis
/// scale for errors and bounds, so a squashed or stretched instance stays conservative.)
pub fn terrain() -> Mat4 {
    Mat4::from_scale(Vec3::new(1.0, 5.0, 1.0))
}

pub fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.2,
            ev100: 14.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.6, 0.8),
        sun: Some(Sun {
            direction: Vec3::new(0.5, -0.6, -0.35),
            color: Vec3::ONE,
            illuminance: 80_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::new(0.6, 0.7, 1.0),
            brightness: 3_000.0,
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

/// The viewpoints (name, eye, target) over the terrain of `heightfield::build(8, levels, 0.5)`.
pub fn views(levels: u32) -> [(&'static str, Vec3, Vec3); 3] {
    let half = (8u32 << levels) as f32 * 0.25;
    [
        (
            "overview",
            Vec3::new(0.0, half * 1.2, half * 1.3),
            Vec3::new(0.0, 20.0, 0.0),
        ),
        (
            "across",
            Vec3::new(half * 0.1, 70.0, half * 0.95),
            Vec3::new(0.0, 20.0, -half),
        ),
        (
            "close",
            Vec3::new(3.0, 65.0, 30.0),
            Vec3::new(0.0, 25.0, 0.0),
        ),
    ]
}
