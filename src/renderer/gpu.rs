//! The uniform and storage layouts the shaders read (`shaders/lit.wgsl`).

use crate::{
    irradiance_volume::{GpuIrradianceVolume, MAX_VIEW_IRRADIANCE_VOLUMES},
    scene::MAX_CASCADES,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec4, Vec4};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct FrameUniform {
    pub(super) clip_from_world: Mat4,
    pub(super) view_from_world: Mat4,
    pub(super) cascade_clip_from_world: [Mat4; MAX_CASCADES],
    /// Per cascade: x far bound (m), y texel size (m).
    pub(super) cascade_params: [Vec4; MAX_CASCADES],
    pub(super) eye: Vec4,
    pub(super) direction_to_light: Vec4,
    pub(super) sun_color: Vec4,
    pub(super) ambient_color: Vec4,
    /// x depth bias (m), y normal bias (texels), z overlap proportion, w cascade count.
    pub(super) shadow: Vec4,
    /// x exposure, y 1 when the sun casts shadows, z 1 when there is a sun, w 1 for Gaussian
    /// filtering.
    pub(super) flags: Vec4,
    /// x environment-map intensity (cd/m²), y smallest specular mip level, z 1 when there is an
    /// environment map, w the irradiance volumes in `irradiance_volumes`.
    pub(super) environment: Vec4,
    /// Distance fog (Bevy `GpuFog`): linear RGBA colour.
    pub(super) fog_color: Vec4,
    /// Sun inscattering colour, alpha = strength (0 = off).
    pub(super) fog_directional_light_color: Vec4,
    /// xyz: Bevy `be` (linear: start, end; exponential: density; atmospheric: extinction),
    /// w: directional-light exponent.
    pub(super) fog_be: Vec4,
    /// xyz: Bevy `bi` (atmospheric inscattering), w: mode (0 off, 1 linear, 2 exponential,
    /// 3 exponential squared, 4 atmospheric).
    pub(super) fog_bi: Vec4,
    /// x point lights, y spot lights (the spot lights follow the point lights in the list), z 1
    /// with screen-space ambient occlusion (#232).
    pub(super) light_counts: UVec4,
    /// Unit direction towards the moon, w 1 when there is a moon.
    pub(super) moon_direction_to_light: Vec4,
    pub(super) moon_color: Vec4,
    pub(super) world_to_atmosphere: Mat4,
    /// x planet radius, y atmosphere radius, z 1 with a sky, w 1 when the moon is shaded first.
    pub(super) atmosphere: Vec4,
    /// x sun disc, y moon disc angular size, z the scene's presentation time (s), w the
    /// viewport's `WaterEffects` bits.
    pub(super) disks: Vec4,
    /// The water volume (#230): xyz its box's corners; `water_min.w` 1 with a volume,
    /// `water_max.w` the camera's near plane (m).
    pub(super) water_min: Vec4,
    pub(super) water_max: Vec4,
    /// xyz the volume's absorption (1/m), w 1 while the frame has an underwater part.
    pub(super) water_absorption: Vec4,
    /// xyz the volume's scattering albedo.
    pub(super) water_scattering: Vec4,
    /// xyz the camera's unit forward axis.
    pub(super) camera_forward: Vec4,
    /// Water reflections (#228): x 1 in a reflection pass, y its plane's height (what is below
    /// is clipped), z the planes the water reads, w how far (m) a surface may lie from one.
    pub(super) water_reflection: Vec4,
    /// The heights of the planes the water reads.
    pub(super) water_reflection_heights: Vec4,
    /// The viewport's wind (#273, `wind::frame_fields`): x, z of its direction, strength, gust
    /// strength; gust spacing (m), gust speed (m/s). Zero without.
    pub(super) wind: Vec4,
    pub(super) wind_gust: Vec4,
    /// Height fog (#279, `height_fog::frame_fields`): rgb colour, w density (1/m); x base
    /// height, y falloff, z sun-glow exponent, w 1 when on; the sun glow (rgb × a); x the mist
    /// volumes, then three vec4s per volume.
    pub(super) height_fog_color: Vec4,
    pub(super) height_fog: Vec4,
    pub(super) height_fog_glow: Vec4,
    pub(super) mist_count: UVec4,
    pub(super) mist: [Vec4; 3 * crate::height_fog::MAX_MIST_VOLUMES],
    /// The mist grid (#301), while `mist_count.y` is 1: the distances (m) of its first and last
    /// slice, and the render size (px).
    pub(super) mist_grid: Vec4,
    /// The light shafts (#279): the inverse of `clip_from_world`; x steps, y how far (m) they
    /// march, z render pixels per marched texel, w 1 while they draw.
    pub(super) world_from_clip: Mat4,
    pub(super) shafts: Vec4,
    /// Screen-space ambient occlusion from the main pass's depth (#301): the previous frame's
    /// `clip_from_world`, whose pixels the AO texture holds.
    pub(super) ao_clip_from_world: Mat4,
    /// Temporal anti-aliasing (#356): `clip_from_world` without its sub-pixel jitter, and the
    /// previous frame's (without its jitter), between which the motion vectors are measured.
    pub(super) unjittered_clip_from_world: Mat4,
    pub(super) previous_clip_from_world: Mat4,
    /// x the previous frame's presentation time (s), y the dither patterns' offset this frame
    /// (pixels; 0 without temporal anti-aliasing), z the material textures' mip bias, w 1 under
    /// temporal anti-aliasing.
    pub(super) temporal: Vec4,
    /// xyz the previous frame's eye.
    pub(super) previous_eye: Vec4,
    /// Cloud shadows (#374, `cloud_shadows::frame_fields`): x the layer's height, y 1 / scale, z
    /// shade, w 1 when on; x the coverage's bias, y 1 / softness; the octaves' drift.
    pub(super) clouds: Vec4,
    pub(super) cloud_cover: Vec4,
    pub(super) cloud_drift: [Vec4; 2],
    /// The irradiance volumes nearest the camera (#669, `IrradianceStore::nearest`).
    pub(super) irradiance_volumes: [GpuIrradianceVolume; MAX_VIEW_IRRADIANCE_VOLUMES],
}

/// One point or spot light, laid out like Bevy's `GpuClusteredLight`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuLight {
    /// Point: the cube-face projection's lower-right 2×2 terms. Spot: direction x and z, spot
    /// scale, spot offset.
    pub(super) light_custom_data: Vec4,
    /// rgb colour × intensity / 4π, w 1 / range².
    pub(super) color_inverse_square_range: Vec4,
    pub(super) position_radius: Vec4,
    pub(super) flags: u32,
    pub(super) shadow_depth_bias: f32,
    /// Premultiplied by the shadow texel size at 1 m and √2, like Bevy.
    pub(super) shadow_normal_bias: f32,
    pub(super) shadow_map_near_z: f32,
    pub(super) spot_light_tan_angle: f32,
    /// The light radius with soft shadows, else 0.
    pub(super) soft_shadow_size: f32,
    /// Point: cube index in the cube array. Spot: layer in the directional shadow array.
    pub(super) shadow_index: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct InstanceData {
    pub(super) world_from_local: Mat4,
    // Three columns padded to 16 bytes; the padding holds the instance's tint (#277).
    pub(super) normal_from_local: [Vec4; 3],
    /// x 1 when the mesh has tangents, y bit 0 set when the model matrix mirrors and bits 16–31
    /// the fade (`Appearance::fade_bits`, #277), z the skin's first joint in the joint buffer, w
    /// the GPU culling row plus one.
    pub(super) flags: UVec4,
}
