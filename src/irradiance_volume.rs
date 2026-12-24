//! Irradiance volumes (#669): baked indirect light for interiors and caves. A volume is a box in
//! the world filled with a grid of voxels, each holding the light arriving from six directions
//! (Valve's ambient cube, Bevy's `IrradianceVolume`). Inside it, the lit pass takes the diffuse
//! indirect light from the voxels in place of the environment map's; [`World::add_irradiance_volume`]
//! places one.
//!
//! The voxels lie in one storage buffer per [`World`], read with a trilinear filter in the shader:
//! the lit pass's 16 sampled textures (WebGPU's limit) are all in use, so there is no slot for
//! Bevy's 3D texture.
//!
//! [`World`]: crate::world::World
//! [`World::add_irradiance_volume`]: crate::world::World::add_irradiance_volume

use crate::{
    free_ranges::FreeRanges,
    world::{Key, Slots},
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec3, UVec4, Vec3, Vec4};
use std::sync::Arc;

/// The volumes a frame reads: with more in the world, those whose centres are nearest the camera
/// (Bevy `MAX_VIEW_LIGHT_PROBES`).
pub const MAX_VIEW_IRRADIANCE_VOLUMES: usize = 8;

/// Bevy's smallest falloff: a hard edge.
const MIN_FALLOFF: f32 = 1e-4;

/// A box of baked indirect light (Bevy `LightProbe` with an `IrradianceVolume`).
///
/// It replaces the environment map's (or the sky's) *diffuse* light on what it contains; screen-space
/// and baked occlusion still darken it. The scene's `Ambient` is added everywhere, as in Bevy, and
/// specular reflections still come from the environment map. Where volumes overlap their light is
/// averaged by weight; where the weights add up to less than one (the falloff at an edge) the
/// environment map fills in the rest.
#[derive(Clone, Debug)]
pub struct IrradianceVolume {
    /// Places the unit cube around the origin (±0.5) in the world: its scale is the box's size
    /// (m). Voxel sides are world directions whatever the rotation, as in Bevy.
    pub world_from_volume: Mat4,
    /// The baked light. Volumes may share it; a change to the other fields does not upload it
    /// again.
    pub voxels: Arc<IrradianceVoxels>,
    /// Scales the voxels to cd/m² (Bevy `intensity`).
    pub intensity: f32,
    /// Per axis, the share of the box's size over which its weight rises from 0 at each face to
    /// 1 (Bevy `LightProbe::falloff`): 0 is a hard edge, 0.5 rises all the way to the centre.
    pub falloff: Vec3,
}

/// A side of a voxel: the direction the surface it lights faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelSide {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl VoxelSide {
    pub const ALL: [VoxelSide; 6] = [
        VoxelSide::PosX,
        VoxelSide::NegX,
        VoxelSide::PosY,
        VoxelSide::NegY,
        VoxelSide::PosZ,
        VoxelSide::NegZ,
    ];

    /// The unit direction the side faces.
    pub fn direction(self) -> Vec3 {
        match self {
            VoxelSide::PosX => Vec3::X,
            VoxelSide::NegX => Vec3::NEG_X,
            VoxelSide::PosY => Vec3::Y,
            VoxelSide::NegY => Vec3::NEG_Y,
            VoxelSide::PosZ => Vec3::Z,
            VoxelSide::NegZ => Vec3::NEG_Z,
        }
    }
}

/// The voxels of an [`IrradianceVolume`], in the layout of Bevy's 3D texture: a grid of
/// `resolution` voxels is a texture of (x, 2 y, 3 z) texels, the sides facing +X, +Y and +Z one
/// after the other in depth, and below each the opposite side. A value is irradiance / π: the
/// radiance a white Lambertian surface facing that way reflects. Stored as `Rgb9e5Ufloat`, 24
/// bytes a voxel.
#[derive(Clone, PartialEq, Eq)]
pub struct IrradianceVoxels {
    resolution: UVec3,
    texels: Vec<u32>,
}

impl IrradianceVoxels {
    /// Bakes a grid: `light(voxel, side)` for every side of every voxel. Voxel centres lie at
    /// `(voxel + 0.5) / resolution − 0.5` in the volume's cube.
    ///
    /// # Panics
    ///
    /// Without voxels on some axis.
    pub fn from_fn(resolution: UVec3, mut light: impl FnMut(UVec3, VoxelSide) -> Vec3) -> Self {
        assert!(
            resolution.min_element() > 0,
            "an irradiance volume needs a voxel on every axis, got {resolution}"
        );
        let mut texels = Vec::with_capacity(6 * resolution.element_product() as usize);
        for [positive, negative] in [
            [VoxelSide::PosX, VoxelSide::NegX],
            [VoxelSide::PosY, VoxelSide::NegY],
            [VoxelSide::PosZ, VoxelSide::NegZ],
        ] {
            for z in 0..resolution.z {
                for side in [positive, negative] {
                    for y in 0..resolution.y {
                        for x in 0..resolution.x {
                            texels.push(rgb9e5(light(UVec3::new(x, y, z), side)));
                        }
                    }
                }
            }
        }
        Self { resolution, texels }
    }

    /// Decodes Bevy's 3D texture from a KTX2 file (`E5B9G9R9_UFLOAT_PACK32` or
    /// `R16G16B16A16_SFLOAT`, optionally zstd-supercompressed), as Bevy's `export-blender-gi` or
    /// the oracle's `bake_irradiance` writes it. Half floats are packed to `Rgb9e5Ufloat`.
    pub fn from_ktx2(bytes: &[u8]) -> Result<Self, crate::ktx::Error> {
        let t = crate::ktx::decode(bytes)?;
        let grid = UVec3::new(t.width, t.height / 2, t.depth / 3);
        if t.faces != 1
            || grid.min_element() == 0
            || !t.height.is_multiple_of(2)
            || !t.depth.is_multiple_of(3)
        {
            return Err(crate::ktx::Error::new(format!(
                "expected an irradiance volume's 3D texture of (x, 2 y, 3 z) texels, got {}×{}×{} with {} faces",
                t.width, t.height, t.depth, t.faces
            )));
        }
        let texels = match t.format {
            wgpu::TextureFormat::Rgb9e5Ufloat => t.levels[0]
                .as_chunks()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect(),
            _ => t.levels[0]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| {
                    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
                    rgb9e5(Vec3::new(half(0), half(2), half(4)))
                })
                .collect(),
        };
        Ok(Self {
            resolution: grid,
            texels,
        })
    }

    /// Voxels per axis.
    pub fn resolution(&self) -> UVec3 {
        self.resolution
    }

    /// The `Rgb9e5Ufloat` texels, x fastest, in the layout of the type's docs.
    pub fn texels(&self) -> &[u32] {
        &self.texels
    }
}

impl std::fmt::Debug for IrradianceVoxels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IrradianceVoxels")
            .field("resolution", &self.resolution)
            .finish_non_exhaustive()
    }
}

/// Packs a colour as `Rgb9e5Ufloat` (the shared-exponent format's reference encoder); negative
/// channels are 0.
fn rgb9e5(c: Vec3) -> u32 {
    const MANTISSA: i32 = 9;
    const BIAS: i32 = 15;
    const MAX: f32 = 65408.0;
    let c = c.to_array().map(|v| v.clamp(0.0, MAX));
    let max = c[0].max(c[1]).max(c[2]);
    if max == 0.0 {
        return 0;
    }
    let mut exponent = (max.log2().floor() as i32).max(-BIAS - 1) + 1 + BIAS;
    let mut scale = 2f32.powi(exponent - BIAS - MANTISSA);
    if (max / scale + 0.5).floor() as i32 >= 1 << MANTISSA {
        exponent += 1;
        scale *= 2.0;
    }
    let m = |v: f32| (v / scale + 0.5).floor() as u32;
    m(c[0]) | (m(c[1]) << 9) | (m(c[2]) << 18) | ((exponent as u32) << 27)
}

fn f16_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let mantissa = f32::from(half & 0x3ff);
    sign * match (half >> 10) & 0x1f {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

/// A volume as the shaders read it (`lit.wgsl` `IrradianceVolume`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuIrradianceVolume {
    /// The rows of the world's transform into the unit cube.
    volume_from_world: [Vec4; 3],
    /// xyz falloff, w intensity.
    falloff: Vec4,
    /// xyz voxels per axis, w the first texel in the world's buffer.
    voxels: UVec4,
}

struct Placed {
    volume: IrradianceVolume,
    /// Its first texel in the buffer.
    first: u32,
}

/// A [`World`](crate::world::World)'s volumes and the buffer of their texels.
pub(crate) struct IrradianceStore {
    volumes: Slots<Placed>,
    /// `None` until the first volume, and in a mirrored world.
    buffer: Option<wgpu::Buffer>,
    capacity: u32,
    free: FreeRanges,
}

/// The device a world uploads to; `None` for a mirrored world.
type Gpu<'a> = Option<(&'a wgpu::Device, &'a wgpu::Queue)>;

impl IrradianceStore {
    pub(crate) fn new() -> Self {
        Self {
            volumes: Slots::new(),
            buffer: None,
            capacity: 0,
            free: FreeRanges::new(0),
        }
    }

    /// Adds a volume; returns its key and the bytes uploaded.
    pub(crate) fn add(&mut self, gpu: Gpu, volume: &IrradianceVolume) -> (Key, u64) {
        validate(volume);
        let (first, bytes) = self.place(gpu, &volume.voxels);
        let volume = volume.clone();
        (self.volumes.insert(Placed { volume, first }), bytes)
    }

    /// Replaces a volume, uploading its voxels only when they are others (by `Arc`). `None` when
    /// it is removed.
    pub(crate) fn set(&mut self, gpu: Gpu, key: Key, volume: &IrradianceVolume) -> Option<u64> {
        validate(volume);
        let placed = self.volumes.get(key)?;
        let mut first = placed.first;
        let mut bytes = 0;
        if !Arc::ptr_eq(&placed.volume.voxels, &volume.voxels) {
            let old = texel_range(placed);
            self.free.give(old);
            (first, bytes) = self.place(gpu, &volume.voxels);
        }
        *self.volumes.get_mut(key)? = Placed {
            volume: volume.clone(),
            first,
        };
        Some(bytes)
    }

    pub(crate) fn remove(&mut self, key: Key) {
        if let Some(placed) = self.volumes.remove(key) {
            self.free.give(texel_range(&placed));
        }
    }

    /// The texels' buffer, once there is one. A new object whenever it grew.
    pub(crate) fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// The volumes whose centres are nearest `eye`, nearest first, and how many there are.
    pub(crate) fn nearest(
        &self,
        eye: Vec3,
    ) -> ([GpuIrradianceVolume; MAX_VIEW_IRRADIANCE_VOLUMES], usize) {
        let mut rows = [GpuIrradianceVolume::zeroed(); MAX_VIEW_IRRADIANCE_VOLUMES];
        let mut placed: Vec<(f32, &Placed)> = (0..self.volumes.len() as u32)
            .filter_map(|i| self.volumes.at(i))
            .map(|p| {
                let centre = p.volume.world_from_volume.w_axis.truncate();
                (centre.distance_squared(eye), p)
            })
            .collect();
        placed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let count = placed.len().min(MAX_VIEW_IRRADIANCE_VOLUMES);
        for (row, (_, p)) in rows.iter_mut().zip(&placed) {
            let v = &p.volume;
            let volume_from_world = v.world_from_volume.inverse().transpose();
            *row = GpuIrradianceVolume {
                volume_from_world: [
                    volume_from_world.x_axis,
                    volume_from_world.y_axis,
                    volume_from_world.z_axis,
                ],
                falloff: v.falloff.max(Vec3::splat(MIN_FALLOFF)).extend(v.intensity),
                voxels: v.voxels.resolution.extend(p.first),
            };
        }
        (rows, count)
    }

    /// Finds room for the texels, growing the buffer when there is none, and writes them.
    fn place(&mut self, gpu: Gpu, voxels: &IrradianceVoxels) -> (u32, u64) {
        let Some((device, queue)) = gpu else {
            return (0, 0);
        };
        let len = voxels.texels.len() as u32;
        let first = match self.free.take(len) {
            Some(first) => first,
            None => {
                self.grow(device, queue, len);
                self.free.take(len).expect("the buffer grew by the texels")
            }
        };
        let buffer = self.buffer.as_ref().expect("the buffer holds the range");
        let bytes: &[u8] = bytemuck::cast_slice(&voxels.texels);
        queue.write_buffer(buffer, 4 * u64::from(first), bytes);
        (first, bytes.len() as u64)
    }

    /// Doubles the buffer, or more for `len` further texels, keeping what it holds.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, len: u32) {
        let limit = device.limits().max_storage_buffer_binding_size / 4;
        let needed = u64::from(self.capacity) + u64::from(len);
        assert!(
            needed <= limit,
            "irradiance volumes of {needed} texels exceed the device's storage binding ({limit})"
        );
        let capacity = needed.max(2 * u64::from(self.capacity)).min(limit) as u32;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("irradiance volumes"),
            size: 4 * u64::from(capacity),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if let Some(old) = &self.buffer {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("irradiance volumes grow"),
            });
            encoder.copy_buffer_to_buffer(old, 0, &buffer, 0, 4 * u64::from(self.capacity));
            queue.submit([encoder.finish()]);
        }
        self.free.give(self.capacity..capacity);
        self.capacity = capacity;
        self.buffer = Some(buffer);
    }
}

fn texel_range(placed: &Placed) -> std::ops::Range<u32> {
    placed.first..placed.first + placed.volume.voxels.texels.len() as u32
}

fn validate(volume: &IrradianceVolume) {
    let determinant = volume.world_from_volume.determinant();
    assert!(
        determinant.is_finite() && determinant != 0.0,
        "an irradiance volume needs a size on every axis, got {}",
        volume.world_from_volume
    );
    assert!(
        volume.intensity.is_finite() && volume.intensity >= 0.0,
        "an irradiance volume's intensity is {}",
        volume.intensity
    );
    assert!(
        volume.falloff.cmpge(Vec3::ZERO).all() && volume.falloff.cmple(Vec3::ONE).all(),
        "an irradiance volume's falloff is a share of its size, got {}",
        volume.falloff
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack(v: u32) -> Vec3 {
        let scale = 2f32.powi((v >> 27) as i32 - 24);
        Vec3::new(
            (v & 511) as f32,
            ((v >> 9) & 511) as f32,
            ((v >> 18) & 511) as f32,
        ) * scale
    }

    #[test]
    fn rgb9e5_keeps_colours_to_half_a_step() {
        for c in [
            Vec3::ZERO,
            Vec3::ONE,
            Vec3::new(1234.0, 3.0, 0.25),
            Vec3::splat(0.999_999),
            Vec3::splat(65408.0),
            Vec3::new(1e-4, 2e-5, 0.0),
        ] {
            let error = (unpack(rgb9e5(c)) - c).abs().max_element();
            assert!(error <= c.max_element() / 511.0, "{c}: off by {error}");
        }
        assert_eq!(rgb9e5(Vec3::splat(-1.0)), 0);
        assert_eq!(unpack(rgb9e5(Vec3::splat(1e9))), Vec3::splat(65408.0));
    }

    #[test]
    fn half_floats_decode() {
        for (half, value) in [
            (0x0000, 0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x0001, 2f32.powi(-24)),
            (0x3555, 0.333_251_95),
        ] {
            assert_eq!(f16_to_f32(half), value);
        }
    }

    /// Bevy's packing: the positive sides in the first half of each slice, X, Y and Z slices one
    /// after the other.
    #[test]
    fn voxels_are_laid_out_as_bevys_texture() {
        let (rx, ry, rz) = (3, 2, 4);
        let light = |v: UVec3, side: VoxelSide| {
            Vec3::splat((50 * (side as u32 + 1) + v.x + 5 * v.y + 10 * v.z) as f32)
        };
        let voxels = IrradianceVoxels::from_fn(UVec3::new(rx, ry, rz), light);
        for (i, side) in VoxelSide::ALL.into_iter().enumerate() {
            let (axis, negative) = (i as u32 / 2, i as u32 % 2);
            for (x, y, z) in [(0, 0, 0), (2, 1, 3), (1, 0, 2)] {
                let (t, p) = (y + negative * ry, z + axis * rz);
                let texel = voxels.texels()[(x + rx * (t + 2 * ry * p)) as usize];
                assert_eq!(unpack(texel), light(UVec3::new(x, y, z), side), "{side:?}");
            }
        }
    }
}
