//! The mist grid (#301, `mist_grid.wgsl`): the height fog's mist volumes integrated once per
//! frame instead of per fogged fragment. Per tile of an even split of the view ([`ROWS`] down) it
//! holds the volumes' optical depth from the eye along the tile's centre ray at [`SLICES`]
//! distances, quadratic between the nearest and the farthest volume, computed by `lit.wgsl`'s own
//! `mist_depth`; the fogged fragments of the main view (lit, water, fogged particles) interpolate
//! it. One compute pass (`mist grid`) before the main pass, while the viewport's height fog has
//! mist volumes and its [`MistEvaluation`] is the default [`MistEvaluation::Grid`].
//!
//! The grid is an [`FORMAT`] texture, 4 slices a texel: the 16 slice groups lie side by side, 4
//! across and 4 down, each a texel per tile, so a fragment filters between tiles in hardware and
//! reads the two slices around its distance with one sample (two where they straddle a group).

use super::{Renderer, Viewport, encode::Stamps, pipelines::lit_source};
use crate::height_fog::{MistEvaluation, mist_distances};
use glam::{Vec3, Vec4};

/// Tiles down the view (fewer on a frame less tall): about 15 px at 1080p, 10 at 720p, the same
/// angular size at every resolution and render scale, so the grid costs the same.
pub(super) const ROWS: u32 = 72;
/// Slices per tile (`lit.wgsl`'s `MIST_SLICES`): 16 groups of 4.
pub(super) const SLICES: u32 = 64;
/// The grid's texel format: 4 slices, filterable and a storage format everywhere.
pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The grid's compute pipeline on the reference path's module, reading the frame uniform
/// (group 0) and writing the grid (group 1).
pub(super) struct MistGridPipeline {
    pipeline: wgpu::ComputePipeline,
    frame_layout: wgpu::BindGroupLayout,
    grid_layout: wgpu::BindGroupLayout,
}

impl MistGridPipeline {
    fn new(renderer: &Renderer) -> Self {
        let device = &renderer.device;
        let cache = renderer.pipeline_cache();
        let source = format!(
            "{}\n{}",
            lit_source(include_str!("../shaders/lit.wgsl")),
            include_str!("../shaders/mist_grid.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mist grid"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = |binding, ty| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mist grid"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty,
                    count: None,
                }],
            })
        };
        let frame_layout = layout(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        );
        let grid_layout = layout(
            20,
            wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mist grid"),
            bind_group_layouts: &[Some(&frame_layout), Some(&grid_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mist grid"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("mist_grid_main"),
            compilation_options: Default::default(),
            cache,
        });
        Self {
            pipeline,
            frame_layout,
            grid_layout,
        }
    }
}

/// A viewport's mist grid at its render size.
pub(super) struct MistGrid {
    /// The optical depths, 4 slices a texel, the slice groups side by side.
    pub(super) view: wgpu::TextureView,
    /// Tiles across and down.
    columns: (u32, u32),
    /// The render size it covers.
    size: (u32, u32),
    frame_group: wgpu::BindGroup,
    grid_group: wgpu::BindGroup,
}

impl MistGrid {
    /// Bytes of its texture.
    pub(super) fn memory(&self) -> u64 {
        u64::from(self.columns.0 * self.columns.1 * SLICES / 4)
            * u64::from(FORMAT.block_copy_size(None).unwrap_or(8))
    }

    /// Records the pass that fills it, timed as one span.
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &Renderer,
        stamps: &Stamps<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mist grid"),
            timestamp_writes: stamps.compute(),
        });
        pass.set_pipeline(&renderer.mist_grid_pipeline().pipeline);
        pass.set_bind_group(0, &self.frame_group, &[]);
        pass.set_bind_group(1, &self.grid_group, &[]);
        // One workgroup per tile, an invocation per slice.
        pass.dispatch_workgroups(self.columns.0, self.columns.1, 1);
    }
}

/// The grid's tiles across and down a render `size`: [`ROWS`] down and as many across as keeps
/// them square, each at least a pixel.
fn columns(size: (u32, u32)) -> (u32, u32) {
    let rows = ROWS.min(size.1).max(1);
    let across = (f64::from(rows) * f64::from(size.0) / f64::from(size.1.max(1))).round() as u32;
    (across.clamp(1, size.0.max(1)), rows)
}

impl Renderer {
    /// The mist grid's pipeline, compiled by the first frame that fills one.
    pub(super) fn mist_grid_pipeline(&self) -> &MistGridPipeline {
        self.mist_grid_pipeline
            .get_or_init(|| MistGridPipeline::new(self))
    }

    /// The mist grid (#301) for a frame seen from `eye`: while the viewport's height fog has
    /// mist volumes and [`MistEvaluation::Grid`], its grid at the render size (built, or rebuilt
    /// after a resize, with the frame group then rebuilt too) and the frame's `mist_grid`
    /// fields; else none, the grid dropped.
    pub(super) fn prepare_mist_grid(&self, viewport: &mut Viewport, eye: Vec3) -> Option<Vec4> {
        let range = viewport
            .height_fog
            .as_ref()
            .filter(|_| viewport.mist_evaluation == MistEvaluation::Grid)
            .and_then(|fog| mist_distances(&fog.volumes, eye));
        let Some((near, far)) = range else {
            if viewport.mist_grid.take().is_some() {
                viewport.frame_group = None;
            }
            return None;
        };
        let size = (viewport.render_width, viewport.render_height);
        if viewport.mist_grid.as_ref().is_none_or(|g| g.size != size) {
            let device = &self.device;
            let p = self.mist_grid_pipeline();
            let columns = columns(size);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("mist grid"),
                size: wgpu::Extent3d {
                    width: columns.0 * 4,
                    height: columns.1 * SLICES / 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let group = |layout, entry| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mist grid"),
                    layout,
                    entries: &[entry],
                })
            };
            viewport.mist_grid = Some(MistGrid {
                frame_group: group(
                    &p.frame_layout,
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: viewport.frame_buffer.as_entire_binding(),
                    },
                ),
                grid_group: group(
                    &p.grid_layout,
                    wgpu::BindGroupEntry {
                        binding: 20,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ),
                view,
                columns,
                size,
            });
            // The frame group binds the grid.
            viewport.frame_group = None;
        }
        let columns = columns(size);
        Some(Vec4::new(
            near,
            far.max(near + 0.01),
            columns.0 as f32,
            columns.1 as f32,
        ))
    }
}

impl Viewport {
    /// How fogged surfaces integrate the height fog's mist volumes (#301): once per frame into
    /// a grid they interpolate ([`MistEvaluation::Grid`], the default), or each along its own
    /// ray ([`MistEvaluation::PerFragment`], the reference). Takes effect at the next
    /// [`Renderer::prepare`].
    pub fn set_mist_evaluation(&mut self, evaluation: MistEvaluation) {
        self.mist_evaluation = evaluation;
    }

    /// What [`Viewport::set_mist_evaluation`] set.
    pub fn mist_evaluation(&self) -> MistEvaluation {
        self.mist_evaluation
    }
}
