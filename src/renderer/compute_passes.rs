//! Compute pipelines that compile lazily, as the draws' variants do ([`Lazy`]): on their first
//! dispatch, in a warm-up, or in the background with
//! [`Renderer::set_async_pipelines`](super::Renderer::set_async_pipelines). A capability lists its
//! passes once ([`LazyCompute::new`]) and dispatches those that are ready; what reads their
//! results must stand without them until then.

use super::{
    LazyModule,
    warm_up::{Lazy, Variants},
};

/// One compute pipeline: `entry_point` of `module` over `layout`.
pub(crate) struct ComputePass {
    pub label: &'static str,
    pub entry_point: &'static str,
    pub module: LazyModule,
    pub layout: wgpu::PipelineLayout,
}

impl ComputePass {
    /// `entry_point` of `module` over bind groups of `groups`.
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &'static str,
        module: &LazyModule,
        entry_point: &'static str,
        groups: &[Option<&wgpu::BindGroupLayout>],
    ) -> Self {
        Self {
            label,
            entry_point,
            module: module.clone(),
            layout: device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            }),
        }
    }
}

/// What a [`LazyCompute`] compiles, indexed in the order it was given.
pub(crate) struct ComputePasses {
    device: wgpu::Device,
    /// The renderer's pipeline cache (#391).
    cache: Option<wgpu::PipelineCache>,
    passes: Vec<ComputePass>,
}

impl Variants for ComputePasses {
    type Pipeline = wgpu::ComputePipeline;

    #[cfg(target_arch = "wasm32")]
    fn device(&self) -> &wgpu::Device {
        &self.device
    }

    fn len(&self) -> usize {
        self.passes.len()
    }

    fn create(&self, index: usize) -> wgpu::ComputePipeline {
        let pass = &self.passes[index];
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(pass.label),
                layout: Some(&pass.layout),
                module: pass.module.get(&self.device),
                entry_point: Some(pass.entry_point),
                compilation_options: Default::default(),
                cache: self.cache.as_ref(),
            })
    }
}

/// A capability's compute passes.
pub(crate) type LazyCompute = Lazy<ComputePasses>;

impl LazyCompute {
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        passes: Vec<ComputePass>,
    ) -> Self {
        Lazy::of(ComputePasses {
            device: device.clone(),
            cache: cache.cloned(),
            passes,
        })
    }

    /// Whether every pass is compiled, for a chain of dispatches that is no use in part. With
    /// `asynchronous`, those that are not start compiling in the background and the caller leaves
    /// the chain out this frame; otherwise they compile now.
    pub(crate) fn all_ready(&self, asynchronous: bool) -> bool {
        // Not `all`: each one missing starts.
        (0..self.len())
            .filter(|&i| self.ready(i, asynchronous).is_none())
            .count()
            == 0
    }

    /// [`LazyCompute::all_ready`] for passes that what is on screen needs: with `asynchronous`
    /// only those already on their way are waited for, the rest compile now.
    pub(crate) fn all_ready_or_compiled(&self, asynchronous: bool) -> bool {
        (0..self.len())
            .filter(|&i| self.ready(i, asynchronous && self.queued(i)).is_none())
            .count()
            == 0
    }
}
