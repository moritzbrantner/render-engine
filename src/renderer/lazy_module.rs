//! Shader modules created with the first pipeline that compiles from them. A browser parses each
//! module on its GPU process's own thread (0.1 to 0.25 s for one with `lit.wgsl` in it), which
//! holds the page up; created with their families at startup they did so one after the other, for
//! over a second. A family names its module instead, and pays for it when a variant's turn to
//! compile comes, or never.

use std::{
    borrow::Cow,
    sync::{Arc, OnceLock},
};

/// A WGSL module that is created on first use, shared by its clones.
#[derive(Clone)]
pub(crate) struct LazyModule(Arc<Inner>);

struct Inner {
    label: &'static str,
    source: Box<dyn Fn() -> Cow<'static, str> + Send + Sync>,
    module: OnceLock<wgpu::ShaderModule>,
}

impl LazyModule {
    /// `source` runs on first use too: the main pass's modules are assembled from many parts.
    pub(crate) fn new<S: Into<Cow<'static, str>>>(
        label: &'static str,
        source: impl Fn() -> S + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(Inner {
            label,
            source: Box::new(move || source().into()),
            module: OnceLock::new(),
        }))
    }

    /// The module, created on `device` now if nothing used it yet.
    pub(crate) fn get(&self, device: &wgpu::Device) -> &wgpu::ShaderModule {
        self.0.module.get_or_init(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(self.0.label),
                source: wgpu::ShaderSource::Wgsl((self.0.source)()),
            })
        })
    }
}
