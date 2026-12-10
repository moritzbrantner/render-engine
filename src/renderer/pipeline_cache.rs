//! A persistent pipeline cache (#391): the consumer's `wgpu::PipelineCache`, which the renderer
//! passes to every render and compute pipeline it creates (on the frame, in
//! [`Renderer::warm_up`](super::Renderer::warm_up) and on the native pipeline workers), so that a
//! second launch builds its pipelines from the bytes the first one stored. Vulkan only
//! (`Features::PIPELINE_CACHE`); without a cache every pipeline compiles as before.

/// A pipeline cache on `device` from `data`, the bytes an earlier run stored from
/// [`wgpu::PipelineCache::get_data`] (or `None` for an empty cache), to hand to
/// [`Renderer::with_pipeline_cache`](super::Renderer::with_pipeline_cache). `None` when the
/// device was created without `Features::PIPELINE_CACHE` (every backend but Vulkan, or a device
/// that did not ask for it): the renderer then compiles as without a cache.
///
/// Key the stored bytes by [`wgpu::util::pipeline_cache_key`] of the adapter (adapter, driver
/// and backend). wgpu checks the bytes' header against the device and falls back to an empty
/// cache when they are truncated, corrupted, outdated or from another adapter or driver.
///
/// # Safety
///
/// As [`wgpu::Device::create_pipeline_cache`]: `data` must be bytes `get_data` returned. wgpu's
/// header check catches accidents (a truncated or foreign file, a driver update), not crafted
/// bytes: keep them where only the application writes, such as its own cache directory.
#[allow(unsafe_code)]
pub unsafe fn create_pipeline_cache(
    device: &wgpu::Device,
    data: Option<&[u8]>,
) -> Option<wgpu::PipelineCache> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    // SAFETY: the caller's contract; `fallback` replaces bytes wgpu rejects with an empty cache.
    Some(unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("render-engine pipelines"),
            data,
            fallback: true,
        })
    })
}

#[cfg(test)]
mod tests {
    /// Every pipeline the engine creates takes the renderer's cache: no descriptor in `src/`
    /// leaves it out (the descriptor field set to `None`).
    #[test]
    fn every_pipeline_takes_the_cache() {
        fn visit(dir: &std::path::Path, missing: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).expect("src is readable") {
                let path = entry.expect("a directory entry").path();
                if path.is_dir() {
                    visit(&path, missing);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).expect("a source file");
                    for (line, text) in text.lines().enumerate() {
                        if text.contains(concat!("cache", ": None")) {
                            missing.push(format!("{}:{}", path.display(), line + 1));
                        }
                    }
                }
            }
        }
        let mut missing = Vec::new();
        visit(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut missing,
        );
        assert!(
            missing.is_empty(),
            "pipelines without the renderer's cache: {missing:?}"
        );
    }
}
