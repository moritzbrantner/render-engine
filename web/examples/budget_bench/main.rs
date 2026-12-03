//! The quality profiles' budgets in the browser (#204): `examples/budget_scene/scene.rs` at a
//! profile, resolved on the browser's WebGPU device and applied, through `render_engine_web`'s
//! device and `timing::frame_times` with the particles stepped every frame: the protocol of the
//! native `budget_frame` example. `web/budget/` is its page, `scripts/budget-bench.sh` runs it.
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/budget_scene/scene.rs"]
mod scene;

use render_engine::{quality::QualityProfile, renderer::Viewport, world::World};
use render_engine_web::{Gpu, Options, timing};
use wasm_bindgen::prelude::*;

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

/// Times `frames` frames at `profile` (`low`, `medium` or `high`) and resolves to one JSON object
/// in `budget_frame`'s shape.
#[wasm_bindgen]
pub async fn run(profile: String, frames: u32) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let profile = QualityProfile::from_name(&profile)
        .ok_or_else(|| JsValue::from_str("profile: low, medium or high"))?;
    let gpu = Gpu::new(&Options::default()).await?;
    let mut world = World::new(&gpu.renderer);
    let mut built = scene::build(&mut world);
    let resolved = profile.resolve(&gpu.renderer.capabilities());
    resolved.apply(&mut built);
    resolved.apply_particles(&mut world);
    let shadowed_points = built
        .point_lights
        .iter()
        .filter(|l| l.shadows.is_some())
        .count();
    let shadowed_spots = built
        .spot_lights
        .iter()
        .filter(|l| l.shadows.is_some())
        .count();
    let mut viewport = Viewport::new(&gpu.renderer, scene::WIDTH, scene::HEIGHT);
    // The particles' steady state.
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for _ in 0..(scene::WARM_SECONDS / scene::DT) as usize {
        world.step_particles(&mut encoder, scene::DT, None);
    }
    gpu.queue.submit([encoder.finish()]);
    let t = timing::frame_times(
        &gpu,
        &mut viewport,
        &mut world,
        &built,
        &[],
        frames,
        Some(scene::DT),
    )
    .await?;
    // The scene has no sky, GPU culling or soft particles: a frame's passes are its shadow
    // passes (how many varies with staggered cascades), the main pass, tone mapping and the blit.
    let main_at = |p: &[f64]| p.len().saturating_sub(3);
    let shadow_ms = median(
        t.passes
            .iter()
            .map(|p| p[..main_at(p)].iter().sum())
            .collect(),
    );
    let lit_ms = median(
        t.passes
            .iter()
            .filter_map(|p| p.get(main_at(p)).copied())
            .collect(),
    );
    let alive: u32 = world
        .read_alive_particles()
        .await
        .iter()
        .map(|(_, n)| n)
        .sum();
    let ms = |v: Option<f64>| v.map_or("null".into(), |v| format!("{v:.3}"));
    let info = gpu.adapter.get_info();
    let (errors, first_error) = gpu.errors();
    Ok(format!(
        "{{\"backend\":\"webgpu\",\"adapter\":{:?},\"quality\":\"{}\",\"degradations\":{},\"frames\":{},\"gpuMs\":{},\"particleSimMs\":{},\"shadowMs\":{},\"litMs\":{},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"submitMs\":{:.3},\"wallMs\":{:.3},\"alive\":{alive},\"shadowedPointLights\":{shadowed_points},\"shadowedSpotLights\":{shadowed_spots},\"views\":{},\"errors\":{errors},\"firstError\":{:?}}}",
        format!("{} {}", info.name, info.driver).trim(),
        profile.name(),
        resolved.degradations.len(),
        t.frames,
        ms(t.gpu_ms),
        ms(t.particles_ms),
        ms(shadow_ms),
        ms(lit_ms),
        t.prepare_ms,
        t.encode_ms,
        t.submit_ms,
        t.wall_ms,
        viewport.work().views,
        first_error.unwrap_or_default(),
    ))
}
