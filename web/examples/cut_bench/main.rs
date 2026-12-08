//! The opt-in virtual geometry cut in the browser (#165): the native `virtual_geometry`
//! example's terrain (`examples/virtual_geometry/heightfield.rs`, 2.1 M source triangles) at
//! its viewpoints and budgets (`examples/virtual_geometry/views.rs`), drawn through
//! `render_engine_web`'s device and timed by `timing::frame_times`, the protocol of
//! `scale_bench`. WebGPU has no counted multi-draw, so the cut is selected in `prepare`
//! (`CutSelection::Cpu`); that the GPU selection is refused here is part of the result.
//! `web/cut/` is its page, `scripts/web-cut.sh` runs it.
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/virtual_geometry/heightfield.rs"]
mod heightfield;
#[path = "../../../examples/virtual_geometry/views.rs"]
mod views;

use render_engine::{
    renderer::Viewport,
    virtual_geometry::{CutSelection, VirtualGeometry},
    world::{Instance, ShadowCasting, World},
};
use render_engine_web::{Gpu, Options, now, timing};
use wasm_bindgen::prelude::*;

/// Times every viewpoint over the terrain of `heightfield::build(8, levels, 0.5)` (7 is the
/// native example's: 1 024 × 1 024 quads) as the source and at cuts of 1, 2 and 4 px, `frames` frames each, and
/// resolves to one JSON object: the adapter, the terrain's build and upload, whether the GPU
/// selection was refused, and per run the medians and what `prepare` selected.
#[wasm_bindgen]
pub async fn run(frames: u32, levels: u32) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let gpu = Gpu::new(&Options::default()).await?;
    let renderer = &gpu.renderer;
    let mut world = World::new(renderer);
    let material = world.add_material(&views::material());
    let start = now();
    let data = heightfield::build(8, levels, 0.5);
    let build_ms = now() - start;
    let start = now();
    let terrain = world
        .add_cluster_mesh(&data)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let upload_ms = now() - start;
    let instances = [Instance {
        mesh: terrain,
        material,
        world_from_local: views::terrain(),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let gpu_cut_refused = Viewport::new(renderer, 16, 16)
        .set_cut_selection(renderer, CutSelection::Gpu)
        .is_err();
    let modes = [
        ("source", VirtualGeometry::Off),
        ("1px", VirtualGeometry::Cut { pixels: 1.0 }),
        ("2px", VirtualGeometry::Cut { pixels: 2.0 }),
        ("4px", VirtualGeometry::Cut { pixels: 4.0 }),
    ];
    let mut runs = Vec::new();
    for (view, eye, target) in views::views(levels) {
        let scene = views::scene(eye, target);
        for (mode, geometry) in modes {
            let mut viewport = Viewport::new(renderer, views::WIDTH, views::HEIGHT);
            viewport.set_virtual_geometry(geometry);
            let t = timing::frame_times(
                &gpu,
                &mut viewport,
                &mut world,
                &scene,
                &instances,
                frames,
                None,
            )
            .await?;
            let w = viewport.work();
            runs.push(format!(
                "{{\"view\":\"{view}\",\"mode\":\"{mode}\",\"select\":\"cpu\",\"frames\":{},\"gpuMs\":{},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"submitMs\":{:.3},\"wallMs\":{:.3},\"clusters\":{},\"cutTriangles\":{},\"triangles\":{},\"shadowTriangles\":{},\"draws\":{},\"shadowDraws\":{},\"merged\":{}}}",
                t.frames,
                t.gpu_ms.map_or("null".into(), |g| format!("{g:.3}")),
                t.prepare_ms,
                t.encode_ms,
                t.submit_ms,
                t.wall_ms,
                w.virtual_clusters,
                w.virtual_triangles,
                w.cpu_triangles,
                w.cpu_shadow_triangles,
                w.draws,
                w.shadow_draws,
                w.virtual_draws_merged,
            ));
        }
    }
    let info = gpu.adapter.get_info();
    let (errors, first_error) = gpu.errors();
    Ok(format!(
        "{{\"adapter\":{:?},\"backend\":\"{:?}\",\"levels\":{levels},\"clusters\":{},\"vertices\":{},\"hierarchyTriangles\":{},\"buildMs\":{build_ms:.1},\"uploadMs\":{upload_ms:.1},\"gpuCutRefused\":{gpu_cut_refused},\"errors\":{errors},\"firstError\":{:?},\"runs\":[{}]}}",
        format!("{} {}", info.name, info.driver).trim(),
        info.backend,
        data.clusters.len(),
        data.mesh.positions.len(),
        data.mesh.indices.len() / 3,
        first_error.unwrap_or_default(),
        runs.join(","),
    ))
}
