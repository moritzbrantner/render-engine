//! The procedural material benchmark in the browser (#213): `examples/material_bench/scene.rs`
//! on WebGPU through `render_engine_web`'s device and `timing::frame_times`, the protocol of the
//! native `material_bench` example. Its page is `web/materials/`; `scripts/material-bench.sh`
//! runs it. The same module also serves the WebGL 2 fallback page (`web/materials/webgl2.html`):
//! the kit's maps transcoded by the same `basisu` ([`transcode`]) and each workload's camera,
//! lights and placements ([`layouts`]), so both browser backends draw the same content.
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/material_bench/scene.rs"]
mod scene;

use render_engine::{renderer::Viewport, wgpu, world::World};
use render_engine_web::{Gpu, Options, RENDERER_FEATURES, now, timing};
use scene::{Encoding, Workload};
use serde_json::{Value as Json, json};
use wasm_bindgen::prelude::*;

fn reader(files: &js_sys::Map) -> impl Fn(&str) -> Vec<u8> + '_ {
    move |path| {
        let v = files.get(&JsValue::from_str(path));
        assert!(!v.is_undefined(), "the page did not fetch {path}");
        js_sys::Uint8Array::new(&v).to_vec()
    }
}

fn round3(v: f64) -> Json {
    if v.is_finite() {
        json!((v * 1000.0).round() / 1000.0)
    } else {
        Json::Null
    }
}

/// The kit-relative paths the variants read, as a JSON array, from the kit's `manifest.json`.
#[wasm_bindgen]
pub fn files(manifest: &str) -> String {
    let manifest: Json = serde_json::from_str(manifest).expect("manifest.json");
    let mut all: Vec<String> = scene::VARIANTS
        .iter()
        .flat_map(|v| scene::files(&manifest, v))
        .collect();
    all.sort();
    all.dedup();
    json!(all).to_string()
}

/// The variants and encodings, as a JSON array of `[variant, encoding]` pairs, in the order the
/// page runs them: the smallest residency first, so a browser that runs out of memory has
/// measured what fits before it does.
#[wasm_bindgen]
pub fn combinations() -> String {
    let mut pairs: Vec<(&str, Encoding)> = scene::VARIANTS
        .iter()
        .flat_map(|v| Encoding::ALL.map(|e| (*v, e)))
        .collect();
    let texels = |v: &str| if v == "1024" { 1 } else { 4 } + if v == "2048-normal" { 1 } else { 0 };
    let per_texel = |e: Encoding| if e == Encoding::Bc7 { 1 } else { 4 };
    pairs.sort_by_key(|(v, e)| texels(v) * per_texel(*e));
    json!(
        pairs
            .iter()
            .map(|(v, e)| [*v, e.name()])
            .collect::<Vec<_>>()
    )
    .to_string()
}

/// `variant` in `encoding` on every workload, timed on a device of its own (so one that runs out
/// of memory leaves the others measurable): one JSON object shaped like the native example's
/// output. `files` maps kit-relative paths to their bytes.
#[wasm_bindgen]
pub async fn run(
    files: js_sys::Map,
    frames: u32,
    variant: String,
    encoding: String,
) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let read = reader(&files);
    let gpu = Gpu::new(&Options {
        optional_features: RENDERER_FEATURES | wgpu::Features::TEXTURE_COMPRESSION_BC,
        ..Options::default()
    })
    .await?;
    let features = gpu.device.features();
    let (mut transcodes, mut results, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    let encoding = Encoding::from_name(&encoding).ok_or("rgba8 or bc7")?;
    for variant in [variant.as_str()] {
        let swatches = scene::swatches(&read, variant);
        for encoding in [encoding] {
            if !encoding.supported(features) {
                skipped.push(json!({
                    "variant": variant,
                    "encoding": encoding.name(),
                    "reason": "the adapter lacks texture-compression-bc",
                }));
                continue;
            }
            let (maps, transcode_ms) = scene::transcode_all(&read, &swatches, encoding, &now);
            let mut world = World::new(&gpu.renderer);
            let t0 = now();
            let added = scene::add(&mut world, &swatches, &maps);
            let upload_ms = now() - t0;
            transcodes.push(json!({
                "variant": variant,
                "encoding": encoding.name(),
                "transcode_ms": round3(transcode_ms),
                "upload_ms": round3(upload_ms),
            }));
            // The texels are on the GPU now; keep only their sizes (wasm32 has 4 GiB).
            let bytes: Vec<u64> = maps
                .iter()
                .map(|m| m.iter().map(|m| m.gpu_bytes).sum())
                .collect();
            drop(maps);
            for workload in Workload::all() {
                let layout = scene::layout(&swatches, workload);
                let used: Vec<usize> = match workload {
                    Workload::Swatch(m) => vec![m],
                    _ => (0..scene::MATERIALS.len()).collect(),
                };
                let placed = scene::place_all(&mut world, &added, &layout.placements);
                let mut viewport = Viewport::new(&gpu.renderer, scene::WIDTH, scene::HEIGHT);
                let t =
                    timing::frame_times(&gpu, &mut viewport, &world, &layout.scene, &[], frames)
                        .await?;
                let w = viewport.work();
                let mut totals: Vec<f64> = t.passes.iter().map(|p| p.iter().sum()).collect();
                totals.sort_by(f64::total_cmp);
                let p95 = totals
                    .get(((totals.len() as f64 - 1.0) * 0.95).round() as usize)
                    .copied();
                results.push(json!({
                    "variant": variant,
                    "encoding": encoding.name(),
                    "workload": workload.id(),
                    "material": workload.material(),
                    "instances": w.instances,
                    "draws": w.draws,
                    "texture_bytes": used.iter().map(|&m| bytes[m]).sum::<u64>(),
                    "frames": t.frames,
                    "gpu_ms": t.gpu_ms.map_or(Json::Null, round3),
                    "gpu_p95_ms": p95.map_or(Json::Null, round3),
                    "gpu_pass_ms": scene::pass_medians(&viewport.pass_labels(), &t.passes)
                        .into_iter()
                        .map(|(l, ms)| (l.to_owned(), round3(ms)))
                        .collect::<serde_json::Map<_, _>>(),
                    "prepare_ms": round3(t.prepare_ms),
                    "encode_ms": round3(t.encode_ms),
                    "submit_ms": round3(t.submit_ms),
                    "wall_ms": round3(t.wall_ms),
                }));
                scene::remove_all(&mut world, placed);
            }
        }
    }
    let info = gpu.adapter.get_info();
    let adapter_features = gpu.adapter.features();
    let (errors, first_error) = gpu.errors();
    // Frees this combination's textures before the page starts the next one.
    gpu.device.destroy();
    Ok(json!({
        "platform": "webgpu",
        "adapter": info.name,
        "backend": format!("{:?}", info.backend),
        "device_type": format!("{:?}", info.device_type),
        "driver": format!("{} {}", info.driver, info.driver_info).trim(),
        "timestamps": features.contains(wgpu::Features::TIMESTAMP_QUERY),
        "adapter_compression": {
            "bc": adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            "etc2": adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2),
            "astc": adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
        },
        "transcodes": transcodes,
        "results": results,
        "skipped": skipped,
        "errors": errors,
        "first_error": first_error,
    })
    .to_string())
}

/// For the WebGL 2 page: `bytes` (a kit KTX2 map) transcoded to RGBA8 by the same `basisu` as
/// the WebGPU side, as `[width, height, level 0, level 1, …]`.
#[wasm_bindgen]
pub fn transcode(bytes: &[u8], srgb: bool) -> js_sys::Array {
    let t = scene::transcode(bytes, srgb, Encoding::Rgba8);
    let out = js_sys::Array::new();
    out.push(&t.width.into());
    out.push(&t.height.into());
    for level in &t.levels {
        out.push(&js_sys::Uint8Array::from(level.as_slice()));
    }
    out
}

/// For the WebGL 2 page: `variant`'s swatches (mesh streams, map paths) and every workload's
/// camera, sun, sky and placements, as JSON in `examples/water_web`'s shapes.
#[wasm_bindgen]
pub fn layouts(files: js_sys::Map, variant: &str) -> String {
    let read = reader(&files);
    let swatches = scene::swatches(&read, variant);
    let flat3 = |v: &[glam::Vec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>();
    let flat4 = |v: &[glam::Vec4]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>();
    let v3 = |v: glam::Vec3| v.to_array();
    let workloads: Vec<Json> = Workload::all()
        .into_iter()
        .map(|workload| {
            let layout = scene::layout(&swatches, workload);
            let s = &layout.scene;
            let (sun, sky) = (s.sun.expect("a sun"), s.sky.expect("a sky"));
            let disk =
                |d: render_engine::scene::SunDisk| json!({ "angularSize": d.angular_size, "intensity": d.intensity });
            json!({
                "workload": workload.id(),
                "material": workload.material(),
                "camera": {
                    "eye": v3(s.camera.eye),
                    "target": v3(s.camera.target),
                    "fovY": s.camera.fov_y,
                    "near": s.camera.near,
                    "ev100": s.camera.ev100,
                },
                "sun": { "direction": v3(sun.direction), "color": v3(sun.color), "illuminance": sun.illuminance, "shadows": null },
                "sky": {
                    "groundAlbedo": v3(sky.ground_albedo),
                    "sunDisk": disk(sky.sun_disk),
                    "moonDisk": disk(sky.moon_disk),
                    "environmentIntensity": sky.environment_intensity,
                },
                "ambient": { "color": v3(s.ambient.color), "brightness": s.ambient.brightness },
                "placements": layout.placements.iter().map(|p| json!({
                    "material": p.material,
                    "matrix": p.world_from_local.to_cols_array(),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "width": scene::WIDTH,
        "height": scene::HEIGHT,
        "swatches": swatches.iter().map(|s| json!({
            "key": s.key,
            "positions": flat3(&s.mesh.positions),
            "normals": flat3(&s.mesh.normals),
            "tangents": flat4(&s.mesh.tangents),
            "uvs": s.mesh.uvs.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>(),
            "colors": flat4(&s.mesh.colors),
            "indices": s.mesh.indices,
            "maps": s.maps.iter().map(|m| json!({ "role": m.role, "path": m.path, "srgb": m.srgb })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "workloads": workloads,
    })
    .to_string()
}
