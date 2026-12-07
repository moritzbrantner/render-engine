//! The procedural material benchmark in the browser (#213): `examples/material_bench/scene.rs`
//! on WebGPU through `render_engine_web`'s device and `timing::frame_times`, the protocol of the
//! native `material_bench` example. Its page is `web/materials/`; `scripts/material-bench.sh`
//! runs it. The same module also serves the WebGL 2 fallback page (`web/materials/webgl2.html`):
//! the kit's maps transcoded by the same `basisu` ([`transcode`]) and each workload's camera,
//! lights and placements ([`layouts`]), so both browser backends draw the same content. The GPU
//! generation evaluation (#214) runs here too: [`gpu_gen`] on WebGPU (`web/materials/gpu-gen.html`)
//! and [`gen_params`], [`gen_diff`] and [`gen_fnv`] for its WebGL 2 page.
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/material_bench/gpu_gen.rs"]
mod gpu_gen;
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
/// output. `files` maps kit-relative paths to their bytes. `workload` limits it to one workload
/// (`field`; every one without), and `anisotropy` lists the texture anisotropy levels to time
/// each at (`1,4,8,16`, #262; 1 without), `sampling` the material sampling modes (`plain,hex`,
/// #263; `plain` without).
#[wasm_bindgen]
pub async fn run(
    files: js_sys::Map,
    frames: u32,
    variant: String,
    encoding: String,
    only_workload: Option<String>,
    anisotropy: Option<String>,
    sampling: Option<String>,
) -> Result<String, JsValue> {
    let levels = scene::anisotropy_levels(anisotropy.as_deref());
    let modes = scene::sampling_modes(sampling.as_deref());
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
                if only_workload.as_deref().is_some_and(|w| w != workload.id()) {
                    continue;
                }
                let layout = scene::layout(&swatches, workload);
                let used: Vec<usize> = match workload {
                    Workload::Swatch(m) => vec![m],
                    _ => (0..scene::MATERIALS.len()).collect(),
                };
                let placed = scene::place_all(&mut world, &added, &layout.placements);
                for (&level, mode) in levels
                    .iter()
                    .flat_map(|l| modes.iter().map(move |m| (l, m)))
                {
                    world.set_texture_anisotropy(level);
                    scene::set_sampling(&mut world, &added, mode);
                    let mut viewport = Viewport::new(&gpu.renderer, scene::WIDTH, scene::HEIGHT);
                    let t = timing::frame_times(
                        &gpu,
                        &mut viewport,
                        &mut world,
                        &layout.scene,
                        &[],
                        frames,
                        None,
                    )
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
                        "anisotropy": level,
                    "sampling": mode,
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
                }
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

/// Waits until the GPU has run everything submitted before.
async fn gpu_done(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), JsValue> {
    let fence = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fence"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    // A copy into the fence orders its mapping after the work queued so far.
    let source = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fence source"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&source, 0, &fence, 0, 4);
    queue.submit([encoder.finish()]);
    timing::read_buffer(&fence).await.map(|_| ())
}

/// The GPU generation evaluation (#214) on WebGPU: for each evaluated stone material and size,
/// the generation timed cold and warm, its maps compared with asset-tooling's CPU output
/// (`reference` maps `<key>.<size>.<map>` to its RGBA8 texels), and the per-pixel evaluation
/// timed; one JSON object shaped like a native `material_bench --gpu-gen` run, without the frame
/// comparison.
#[wasm_bindgen]
pub async fn gpu_gen(descriptor: String, reference: js_sys::Map) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let descriptor: Json = serde_json::from_str(&descriptor).expect("the kit's descriptor");
    let gpu = Gpu::new(&Options::default()).await?;
    let (device, queue) = (&gpu.device, &gpu.queue);
    let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let t0 = now();
    let generator = gpu_gen::Generator::new(device);
    let pipeline_ms = now() - t0;
    let size = u64::from(gpu_gen::QUERIES) * 8;
    let stamps = timestamps.then(|| {
        (
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("generation timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: gpu_gen::QUERIES,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("generation resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        )
    });
    let period = f64::from(queue.get_timestamp_period());
    // Resolves `queries` timestamps into a fresh buffer (mapping one buffer per read keeps the
    // reads independent) and returns their spans.
    let spans = |encoder: &mut wgpu::CommandEncoder, queries: u32| {
        stamps.as_ref().map(|(query_set, resolve)| {
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("generation readback"),
                size: u64::from(queries) * 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.resolve_query_set(query_set, 0..queries, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, &readback, 0, u64::from(queries) * 8);
            readback
        })
    };
    let read_spans = |bytes: Vec<u8>| -> Vec<f64> {
        let ticks: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        ticks
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[1].wrapping_sub(p[0]) as f64 * period / 1e6)
            .collect()
    };
    let eval_target = gpu_gen::eval_target(device);
    let eval_view = eval_target.create_view(&Default::default());
    let mut results = Vec::new();
    for key in gpu_gen::KEYS {
        for (size, variant) in gpu_gen::SIZES {
            let params = gpu_gen::params(&descriptor, key, size);
            let t = now();
            let mut encoder = device.create_command_encoder(&Default::default());
            let first = generator.generate(device, &mut encoder, &params, None);
            queue.submit([encoder.finish()]);
            gpu_done(device, queue).await?;
            let cold_ms = now() - t;
            drop(first);
            let (mut wall, mut runs) = (Vec::new(), Vec::new());
            let mut maps = None;
            for _ in 0..20 {
                let t = now();
                let mut encoder = device.create_command_encoder(&Default::default());
                let generated = generator.generate(
                    device,
                    &mut encoder,
                    &params,
                    stamps.as_ref().map(|(q, _)| (q, 0)),
                );
                let readback = spans(&mut encoder, gpu_gen::QUERIES);
                queue.submit([encoder.finish()]);
                match readback {
                    Some(b) => runs.push(read_spans(timing::read_buffer(&b).await?)),
                    None => gpu_done(device, queue).await?,
                }
                wall.push(now() - t);
                maps = Some(generated);
            }
            let maps = maps.expect("generated");
            let span = |i: usize| {
                (!runs.is_empty())
                    .then(|| gpu_gen::median_p95(runs.iter().map(|s| s[i]).collect()).0)
                    .map_or(Json::Null, round3)
            };
            let total = (!runs.is_empty())
                .then(|| gpu_gen::median_p95(runs.iter().map(|s| s.iter().sum()).collect()).0)
                .map_or(Json::Null, round3);
            let mut encoder = device.create_command_encoder(&Default::default());
            let readbacks: Vec<gpu_gen::Readback> = maps
                .textures()
                .into_iter()
                .flat_map(|t| gpu_gen::read_levels(device, &mut encoder, t, 0..1))
                .collect();
            queue.submit([encoder.finish()]);
            let (mut equivalence, mut hashes) = (serde_json::Map::new(), serde_json::Map::new());
            for (r, map) in readbacks.iter().zip(gpu_gen::MAPS) {
                let texels = r.texels(&timing::read_buffer(&r.buffer).await?);
                let name = format!("{key}.{size}.{map}");
                let cpu = reference.get(&JsValue::from_str(&name));
                if cpu.is_undefined() {
                    return Err(format!("the page did not fetch {name}").into());
                }
                let cpu = js_sys::Uint8Array::new(&cpu).to_vec();
                equivalence.insert(
                    map.to_owned(),
                    json!({ "generated": gpu_gen::diff(&texels, &cpu) }),
                );
                hashes.insert(map.to_owned(), json!(gpu_gen::fnv(&texels)));
            }
            let mut evaluate = Vec::new();
            if let Some((query_set, _)) = &stamps {
                for _ in 0..100 {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    generator.evaluate(
                        device,
                        &mut encoder,
                        &params,
                        &eval_view,
                        Some((query_set, 0)),
                    );
                    let readback = spans(&mut encoder, 2).expect("timestamps");
                    queue.submit([encoder.finish()]);
                    evaluate.push(read_spans(timing::read_buffer(&readback).await?)[0]);
                }
            }
            results.push(json!({
                "material": key,
                "size": size,
                "variant": variant,
                "generated": {
                    "cold_ms": round3(cold_ms),
                    "warm_ms": round3(gpu_gen::median_p95(wall).0),
                    "gpu_ms": total,
                    "gpu_generate_ms": span(0),
                    "gpu_normal_ms": span(1),
                    "gpu_mips_ms": span(2),
                    "runs": 20,
                    "resident_bytes": maps.resident_bytes(),
                    "transient_bytes": maps.transient_bytes(),
                    "fnv1a64": hashes,
                },
                "equivalence": equivalence,
                "per_pixel": {
                    "width": gpu_gen::EVAL_SIZE.0,
                    "height": gpu_gen::EVAL_SIZE.1,
                    "evaluations_per_pixel": 3,
                    "gpu_ms": if evaluate.is_empty() { Json::Null } else { round3(gpu_gen::median_p95(evaluate).0) },
                },
            }));
        }
    }
    let info = gpu.adapter.get_info();
    let (errors, first_error) = gpu.errors();
    gpu.device.destroy();
    if errors > 0 {
        return Err(format!("{errors} WebGPU errors, the first: {first_error:?}").into());
    }
    Ok(json!({
        "platform": "webgpu",
        "adapter": info.name,
        "backend": format!("{:?}", info.backend),
        "device_type": format!("{:?}", info.device_type),
        "driver": format!("{} {}", info.driver, info.driver_info).trim(),
        "timestamps": timestamps,
        "pipeline_ms": round3(pipeline_ms),
        "results": results,
    })
    .to_string())
}

/// For the WebGL 2 generation page: the evaluated materials and sizes, as
/// `[[key, size, variant], …]`.
#[wasm_bindgen]
pub fn gen_cases() -> String {
    json!(
        gpu_gen::KEYS
            .iter()
            .flat_map(|k| gpu_gen::SIZES.map(|(s, v)| json!([k, s, v])))
            .collect::<Vec<_>>()
    )
    .to_string()
}

/// For the WebGL 2 generation page: `stone.wgsl`'s `Params` for `key` at `size`.
#[wasm_bindgen]
pub fn gen_params(descriptor: &str, key: &str, size: u32) -> Vec<u8> {
    let descriptor: Json = serde_json::from_str(descriptor).expect("the kit's descriptor");
    gpu_gen::params(&descriptor, key, size)
}

/// For the WebGL 2 generation page: [`gpu_gen::diff`] as JSON.
#[wasm_bindgen]
pub fn gen_diff(a: &[u8], b: &[u8]) -> String {
    gpu_gen::diff(a, b).to_string()
}

/// For the WebGL 2 generation page: [`gpu_gen::fnv`].
#[wasm_bindgen]
pub fn gen_fnv(bytes: &[u8]) -> String {
    gpu_gen::fnv(bytes)
}
