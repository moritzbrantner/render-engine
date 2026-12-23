//! The WebGL 2 lane of one `World` (#551): a page without WebGPU builds its world with
//! `World::mirrored()`, exactly as it builds one on a [`Gpu`](crate::Gpu), and hands three-lighting
//! what changed each frame. [`frame`] is the object three-lighting's `WorldMirror.apply` takes
//! (`@moritzbrantner/three-lighting/world`): the world's changes, then the frame's `Scene` and
//! `ViewSettings`, which `WorldMirror.prepare` sets on `Lighting`; it is this lane's
//! `Renderer::prepare`. [`changes`] and [`scene`] are its parts, for pages that set `Lighting`
//! themselves. [`capabilities`] reads three-lighting's `webgl2Capabilities`, so a quality profile
//! resolves in Rust for both lanes. The page keeps its frame loop, camera, input and UI, as on
//! WebGPU.

use js_sys::{Object, Reflect, Uint8Array};
use render_engine::{
    mirror::{MirrorChanges, scene_json},
    quality::Capabilities,
    renderer::ViewSettings,
    scene::Scene,
    world::{Instance, World},
};
use wasm_bindgen::JsValue;

/// `{ commands, data, work }` for `WorldMirror.apply`: the world's changes since the last call,
/// with `listed` as this frame's listed instances. `data` is a copy the page owns.
pub fn changes(world: &mut World, listed: &[Instance]) -> Object {
    to_js(&world.mirror_changes(listed))
}

/// [`changes`] with the frame (`World::mirror_frame`): the scene's environment cube maps when
/// they changed, then `scene` and `view` (sent when changed), which `WorldMirror.prepare` sets
/// on `Lighting` and the mirror's grass field.
pub fn frame(world: &mut World, scene: &Scene, view: &ViewSettings, listed: &[Instance]) -> Object {
    to_js(&world.mirror_frame(scene, view, listed))
}

/// [`MirrorChanges`] as the page takes them.
pub fn to_js(changes: &MirrorChanges) -> Object {
    let object = Object::new();
    let set = |key: &str, value: JsValue| {
        Reflect::set(&object, &key.into(), &value).expect("a plain object");
    };
    set("commands", JsValue::from_str(&changes.commands));
    let data = Uint8Array::new_with_length(changes.data.len() as u32);
    let mut at = 0;
    for segment in changes.data.segments() {
        let end = at + segment.len() as u32;
        data.subarray(at, end).copy_from(segment);
        at = end;
    }
    set("data", data.into());
    let w = &changes.work;
    let work = Object::new();
    for (key, value) in [
        ("meshBytes", w.mesh_bytes),
        ("textureBytes", w.texture_bytes),
        ("skinBytes", w.skin_bytes),
        ("grassBytes", w.grass_bytes),
        ("rows", w.rows),
        ("batchesCreated", w.batches_created),
        ("commandBytes", w.command_bytes),
        ("dataBytes", w.data_bytes),
    ] {
        Reflect::set(&work, &key.into(), &JsValue::from_f64(value as f64)).expect("a plain object");
    }
    set("work", work.into());
    object
}

/// `scene` as `applyScene` takes it (JSON).
pub fn scene(scene: &Scene) -> String {
    scene_json(scene)
}

/// The WebGL 2 context's capabilities from three-lighting's `webgl2Capabilities(gl)` (its
/// `Capabilities`, render-engine's fields in camelCase), for `QualityProfile::resolve`: the
/// profile then resolves in Rust as on WebGPU, and `ResolvedQuality::apply` and `apply_view`
/// limit the scene and view settings that cross. Missing fields read as false or 1 (`gpuCut`
/// is never on WebGL 2).
pub fn capabilities(js: &JsValue) -> Capabilities {
    let number = |key: &str, default: f64| {
        Reflect::get(js, &key.into())
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(default)
    };
    let flag = |key: &str| {
        Reflect::get(js, &key.into())
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    };
    Capabilities {
        max_texture_size: number("maxTextureSize", 2048.0) as u32,
        max_texture_array_layers: number("maxTextureArrayLayers", 256.0) as u32,
        msaa_samples: number("msaaSamples", 1.0) as u32,
        clustered_lighting: flag("clusteredLighting"),
        gpu_culling: flag("gpuCulling"),
        gpu_cut: flag("gpuCut"),
        sky: flag("sky"),
        unclipped_depth: flag("unclippedDepth"),
        timestamps: flag("timestamps"),
        max_shadowed_point_lights: number("maxShadowedPointLights", 0.0) as u32,
        max_shadowed_spot_lights: number("maxShadowedSpotLights", 0.0) as u32,
        max_anisotropy: number("maxAnisotropy", 1.0) as u16,
        light_shafts: flag("lightShafts"),
        bloom: flag("bloom"),
        ambient_occlusion: flag("ambientOcclusion"),
        water_reflections: flag("waterReflections"),
        underwater: flag("underwater"),
        render_scale: flag("renderScale"),
        overlay: flag("overlay"),
    }
}
