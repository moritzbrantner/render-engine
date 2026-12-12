//! The WebGL 2 lane of one `World` (#551): a page without WebGPU builds its world with
//! `World::mirrored()`, exactly as it builds one on a [`Gpu`](crate::Gpu), and hands three-lighting
//! what changed each frame. [`changes`] is the object three-lighting's `WorldMirror.apply` takes
//! (`@moritzbrantner/three-lighting/world`); [`scene`] the frame's `Scene` for its `applyScene`.
//! The page keeps its frame loop, camera, input and UI, as on WebGPU.

use js_sys::{Object, Reflect, Uint8Array};
use render_engine::{
    mirror::{MirrorChanges, scene_json},
    scene::Scene,
    world::{Instance, World},
};
use wasm_bindgen::JsValue;

/// `{ commands, data, work }` for `WorldMirror.apply`: the world's changes since the last call,
/// with `listed` as this frame's listed instances. `data` is a copy the page owns.
pub fn changes(world: &mut World, listed: &[Instance]) -> Object {
    to_js(&world.mirror_changes(listed))
}

/// [`MirrorChanges`] as the page takes them.
pub fn to_js(changes: &MirrorChanges) -> Object {
    let object = Object::new();
    let set = |key: &str, value: JsValue| {
        Reflect::set(&object, &key.into(), &value).expect("a plain object");
    };
    set("commands", JsValue::from_str(&changes.commands));
    set("data", Uint8Array::from(changes.data.as_slice()).into());
    let w = &changes.work;
    let work = Object::new();
    for (key, value) in [
        ("meshBytes", w.mesh_bytes),
        ("textureBytes", w.texture_bytes),
        ("skinBytes", w.skin_bytes),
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
