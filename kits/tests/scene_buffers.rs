//! Resident glTF and GLB buffers may include other scenes' geometry. Reading a scene
//! decodes its referenced vertices while the rest of each buffer stays with its provider.
use gltf::binary::{Glb, Header};
use render_engine_kits::{Files, FromFn, scene};
use serde_json::json;
use std::{borrow::Cow, collections::HashMap, hint::black_box, time::Instant};

#[path = "../../tests/work/evidence.rs"]
mod evidence;

fn files(bytes: usize, triangles: usize) -> HashMap<String, Vec<u8>> {
    let mut buffer = vec![0; bytes];
    let vertices = [[0f32, 0., 0.], [2., 0., 0.], [0., 1., 0.]];
    for (i, triangle) in buffer[..36 * triangles]
        .as_chunks_mut::<36>()
        .0
        .iter_mut()
        .enumerate()
    {
        for (out, mut point) in triangle.as_chunks_mut::<12>().0.iter_mut().zip(vertices) {
            point[2] = i as f32;
            for (bytes, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(point) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    let mut doc = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0}], "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"name":"stone"}], "buffers":[{"byteLength":bytes}],
        "bufferViews":[{"buffer":0,"byteLength":36 * triangles}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3 * triangles,"type":"VEC3"}]
    });
    let glb = Glb {
        header: Header {
            magic: *b"glTF",
            version: 2,
            length: 0,
        },
        json: Cow::Owned(serde_json::to_vec(&doc).unwrap()),
        bin: Some(Cow::Borrowed(&buffer)),
    }
    .to_vec()
    .unwrap();
    doc["buffers"][0]["uri"] = json!("mesh.bin");
    HashMap::from([
        ("mesh.gltf".to_owned(), serde_json::to_vec(&doc).unwrap()),
        ("mesh.glb".to_owned(), glb),
        ("mesh.bin".to_owned(), buffer),
    ])
}

fn check(files: &impl Files, path: &str, triangles: usize) {
    let scene = scene::read(files, path).unwrap();
    assert_eq!(scene.triangles(), triangles);
    let mesh = &scene.parts[0].mesh;
    assert!(mesh.indices.iter().copied().eq(0..(triangles * 3) as u32));
    assert_eq!(
        scene.bounds().unwrap().1.to_array(),
        [2., 1., (triangles - 1) as f32]
    );
    assert_eq!(scene.parts[0].material.name, "stone");
    assert_eq!(scene::read_materials(files, path).unwrap()[0].name, "stone");
}

#[test]
fn resident_scene_allocation_is_independent_of_unused_buffer_bytes() {
    let mut first = None;
    for bytes in [16_384, 131_072, 1_048_576] {
        let files = files(bytes, 1);
        let owned = FromFn(|path: &str| files.get(path).cloned());
        let allocated = ["mesh.gltf", "mesh.glb"].map(|path| {
            check(&files, path, 1);
            check(&owned, path, 1);
            allocation_counter::measure(|| {
                black_box(scene::read(&files, path).unwrap());
            })
            .bytes_total
        });
        evidence::record(
            "kit-scene-buffers",
            json!({"buffer_bytes":bytes}),
            json!({"external_bytes":allocated[0], "embedded_bytes":allocated[1]}),
        );
        assert_eq!(allocated, *first.get_or_insert(allocated));
    }
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_resident_scene_decode() {
    for (bytes, triangles) in [
        (16_384, 1),
        (131_072, 1),
        (1_048_576, 1),
        (1_048_576, 29_127),
    ] {
        let files = files(bytes, triangles);
        for path in ["mesh.gltf", "mesh.glb"] {
            check(&files, path, triangles);
            let mut timings = Vec::new();
            let calls = if triangles == 1 { 64 } else { 8 };
            for _ in 0..11 {
                let start = Instant::now();
                for _ in 0..calls {
                    black_box(scene::read(black_box(&files), path).unwrap());
                }
                timings.push(start.elapsed().as_nanos() / calls);
            }
            timings.sort_unstable();
            println!(
                "{path} {bytes} bytes, {triangles} triangles, {} ns/decode",
                timings[5]
            );
        }
    }
}
