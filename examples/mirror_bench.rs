//! The mirrored frames of a world at worldgen's scale (#551, slices 2 and 4), for
//! `scripts/mirror-bench.mjs` to replay on WebGL 2: a 7 × 7 ring of 64 m terrain chunks with a
//! forest (two parts a tree), rocks and buildings in each (about 38 000 retained instances), a
//! grass field of three species on every chunk, a sky, a shadowed sun and view settings with wind
//! and cloud shadows. The kit's materials sample 2048² BC7 maps (bark and leaves per tree variant,
//! stone, plaster and roofing: about 120 MB with their mips, as worldgen's kits arrive), each
//! chunk's ground its own 512² RGBA8 map, and a third of the crowns cross-fade, drawing the
//! materials' fading variants (#558: what the first frames compile and upload). The camera walks
//! along +x at 12 m/s; each time it crosses a chunk the ring streams a column out behind and a
//! column in ahead (meshes, ground maps and materials, instances and grass tiles). Every frame goes
//! through `World::mirror_frame`, as a page's WebGL 2 lane takes it.
//!
//! As worldgen's forests do (#564), each crown has two levels of detail and switches to the coarser
//! one past [`LOD_DISTANCE`] (an instance moving between batches as the camera walks), casts its
//! own mesh into the near cascades and a shell proxy (positions only) into the
//! far ones, and trunks cast into the two nearest cascades only. With a batching cell of `inf`
//! (`World::set_mirror_cell(f32::INFINITY)`, worldgen's, #560) a batch spans the ring and every
//! crossing and level change edits batches already on screen.
//!
//! With `kits-first` the late kit's maps, meshes and materials cross with the first changes, as
//! worldgen loads its kits at startup, and only its instances arrive at [`LATE_KIT_FRAME`] (#575:
//! the programs its materials draw with can link before any batch of them arrives).
//!
//! Writes `first.json`/`first.bin` (the world's first frame), `frames.json` (each later frame's
//! commands and its bytes' range in `frames.bin`, and whether it streams) and prints the Rust
//! side's time per kind of frame. CPU only; evidence, not a gate.
//!
//!   cargo run --release --example mirror_bench -- [out dir, default target/mirror-bench] [frames, default 700] [cell: metres or inf, default 256] [kits-first]

#[path = "mirror_scene/scene.rs"]
mod scene;

use scene::Route;
use std::{io::Write, time::Instant};

fn main() {
    let out = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/mirror-bench".into()),
    );
    let frames: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(700);
    let cell: f32 = match std::env::args().nth(3).as_deref() {
        None => render_engine::mirror::MIRROR_CELL,
        Some("inf") => f32::INFINITY,
        Some(m) => m.parse().expect("a cell in metres, or inf"),
    };
    let kits_first = std::env::args().nth(4).as_deref() == Some("kits-first");
    std::fs::create_dir_all(&out).expect("the output directory");
    let t = Instant::now();
    let mut route = Route::new(cell, kits_first);
    let first = route.changes(0);
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    std::fs::write(out.join("first.json"), &first.commands).unwrap();
    std::fs::write(out.join("first.bin"), &*first.data.contiguous()).unwrap();
    println!(
        "first frame: {first_ms:.1} ms (building included), {} batches, {} rows, {} KB commands, {} KB data ({} KB grass)",
        route.world.mirror_batches(),
        first.work.rows,
        first.work.command_bytes / 1024,
        first.work.data_bytes / 1024,
        first.work.grass_bytes / 1024
    );

    let mut index = Vec::new();
    let mut bin = std::fs::File::create(out.join("frames.bin")).unwrap();
    let mut offset = 0usize;
    let (mut steady, mut stream) = (Vec::new(), Vec::new());
    for f in 1..frames {
        let t = Instant::now();
        let streams = route.advance(f);
        let changes = route.changes(f);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if streams { &mut stream } else { &mut steady }.push(ms);
        for segment in changes.data.segments() {
            bin.write_all(segment).unwrap();
        }
        index.push(format!(
            "{{\"commands\":{},\"offset\":{offset},\"length\":{},\"streams\":{streams}}}",
            changes.commands,
            changes.data.len()
        ));
        offset += changes.data.len();
    }
    std::fs::write(out.join("frames.json"), format!("[{}]", index.join(","))).unwrap();
    let p50 = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    println!(
        "{} steady frames: {:.3} ms p50 (the scene alone); {} streaming frames: {:.1} ms p50 (a column of 7 chunks out and in, edits included, or the late kit arriving)",
        steady.len(),
        p50(&mut steady),
        stream.len(),
        p50(&mut stream)
    );
    println!(
        "{} instances, {} batches; frames in {}",
        route.instances(),
        route.world.mirror_batches(),
        out.display()
    );
}
