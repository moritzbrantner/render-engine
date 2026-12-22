# What crosses between WebAssembly and JavaScript

`scripts/web-boundary.sh` measures the WebGL 2 lane of a wasm game (#551) at the boundary: the time
in Rust (the game's edits and `World::mirror_frame`), copying the changes to JavaScript
(`render_engine_web::mirror::to_js`) and applying them (`WorldMirror.apply`), the bytes and rows
that cross, and the size of the wasm heap, which never shrinks. It runs the wasm in Node (V8, as
Chromium), without a GPU, a renderer or a lease. Evidence, not a gate; `tests/mirror.rs` holds
the counts that must not grow (`mirror-mesh-edit`, `mirror-load-staging` in
`.performance/contract.json`, checked by CI).

The world is `mirror_bench`'s (`examples/mirror_scene/scene.rs`, 37 681 retained instances and
204 MiB of maps and meshes), edited one way at a time. `mirror_bench` with
`scripts/mirror-bench.mjs` measures what this leaves out: drawing, uploads and shader compiles, on
frames recorded natively. To add an edit, give it a name in `EDITS` (`web/boundary/run.mjs`) and
an arm in `Boundary::edit` (`web/examples/boundary_bench/main.rs`).

## Results

2026-12-22, Node on the development machine, 300 frames an edit, one run before and one after,
with other work on the machine. Medians, in milliseconds, batched in 64 m cells:

| Edit per frame | Rust | Copy | Apply | Crosses |
| --- | ---: | ---: | ---: | ---: |
| None | 0.01 | 0.01 | 0.01 | 0.8 KB |
| 1 instance moves | 0.03 | 0.02 | 0.03 | 1.0 KB |
| 1000 instances move | 0.14 | 0.06 | 0.13 | 87 KB |
| 32 skins of 64 joints pose | 0.06 | 0.08 | 0.20 | 130 KB |
| 64 materials change colour (`set_material_colors`) | 0.08 | 0.01 | 0.06 | 9 KB |
| A walk: levels of detail change, chunks stream | 0.07 | 0.01 | 0.02 | 1.8 KB |
| 1 mesh of 325 vertices deforms, before | 4.44 | 0.33 | 5.08 | 3410 KB |
| 1 mesh of 325 vertices deforms, now | 0.05 | 0.02 | 0.02 | 8.6 KB |

The bench found two costs, both fixed with it:

- **Setting one mesh sent the whole world again.** `set_mesh`, `set_mesh_positions_normals` and a
  `set_material` that changes blending sorted every instance again and sent every row, 38 714 of
  them. Now only the batches that draw the mesh or material are sorted, and a row crosses only
  when it changed.
- **A load left the wasm heap at 2.5 times its size.** The staged bytes grew by doubling one
  buffer. They are staged in segments of up to 4 MiB now (`MirrorData`): loading 204 MiB leaves
  the heap at 274 MiB instead of 519.

Not improved: that load still takes about 130 ms to copy to JavaScript and 100–230 ms in `apply`,
which copies each map and mesh out of the changes again. Spread loads over frames, or build the
world in a worker as worldgen does, which moves the first copy off the page's thread.

The WebGPU lane has no such step. `scripts/web-scale.sh` times it: at 22 016 instances Chromium
took 1.35 ms of main-thread time a frame and the native build 1.45 (one run each, other processes on the
GPU).

## For consumers

- `MirrorChanges::data` is a `MirrorData`. A page with its own bindings that passed
  `&changes.data` as `&[u8]` passes `&changes.data.contiguous()`, which copies nothing unless the
  frame carries more than one segment. `mirror::frame`, `changes` and `to_js` are unchanged.
- A `&[u8]` passed to an imported JavaScript function is a view into wasm memory, valid only
  until that call returns. `WorldMirror.apply` copies what it keeps, so handing it such a view is
  safe; keeping the changes for a later frame is not.
