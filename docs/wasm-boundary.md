# What crosses between WebAssembly and JavaScript

`scripts/web-boundary.sh` measures the WebGL 2 lane of a wasm game (#551) at the boundary: the time
in Rust (the game's edits and `World::mirror_frame`), copying the changes to JavaScript
(`render_engine_web::mirror::to_js`) and applying them (`WorldMirror.apply`), the bytes and rows
that cross, and the size of the wasm heap, which never shrinks. It runs the wasm in Node (V8, as
Chromium), without a GPU, a renderer or a lease. Evidence, not a gate; `tests/mirror.rs` holds
the counts that must not grow (`mirror-mesh-edit`, `mirror-held-poses`, `mirror-load-staging` in
`.performance/contract.json`, checked by CI).

The world is `mirror_bench`'s (`examples/mirror_scene/scene.rs`, 37 681 retained instances and
204 MiB of maps and meshes), edited one way at a time. `mirror_bench` with
`scripts/mirror-bench.mjs` measures what this leaves out: drawing, uploads and shader compiles, on
frames recorded natively. To add an edit, give it a name in `EDITS` (`web/boundary/run.mjs`) and
an arm in `Boundary::edit` (`web/examples/boundary_bench/main.rs`).

## Textures decoded outside Wasm

When the browser already owns RGBA8 levels, call `World::reserve_mirror_texture()`.
Use its handle in Rust and pass its numeric id to
`mirror.importTexture(id, { width, height, srgb, levels, sampler })` before applying
changes that use it. The optional sampler defaults to repeat and trilinear filtering.
The mirror keeps the original arrays, including for writes to level zero.
A render worker can receive the buffers by transfer before importing them.
Use owned arrays for this path. Keep using `World::add_texture` for pixels edited
in Rust, views into Wasm memory, and device uploads.

The work check `webgl-import-texture` checks the backing arrays at three widths.
To measure a real consumer, build both Shooter revisions with `scripts/build-web.sh`
(keep names) and run the [time tree](time-tree.md) with
`scripts/time-tree/scenarios/shooter-menu.mjs`. It stops on the first rendered
Potato menu frame with both kits installed.

In three Chromium runs per build on 2026-12-22, a local Shooter integration
imported 14 textures and kept two weathered maps on the Rust path. That saved
36,350,616 bytes into Wasm and the same texel payload back out. Median texture
staging fell from 107 to 34 ms, the mirror row rose from 33 to 55 ms, and total
startup went from 945 (939–992) to 878 (868–885) ms. Other applications shared
the GPU. Treat the timings as advisory.

## Repeated joint poses

A figure can move without changing its local joint matrices. A mirrored
`World::set_skin` compares the palette bytes before queuing a change. Initial
palettes and changes in joint count still cross. For moving joints the mirror
copies the matrix columns directly into the outgoing data.

Run `scripts/web-boundary.sh 300 64` to compare `figures` (all poses change)
and `held` (one changes). Both set 32 palettes of 64 joints every frame.
In one Node run per build on 2026-12-22, the median frame with one changing
pose fell from 133,378 to 5,002 bytes including commands and frame data.
Median Rust time rose from 0.061 to 0.090 ms while JavaScript application
fell from 0.116 to 0.010 ms. With every pose changing both builds sent
133,378 bytes and median Rust time stayed at 0.064 ms. These measurements
exclude GPU drawing.

## Applying joint and vertex updates

On WebGL 2 the mirror reads a joint matrix into a bone and writes edited
positions and normals into existing attributes. These reads finish inside
`apply`, so they can use views of the incoming data. New geometry and texture
levels must keep their own copies. When adding another command, use a view
only if the consumer copies the values before `apply` returns.

`packages/three-lighting/mirror-stream.test.js` overwrites the input after each
call and checks the retained data. It also reports `webgl-mirror-stream` to
the work contract. The count covers bytes copied by temporary float slices
during aligned updates. An unaligned frame still needs one aligned buffer.

After building with `scripts/web-boundary.sh 300 64`, run
`node web/boundary/run.mjs target/web-boundary 300 64 --json` against each
JavaScript build. On 2026-12-22 four runs per build used the same Wasm module.
The table shows median JavaScript application time in microseconds per frame,
with the range of run medians in parentheses.

| Edit | Before | With views |
| --- | ---: | ---: |
| 32 moving poses | 198.5 (122.9–203.9) | 93.7 (93.5–163.7) |
| One moving pose of 32 | 10.1 (9.6–10.7) | 9.1 (9.0–9.2) |
| Deform 325 vertices | 14.5 (13.0–17.9) | 11.9 (11.5–21.4) |

Bytes crossing the boundary stayed the same. Timing varied, especially for
the mesh edit, whose median p99 rose from 65.5 to 76.5 µs. The benchmark
isolates application time and cannot predict whole-game FPS.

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
