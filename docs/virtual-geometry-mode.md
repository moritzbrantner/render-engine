# Opt-in virtual geometry mode (#165)

An experiment beside the conventional path, which stays the default and is unchanged. It is
not an adoption: [ADR 0001](adr/0001-virtual-geometry-evaluation.md) still holds for the games
(conventional LODs, no migration). Worldgen is the showcase consumer. Its dense geological
valley (worldgen#76) is measured against its own conventional LOD under
[Worldgen's geological valley](#worldgens-geological-valley-valley_route). The earlier slices
were measured on a synthetic terrain.

## API

- `World::add_cluster_mesh(&ClusterMeshData) -> Result<MeshId, ClusterError>`: a mesh with its
  cluster hierarchy (`render_engine::virtual_geometry`). The consumer, or its asset pipeline,
  builds the hierarchy; the engine checks it and draws it (D7). The hierarchy is a DAG in
  Nanite's and meshoptimizer's `clusterlod` form. Each `Cluster` has an index range, a
  simplification `group`, its group's `lod` (`LodBounds`: mesh-local sphere and geometric
  error, 0 for an exact source) and the `parent` group's (`None` at a root). The source clusters,
  those of the groups nothing was simplified into, take the start of the index buffer. Their
  error is usually 0. A hierarchy without its finest levels keeps its leaves' own error, so
  their error says how coarse the mesh's finest level is (`drop_levels` below).
- The engine checks:
  - ranges are whole triangles inside the indices;
  - siblings agree on `lod` and `parent`;
  - no parent is more exact than its children;
  - the source clusters cover `0..n` without gaps.

  It cannot check what keeps a cut crack-free: each group's outer border unchanged through its
  simplification.
- `ClusterMeshData::from_grid(mesh, cells, GridClusters { cluster_cells, diagonal })` builds
  such a hierarchy for a surface on a regular grid of `cells × cells` cells
  (`src/virtual_geometry/grid.rs`): a heightfield, or a grid whose vertices lean off it
  (ledges, overhangs), as worldgen's geological valley detail chunks do. It is the one
  hierarchy builder in the engine, for the format it draws; meshes of any other topology still
  bring their own (D7).
  - `mesh` holds the `(cells + 1)²` vertices row by row with their normals and any other
    attributes (no skin); its indices are replaced. The source clusters cut each cell along
    `Diagonal::Main` or `Diagonal::Anti` (worldgen's), so with virtual geometry off the mesh
    draws exactly the consumer's grid.
  - A quadtree: source clusters of at most `cluster_cells` cells a side (default 8, up to 128
    triangles), then nodes of at most `cluster_cells` coarser cells a side, each a fan from a
    grid vertex near its centre, every node's outer border kept at the source resolution. So
    every cut is crack-free by construction, every level reuses the source's vertices (the
    hierarchy adds indices only), and any grid size works (a level's columns differ by at
    most one cell; worldgen's 88, 280 and 884 cells a chunk need no padding).
  - A node's error is the farthest any source vertex inside it lies from its fans at the same
    grid position (3D distance, so leaning vertices count), and strictly above its children's;
    its sphere holds its vertices and its children's spheres, so the walk's pruning holds.
    Each level's nodes follow a Z-order curve (#196).
  - Its unit tests check, on grids from 1 to 88 cells with leaning vertices, that every cut
    sampled from several eyes and budgets tiles the grid exactly: the areas add up and every
    edge inside it is shared by two triangles turning opposite ways (a T-junction control
    fails the check).
  - `GridClusters::drop_levels: n` builds the same hierarchy without its finest `n` levels,
    for residency that follows the cut. The consumer streams which depth of each mesh is
    resident, as it streams anything else (D7).
    - Its leaves are the nodes `n` levels above the source clusters, and the mesh keeps only
      the vertices its levels use. Every supplied stream follows those vertices, including
      the second UV set and either wind weights or a layered surface mask. A mismatched
      stream or the two competing byte streams together return `GridError::Attributes`.
    - The builder writes indices for the retained levels and measures every level’s bounds
      and error from the source grid. With only the root retained, its index storage grows
      with the grid border at a fixed cluster size. The `grid-root-storage` work check
      observes 1,344, 3,648 and 12,864 index bytes and one cluster slot at 16, 64 and
      256 cells per side with four coarse cells per side.
    - The leaves keep their own error, and every cut above them matches the full hierarchy.
    - Borders stay at the source resolution. Neighbouring meshes left out to different depths
      still meet without cracks.
    - When a leaf's error projects above the budget, the cut would want finer; the consumer
      then makes a deeper hierarchy resident. Beyond the depth, the root alone.
    - Tested like the whole hierarchy: watertight cuts, each cluster either the whole
      hierarchy's or a leaf standing in for finer ones.
- The source clusters are those of the groups nothing was simplified into (before, those of
  error 0). This changes nothing for an exact hierarchy and lets a truncated one keep honest
  errors.
- `Viewport::set_virtual_geometry(VirtualGeometry::Cut { pixels })`, default
  `VirtualGeometry::Off`. Off, a cluster mesh is an ordinary mesh of its source clusters (the
  conventional path, the same image). With a cut, each frame and instance draws the clusters
  whose group error, projected from the camera, is within `pixels` and whose parent group's is
  not (with the instance's largest axis scale, measured to the bounds' sphere).
- Instances of cluster meshes are ordinary `Instance`s, listed or retained, mixed with any
  other mesh. The cut's clusters become instanced draws over their index ranges, through the
  existing pipelines, materials, shadows and post-processing.
- Every view draws the camera's cut, culled per view by walking its tree of groups (each
  group's sphere, as a box under the instance's transform). So the shadows match the drawn geometry, and casters off the camera still cast.
- The cut is chosen by walking the tree of groups from the roots: a group fine enough is drawn,
  otherwise the groups simplified into it are tried. An instance's selected clusters whose
  indices follow on draw as one range, so a builder that orders each level's clusters
  spatially gets fewer draws.
- `PrepareWork::virtual_groups_tested` and `virtual_draws_merged` count the walk and the
  merging.
- `PrepareWork::virtual_clusters`, `virtual_triangles` and `virtual_source_triangles` count the
  cut.
- `Viewport::set_cut_selection(&renderer, CutSelection::Gpu)` moves the selection and every
  view's culling into a compute pass (#195). `CutSelection::Cpu`, the walks above, stays the
  default and the reference.
  - The world keeps each cluster mesh's groups and clusters in two storage buffers, written by
    `add_cluster_mesh`.
  - `prepare` writes one row per cluster mesh instance and the views, nothing per group or
    cluster.
  - The pass runs twice (`src/shaders/gpu_cut.wgsl`):
    - per instance and group, the walk's rule: the group is fine enough (or nothing was
      simplified into it) and no group above it is;
    - per instance, cluster and view, the walk's test of the group's sphere against the view.
      The first of up to 64 drawn clusters whose indices follow on appends their indirect draw.
  - Each view draws the instances of one mesh, material and face with one
    `multi_draw_indexed_indirect_count`.
  - It needs `MULTI_DRAW_INDIRECT_COUNT`, `INDIRECT_FIRST_INSTANCE` and seven storage buffers
    per shader stage (`Renderer::supports_gpu_cut`). Without them `set_cut_selection` returns
    `GpuCutUnsupported` and the viewport stays on the CPU. Browsers' WebGPU has no counted
    multi-draw, so there the cut is always selected on the CPU.
  - A frame with more than 128 views selects on the CPU, as do the instances beyond 4.19 M
    groups or clusters in one frame.
  - `Renderer::read_gpu_cut` reads back each view's draws and triangles, for tests and tools.
    `PrepareWork::virtual_gpu_tests` counts the pass's tests; the counters of the cut above are
    zero for it.
  - The indirect buffer reserves a draw (20 bytes) per cluster of each instance's largest cut
    and view.

Not with virtual geometry: blended materials and instances with a shadow proxy
(`ShadowCasting::proxies`), which draw their source. `Culling::GpuIndirect` (#71) culls the
ordinary instances; the cut is selected and culled as `CutSelection` says, beside it.

### Compact vertices

`World::add_compact_cluster_mesh(&data, quantum)` and `World::add_compact_mesh(&mesh, quantum)`
store a mesh at 16 bytes a vertex instead of 68 (64 before the wind weights of #312;
`src/compact.rs`). Worldgen's viewer made the
same move, from 36 to 16 bytes.

- **Layout:**

  | Attribute | Format | Bytes | Notes |
  | --- | --- | --- | --- |
  | Position | `Unorm16x4` | 8 | rounded to a grid of `quantum` metres, stored relative to a grid point below the mesh's bounds |
  | Normal | `Snorm8x4` | 4 | |
  | Colour | `Unorm8x4`, linear | 4 | in one stream with the normal |
  | UV and tangent | — | 0 | read at stride 0 from a constant buffer: zero, as for a full mesh without them |

- **16-bit indices:** a compact mesh of at most 65 536 vertices
  (`compact::MAX_INDEX16_VERTICES`) gets 2-byte indices instead of 4.
  - Its whole range shares one base vertex, so the draws, Off mode, culling and the cut (CPU
    and GPU) are those of any mesh.
  - Its shared mesh-pool slabs keep 16-bit indices apart, ranges padded to an even count so
    every write stays 4-byte aligned. Each slab binds its own index format.
  - A larger compact mesh keeps 32-bit indices. A grid consumer gets the narrow ones by
    splitting its grid into tiles of at most 255 cells a side (`from_grid` on each tile; their
    borders stay at the source resolution, so the tiles meet without cracks).
  - The default path's meshes keep 32-bit indices.
- **Shared borders:** meshes that share border vertices and the quantum still share them
  exactly, so neighbouring chunks meet without cracks.
- **No shader changes:**
  - The hardware decodes these formats into the shaders' usual `vec3`/`vec4` inputs. wgpu and
    WebGPU only require the scalar kind to match.
  - The quantization is undone by the instance's transform: each instance row of a compact mesh
    carries `world_from_local · local_from_quantized`. The quantum is the same on all axes, so
    the normal matrix stays the instance's.
  - Culling, the cut's selection and per-view culling (CPU and GPU) and the blended order keep
    the mesh's own coordinates.
  - A third mesh-pool kind and one more pipeline variant per vertex kind in each family carry
    them, compiled lazily (#245). `Warmup::compact` warms them.
- **Limits:**
  - No UVs, tangents or skin (`CompactError::Attributes`).
  - At most 65 535 quanta across (`CompactError::Extent`).
  - Not with a water material or a shadow proxy (both panic).
  - `set_mesh` turns a compact mesh into a full one; `set_mesh_positions_normals` refuses one.
- **Tests:** `tests/compact_vertices.rs`, on the RTX 3060 Ti and on lavapipe:
  - a compact mesh draws its full mesh's frame within 1 % of pixels, placed, scaled, turned
    and mirrored, culled on the CPU or the GPU, with the GPU culling frame bit for bit the
    CPU's;
  - two compact meshes split along a shared column meet without a crack pixel;
  - a compact cluster mesh selects the full mesh's cut, counter for counter, over several
    placed instances, CPU and GPU selected;
  - uploads count 16 bytes a vertex and 2 an index (padded to an even count), 4 an index above
    65 536 vertices;
  - 16-bit and 32-bit compact meshes draw their full meshes' frames, an odd index count and a
    16-bit range freed and taken again included;
  - what compact vertices cannot hold is refused.

## Evidence

`tests/virtual_geometry.rs`:

- Off draws the source as an ordinary mesh; a zero budget picks every source cluster, with the
  same image bit for bit.
- Farther views draw fewer triangles.
- A 128 m terrain seen obliquely, at budgets of 0.25 to 8 px: six cuts that mix levels, from
  208 down to 28 clusters, without a single crack pixel against the source frame.
- Listed and retained instances give the same frame, beside an ordinary mesh.
- An inconsistent hierarchy is refused.
- An oblique view draws less than the cut, in fewer draws than clusters, and the walk tests
  fewer than a quarter of the clusters.
- `CutSelection::Gpu` draws the walks' cut: in each of the tests above, the same frame bit for
  bit and the same triangles in the camera's view and over the shadow views (read back). Also
  with several instances of two cluster meshes (scaled, turned, mirrored, alpha-masked, casting
  into no view or one cascade) under a sun, a shadowed spot light and a shadowed point light,
  listed and retained, and with `Culling::GpuIndirect` beside it. Passes on the RTX 3060 Ti and
  on lavapipe.
- A blended instance in front of a cut blends over it, as with virtual geometry off. (Before
  #195 a cut's clusters drew after the blended instances in a scene without a sky.)

`examples/virtual_geometry.rs` (`cargo run --release --example virtual_geometry`):

- The terrain: `examples/virtual_geometry/heightfield.rs`, a quadtree DAG over a 1024 × 1024
  quad heightfield, 2.1 M source triangles over 512 m, heights scaled to 0–60 m. It is
  crack-free by construction: node borders stay at the source resolution.
- 21 845 clusters and 3.8 M triangles over all levels; built in 0.37 s, uploaded in 70 ms.
- The tables below were measured with the example's own builder, before `from_grid` replaced
  it. That one bounded the synthetic terrain's groups by a fixed 0–12 m slab and estimated
  errors from each cell's corner fans; `from_grid` bounds them by their vertices and measures
  every fan, so the same budgets now pick somewhat finer cuts (close view at 1 px: 6 592
  clusters, 0.67 ms of GPU against the source's 1.23 ms; built in 0.63 s), at the same image
  error.
- 1280×720, a shadowed sun (four cascades), RTX 3060 Ti, 2026-11-29, medians over 120 frames.
- Image error is measured against the source frame.

Two rounds of the same run:

- **First slice (#191):** selection tested every cluster, every view drew the whole cut, and
  each cluster was its own draw.
- **Second slice (this one):**
  - selection walks the tree of groups from the roots;
  - each view culls the cut cluster by cluster (by its group's sphere);
  - an instance's selected clusters whose indices follow on draw as one range.

Same terrain, views and budgets:

| view | mode | GPU ms (first → second) | `prepare` ms | main / shadow triangles (second) | draws main / shadow (first → second) | pixels > 8/255 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| overview | source | 1.83 / 1.85 | 0.04 / 0.03 | 2.10 M / 4.19 M | 1 / 2 | — |
| overview | 1 px | 0.62 → 0.43 | 0.82 → 0.27 | 0.40 M / 0.10 M | 1 168 / 2 336 → 49 / 46 | 0.12 % |
| overview | 4 px | 0.42 → 0.34 | 0.69 → 0.14 | 0.19 M / 0.09 M | 460 / 920 → 19 / 23 | 0.78 % |
| across | source | 1.59 / 1.60 | 0.05 / 0.07 | 2.10 M / 8.39 M | 1 / 4 | — |
| across | 1 px | 1.27 → 0.77 | 1.43 → 1.07 | 0.58 M / 0.97 M | 4 324 / 17 296 → 96 / 201 | 0.07 % |
| across | 4 px | 0.71 → 0.56 | 0.93 → 0.43 | 0.28 M / 0.64 M | 1 660 / 6 640 → 58 / 187 | 0.25 % |
| close | source | 1.23 / 1.24 | 0.04 / 0.07 | 2.10 M / 8.39 M | 1 / 4 | — |
| close | 1 px | 1.64 → 0.68 | 1.38 → 1.64 | 0.33 M / 1.32 M | 7 144 / 28 576 → 82 / 344 | 0.00 % |
| close | 4 px | 0.93 → 0.61 | 0.93 → 0.71 | 0.29 M / 0.93 M | 2 812 / 11 248 → 75 / 313 | 0.00 % |

The 2 px runs lie between. What this shows:

- **GPU:** the cut is now cheaper than the source in every view and budget measured, 1.8–5.4×,
  at image differences under 1 % of pixels. The difference stays that of the cut alone: culling
  and merging change no pixel.
- **Draws:** merging takes them from thousands to tens or a few hundred.
- **`prepare`:**
  - It fell where the walk saves the most.
  - It rose in the close view at 1 px (1.38 → 1.64 ms): per-cluster culling tests each of the
    7 144 selected clusters in each of five views (about 36 000 box tests).
  - Against the source's 0.03–0.07 ms it is still the cost of the mode, as ADR 0001 found for
    the earlier candidate.
- **Third slice (#165, culling):** each view walks the cut's tree of groups instead of testing
  every selected cluster. A group clearly outside the view drops everything below it, and one
  clearly inside takes it untested. Instance checks (`ShadowCasting`, size) run once per
  instance and view. Pruning needs nested spheres, which the hierarchy is checked for at load;
  without them each selected group is tested. Draws and triangles are those of the second
  slice, unchanged. `prepare` (second → third slice, same budgets):

  | view | 1 px | 2 px | 4 px |
  | --- | ---: | ---: | ---: |
  | overview | 0.27 → 0.18 | 0.18 → 0.11 | 0.14 → 0.10 |
  | across | 1.07 → 0.60 | 0.66 → 0.40 | 0.43 → 0.34 |
  | close | 1.64 → 0.90 | 0.99 → 0.60 | 0.71 → 0.42 |

  Against the source's 0.04 ms, the cut still costs 0.1–0.9 ms of CPU per frame on this
  terrain. The next step for it would be the selection and the walks on the GPU (#195).
- **Cluster order (#196):** the terrain builder emits each level's clusters along a Z-order
  (Morton) curve instead of row by row, so a region's clusters follow on in the indices and
  more of a cut's neighbours merge into one draw. The engine merges whatever follows on. A
  consumer's hierarchy builder should therefore order each level's clusters spatially
  (meshoptimizer's `clusterlod` keeps its partitions' locality; a grid or quadtree builder
  should use a space-filling curve). Same cut, triangles and images, bit for bit; draws main /
  shadow (row by row → Z-order):

  | view | 1 px | 2 px | 4 px |
  | --- | ---: | ---: | ---: |
  | overview | 49 / 46 → 17 / 22 | 11 / 18 → 5 / 14 | 19 / 23 → 15 / 17 |
  | across | 96 / 201 → 79 / 143 | 76 / 221 → 56 / 133 | 58 / 187 → 43 / 118 |
  | close | 82 / 344 → 62 / 201 | 82 / 335 → 51 / 187 | 75 / 313 → 41 / 154 |

  At tens to a few hundred draws, `encode` (0.06–0.10 ms) and GPU time stayed within run-to-run
  noise. Fewer draws matter more once many cluster-mesh instances share a frame.
- **GPU selection and culling (#195, `CutSelection::Gpu`):** the same run with the cut selected
  and culled by the walks in `prepare` (CPU, the reference) and by the compute pass (GPU).
  Same terrain (Z-order), views and budgets, RTX 3060 Ti, 2026-12-01, on the shared mesh
  buffers of #197. Each number is the lowest of three runs' medians; CPU → GPU:

  | view | budget | `prepare` ms | GPU ms (the pass) | draw calls, main + shadow (indirect draws) |
  | --- | --- | ---: | ---: | ---: |
  | overview | 1 px | 0.16 → 0.03 | 0.41 → 0.47 (0.054) | 39 → 5 (58) |
  | overview | 2 px | 0.11 → 0.03 | 0.34 → 0.40 (0.054) | 19 → 5 (29) |
  | overview | 4 px | 0.09 → 0.03 | 0.33 → 0.38 (0.054) | 32 → 5 (37) |
  | across | 1 px | 0.55 → 0.03 | 0.75 → 0.82 (0.066) | 222 → 5 (296) |
  | across | 2 px | 0.36 → 0.03 | 0.63 → 0.69 (0.062) | 189 → 5 (233) |
  | across | 4 px | 0.26 → 0.03 | 0.55 → 0.60 (0.059) | 161 → 5 (185) |
  | close | 1 px | 0.86 → 0.03 | 0.67 → 0.77 (0.073) | 263 → 5 (354) |
  | close | 2 px | 0.54 → 0.03 | 0.66 → 0.74 (0.069) | 238 → 5 (303) |
  | close | 4 px | 0.39 → 0.03 | 0.61 → 0.68 (0.064) | 195 → 5 (242) |

  The source in the same runs: `prepare` 0.03 ms, `encode` 0.06–0.07 ms, GPU 1.95, 1.64 and
  1.19 ms.

  - **Same cut, same images:** in all nine runs the GPU frame equals the CPU frame bit for bit
    (`differsFromCpu` 0), with the same triangles in the camera's view and over the cascades.
  - **`prepare`:** 0.09–0.86 ms becomes 0.03 ms, the source's. It no longer depends on the
    cut: an instance costs one row.
  - **`encode`:** 0.057–0.083 ms becomes 0.072–0.076 ms, whatever the cut.
  - **GPU:** the compute pass takes 0.05–0.07 ms (5 461 groups, then 21 845 clusters in five
    views), and the frame's GPU time rises by 0.05–0.10 ms. The cut stays 1.5–5× cheaper than
    the source.
  - **Draws:** a view is one multi-draw per mesh, material and face (5 calls instead of
    19–263). Inside them the pass writes 15–50 % more indirect draws than the walk merges (a
    run ends after 64 clusters).
  - **Why 64:** the first cluster of a run scans its neighbours one by one. With runs of up to
    1 024 clusters the GPU time rose by 0.1–0.5 ms, for about the walk's number of draws.
  - **Memory:** 2.1 MB of viewport buffers, nearly all of it the indirect draws reserved for
    the largest cut (16 384 clusters × 5 views × 20 bytes, rounded up), and 0.8 MB of table
    buffers in the world.
  - **Integrated GPU:** unverified. This machine has the RTX 3060 Ti alone; lavapipe runs the
    tests but its timings say nothing about one.
  - **Browser:** WebGPU has no counted multi-draw (`MULTI_DRAW_INDIRECT_COUNT` is native-only
    in wgpu), so `set_cut_selection` returns `GpuCutUnsupported` there and the cut is selected
    on the CPU. That refusal is tested natively on a device without the feature. The crate
    builds for `wasm32` and `scripts/webgpu-smoke.sh sun_shadows many_instances` still matches
    native in Chromium. Cluster meshes in the browser: [Browser (WebGPU)](#browser-webgpu).

## Browser (WebGPU)

The cut in the browser (`web/examples/cut_bench/main.rs`, page `web/cut/`,
`bash scripts/web-cut.sh`; evidence, not a gate).

- **Scene:** the native example's terrain, viewpoints and budgets, shared through
  `examples/virtual_geometry/views.rs`, drawn through `render-engine-web`.
- **Timing:** the protocol of `scale_bench` (`timing::frame_times`), medians over 120 frames at
  1280 × 720.
- **Selection:** on the CPU, since WebGPU has no counted multi-draw. Both browsers refuse
  `CutSelection::Gpu` (`gpuCutRefused`), and the viewport stays on the CPU.
- **Run:** RTX 3060 Ti; Playwright's Chromium 159 (Vulkan) and Firefox 159 (under
  `xvfb-run`); 2026-12-07.

**Same cut as natively.** In every view and budget, both browsers select the same clusters and
submit the same triangles to the camera's view and to the shadow views as the native run, to
the triangle. The wasm build's floating point picks the same cut.

GPU ms / `prepare` ms / wall ms per frame. Wall is the frame including the browser's GPU
process, frames submitted back to back. Native has no wall column.

| Terrain | View | Mode | Native | Chromium | Firefox |
| --- | --- | --- | --- | --- | --- |
| 2.1 M (levels 7) | overview | source | 2.05 / 0.15 | 2.02 / 0.10 / 5.4 | out of memory |
| 2.1 M | overview | 1 px | 0.45 / 0.29 | 0.44 / 0.26 / 2.1 | |
| 2.1 M | across | source | 1.70 / 0.11 | 1.68 / 0.07 / 14.4 | |
| 2.1 M | across | 1 px | 0.72 / 1.03 | 0.72 / 1.10 / 5.6 | |
| 2.1 M | across | 4 px | 0.54 / 0.42 | 0.54 / 0.27 / 4.2 | |
| 2.1 M | close | source | 1.22 / 0.09 | 1.20 / 0.04 / 12.5 | |
| 2.1 M | close | 1 px | 0.67 / 1.58 | 0.68 / 1.12 / 6.8 | |
| 2.1 M | close | 4 px | 0.61 / 0.72 | 0.62 / 0.52 / 5.2 | |
| 0.5 M (levels 6) | overview | source | 1.00 / 0.07 | 1.08 / 0.08 / 1.4 | 1.02 / 0.20 / 4.8 |
| 0.5 M | overview | 1 px | 0.52 / 0.35 | 0.51 / 0.37 / 2.3 | 0.52 / 0.62 / 3.0 |
| 0.5 M | across | source | 0.77 / 0.07 | 0.77 / 0.07 / 6.0 | 0.77 / 0.18 / 4.0 |
| 0.5 M | across | 1 px | 0.60 / 0.71 | 0.60 / 0.50 / 5.0 | 0.60 / 1.12 / 6.6 |
| 0.5 M | close | source | 0.63 / 0.06 | 0.63 / 0.11 / 5.5 | 0.63 / 0.18 / 4.2 |
| 0.5 M | close | 1 px | 0.57 / 0.85 | 0.58 / 0.63 / 4.9 | 0.57 / 1.32 / 6.7 |

The 2 px runs lie between. All of them are in `artifacts-r165/web-*.json` on the owner's
machine.

- **GPU:** the browsers' GPU time is native's, within 0.08 ms. So the cut saves on the GPU in
  the browser what it saves natively: 1.8 to 4.6 times at 2.1 M source triangles.
- **CPU:** `prepare` in wasm is about native's in Chromium (0.3 to 1.1 ms at 1 px) and 1.5 to 2
  times it in Firefox. The CPU selection is the browser's only one, and its cost grows with the
  cut, as natively before #195.
- **Wall time, Chromium:**
  - At 2.1 M triangles, the source takes 12.5 to 14.4 ms a frame in the two oblique views and
    the 1 px cut 5.6 to 6.8 ms. That is a larger gain than the GPU timestamps show: the
    browser's GPU process and the shadow cascades' 8.4 M triangles weigh on the whole frame.
  - At 0.5 M the views differ by about 1 ms either way.
- **Firefox:**
  - It runs out of memory on the 2.1 M terrain: one GPU out-of-memory error, then every buffer
    is invalid. It does so on every attempt, with the GPU nearly idle (0.8 of 8 GB in use), so
    this is a limit inside Firefox's WebGPU.
  - Splitting the mesh uploads into 4 MB writes did not help, and was not kept.
  - The 0.5 M terrain (263 k vertices, one slab of 21 MB) runs.
  - One attempt was refused a device ("Not enough memory left") while other agents' GPU work
    ran; a retry ran.
- **Build:** in wasm, `from_grid` takes 0.89 s at 2.1 M source triangles (Chromium), and 0.21 s
  (Chromium) to 0.45 s (Firefox) at 0.5 M. The upload takes 0.04 to 0.16 s.
- **Not measured:** integrated or mobile GPUs (ADR 0001's browser findings there stand), Safari,
  image error in the browser. The cut is the native one, and the frames were not read back.

## Worldgen's geological valley (`valley_route`)

The cut on its designated workload, against worldgen's own conventional LOD
(`examples/valley_route.rs`, `cargo run --release --example valley_route`; evidence, not a
gate).

- **Scene:** worldgen's benchmark scene, the 64 chunks of 240 m of `valley_scene_coords`.
  Each is the visual detail mesh `generate_valley_detail` makes at a density tier, with its
  ledges and overhangs, so no heightfield. Seed `"geological valley"`, through the
  `worldgen-core` dev-dependency (locked at 07807c8).
- **Route:** the native viewer's fly-through (`apps/wgpu-viewer/src/route.rs`, ported):
  - 30 s at 60 frames;
  - close-up cliff rocks;
  - a fast flight down the floor across chunk borders;
  - a rise looking down the valley at the mountains.
- **Paths:** all draw one vertex-coloured material under one shadowed sun (four cascades) at
  1280 × 720.
  - `source`: each chunk's cluster mesh with virtual geometry off. That is exactly the grid as
    worldgen triangulates it (its reference mode), and the image reference.
  - `lod`: worldgen's bands (`valley_lod_profile`). By Chebyshev distance in chunks from the
    camera's chunk: the tier's resolution within 1, half within 3, a quarter beyond, each with
    its 6 m skirt.
  - `lod-fine`: each band a step finer (full within 3, half beyond).
  - `cut-1px`, `cut-1px-gpu`, `cut-4px-gpu`: each chunk's `from_grid` hierarchy
    (`Diagonal::Anti`, 11 or 9 cells a cluster side).
- **LOD is settled:** every band's mesh is generated and uploaded up front, as in worldgen's
  capture runs. So the LOD paths never miss a chunk, which worldgen's streamed timed runs do.
- **Measures:** those of the [terrain LOD report](terrain-lod.md) (`terrain_lod/measure.rs`,
  now shared): holes, share of pixels off by more than 8/255 (p95), pops (p99), CPU
  (`prepare` and `encode`) and GPU time per frame (p50 / p95 over three repeats), triangles in
  the camera's view and summed over the shadow views. The shadow views' casters include chunks
  off the camera.
- **Run:** RTX 3060 Ti, Vulkan, 595.99.02, 2026-12-07, on a machine shared with other agents'
  builds.

| Tier | Path | CPU ms p50 / p95 | GPU ms p50 / p95 | Triangles main / shadow (p50) | Draws main / shadow | Off p95 | Pops p99 | Holes px | Resident MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1m | `source` | 0.37 / 0.63 | 0.42 / 0.52 | 480 k / 403 k | 31 / 26 | 0 % | 0 % | 0 | 53 |
| 1m | `lod` | 0.36 / 0.57 | 0.35 / 0.37 | 147 k / 348 k | 31 / 26 | 17.09 % | 3.65 % | 0 | 12 |
| 1m | `lod-fine` | 0.33 / 0.61 | 0.38 / 0.42 | 310 k / 439 k | 31 / 26 | 2.96 % | 1.43 % | 0 | 28 |
| 1m | `cut-1px` | 0.90 / 2.82 | 0.43 / 0.75 | 421 k / 197 k | 46 / 43 | 0.12 % | 0.08 % | 0 | 53 |
| 1m | `cut-1px-gpu` | 0.54 / 1.09 | 0.47 / 0.67 | 421 k / 197 k | 47 / 43 | 0.12 % | 0.08 % | 0 | 53 |
| 1m | `cut-4px-gpu` | 0.29 / 0.65 | 0.41 / 0.45 | 160 k / 201 k | 44 / 48 | 6.02 % | 2.36 % | 0 | 53 |
| 10m | `source` | 0.31 / 0.50 | 1.72 / 2.35 | 4.86 M / 4.08 M | 31 / 26 | 0 % | 0 % | 0 | 539 |
| 10m | `lod` | 0.29 / 0.46 | 0.92 / 1.01 | 1.35 M / 3.31 M | 31 / 26 | 11.31 % | 6.43 % | 5 | 115 |
| 10m | `lod-fine` | 0.29 / 0.44 | 1.27 / 1.44 | 2.92 M / 4.19 M | 31 / 26 | 2.34 % | 1.74 % | 3 | 263 |
| 10m | `cut-1px` | 3.52 / 7.03 | 1.47 / 2.01 | 2.29 M / 1.00 M | 470 / 191 | 2.35 % | 1.51 % | 1 | 539 |
| 10m | `cut-1px-gpu` | 0.39 / 0.59 | 1.08 / 1.33 | 2.29 M / 1.00 M | 559 / 244 | 2.35 % | 1.51 % | 1 | 539 |
| 10m | `cut-4px-gpu` | 0.40 / 0.54 | 0.77 / 0.88 | 642 k / 714 k | 197 / 204 | 12.53 % | 6.67 % | 1 | 539 |

Resident is the mesh bytes drawn from: for the LOD paths, the bands drawn at the median frame,
which is the least a settled streamer holds. For the cut it is every chunk's whole hierarchy,
since nothing streams yet. Holes are summed over 1 800 frames; single pixels at a few frames
are the count's noise. The 3 × 3 GPU medians of each path agree within 0.02 ms, except
`cut-1px` (1.27, 1.47, 1.71 ms).

Loading, per chunk on 4 worker threads, uploads on the main thread:

| Tier | worldgen generation ms p50 / p95 (full, half, quarter) | `from_grid` ms p50 / p95 | Upload ms p50 / p95 | Clusters | Triangles over every level | Load s | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1m (88 cells) | 79 / 99, 9 / 53, 2 / 7 | 1 / 6 | 1 / 45 | 5 440 | 1.74 M (1.76 × source) | 1.6 | 430 MB |
| 10m (280 cells) | 655 / 1 474, 158 / 304, 33 / 106 | 46 / 134 | 57 / 131 | 87 360 | 18.0 M (1.79 × source) | 16.6 | 615 MB |

What this shows:

- **Equal quality, 10m:**
  - At 2.35 % of pixels off, the GPU-selected 1 px cut costs 1.08 ms of GPU against
    `lod-fine`'s 1.27 ms at 2.34 %.
  - At 12 to 13 % off, `cut-4px-gpu` costs 0.77 ms against worldgen's `lod` at 0.92 ms.
  - Both times the cut is about 15 % cheaper on the GPU, for about 0.1 ms more CPU. It also
    pops less at equal error.
  - The saving is in the shadow views. Every view draws the camera's cut, so the cascades get
    1.0 M triangles against the LOD's 3.3 to 4.2 M, whose shadow views draw each chunk at its
    camera band. The camera's view draws a comparable number.
- **Equal quality, 1m:** no win.
  - The source costs 0.42 ms and the LOD 0.35 to 0.38 ms.
  - The cut costs 0.41 to 0.47 ms on the GPU and more CPU. At this density (2.7 m between
    vertices) the GPU has nothing to save, as ADR 0001 found for its light workloads.
- **Fidelity:**
  - At the LOD's own cost the cut is far more faithful. On the 1m tier, `cut-4px-gpu` is
    6.0 % off against `lod`'s 17.1 %, for 0.06 ms more GPU.
  - worldgen's quarter band loses the plateau's strata texture, the same finding as worldgen's
    own report.
- **CPU selection** (`cut-1px`) does not scale to this scene:
  - `prepare` costs 3.5 ms at the median (p95 7.0 ms) for 64 instances of 1 365 clusters.
  - Its GPU time varies between repeats.
  - The compute pass keeps `prepare` at the source's cost (0.13 ms).
- **Residency is the cut's cost:**
  - Every level of every chunk stays resident: 539 MB at 10m, 2 × `lod-fine`'s drawn bands and
    4.7 × `lod`'s. The hierarchy adds 79 % indices, none of them vertices.
  - A paged cut would hold only the clusters the cut draws. On the CPU, the engine's rule per
    frame (`cutNeededBytes`, each cluster with its own vertices) gives 300 MB at the median and
    314 MB at most at 1 px, against `lod-fine`'s 263 MB. So paging alone would bring the cut
    near the LOD's residency, not below it.
  - That counts no prefetch, and it is the same estimate at 1m (46 MB against 28 MB).
  - Worldgen's 100M tier (3 GB of source, 5.4 GB with its hierarchy) cannot be drawn this way
    on this GPU without paging. It was not run.
- **Generation**, not the cut, stays the load cost: worldgen's full-resolution chunk takes
  0.66 s at the median at 10m, and `from_grid` adds 46 ms (7 %).

`summary.json`, `frames.csv`, the stills at the viewer's still frames and a 2 × 2 video per
tier (`source`, `lod` / `cut-1px`, `cut-1px-gpu`) are in `artifacts-r165/full2/` on the owner's
machine, not in git.

Limits:

- One discrete GPU and native Vulkan only, no fog, and one material without the
  viewer's shading.
- The LOD is settled rather than streamed.
- Image error and pops are pixel shares against the source frame, not a perceptual metric.

### Residency that follows the cut

Can the cut hold only what it draws, so that its residency approaches the LOD's? Measured
consumer-side, with no engine paging:

- **Path:** `cut-1px-gpu-streamed` (`--paths`, `--stream-tiles N`).
- **Units:** each chunk, or each of its `N × N` tiles, is a residency unit with its own grid
  hierarchy. Tile borders are shared at the source resolution, so units still meet without
  cracks.
- **Variants:** the CPU keeps every depth of each unit (`drop_levels` 0 up to the root alone),
  as a cache of builds would.
- **Policy:**
  - The GPU holds each unit's coarsest variant whose leaves the 1 px cut would not want finer.
  - The unit whose leaves are furthest over budget refines first. A unit coarsens when the
    next coarser variant stays within half the budget.
  - At most two swaps a frame each way.
  - Settled at the first pose, as a load leaves it.
- **Run:** same machine and route, 3 repeats, 2026-12-07.

| Tier | Units | CPU ms p50 / p95 | GPU ms p50 / p95 | Draws main / shadow | Off p95 | Pops p99 | Resident MB p50 / max | Frames behind (most units) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1m | all resident (`cut-1px-gpu`) | 0.30 / 0.37 | 0.45 / 0.51 | 47 / 43 | 0.12 % | 0.08 % | 53 / 53 | — |
| 1m | 64 chunks | 0.48 / 0.87 | 0.45 / 0.54 | 47 / 43 | 0.12 % | 0.08 % | 52 / 53 | 0 |
| 1m | 1 024 tiles of 60 m | 1.75 / 1.92 | 0.69 / 0.86 | 463 / 204 | 0.39 % | 0.26 % | 46 / 50 | 10 (2) |
| 10m | all resident (`cut-1px-gpu`) | 0.51 / 0.73 | 1.09 / 2.15 | 559 / 244 | 2.35 % | 1.51 % | 539 / 539 | — |
| 10m | 64 chunks | 0.48 / 0.98 | 1.09 / 1.37 | 559 / 244 | 2.35 % | 1.51 % | 489 / 535 | 0 |
| 10m | 1 024 tiles of 60 m | 3.02 / 5.50 | 1.44 / 2.35 | 717 / 256 | 2.50 % | 1.58 % | 378 / 426 | 217 (6) |

The variants of a 10m chunk hold 539, 286, 92, 32, 13 and 6 MB over the scene at 0 to 5 levels
dropped. So a chunk holds its full depth whenever any part of it is near enough.

**Verdict: residency that follows the cut does not pay on this scene.**

- **Per chunk** it saves 9 % (489 of 539 MB) at no other cost. The valley's cliffs keep a leaf
  that wants the source within a few hundred metres, and nearly every 240 m chunk has one.
- **Per 60 m tile** it saves 30 % (378 MB). That costs:
  - 2.5 ms more CPU at the median: 1 024 instances, their swaps and uploads;
  - 0.35 ms more GPU: 16 times the instances in the compute pass, and more draws;
  - a lag in 12 % of the frames.
- **Finer paging**, by the cut's own clusters (engine-side paging), would need about 300 MB
  (`cutNeededBytes` above). That is still above `lod-fine`'s 263 MB at the same image error.
- **The bigger lever is the vertex.**
  - The engine stores 64 bytes a vertex. Of the 10m hierarchy's 539 MB, 323 MB are vertices.
  - A compact vertex for cluster meshes would save more than any paging measured here, and it
    needs no streaming policy. For example, positions quantized to the cluster's bounds, an
    octahedral normal and an 8-bit colour, about 16 bytes.
- **The API stays: `GridClusters::drop_levels`.** It is small, tested and crack-free, and it
  is how a consumer would stream a scene too large to hold. Worldgen's 100M tier needs 5.4 GB
  with its hierarchy, fully resident. On this scene, though, the data gives no reason to build
  engine-side paging.
- **100M not measured:** its source cannot be held beside the other paths on this GPU, and its
  cached variants not within this machine's 6 GB a run.

### Streamed hierarchy uploads

A world keeps the group and cluster rows of resident meshes in two GPU storage
buffers. Removing the last run of rows lets the next hierarchy extend from that
point. Interior holes remain available to smaller meshes. When a buffer grows,
`World::work().upload_bytes` includes the old rows written into its replacement.

The `streamed-cluster-tables` work check keeps one mesh resident, adds a
hierarchy with 4, 16 or 64 rows per table, removes it, then adds a hierarchy
one row larger. With queue-write accounting corrected on baseline `8416c74`,
the replacement recopied 240, 816 and 3,120 extra bytes respectively. Reusing the
tail eliminates those copies. Growth still counts the live mesh’s 48 bytes.
The persistent-viewport regression test compares GPU selection to the CPU cut as
four different terrain hierarchies enter and leave the world.

For release timings, run `cargo test --release --test compact_vertices time_streamed_cluster_replacements -- --ignored --nocapture`.
Over five alternating runs, the 64-row workload took 53.51–63.92 µs per swap
before and 52.80–60.09 µs after, including submission and the final wait.
The ranges also overlapped at 4 and 16 rows.

The compact 1M valley route (`--quick --paths cut-1px-gpu-streamed`, 450 frames)
kept zero holes and all six saved images matched the baseline byte for byte.
Across three alternating runs on an RTX 3060 Ti, CPU frame p50 was
1.647–1.988 ms before and 1.561–1.564 ms after. GPU p50 was 0.601–0.608 ms
before and 0.607–0.608 ms after. The lease reported a desktop process.
A separate replay fixed warm-up at 180 frames on each build and used the
corrected byte counter on both. All 450 per-frame upload totals matched
(10,069,888 bytes in total). The measured copy savings apply to the larger
replacement in the work check; this route had identical upload traffic.

### Compact vertices on the valley

`valley_route --compact` uploads every mesh in compact vertices: the cluster meshes and the LOD
paths' meshes alike, with a quantum of 1/128 m, since a chunk's height spans up to about 450 m.
The `source` path keeps a full-vertex copy as the image reference, so the error below includes
the quantization. Run: RTX 3060 Ti, 2026-12-07, 3 repeats of the 1 800-frame route.

**10M source triangles**, full vertices (the table above) against compact:

| Path | GPU ms p50, full → compact | Off p95, full → compact | Pops p99 (compact) | Holes px (compact) | Resident MB, full → compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `source` | 1.72 | 0 % | 0 % | 0 | 539 (the reference) |
| `lod` | 0.92 → 0.87 | 11.31 → 11.30 % | 6.43 % | 7 | 115 → 52 |
| `lod-fine` | 1.27 → 1.18 | 2.34 → 2.37 % | 1.77 % | 5 | 263 → 120 |
| `cut-1px-gpu` | 1.08 → 1.03 | 2.35 → 2.40 % | 1.55 % | 3 | 539 → 297 |
| `cut-4px-gpu` | 0.77 → 0.76 | 12.53 → 12.54 % | 6.67 % | 3 | 539 → 297 |

- **Error:** the quantization costs at most 0.05 points of image error and draws the same
  triangles. Holes stay at the count's noise: single pixels at a few of 1 800 frames, as with
  full vertices.
- **GPU:** 1 to 7 % cheaper, from the narrower vertex fetch. CPU is unchanged (0.35 to 0.6 ms at
  the median).
- **Equal quality, unchanged:** the 1 px cut costs 1.03 ms against `lod-fine`'s 1.18 at 2.4 %
  off, and the 4 px cut 0.76 against `lod`'s 0.87 at about 12 %.
- **Residency:** the cut's hierarchy shrinks from 539 to 297 MB. Of that, 216 MB are its 32-bit
  indices, now the larger share; the vertices are 81 MB. `lod-fine` holds 120 MB at the same
  error, `lod` 52 MB.
- **Loading:** a chunk uploads in about half the time (the 64 chunks load in 7.7 s against
  16.6 s with full vertices).

**100M source triangles** (884 cells a chunk), compact, `--no-full-reference`:
- Its full-vertex source does not fit beside anything else on this GPU. Here `source` draws the
  compact hierarchies with virtual geometry off, and the error is measured against that.
- No LOD path ran: its meshes would not fit either.

| Path | CPU ms p50 / p95 | GPU ms p50 / p95 | Triangles main / shadow (p50) | Draws main / shadow | Off p95 | Pops p99 | Holes px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source` (compact) | 0.33 / 0.51 | 10.57 / 14.78 | 48.5 M / 40.6 M | 31 / 26 | 0 % | 0 % | 0 |
| `cut-1px-gpu` | 0.70 / 1.08 | 3.18 / 3.89 | 8.8 M / 4.8 M | 3 119 / 1 652 | 9.64 % | 7.09 % | 2 |
| `cut-4px-gpu` | 0.60 / 0.91 | 1.89 / 2.18 | 2.0 M / 3.0 M | 820 / 1 154 | 20.99 % | 14.83 % | 10 |

- **It fits:**
  - Every level of all 64 chunks is resident: 1.4 M clusters and 185 M triangles in 3.0 GB of
    cluster meshes.
  - With full vertices that would be 5.4 GB, and worldgen's own 100M reference holds 3.0 GB of
    source alone.
  - The device used 5.2 of its 8 GB, other processes included.
- **GPU:** the 1 px cut costs 3.2 ms against the source's 10.6 ms, a third, and the 4 px cut
  1.9 ms. Worldgen's own conventional LOD measured 4.8 ms at 100M (its viewer and shading, so
  that is no equal comparison).
- **Error:** larger than at 10M. At 0.27 m between vertices, the source's sub-pixel ledges and
  rubble shade differently from any simplification of them. So the share of pixels off the
  source grows with density for every reduction: 9.6 % at 1 px. Worldgen's LOD measured 4.3 %
  against its full-vertex reference with its own shading and fog. No equal-quality LOD
  comparison was possible at this tier.
- **Loading:**
  - Generation dominates: worldgen's 884-cell chunk takes 3.8 s at the median on a loaded
    machine.
  - `from_grid` takes 0.9 s and the upload 0.4 s.
  - 91 s for the 64 chunks on 4 threads.
- **Memory:** the process peaked at 7.0 GB, above this machine's 6 GB a run. Every
  `write_buffer` of the load stayed staged on the CPU until the first frame's submit.
  - `valley_route` now submits (and polls) after each chunk's upload.
  - A `--quick` re-run of the same tier peaked at 1.17 GB and loaded in 35 s, with the same
    cut: 8.8 M triangles, 9.6 % off.
  - A consumer streaming large hierarchies should do the same: submit between uploads.

### 16-bit indices on the valley

After compact vertices the 32-bit indices were most of a hierarchy's bytes (216 of 297 MB at
10M).
- `valley_route --compact --split auto` splits each chunk's grid into the fewest tiles whose
  meshes fit 16-bit indices: 2 × 2 tiles of 140 cells at 10M, 4 × 4 of 221 at 100M. Each tile
  is its own `from_grid` hierarchy and its own instance.
- The LOD paths' meshes take 16-bit indices where they fit too: the half and quarter bands at
  10M.
- Same machine, route and repeats; the source's 1.71 ms matches the runs above, so the times
  compare.

**10M** (compact, 16-bit indices against compact with 32-bit, above):

| Path | GPU ms p50 | CPU ms p50 / p95 | Draws main / shadow | Off p95 | Holes px | Resident MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lod-fine` | 1.18 → 1.19 | 0.17 / 0.29 | 31 / 26 | 2.37 % | 5 | 120 → 111 |
| `cut-1px-gpu` | 1.03 → 1.12 | 0.53 / 0.99 | 576 / 244 | 2.40 % | 3 | 297 → 189 |
| `cut-4px-gpu` | 0.76 → 0.79 | 0.50 / 0.54 | 256 / 211 | 12.54 → 13.14 % | 4 | 297 → 189 |

**100M** (compact, `--no-full-reference`, 16-bit indices against 32-bit):

| Path | GPU ms p50 | CPU ms p50 / p95 | Triangles main / shadow (p50) | Draws main / shadow | Off p95 | Holes px | Resident GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source` | 10.57 → 8.86 | 0.43 / 0.78 | 44.2 M / 14.6 M | 452 / 149 | — | 0 | 3.02 → 1.91 |
| `cut-1px-gpu` | 3.18 → 4.23 | 1.75 / 3.84 | 8.7 M / 4.8 M | 3 239 / 1 661 | 9.67 % | 2 | 3.02 → 1.91 |
| `cut-4px-gpu` | 1.89 → 2.56 | 1.85 / 3.48 | 2.1 M / 2.9 M | 1 039 / 1 195 | 21.84 % | 10 | 3.02 → 1.91 |

- **Bytes:**
  - The hierarchies shrink by 36 to 37 %: 297 → 189 MB at 10M, 3.02 → 1.91 GB at 100M.
    Together with compact vertices that is 65 % less than full vertices (539 MB and 5.4 GB).
  - Worldgen's 100M scene with every level resident now takes less than its own source with
    36-byte vertices (3.0 GB).
- **Same cut:**
  - The 1 px cut draws the same triangles at the same error, and tiles meet without cracks
    (holes stay at the count's noise).
  - The 4 px cut changes slightly (12.5 → 13.1 % at 10M), because a tile's root is coarser
    than a chunk's level above it would be.
- **Cost of the split:** the narrow indices are free on their own; the split's extra instances
  are not.
  - 10M: 256 instances instead of 64. The cuts cost 0.03 to 0.09 ms more GPU and the CPU is
    unchanged. The 1 px cut stays below `lod-fine` (1.12 against 1.19 ms at 2.4 % off).
  - 100M: 1 024 instances instead of 64. The cuts cost 0.7 to 1.1 ms more GPU and about 1 ms
    more CPU. The cause is not isolated. The compute pass tests every group and cluster of
    every instance either way, but `prepare` writes a row per instance and the draws grow by
    a few percent.
  - The source gains from the split: per-tile culling submits fewer shadow triangles (14.6
    against 40.6 M).
- **Trade at 100M:** 1.1 GB less for about 1 ms more of GPU and of CPU a frame. At 10M it is
  108 MB for under 0.1 ms. A consumer picks its tile size by its memory budget. Cluster-local
  indices with one base vertex per cluster would give the narrow indices without the split,
  and need per-cluster bases in every draw path.
- **Load and memory:**
  - 100M loaded in 19 s, with generation at 0.76 s a chunk on an idle machine.
  - The process peaked at 1.4 GB.

## Not done yet (next slices)

- Worldgen's own viewer drawing the valley through the cut (worldgen#76's slice, on
  `from_grid`).
- Per-cluster base vertices, for 16-bit (or 8-bit) indices without splitting meshes into tiles
  (the split costs about 1 ms of GPU and CPU at 100M, above). Engine-side paging only if a
  scene shows residency that streaming whole units cannot follow.
- The GPU-selected cut on an integrated GPU, and with many instances of cluster meshes: the
  pass tests every group and cluster of every instance (no walk prunes them), and reserves a
  draw per cluster of each instance's largest cut and view.
- A GPU-selected cut in the browser: without a counted multi-draw it would need the selected
  indices compacted into one index buffer per view.
