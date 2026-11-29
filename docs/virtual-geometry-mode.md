# Opt-in virtual geometry mode (#165)

An experiment beside the conventional path, which stays the default and is unchanged. It is
not an adoption: [ADR 0001](adr/0001-virtual-geometry-evaluation.md) still holds for the games
(conventional LODs, no migration). Worldgen is to be the showcase consumer, once its dense
geological valley (worldgen#76, after worldgen#62 and #63) exists. This first slice is
render-engine's side alone, measured on a synthetic terrain.

## API

- `World::add_cluster_mesh(&ClusterMeshData) -> Result<MeshId, ClusterError>`: a mesh with its
  cluster hierarchy (`render_engine::virtual_geometry`). The consumer, or its asset pipeline,
  builds the hierarchy; the engine checks it and draws it (D7). The hierarchy is a DAG in
  Nanite's and meshoptimizer's `clusterlod` form. Each `Cluster` has an index range, a
  simplification `group`, its group's `lod` (`LodBounds`: mesh-local sphere and geometric
  error, 0 for source clusters) and the `parent` group's (`None` at a root). The source clusters
  take the start of the index buffer.
- The engine checks:
  - ranges are whole triangles inside the indices;
  - siblings agree on `lod` and `parent`;
  - no parent is more exact than its children;
  - the source clusters cover `0..n` without gaps.

  It cannot check what keeps a cut crack-free: each group's outer border unchanged through its
  simplification.
- `Viewport::set_virtual_geometry(VirtualGeometry::Cut { pixels })`, default
  `VirtualGeometry::Off`. Off, a cluster mesh is an ordinary mesh of its source clusters (the
  conventional path, the same image). With a cut, each frame and instance draws the clusters
  whose group error, projected from the camera, is within `pixels` and whose parent group's is
  not (with the instance's largest axis scale, measured to the bounds' sphere).
- Instances of cluster meshes are ordinary `Instance`s, listed or retained, mixed with any
  other mesh. The cut's clusters become instanced draws over their index ranges, through the
  existing pipelines, materials, shadows and post-processing.
- Every view draws the camera's cut, and the instance's box culls it per view. So the shadows
  match the drawn geometry, and casters off the camera still cast.
- `PrepareWork::virtual_clusters`, `virtual_triangles` and `virtual_source_triangles` count the
  cut.

Not with virtual geometry: blended materials and instances with a shadow proxy
(`ShadowCasting::proxies`), which draw their source. Under `Culling::GpuIndirect` the cut is
culled on the CPU.

## Evidence

`tests/virtual_geometry.rs`:

- Off draws the source as an ordinary mesh; a zero budget picks every source cluster, with the
  same image bit for bit.
- Farther views draw fewer triangles.
- A 128 m terrain seen obliquely, at budgets of 0.25 to 8 px: six cuts that mix levels, from
  208 down to 28 clusters, without a single crack pixel against the source frame.
- Listed and retained instances give the same frame, beside an ordinary mesh.
- An inconsistent hierarchy is refused.

`examples/virtual_geometry.rs` (`cargo run --release --example virtual_geometry`):

- The terrain: `examples/virtual_geometry/heightfield.rs`, a quadtree DAG over a 1024 × 1024
  quad heightfield, 2.1 M source triangles over 512 m, heights scaled to 0–60 m. It is
  crack-free by construction: node borders stay at the source resolution.
- 21 845 clusters and 3.8 M triangles over all levels; built in 0.37 s, uploaded in 70 ms.
- 1280×720, a shadowed sun (four cascades), RTX 3060 Ti, 2026-11-29, medians over 120 frames.
- Image error is measured against the source frame.

| view | mode | GPU ms | `prepare` ms | clusters | main triangles | shadow triangles | draws (main / shadow) | mean diff (of 255) | pixels > 8/255 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overview | source | 1.83 | 0.04 | — | 2.10 M | 4.19 M | 1 / 2 | — | — |
| overview | 1 px | 0.62 | 0.82 | 1 168 | 0.40 M | 0.79 M | 1 168 / 2 336 | 0.33 | 0.12 % |
| overview | 4 px | 0.42 | 0.69 | 460 | 0.19 M | 0.37 M | 460 / 920 | 0.67 | 0.78 % |
| across | source | 1.59 | 0.05 | — | 2.10 M | 8.39 M | 1 / 4 | — | — |
| across | 1 px | 1.27 | 1.43 | 4 324 | 0.92 M | 3.70 M | 4 324 / 17 296 | 0.08 | 0.07 % |
| across | 4 px | 0.71 | 0.93 | 1 660 | 0.43 M | 1.70 M | 1 660 / 6 640 | 0.21 | 0.25 % |
| close | source | 1.23 | 0.04 | — | 2.10 M | 8.39 M | 1 / 4 | — | — |
| close | 1 px | 1.64 | 1.38 | 7 144 | 1.37 M | 5.50 M | 7 144 / 28 576 | 0.00 | 0.00 % |
| close | 4 px | 0.93 | 0.93 | 2 812 | 0.67 M | 2.68 M | 2 812 / 11 248 | 0.01 | 0.00 % |

The 2 px runs lie between. What this shows:

- Where the cut drops most triangles (far and oblique views) the GPU time falls by up to 4×, at
  image differences under 1 % of pixels.
- Close up at 1 px, the cut is slower than the source, though it draws fewer triangles.
- What it costs, as ADR 0001 found for the earlier candidate:
  - CPU selection over every cluster each frame (0.7–1.4 ms of `prepare`, against 0.04 ms);
  - a draw per selected cluster in every view, the four cascades included (up to 28 576 shadow
    draws).

## Not done yet (next slices)

- The Worldgen valley as the workload (worldgen#76) and the conventional-LOD comparison on it.
  This slice compares against the full source only; there is no conventional LOD of the
  synthetic terrain.
- Per-cluster culling in each view (today a view culls the instance and draws the whole cut,
  which is what multiplies the shadow triangles).
- Fewer draws: merging a mesh's selected clusters into one draw, or GPU-driven submission (the
  #71 path).
- Selection that walks the hierarchy instead of every cluster.
- Streaming and paging, residency counters, and the browser (WebGPU) side.
