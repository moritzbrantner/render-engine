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
- An oblique view draws less than the cut, in fewer draws than clusters, and the walk tests
  fewer than a quarter of the clusters.

`examples/virtual_geometry.rs` (`cargo run --release --example virtual_geometry`):

- The terrain: `examples/virtual_geometry/heightfield.rs`, a quadtree DAG over a 1024 × 1024
  quad heightfield, 2.1 M source triangles over 512 m, heights scaled to 0–60 m. It is
  crack-free by construction: node borders stay at the source resolution.
- 21 845 clusters and 3.8 M triangles over all levels; built in 0.37 s, uploaded in 70 ms.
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

## Not done yet (next slices)

- The Worldgen valley as the workload (worldgen#76) and the conventional-LOD comparison on it.
  These slices compare against the full source only; there is no conventional LOD of the
  synthetic terrain.
- GPU selection and culling of the cut (both run on the CPU, through the tree of groups).
- GPU-driven submission (the #71 path) for many instances of cluster meshes.
- Streaming and paging, residency counters, and the browser (WebGPU) side.
