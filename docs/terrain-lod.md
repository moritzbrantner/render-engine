# Heightfield LOD benchmark (#216)

Does a specialised heightfield LOD, a geometry clipmap, pay off for the owner's landscapes
against what exists: mmorpg's 128 m terrain tiles and the opt-in virtual geometry cut (#165)?
Evidence, not a gate, and no engine change: the clipmap and the tiles are ordinary meshes the
consumer side builds and edits through the public `World` API, the cut is the engine's. The
default path is untouched.

**Recommendation: drop the clipmap; keep the tiles for mmorpg; keep the cut as the opt-in for
dense terrain.**

- The clipmap is never crack-prone (0 holes, like the others), but where it draws fewer
  triangles it does so by drawing far less of the terrain: 2 to 20 % of the pixels off the
  source on the synthetic terrain and 10 to 31 % on the geological valley at 128 cells a level,
  6 to 20 % at 256 on the valley, against 0.00 to 1.34 % for the 1 px cut. On top it costs
  0.6 to 6.7 ms of CPU a frame at the median (p95 up to 50 ms) and 0.6 to 5.6 MB of uploads a
  frame, and its GPU time is the least stable of all paths across repeats.
- At Greyhaven's real density (4 m samples, 248 k source triangles) the source, the tiles and
  the cut all cost 0.19 to 0.35 ms of GPU (the clipmaps the same when steady), and the tiles
  look like the source (≤ 0.51 % of pixels off, no holes, 5 KB of uploads a frame): nothing to
  win, so no change for the game (ADR 0001 stands).
- On the two dense terrains (2.1 M source triangles) `cut-1px-gpu` costs a third to a half of
  the source's GPU time (0.40 to 0.74 against 1.15 to 1.67 ms) and 0.16 to 0.31 ms of CPU,
  without uploads. On the valley's terraced walls it draws by far the most faithful reduced
  image: within 0.42 % of the source, where the tiles' stride-2 far level is off by 1.2 to
  7.8 %. On the smooth synthetic terrain the tiles are slightly closer to the source (0.00 to
  0.47 % against 0.07 to 1.34 %) at 0.8 to 0.9 ms of GPU against the cut's 0.53 to 0.69. That
  supports #165's opt-in for worldgen's valley, not an adoption for the games.

A GPU-resident clipmap (levels moved and blended in a vertex shader from a height texture)
would remove the CPU and upload columns, which here are this CPU emulation's. It would not
change the image error at a given level size, and it needs an engine vertex path. This data
gives no reason to build one: it was not built or measured.

## Harness

`cargo run --release --example terrain_lod` (`examples/terrain_lod.rs`; paths in
`examples/terrain_lod/`). Per terrain it writes `summary.json`, `frames.csv` (every timed frame)
and per trajectory stills and two 2 × 2 videos (`main.mp4`: source, tiles, `clipmap-128`,
`cut-1px`; `variants.mp4`: source, `clipmap-128-snap`, `clipmap-256`, `cut-1px-gpu`; each in
reading order), and prints one JSON line per path. `--terrain`, `--trajectory`, `--repeats`,
`--quick` and `--out` narrow a run; a full run of one terrain takes about 30 minutes.

Every path draws the same samples with one material (the virtual geometry example's grey
rock) and the source normals at every level, under one sun with its default cascaded shadows,
low (about 25°) and raking so that relief and its LOD error show, at 1280 × 720, listed as
instances every frame, along the same pinned camera trajectories:

| Trajectory | Frames | Camera |
| --- | --- | --- |
| `traverse` | 1 200 | 3 m above the ground (smoothed), along an S-curve across the terrain, looking 40 m ahead and down: the long traversal |
| `cliff` | 360 | a strafe along the contour of the steepest slope, at its foot, looking up at it |
| `rise` | 360 | from 2 m above the ground to about 1.1 × the terrain's half-width, drifting, looking across |

### Terrains

| Terrain | Samples | Source triangles | Character | Source |
| --- | --- | --- | --- | --- |
| `greyhaven` | 353², 4 m (1 408 m) | 247 808 | −33 to 447 m: Delving Heights and its slopes | a crop of mmorpg's geography fixture (mmorpg#1393), committed as `tests/fixtures/terrain_lod/delving-heights.png` (16-bit, cm); provenance, fingerprint and content revision in its `.json` |
| `synthetic` | 1 025², 0.5 m (512 m) | 2 097 152 | 0 to 60 m of rolling relief | `examples/virtual_geometry/heightfield.rs`, heights × 5 (as that example scales its instance) |
| `valley` | 1 025², 0.9375 m (960 m) | 2 097 152 | carved valley: terraced cliffs, tilted strata, gullies, scree, a river floor | worldgen's geological valley (worldgen#84, `TerrainSurface::geological_valley`, seed `"geological valley"`) through `worldgen-core`, a dev-dependency followed by branch (locked at 07807c8); about its `10m` tier's density |

The valley is its final heightfield only: the visual detail mesh's ledges and overhangs
(`generate_valley_detail`) are no heightfield, so no path here can draw them. The Greyhaven
crop is the zone's own 4 m terrain, the samples the game's tiles draw.

### Paths

| Path | What |
| --- | --- |
| `source` | every sample: the cluster mesh drawn whole (`VirtualGeometry::Off`), the image reference |
| `tiles` | mmorpg's terrain tiles ported onto the samples (`terrain_lod/tiles.rs`, from mmorpg's `crates/mmorpg-presentation/src/tiles.rs`): 128 m tiles, a near level at every sample within 160 m (kept to 176 m), built two a frame within 208 m, evicted beyond 256 m; a far level at every second sample, always resident, merged into 2 × 2 and 4 × 4 chunks; skirts as deep as the far edge strays plus 0.5 m |
| `clipmap-128`, `clipmap-256` | the experiment (`terrain_lod/clipmap.rs`): nested regular grids of 128 or 256 cells a side round the camera, level L every 2^L samples, snapped to 2^(L+1); levels finer than the camera's height dropped; 4 × 4 blocks a level, each a fixed vertex grid, so a move uploads positions and normals alone; borders take the coarser level's heights (crack-free without skirts); morphing over the outer eighth of each level |
| `clipmap-128-snap` | the same without morphing: what the morph changes in popping |
| `cut-1px`, `cut-1px-gpu` | the cluster hierarchy of the samples (`ClusterMeshData::from_grid` through `virtual_geometry/heightfield.rs`'s `build_grid`; the results were measured with that example's earlier builder) at a 1 px cut, selected in `prepare` or by the compute pass (`CutSelection::Gpu`, #195) |
| `clipmap-128-unstitched` | control, quality only: borders left at their own heights, which must crack |

Mismatches with the game's tiles, kept so every path draws the same surface: one material and
the source normals on every level (the game textures its near level, bakes vertex colours into
its far level, draws rocks separately and takes stride-2 normals); no terrain holes; every far
tile and chunk uploaded up front (the game uploads a draw when first drawn). On the synthetic
terrain and the valley the tiles keep the game's metres, so a near tile holds up to 66 049
vertices (at the game's 4 m, 1 089).

### Measures

- **Holes** (seams and cracks): background pixels that the path's terrain encloses
  (4-connected, touching no edge of the frame) where the source frame has terrain. A crack or
  seam opens such an island inside the surface; a silhouette the LOD lowered stays joined to
  the open sky and does not count. A crack that runs out to the silhouette joins the sky too,
  so the count is a lower bound. The control shows it finds cracks: 5 667 to 181 422 pixels
  on every terrain's traversal, in up to 1 070 of its 1 200 frames (the stitched paths: 0 to
  4 pixels in all).
- **Image error** (Off): the share of pixels off the source frame by more than 8/255 in a
  channel, per frame; p95 over the trajectory.
- **Pops**: the share of pixels whose difference from the source frame changed by more than
  16/255 since the previous frame; p99 over the trajectory. Camera motion moves the error too,
  so this compares paths, it is no absolute popping score; the source's own is zero.
- **CPU**: per frame, the path's LOD update (meshes built, edited and uploaded), `prepare` and
  `encode` with `finish`; p50 and p95 over every frame of all three repeats.
- **GPU**: the passes' timestamps per frame (shadow cascades, lit, tone map, blit), frames
  submitted back to back and read every 16.
- **Bytes**: uploaded per frame (the world's `upload_bytes`, averaged over the trajectory) and
  the mesh bytes resident at most (bytes a vertex and 4 an index, as the engine stores them: 64
  in the runs below, 68 since the wind weights of #312; the cluster mesh with every level and its
  cut tables).
- **Draws and triangles**: submitted to the main view and summed over the shadow views
  (`PrepareWork`; the GPU cut's from its readback). Reported, never the verdict (#216).

## Results

RTX 3060 Ti, Vulkan, driver 595.99.02, 2026-12-06, render-engine c899139 plus this change.
Each cell is traverse / cliff / rise; holes are summed over the three.

| Terrain | Path | GPU ms p50 | CPU ms p50 | CPU ms p95 | Off p95 | Pops p99 | Upload KB/frame | Resident MB | Holes px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greyhaven | `source` | 0.32 / 0.29 / 0.35 | 0.27 / 0.15 / 0.20 | 0.44 / 0.27 / 0.29 | 0.00 / 0.00 / 0.00 % | 0.00 / 0.00 / 0.00 % | 0 / 0 / 0 | 13 | 0 |
| greyhaven | `tiles` | 0.25 / 0.27 / 0.19 | 0.27 / 0.16 / 0.14 | 0.42 / 0.26 / 0.24 | 0.33 / 0.03 / 0.51 % | 0.06 / 0.03 / 0.04 % | 5 / 4 / 0 | 16 | 0 |
| greyhaven | `clipmap-128` | 1.01 / 0.26 / 0.17 | 1.21 / 0.76 / 0.58 | 3.34 / 2.03 / 0.96 | 0.54 / 0.04 / 0.64 % | 0.12 / 0.04 / 0.11 % | 903 / 885 / 601 | 4 | 0 |
| greyhaven | `clipmap-256` | 1.24 / 0.27 / 0.20 | 2.00 / 1.10 / 1.06 | 8.78 / 3.18 / 1.42 | 0.11 / 0.01 / 0.26 % | 0.04 / 0.01 / 0.05 % | 2173 / 2089 / 1615 | 10 | 0 |
| greyhaven | `cut-1px` | 0.24 / 0.26 / 0.21 | 0.18 / 0.19 / 0.19 | 0.21 / 0.29 / 0.26 | 0.01 / 0.01 / 0.00 % | 0.01 / 0.01 / 0.00 % | 0 / 0 / 0 | 13 | 0 |
| greyhaven | `cut-1px-gpu` | 0.28 / 0.29 / 0.25 | 0.16 / 0.24 / 0.16 | 0.18 / 0.32 / 0.27 | 0.01 / 0.01 / 0.00 % | 0.01 / 0.01 / 0.00 % | 0 / 0 / 0 | 13 | 0 |
| synthetic | `source` | 1.35 / 1.32 / 1.67 | 0.23 / 0.27 / 0.16 | 0.39 / 0.57 / 0.33 | 0.00 / 0.00 / 0.00 % | 0.00 / 0.00 / 0.00 % | 0 / 0 / 0 | 114 | 0 |
| synthetic | `tiles` | 0.84 / 0.81 / 0.86 | 0.24 / 0.28 / 0.16 | 0.38 / 0.71 / 0.27 | 0.14 / 0.00 / 0.47 % | 0.04 / 0.00 / 0.09 % | 45 / 50 / 0 | 170 | 0 |
| synthetic | `clipmap-128` | 0.40 / 0.78 / 0.22 | 2.38 / 2.45 / 0.56 | 4.07 / 6.21 / 1.51 | 3.62 / 2.18 / 20.11 % | 0.63 / 0.82 / 1.02 % | 1810 / 1287 / 752 | 6 | 0 |
| synthetic | `clipmap-256` | 2.33 / 1.21 / 0.33 | 6.68 / 4.83 / 1.44 | 50.10 / 47.28 / 4.26 | 1.50 / 0.47 / 10.85 % | 0.27 / 0.40 / 0.52 % | 5590 / 3793 / 2584 | 18 | 0 |
| synthetic | `cut-1px` | 0.60 / 0.62 / 0.48 | 1.13 / 0.77 / 0.66 | 1.26 / 1.22 / 0.82 | 0.28 / 0.07 / 1.34 % | 0.07 / 0.02 / 0.19 % | 0 / 0 / 0 | 114 | 0 |
| synthetic | `cut-1px-gpu` | 0.64 / 0.69 / 0.53 | 0.26 / 0.31 / 0.16 | 0.38 / 0.54 / 0.21 | 0.28 / 0.07 / 1.34 % | 0.07 / 0.02 / 0.19 % | 0 / 0 / 0 | 114 | 0 |
| valley | `source` | 1.19 / 1.15 / 1.55 | 0.16 / 0.30 / 0.19 | 0.30 / 0.73 / 0.33 | 0.00 / 0.00 / 0.00 % | 0.00 / 0.00 / 0.00 % | 0 / 0 / 0 | 114 | 0 |
| valley | `tiles` | 0.59 / 0.51 / 0.60 | 0.18 / 0.31 / 0.19 | 0.35 / 0.61 / 0.34 | 4.92 / 1.22 / 7.79 % | 3.80 / 1.26 / 4.39 % | 43 / 37 / 0 | 116 | 4 |
| valley | `clipmap-128` | 0.38 / 0.32 / 0.24 | 1.76 / 2.58 / 0.73 | 3.53 / 6.83 / 1.68 | 20.27 / 10.71 / 30.83 % | 9.15 / 8.38 / 9.53 % | 1810 / 1570 / 822 | 6 | 1 |
| valley | `clipmap-256` | 1.43 / 0.34 / 0.37 | 5.75 / 4.11 / 1.94 | 32.10 / 6.19 / 4.71 | 12.01 / 6.37 / 19.68 % | 6.64 / 5.72 / 7.31 % | 5590 / 4710 / 2769 | 18 | 3 |
| valley | `cut-1px` | 0.70 / 0.32 / 0.70 | 3.05 / 1.86 / 1.89 | 4.89 / 2.19 / 2.11 | 0.00 / 0.42 / 0.42 % | 0.00 / 0.41 / 0.23 % | 0 / 0 / 0 | 114 | 0 |
| valley | `cut-1px-gpu` | 0.62 / 0.40 / 0.74 | 0.31 / 0.20 / 0.18 | 0.50 / 0.33 / 0.28 | 0.00 / 0.42 / 0.42 % | 0.00 / 0.41 / 0.23 % | 0 / 0 / 0 | 114 | 0 |

![valley, rise: source, tiles / clipmap-128, cut-1px](benchmarks/terrain-lod/valley-rise.jpg)

*Valley, rise, frame 180: source (top left), tiles (top right), `clipmap-128` (bottom left),
`cut-1px` (bottom right). The clipmap blurs the strata into lumps; the tiles thin them out far
away; the cut keeps them.* More in [`benchmarks/terrain-lod/`](benchmarks/terrain-lod/):
the same grid on each terrain's traversal and rise, and the control's holes marked red
(`valley-cliff-control-holes.jpg`).

What the numbers say, beyond the recommendation:

- **Seams.** No stitched path cracks: tiles, clipmap and cut all count 0 holes on Greyhaven and
  the synthetic terrain and 0 to 4 pixels over 1 920 valley frames (single pixels at a few
  frames, at the noise of the count). The clipmap's border stitching works; it is simply no
  advantage, since the tiles' skirts and the cut's locked group borders work too.
- **Popping.** The morph does not pay: `clipmap-128` pops as much as `clipmap-128-snap` or more
  (its blend moves the surface every frame) and uploads more. The cut pops least on Greyhaven
  (0.00 to 0.01 %) and the valley (0.00 to 0.41 %, the tiles 1.3 to 4.4 %, where near tiles
  swap in over strata the far level lost); on the synthetic terrain the tiles pop a little less
  (0.00 to 0.09 % against 0.02 to 0.19 %).
- **CPU.** The source, tiles and `cut-1px-gpu` stay at 0.14 to 0.31 ms. The CPU-selected cut
  costs 0.66 to 1.13 ms on the synthetic terrain and 1.86 to 3.05 ms on the valley, whose
  rugged walls keep the walk deep: the GPU selection removes that for −0.08 to +0.08 ms of GPU
  time. The clipmap's update is 0.4 to 6.3 ms at the median and spikes to 50 ms when several
  levels move at once (256 cells, fast traversal).
- **GPU.** On the dense terrains the tiles cost 0.51 to 0.86 ms, the cut 0.32 to 0.74 ms and
  the source 1.15 to 1.67 ms. The clipmap's 128-cell levels are the cheapest when steady (0.22
  to 0.40 ms), but its GPU time jumps between repeats of the same trajectory (synthetic cliff
  0.39, 0.78, 0.88 ms; valley traverse at 256 cells 1.06, 1.18, 3.18 ms) where the source,
  tiles and GPU-selected cut repeat within 0.1 ms; it goes with its per-frame uploads, but the
  cause is not isolated.
- **Bytes.** The clipmap is the smallest resident (4 to 18 MB against 13 to 170 MB), the
  residency a GPU clipmap would also have. The cut keeps every level of its hierarchy resident
  (114 MB for 2.1 M source triangles; no streaming yet) and uploads nothing per frame; the
  tiles, with near tiles at these fine spacings, hold 107 to 170 MB.

### Spread

Each path ran three times along each trajectory on a machine shared with other agents' builds,
tests and GPU runs (an oracle GPU-time run and a water timing run were queued that afternoon);
which outlier any of them caused is not known. The per-repeat medians are in the full tables.
The source, tiles and GPU-selected cut repeat within 0.1 ms; the outliers are `cut-1px` on the
valley traverse (0.65, 1.08, 1.95 ms) and the clipmaps, Greyhaven's traverse among them
(`clipmap-128` 0.44, 1.04, 1.05 ms; `clipmap-256` 1.42, 1.35, 0.26 ms). No verdict here rests on
a difference smaller than the spread.

## Fallback

Every path runs unchanged on a software adapter and draws the same images; nothing needs a
capability the conventional path lacks except `cut-1px-gpu` (`MULTI_DRAW_INDIRECT_COUNT`;
without it `set_cut_selection` fails and the harness skips that path, as the engine keeps the
CPU selection). On llvmpipe (`WGPU_FORCE_FALLBACK_ADAPTER=1`, Mesa 26.2, `--quick --terrain
greyhaven --trajectory rise`, one repeat, 90 frames, beside a compile, so indicative only) the
quality columns match the RTX run (0 holes, the control 2 667 pixels) and the cost order turns
over, since rasterising dominates there: GPU p50 `clipmap-128` 86 ms, `tiles` 199 ms, `clipmap-256`
207 ms, `source` 390 ms, `cut-1px` 545 ms, `cut-1px-gpu` 1 151 ms. On a software rasteriser the
fewest triangles win and the cut's many small draws and compute pass cost most; that is the
lavapipe CI's concern, not a game's.

## Parity limits

- One material, no textures, no water or vegetation: the terrain alone. The game's water and
  vegetation workloads are outside every path alike.
- The clipmap is a CPU emulation of a GPU technique; its CPU and upload columns are this
  emulation's (see the recommendation).
- The tiles are matched to the game's policy in metres, not in sample counts: on the 0.5 m and
  0.94 m terrains their near level is far denser than the game's.
- One discrete desktop GPU, native Vulkan; no browser, integrated or mobile GPU (ADR 0001's
  hardware notes stand).
- Image error and pops are pixel shares against the source frame, not a perceptual metric.

## Full results

Per terrain and trajectory: CPU and GPU milliseconds (p50 / p95 over all frames of all
repeats; the GPU p50 of each repeat), main and shadow triangles and draws (p50), holes (pixels,
frames with any), image error (p95), pops (p99 / max), uploads (KB per frame, the largest
frame in brackets) and resident megabytes (most). The summaries are
[`benchmarks/terrain-lod/{greyhaven,synthetic,valley}.json`](benchmarks/terrain-lod/); the
frames, stills and videos are in `artifacts-r216/` on the owner's machine (`<terrain>/frames.csv`,
`<terrain>/<terrain>/<trajectory>/{main,variants}.mp4`, `middle.*.png`, `worst-pop.*.png`,
`worst-holes.*.png`).

**greyhaven / traverse** (1200 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.27 / 0.44 | 0.00 / 0.00 | 0.32 / 0.40 | 0.35, 0.31, 0.31 | 248 k / 991 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 13.3 |
| `tiles` | 0.27 / 0.42 | 0.01 / 0.06 | 0.25 / 0.30 | 0.24, 0.27, 0.24 | 51 k / 85 k | 12 / 30 | 0 (0) | 0.33 % | 0.06 / 0.17 % | 5 (235) | 15.7 |
| `clipmap-128` | 1.21 / 3.34 | 0.81 / 2.58 | 1.01 / 1.15 | 0.44, 1.04, 1.05 | 25 k / 63 k | 17 / 42 | 0 (0) | 0.54 % | 0.12 / 0.13 % | 903 (2190) | 4.0 |
| `clipmap-128-snap` | 0.38 / 2.51 | 0.00 / 1.95 | 0.60 / 1.03 | 0.41, 0.60, 0.65 | 25 k / 63 k | 17 / 42 | 0 (0) | 0.53 % | 0.08 / 0.09 % | 379 (1948) | 4.0 |
| `clipmap-256` | 2.00 / 8.78 | 1.59 / 7.51 | 1.24 / 2.43 | 1.42, 1.35, 0.26 | 73 k / 161 k | 12 / 27 | 0 (0) | 0.11 % | 0.04 / 0.04 % | 2173 (5709) | 10.3 |
| `cut-1px` | 0.18 / 0.21 | 0.00 / 0.00 | 0.24 / 0.26 | 0.24, 0.24, 0.24 | 40 k / 101 k | 9 / 33 | 0 (0) | 0.01 % | 0.01 / 0.01 % | 0 (0) | 13.3 |
| `cut-1px-gpu` | 0.16 / 0.18 | 0.00 / 0.00 | 0.28 / 0.31 | 0.28, 0.28, 0.28 | 40 k / 101 k | 9 / 33 | 0 (0) | 0.01 % | 0.01 / 0.01 % | 0 (0) | 13.3 |
| `clipmap-128-unstitched` | not timed |  |  |  | 25 k / 63 k | 17 / 42 | 5667 (235) | 0.55 % | 0.12 / 0.14 % |  |  |

**greyhaven / cliff** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.15 / 0.27 | 0.00 / 0.00 | 0.29 / 0.30 | 0.29, 0.29, 0.29 | 248 k / 991 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 13.3 |
| `tiles` | 0.16 / 0.26 | 0.00 / 0.01 | 0.27 / 0.28 | 0.27, 0.27, 0.27 | 16 k / 67 k | 8 / 28 | 0 (0) | 0.03 % | 0.03 / 0.03 % | 4 (117) | 15.7 |
| `clipmap-128` | 0.76 / 2.03 | 0.54 / 1.73 | 0.26 / 0.27 | 0.26, 0.26, 0.26 | 14 k / 57 k | 11 / 40 | 0 (0) | 0.04 % | 0.04 / 0.04 % | 885 (1851) | 3.8 |
| `clipmap-128-snap` | 0.18 / 1.38 | 0.00 / 1.15 | 0.26 / 0.27 | 0.26, 0.26, 0.26 | 14 k / 57 k | 11 / 40 | 0 (0) | 0.02 % | 0.02 / 0.02 % | 297 (1779) | 3.8 |
| `clipmap-256` | 1.10 / 3.18 | 0.94 / 2.97 | 0.27 / 0.28 | 0.27, 0.27, 0.27 | 39 k / 143 k | 7 / 26 | 0 (0) | 0.01 % | 0.01 / 0.01 % | 2089 (5649) | 9.8 |
| `cut-1px` | 0.19 / 0.29 | 0.00 / 0.00 | 0.26 / 0.27 | 0.26, 0.26, 0.26 | 22 k / 86 k | 8 / 32 | 0 (0) | 0.01 % | 0.01 / 0.01 % | 0 (0) | 13.3 |
| `cut-1px-gpu` | 0.24 / 0.32 | 0.00 / 0.00 | 0.29 / 0.31 | 0.29, 0.29, 0.29 | 22 k / 86 k | 8 / 34 | 0 (0) | 0.01 % | 0.01 / 0.01 % | 0 (0) | 13.3 |
| `clipmap-128-unstitched` | not timed |  |  |  | 14 k / 57 k | 11 / 40 | 0 (0) | 0.03 % | 0.04 / 0.04 % |  |  |

**greyhaven / rise** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.20 / 0.29 | 0.00 / 0.00 | 0.35 / 1.91 | 0.38, 0.34, 0.34 | 248 k / 991 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 13.3 |
| `tiles` | 0.14 / 0.24 | 0.00 / 0.01 | 0.19 / 0.27 | 0.19, 0.19, 0.19 | 58 k / 40 k | 6 / 6 | 0 (0) | 0.51 % | 0.04 / 0.04 % | 0 (117) | 15.2 |
| `clipmap-128` | 0.58 / 0.96 | 0.44 / 0.67 | 0.17 / 0.24 | 0.17, 0.17, 0.17 | 16 k / 14 k | 10 / 9 | 0 (0) | 0.64 % | 0.11 / 0.25 % | 601 (2088) | 3.7 |
| `clipmap-128-snap` | 0.14 / 0.21 | 0.00 / 0.00 | 0.17 / 0.23 | 0.17, 0.17, 0.17 | 16 k / 14 k | 10 / 9 | 0 (0) | 0.60 % | 0.09 / 0.22 % | 42 (1774) | 3.7 |
| `clipmap-256` | 1.06 / 1.42 | 0.92 / 1.17 | 0.20 / 0.27 | 0.20, 0.20, 0.20 | 64 k / 33 k | 10 / 8 | 0 (0) | 0.26 % | 0.05 / 0.12 % | 1615 (4648) | 9.2 |
| `cut-1px` | 0.19 / 0.26 | 0.00 / 0.00 | 0.21 / 0.27 | 0.21, 0.21, 0.21 | 78 k / 36 k | 19 / 15 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 13.3 |
| `cut-1px-gpu` | 0.16 / 0.27 | 0.00 / 0.00 | 0.25 / 0.31 | 0.25, 0.25, 0.25 | 78 k / 36 k | 19 / 15 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 13.3 |
| `clipmap-128-unstitched` | not timed |  |  |  | 16 k / 14 k | 10 / 9 | 10473 (149) | 0.59 % | 0.12 / 0.23 % |  |  |

**synthetic / traverse** (1200 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.23 / 0.39 | 0.00 / 0.00 | 1.35 / 1.53 | 1.34, 1.35, 1.35 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.24 / 0.38 | 0.00 / 0.00 | 0.84 / 0.95 | 0.83, 0.85, 0.84 | 780 k / 2777 k | 7 / 22 | 0 (0) | 0.14 % | 0.04 / 0.09 % | 45 (5981) | 170.0 |
| `clipmap-128` | 2.38 / 4.07 | 2.07 / 3.49 | 0.40 / 1.02 | 0.38, 0.40, 0.40 | 35 k / 210 k | 24 / 131 | 0 (0) | 3.62 % | 0.63 / 0.67 % | 1810 (2941) | 6.0 |
| `clipmap-128-snap` | 1.72 / 3.12 | 1.43 / 2.72 | 0.41 / 0.82 | 0.53, 0.39, 0.57 | 35 k / 210 k | 24 / 131 | 0 (0) | 3.46 % | 0.56 / 0.59 % | 1273 (2819) | 6.0 |
| `clipmap-256` | 6.68 / 50.10 | 6.31 / 49.23 | 2.33 / 4.49 | 2.28, 2.62, 2.28 | 117 k / 547 k | 20 / 89 | 0 (0) | 1.50 % | 0.27 / 0.29 % | 5590 (9457) | 18.3 |
| `cut-1px` | 1.13 / 1.26 | 0.00 / 0.00 | 0.60 / 0.74 | 0.63, 0.63, 0.57 | 237 k / 780 k | 45 / 156 | 0 (0) | 0.28 % | 0.07 / 0.07 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.26 / 0.38 | 0.00 / 0.00 | 0.64 / 0.69 | 0.64, 0.64, 0.64 | 237 k / 780 k | 51 / 183 | 0 (0) | 0.28 % | 0.07 / 0.07 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 35 k / 210 k | 24 / 131 | 4250 (339) | 3.60 % | 0.69 / 0.77 % |  |  |

**synthetic / cliff** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.27 / 0.57 | 0.00 / 0.00 | 1.32 / 2.15 | 1.33, 1.32, 1.32 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.28 / 0.71 | 0.00 / 0.01 | 0.81 / 0.84 | 0.81, 0.82, 0.81 | 819 k / 2890 k | 6 / 22 | 0 (0) | 0.00 % | 0.00 / 0.01 % | 50 (5981) | 128.2 |
| `clipmap-128` | 2.45 / 6.21 | 2.01 / 5.01 | 0.78 / 0.91 | 0.39, 0.78, 0.88 | 39 k / 210 k | 25 / 127 | 0 (0) | 2.18 % | 0.82 / 0.85 % | 1287 (2128) | 5.5 |
| `clipmap-128-snap` | 2.02 / 4.42 | 1.55 / 2.89 | 0.90 / 1.02 | 0.92, 0.89, 0.90 | 39 k / 210 k | 25 / 127 | 0 (0) | 2.10 % | 0.81 / 0.83 % | 737 (1657) | 5.5 |
| `clipmap-256` | 4.83 / 47.28 | 4.30 / 44.22 | 1.21 / 2.30 | 1.25, 0.52, 1.33 | 126 k / 559 k | 21 / 91 | 0 (0) | 0.47 % | 0.40 / 0.41 % | 3793 (7236) | 16.4 |
| `cut-1px` | 0.77 / 1.22 | 0.00 / 0.00 | 0.62 / 1.52 | 0.68, 0.62, 0.62 | 328 k / 816 k | 55 / 169 | 0 (0) | 0.07 % | 0.02 / 0.03 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.31 / 0.54 | 0.00 / 0.00 | 0.69 / 0.72 | 0.69, 0.69, 0.69 | 328 k / 816 k | 62 / 196 | 0 (0) | 0.07 % | 0.02 / 0.03 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 39 k / 210 k | 25 / 127 | 6 (3) | 2.13 % | 0.85 / 0.87 % |  |  |

**synthetic / rise** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.16 / 0.33 | 0.00 / 0.00 | 1.67 / 1.77 | 1.67, 1.67, 1.66 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.16 / 0.27 | 0.00 / 0.00 | 0.86 / 0.95 | 0.85, 0.85, 0.87 | 715 k / 2437 k | 9 / 21 | 0 (0) | 0.47 % | 0.09 / 0.09 % | 0 (0) | 146.1 |
| `clipmap-128` | 0.56 / 1.51 | 0.40 / 1.33 | 0.22 / 0.36 | 0.22, 0.22, 0.22 | 18 k / 64 k | 15 / 42 | 0 (0) | 20.11 % | 1.02 / 3.15 % | 752 (2644) | 5.9 |
| `clipmap-128-snap` | 0.16 / 1.05 | 0.00 / 0.86 | 0.23 / 0.36 | 0.23, 0.23, 0.23 | 18 k / 64 k | 15 / 42 | 0 (0) | 20.11 % | 0.96 / 3.12 % | 98 (2067) | 5.9 |
| `clipmap-256` | 1.44 / 4.26 | 1.28 / 4.05 | 0.33 / 0.50 | 0.33, 0.33, 0.33 | 73 k / 248 k | 14 / 43 | 0 (0) | 10.85 % | 0.52 / 2.15 % | 2584 (9070) | 18.0 |
| `cut-1px` | 0.66 / 0.82 | 0.00 / 0.00 | 0.48 / 0.58 | 0.48, 0.48, 0.48 | 259 k / 589 k | 45 / 135 | 0 (0) | 1.34 % | 0.19 / 0.22 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.16 / 0.21 | 0.00 / 0.00 | 0.53 / 0.65 | 0.53, 0.53, 0.53 | 259 k / 589 k | 51 / 154 | 0 (0) | 1.34 % | 0.19 / 0.22 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 18 k / 64 k | 15 / 42 | 153 (94) | 20.11 % | 1.07 / 3.17 % |  |  |

**valley / traverse** (1200 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.16 / 0.30 | 0.00 / 0.00 | 1.19 / 1.29 | 1.19, 1.19, 1.20 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.18 / 0.35 | 0.00 / 0.01 | 0.59 / 0.70 | 0.58, 0.61, 0.59 | 358 k / 1178 k | 10 / 29 | 0 (0) | 4.92 % | 3.80 / 4.19 % | 43 (3532) | 116.0 |
| `clipmap-128` | 1.76 / 3.53 | 1.53 / 2.96 | 0.38 / 0.79 | 0.36, 0.35, 0.63 | 37 k / 160 k | 24 / 104 | 0 (0) | 20.27 % | 9.15 / 9.75 % | 1810 (2941) | 6.0 |
| `clipmap-128-snap` | 2.20 / 5.33 | 1.71 / 4.06 | 1.32 / 1.91 | 1.54, 1.55, 0.40 | 37 k / 160 k | 24 / 104 | 0 (0) | 19.59 % | 8.73 / 9.27 % | 1273 (2819) | 6.0 |
| `clipmap-256` | 5.75 / 32.10 | 5.35 / 25.26 | 1.43 / 5.18 | 1.06, 1.18, 3.18 | 115 k / 419 k | 20 / 72 | 0 (0) | 12.01 % | 6.64 / 6.76 % | 5590 (9457) | 18.3 |
| `cut-1px` | 3.05 / 4.89 | 0.00 / 0.00 | 0.70 / 3.26 | 0.65, 1.08, 1.95 | 494 k / 465 k | 52 / 95 | 0 (0) | 0.00 % | 0.00 / 0.01 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.31 / 0.50 | 0.00 / 0.00 | 0.62 / 0.77 | 0.63, 0.62, 0.62 | 494 k / 465 k | 101 / 130 | 0 (0) | 0.00 % | 0.00 / 0.01 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 37 k / 160 k | 24 / 104 | 181422 (1070) | 19.59 % | 9.02 / 9.68 % |  |  |

**valley / cliff** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.30 / 0.73 | 0.00 / 0.00 | 1.15 / 1.68 | 1.14, 1.15, 1.17 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.31 / 0.61 | 0.00 / 0.01 | 0.51 / 0.75 | 0.50, 0.52, 0.50 | 499 k / 1307 k | 7 / 24 | 0 (0) | 1.22 % | 1.26 / 1.31 % | 37 (1766) | 108.9 |
| `clipmap-128` | 2.58 / 6.83 | 2.14 / 5.41 | 0.32 / 0.54 | 0.25, 0.28, 0.45 | 29 k / 109 k | 20 / 73 | 1 (1) | 10.71 % | 8.38 / 8.53 % | 1570 (2538) | 5.6 |
| `clipmap-128-snap` | 1.07 / 1.88 | 0.88 / 1.61 | 0.26 / 0.36 | 0.25, 0.26, 0.27 | 29 k / 109 k | 20 / 74 | 0 (0) | 9.96 % | 8.04 / 8.19 % | 973 (2521) | 5.6 |
| `clipmap-256` | 4.11 / 6.19 | 3.83 / 5.82 | 0.34 / 0.47 | 0.33, 0.33, 0.35 | 99 k / 317 k | 18 / 54 | 3 (2) | 6.37 % | 5.72 / 5.95 % | 4710 (8383) | 16.5 |
| `cut-1px` | 1.86 / 2.19 | 0.00 / 0.00 | 0.32 / 0.87 | 0.32, 0.32, 0.32 | 100 k / 298 k | 64 / 91 | 0 (0) | 0.42 % | 0.41 / 0.41 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.20 / 0.33 | 0.00 / 0.00 | 0.40 / 1.17 | 0.39, 0.40, 0.42 | 100 k / 298 k | 69 / 113 | 0 (0) | 0.42 % | 0.41 / 0.41 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 29 k / 109 k | 20 / 74 | 50763 (267) | 9.99 % | 8.11 / 8.27 % |  |  |

**valley / rise** (360 frames, 3 repeats)

| Path | CPU ms p50 / p95 | of it LOD | GPU ms p50 / p95 | GPU p50 per repeat | Triangles main / shadow | Draws main / shadow | Holes px (frames) | Off p95 | Pops p99 / max | Upload KB/frame (max) | Resident MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | 0.19 / 0.33 | 0.00 / 0.00 | 1.55 / 2.77 | 1.55, 1.55, 1.55 | 2097 k / 8389 k | 1 / 4 | 0 (0) | 0.00 % | 0.00 / 0.00 % | 0 (0) | 113.9 |
| `tiles` | 0.19 / 0.34 | 0.00 / 0.01 | 0.60 / 0.96 | 0.55, 0.63, 0.59 | 533 k / 990 k | 10 / 17 | 4 (4) | 7.79 % | 4.39 / 4.41 % | 0 (0) | 107.2 |
| `clipmap-128` | 0.73 / 1.68 | 0.56 / 1.47 | 0.24 / 0.40 | 0.24, 0.24, 0.24 | 24 k / 64 k | 18 / 43 | 0 (0) | 30.83 % | 9.53 / 18.04 % | 822 (3287) | 5.9 |
| `clipmap-128-snap` | 0.25 / 1.83 | 0.00 / 1.44 | 0.26 / 0.48 | 0.24, 0.24, 0.31 | 24 k / 64 k | 18 / 43 | 0 (0) | 30.62 % | 9.08 / 18.10 % | 113 (3026) | 5.9 |
| `clipmap-256` | 1.94 / 4.71 | 1.76 / 4.37 | 0.37 / 0.80 | 0.47, 0.34, 0.34 | 98 k / 255 k | 18 / 42 | 0 (0) | 19.68 % | 7.31 / 12.92 % | 2769 (9070) | 18.0 |
| `cut-1px` | 1.89 / 2.11 | 0.00 / 0.00 | 0.70 / 0.88 | 0.69, 0.72, 0.70 | 712 k / 221 k | 168 / 64 | 0 (0) | 0.42 % | 0.23 / 0.24 % | 0 (0) | 113.9 |
| `cut-1px-gpu` | 0.18 / 0.28 | 0.00 / 0.00 | 0.74 / 0.80 | 0.74, 0.74, 0.74 | 712 k / 221 k | 219 / 77 | 0 (0) | 0.42 % | 0.23 / 0.24 % | 0 (0) | 113.9 |
| `clipmap-128-unstitched` | not timed |  |  |  | 24 k / 64 k | 18 / 43 | 87387 (345) | 30.64 % | 9.22 / 18.15 % |  |  |
