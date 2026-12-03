# Procedural materials: keep prebuilt KTX2, no GPU-side generation

Status: technical judgment for the measured workloads, 2026-12-02 (#214).

## Decision

Keep drawing asset-tooling's procedural materials from its prebuilt KTX2 maps. Do not adopt
GPU-side generation of the maps, nor per-pixel evaluation of the material functions, in
render-engine or three-lighting. The WGSL port of the stone family stays an evaluation prototype
(`examples/material_bench/stone.wgsl`, `material_bench --gpu-gen`), not an engine capability.

## Evidence

The [evaluation](../material-bench.md#gpu-generation-against-prebuilt-ktx2-214) ports asset-tooling's
`stone` generator (the kit's rock and cobble) to WGSL, generates their maps at 1024 and 2048 px
natively (Vulkan and lavapipe), on WebGPU (Chromium, Firefox) and, through naga's GLSL ES 3.00,
on WebGL 2, and compares them with the generator's own CPU output and the shipped KTX2 maps. The
numbers are in the report site's `materials/report.json` (`gpu_generation`).

- Generation is cheap on the RTX 3060 Ti (about 0.5 ms of GPU time a 1024 px material, 2 ms at
  2048 px, mips included) where the CPU generator takes seconds and the KTX2 transcode about
  0.1 s, but that transcode happens once per material at load and can leave the main thread.
- What the GPU writes is uncompressed RGBA8: four times the residency of the BC7 the KTX2 path
  uploads, until the engine owns a GPU BC7 encoder.
- The download saving (parameters instead of 1–4 MiB of KTX2 a material) is real but not a
  bottleneck any consumer has.
- Evaluated per pixel instead, the stone function with its normal costs about ten times the whole
  lit opaque pass that samples the baked maps, and would need its own anti-aliasing.
- The port is close to the CPU (±1 in at most 0.03 % of values, far closer than the KTX2
  compression) but not exact, and not the same from one backend to the next on the same GPU, so
  asset-tooling's canonical SHA-256 pins cannot hold for GPU-generated maps.
- It is a second implementation of a generator whose contract is bit-identical output from one
  TypeScript source; every kernel change would have to be made twice.

## Consequences

No engine API for adopting externally generated textures is added, and no consumer changes.
asset-tooling stays the only owner of material generation (D7). Revisit when a consumer needs
materials whose parameters change at run time or a download budget the kit cannot meet, when the
engine has its own reason to encode BC7 or ASTC on the GPU, or when asset-tooling can produce its
canonical output from one shader source both sides share.
