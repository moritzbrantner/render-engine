#!/usr/bin/env bash
# GPU-side procedural material generation against the prebuilt KTX2 path (#214), on every backend
# this machine has, recorded as `gpu_generation` in docs/material-bench.json (the #213 report the
# Pages site serves as materials/report.json; schema docs/material-bench.schema.json). Evidence,
# not a gate; docs/material-bench.md has the results and the decision.
#
# 1. asset-tooling's generator (`src/procedural-materials.ts` at the commit below, checked against
#    the source hash the pinned kit's descriptor records) runs in Bun on the kit's two stone
#    presets at 1024 and 2048 px (web/materials/cpu-reference.ts): the CPU time and the reference
#    texels, checked against the descriptor's canonical RGBA8 SHA-256.
# 2. The WGSL port (examples/material_bench/stone.wgsl) generates the same maps natively on the
#    hardware adapter and on wgpu's fallback adapter (lavapipe), on WebGPU in Chromium and
#    Firefox, and, translated by naga to GLSL ES 3.00, on WebGL 2 in Chromium. A backend that
#    cannot run is recorded under `unmeasured`. Each run notes the load average before it.
#
#   bash scripts/material-gpu-gen.sh
#   MATERIAL_GPU_GEN_RECORD_ONLY=1 bash scripts/material-gpu-gen.sh   # re-record target/material-gpu-gen
set -euo pipefail
cd "$(dirname "$0")/.."
# The asset-tooling commit whose src/procedural-materials.ts built the pinned kit (generator
# version 1, source SHA-256 in the kit's descriptor).
generator_commit=15a5c612fb01931159e00f58b4e5fb1e7428b683
out="$PWD/target/material-gpu-gen"
pkg=web/materials/pkg
kit=target/kits/procedural-materials
descriptor="$kit/procedural-materials.descriptor.json"
mkdir -p "$out"

load() { cut -d' ' -f1-3 /proc/loadavg; }

# attempt <name> <fallback?> <command...>: the command's JSON with the load average before it, or
# an `unmeasured` entry with its error.
attempt() {
  local name=$1 fallback=$2
  shift 2
  echo "== $name"
  local before why
  before=$(load)
  if "$@" >"$out/$name.raw" 2>"$out/$name.err" && jq -e 'has("results")' "$out/$name.raw" >/dev/null; then
    jq -c --arg id "$name" --arg load "$before" --argjson fallback "$fallback" \
      '{id: $id, fallback: $fallback, load_before: $load} + del(.page_errors, .user_agent)' "$out/$name.raw" >"$out/$name.json"
  else
    why=$(jq -r '.error // empty' "$out/$name.raw" 2>/dev/null | head -1)
    [[ -n "$why" ]] || why=$(grep -v '^\s*$' "$out/$name.err" | tail -1)
    jq -n --arg id "$name" --arg reason "${why:-no output}" '{id: $id, reason: $reason}' \
      >"$out/$name.unmeasured"
    echo "   not measured: ${why:-no output}"
  fi
}

if [[ -z "${MATERIAL_GPU_GEN_RECORD_ONLY:-}" ]]; then
  rm -f "$out"/*.json "$out"/*.err "$out"/*.raw "$out"/*.unmeasured
  git rev-parse HEAD >"$out/commit"
  date -u +%Y-%m-%d >"$out/date"
  bash scripts/fetch-kits.sh procedural-materials
  gh api "repos/moritzbrantner/asset-tooling/contents/src/procedural-materials.ts?ref=$generator_commit" \
    -H 'Accept: application/vnd.github.raw' >"$out/procedural-materials.ts"
  want=$(jq -r .generator.sourceSha256 "$descriptor")
  got=$(sha256sum "$out/procedural-materials.ts" | cut -d' ' -f1)
  if [[ "$want" != "$got" ]]; then
    echo "asset-tooling $generator_commit's generator is $got; the pinned kit was built by $want" >&2
    exit 1
  fi
  echo "== cpu reference"
  bun web/materials/cpu-reference.ts "$out/procedural-materials.ts" "$descriptor" "$out/cpu" 5 >"$out/cpu.json"

  cargo build --release --locked --example material_bench
  target/release/examples/material_bench --emit-glsl "$out/glsl"
  (cd web && cargo build --release --locked --target wasm32-unknown-unknown --example material_bench)
  wasm-bindgen --target web --no-typescript --out-dir "$pkg" \
    web/target/wasm32-unknown-unknown/release/examples/material_bench.wasm
  wasm-opt -O3 --strip-debug --strip-producers \
    --enable-bulk-memory --enable-multivalue --enable-mutable-globals \
    --enable-nontrapping-float-to-int --enable-reference-types --enable-sign-ext \
    "$pkg/material_bench_bg.wasm" -o "$pkg/material_bench_bg.wasm"
  display=()
  if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null; then
    display=(xvfb-run -a)
  fi

  attempt native false target/release/examples/material_bench --gpu-gen --reference "$out/cpu"
  attempt native-fallback-adapter true env WGPU_FORCE_FALLBACK_ADAPTER=1 \
    target/release/examples/material_bench --gpu-gen --reference "$out/cpu" --frames 30
  attempt webgpu-chromium false node web/materials/run.mjs chromium gpugen
  attempt webgpu-firefox false "${display[@]}" node web/materials/run.mjs firefox gpugen
  attempt webgl2-chromium true node web/materials/run.mjs chromium gpugen-webgl2
fi

# The decision and what the evaluation does not show.
meta=$(
  cat <<'EOF'
{
  "decision": {
    "verdict": "keep-prebuilt-ktx2",
    "summary": "Keep shipping asset-tooling's prebuilt KTX2 maps; do not adopt GPU-side generation or per-pixel evaluation of procedural materials now.",
    "reasons": [
      "Generation is fast but saves little that matters: on the RTX 3060 Ti a 2048 px material generates in about 2 ms of GPU time against about 0.1 s to transcode its KTX2 maps on the CPU, yet the KTX2 path loads once per material and its transcode can run off the main thread.",
      "Residency is worse: the GPU writes uncompressed RGBA8 (4 bytes a texel) where the KTX2 path uploads BC7 (1 byte a texel), and getting back to BC7 would need a GPU BC7 encoder, another implementation to own.",
      "The download saving is real (a few hundred bytes of parameters against 1–4 MiB of KTX2 per material), but the kit's whole default variant is 7.7 MiB and is not the bottleneck any consumer has reported.",
      "Per-pixel evaluation is the expensive form: about 1.1 ms a 1280 x 720 layer for the stone function with its normal, against about 0.12 ms for the whole lit opaque pass sampling the baked maps, and it would need its own filtering against aliasing in the distance.",
      "Determinism does not survive the GPU: the port's maps differ from asset-tooling's canonical bytes by one step in a few texels on every backend, and from one backend to another (Chromium's Tint against wgpu's naga, lavapipe against NVIDIA), so the descriptor's canonical SHA-256 pins, which the kit and its consumers rely on, cannot hold for GPU-generated maps.",
      "A second implementation of the generator (WGSL, plus naga's GLSL for WebGL 2) must track every kernel change in asset-tooling's TypeScript, whose contract is bit-identical output in Bun and the browser; the stone family alone is close to 300 lines of WGSL (port.wgsl_lines), and every kernel change or generator version bump would have to be made in both."
    ],
    "revisit_when": [
      "A consumer needs materials whose parameters change at run time (per-instance wear, seeded variety without new downloads) or a download budget the KTX2 kit cannot meet.",
      "The engine has a reason to own a GPU BC7 (or ASTC) encoder, which removes the residency penalty.",
      "asset-tooling moves its generator to a form both sides can share (for example WGSL run headless for the canonical output), so there is one implementation, not two."
    ]
  },
  "limitations": [
    "One machine (RTX 3060 Ti) shared with other work, each run with its load average: evidence for the decision, never a gate.",
    "Only the stone family (the kit's rock and cobble) is ported; wood and cloth were not, so their kernels' cost and precision are unmeasured.",
    "Sizes are the kit's 1024 and 2048-normal variants (all maps at one size); the default variant's 1024 px normal under 2048 px colour would be two generations.",
    "The GPU mip chains are 2 x 2 box filters (base colour in linear light, normals renormalised; WebGL 2: generateMipmap in the stored encoding) where the kit's KTX2 chains come from ktx's wrapped filter; only level 0 is compared with the CPU reference.",
    "The rendered comparison draws the generated maps after reading them back and uploading them through World::add_texture: the engine has no API to adopt a texture made elsewhere, which adoption would need.",
    "Cold times on the browsers include the deferred shader compilation of their first generation; native pipeline_ms is the pipeline creation with whatever shader cache the driver keeps.",
    "Firefox's WebGPU timings are coarse: its buffer mapping resolves on a timer of about 100 ms, and the GPU drops its clocks between the spaced generations, so its warm and GPU times overstate the work; its texels match the native run.",
    "The CPU time is asset-tooling's generator in Bun on one core; it builds every channel (height, roughness, metallic too) and was not optimised for speed."
  ]
}
EOF
)

runs=() unmeasured=()
for id in native native-fallback-adapter webgpu-chromium webgpu-firefox webgl2-chromium; do
  [[ -f "$out/$id.json" ]] && runs+=("$out/$id.json")
  [[ -f "$out/$id.unmeasured" ]] && unmeasured+=("$out/$id.unmeasured")
done
section=$(
  jq -n \
    --arg commit "$(cat "$out/commit")" \
    --arg date "$(cat "$out/date")" \
    --arg generator_commit "$generator_commit" \
    --slurpfile cpu "$out/cpu.json" \
    --slurpfile runs <(cat "${runs[@]}" /dev/null) \
    --slurpfile unmeasured <(cat "${unmeasured[@]}" /dev/null) \
    --argjson meta "$meta" \
    --argjson wgsl_lines "$(grep -cv '^\s*\(//.*\)\?$' examples/material_bench/stone.wgsl)" \
    '{
      issue: 214,
      commit: $commit,
      date: $date,
      materials: ["procedural.stone.rock", "procedural.stone.cobble"],
      sizes: [{size: 1024, variant: "1024"}, {size: 2048, variant: "2048-normal"}],
      port: {
        shader: "examples/material_bench/stone.wgsl",
        family: "stone",
        wgsl_lines: $wgsl_lines,
        webgl2: "the same WGSL translated by naga to GLSL ES 3.00 (material_bench --emit-glsl)",
        generator_commit: $generator_commit
      },
      cpu: $cpu[0],
      runs: $runs,
      unmeasured: $unmeasured,
      decision: $meta.decision,
      limitations: $meta.limitations
    }'
)
jq --argjson section "$section" '. + {gpu_generation: $section}' docs/material-bench.json >"$out/report.json"
mv "$out/report.json" docs/material-bench.json
echo "recorded gpu_generation in docs/material-bench.json"
