#!/usr/bin/env bash
# GPU-side procedural material generation against the prebuilt KTX2 path (#214), on every backend
# this machine has, recorded as `gpu_generation` in docs/material-bench.json (the #213 report the
# Pages site serves as materials/report.json; schema docs/material-bench.schema.json). Evidence,
# not a gate; docs/material-bench.md has the results and the decision.
#
# 1. asset-tooling's generator and height packing at the commit below run in Bun on the two stone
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
# version 2, canonical map hashes in the kit's descriptor).
generator_commit=2101a98d2f0848903c8834419e9cfa1491805458
out="$PWD/target/material-gpu-gen"
pkg=web/materials/pkg
kit=target/kits/procedural-materials
mkdir -p "$out"

load() { cut -d' ' -f1-3 /proc/loadavg; }

# attempt <name> <fallback?> <command...>: the command's JSON with the load average before it, or
# an `unmeasured` entry with its error.
attempt() {
  local name=$1 fallback=$2
  shift 2
  echo "== $name"
  local before why contaminated
  before=$(load)
  if bash scripts/gpu-timing.sh run -- "$@" >"$out/$name.raw" 2>"$out/$name.err" && jq -e 'has("results")' "$out/$name.raw" >/dev/null; then
    contaminated=false
    if grep -q '^gpu-timing: CONTAMINATED' "$out/$name.err"; then contaminated=true; fi
    jq -c --argjson contaminated "$contaminated" --arg id "$name" --arg load "$before" --argjson fallback "$fallback" \
      '{id: $id, fallback: $fallback, load_before: $load, timing_contaminated: $contaminated} + del(.page_errors, .user_agent)' "$out/$name.raw" >"$out/$name.json"
  else
    why=$(jq -r '.error // empty' "$out/$name.raw" 2>/dev/null || true)
    [[ -n "$why" ]] || why=$(awk 'NF && !/^gpu-timing:/ { last=$0 } END {print last}' "$out/$name.err")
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
  # The kit's descriptor, an attachment of its bundle.
  descriptor="$kit/$(jq -er '[.assets[].attachments[]? | select(.name == "procedural-materials-descriptor")][0].path' "$kit/manifest.json")"
  # The build measured, as the kit's pin names it.
  jq -n --slurpfile pin assets/kits/procedural-materials.pin.json \
    --arg descriptor "$(sha256sum "$descriptor" | cut -d' ' -f1)" \
    --slurpfile kit "$descriptor" \
    '{build:($pin[0].tarUrl | split("/")[7]), tar_sha256:$pin[0].tarSha256, descriptor_sha256:$descriptor, generator:$kit[0].generator}' >"$out/kit.json"
  printf '%s\n' "$generator_commit" >"$out/generator_commit"
  grep -cv '^\s*\(//.*\)\?$' examples/material_bench/stone.wgsl >"$out/wgsl_lines"
  for file in procedural-materials.ts hash-kernels.ts normal-from-height.ts material-sampling.ts; do
    gh api "repos/moritzbrantner/asset-tooling/contents/src/$file?ref=$generator_commit" \
      -H 'Accept: application/vnd.github.raw' >"$out/$file"
  done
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
      "Prebuilt maps load once per material, and consumers can transcode them off the main thread. The recorded generation, transcode and upload times quantify that trade-off for each size and backend.",
      "GPU generation uses RGBA8 at four bytes per texel. The KTX2 path can keep BC7 at one byte per texel. A GPU BC7 encoder would add another implementation to maintain.",
      "A few hundred bytes of generator parameters save a KTX2 download, while evaluating the stone function and its normal per screen pixel adds work on every frame.",
      "GPU-generated maps differ from the canonical CPU bytes on the tested adapters. The per-map equivalence results and hashes record the differences.",
      "The WGSL implementation and its translated WebGL shader must track the asset-tooling generator and its height packing across kit revisions."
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
    --arg generator_commit "$(cat "$out/generator_commit")" \
    --slurpfile kit "$out/kit.json" \
    --slurpfile cpu "$out/cpu.json" \
    --slurpfile runs <(cat "${runs[@]}" /dev/null) \
    --slurpfile unmeasured <(cat "${unmeasured[@]}" /dev/null) \
    --argjson meta "$meta" \
    --argjson wgsl_lines "$(cat "$out/wgsl_lines")" \
    '{
      issue: 214,
      kit: $kit[0],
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
