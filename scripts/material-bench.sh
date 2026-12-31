#!/usr/bin/env bash
# The procedural material benchmark (#213) on every backend this machine has, recorded in
# docs/material-bench.json for the report site (`materials/report.json` on Pages, schema
# docs/material-bench.schema.json) and asset-tooling's Material Studio. Evidence, not a gate.
#
# Runs the pinned `procedural-materials` kit (assets/kits/procedural-materials.pin.json, which
# scripts/fetch-kits.sh fetches and the report names) natively on the hardware adapter and on wgpu's fallback adapter (lavapipe), on WebGPU in Playwright's Chromium
# and Firefox, and on three-lighting's WebGL 2 fallback in Chromium. A backend that cannot run
# here is recorded under `unmeasured` with its error instead of failing the run. Each run notes
# the machine's load average (other work on the machine moves timings). Needs a hardware GPU,
# what scripts/build-web.sh needs (wasm-bindgen, wasm-opt), `bun install` (Playwright) and, for
# Firefox without a display, xvfb-run.
#
#   bash scripts/material-bench.sh                        # 300 timed frames (30 on lavapipe)
#   MATERIAL_BENCH_FRAMES=60 bash scripts/material-bench.sh
#   MATERIAL_BENCH_RECORD_ONLY=1 bash scripts/material-bench.sh   # re-record target/material-bench
set -euo pipefail
cd "$(dirname "$0")/.."
frames="${MATERIAL_BENCH_FRAMES:-300}"
out="$PWD/target/material-bench"
pkg=web/materials/pkg
kit=target/kits/procedural-materials
mkdir -p "$out"

load() { cut -d' ' -f1-3 /proc/loadavg; }

# attempt <name> <fallback?> <command...>: the command's JSON with the load average before it,
# or an `unmeasured` entry with its error.
attempt() {
  local name=$1 fallback=$2
  shift 2
  echo "== $name"
  local before why
  before=$(load)
  if "$@" >"$out/$name.raw" 2>"$out/$name.err" && jq -e 'has("results")' "$out/$name.raw" >/dev/null; then
    jq -c --arg id "$name" --arg load "$before" --argjson fallback "$fallback" \
      '{id: $id, fallback: $fallback, load_before: $load} + .' "$out/$name.raw" >"$out/$name.json"
  else
    why=$(jq -r '.error // empty' "$out/$name.raw" 2>/dev/null | head -1)
    [[ -n "$why" ]] || why=$(grep -v '^\s*$' "$out/$name.err" | tail -1)
    jq -n --arg id "$name" --arg reason "${why:-no output}" '{id: $id, reason: $reason}' \
      >"$out/$name.unmeasured"
    echo "   not measured: ${why:-no output}"
  fi
}

if [[ -z "${MATERIAL_BENCH_RECORD_ONLY:-}" ]]; then
  rm -f "$out"/*.json "$out"/*.err "$out"/*.raw "$out"/*.unmeasured
  # The source revision and day measured, kept for a later re-record.
  git rev-parse HEAD >"$out/commit"
  date -u +%Y-%m-%d >"$out/date"
  bash scripts/fetch-kits.sh procedural-materials
  cargo build --release --locked --example material_bench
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

  attempt native false target/release/examples/material_bench --frames "$frames"
  attempt native-fallback-adapter true env WGPU_FORCE_FALLBACK_ADAPTER=1 \
    target/release/examples/material_bench --frames 30 --encoding rgba8
  attempt webgpu-chromium false node web/materials/run.mjs chromium webgpu "$frames"
  attempt webgpu-firefox false "${display[@]}" node web/materials/run.mjs firefox webgpu "$frames"
  attempt webgl2-chromium true node web/materials/run.mjs chromium webgl2 "$frames"
fi

# What the report says about itself: the protocol, workloads, encodings and limitations.
meta=$(
  cat <<'EOF'
{
  "protocol": {
    "width": 1280,
    "height": 720,
    "warmup_ms": 500,
    "batch_frames": 64,
    "statistic": "median over the timed frames; gpu_p95_ms the 95th percentile",
    "gpu_time": "sum of the frame's pass timestamp spans, as Bevy's render diagnostics sum their top-level spans (WebGL 2: TIME_ELAPSED around Lighting.render)",
    "cpu_time": "prepare, encode plus finish, and submit around the engine calls (WebGL 2: encode_ms is the whole Lighting.render call)",
    "lighting": "a sun of 130 000 lx above Bevy's atmosphere (RAW_SUNLIGHT) with its sky and sky environment light, EV100 14, TonyMcMapface, no shadows, reverse Z"
  },
  "workloads": [
    { "id": "swatch", "description": "one material's swatch, scaled to 4 m, filling the view from 2.2 m: its per-pixel cost at full texture detail, one draw" },
    { "id": "grid", "description": "the six swatches side by side, 3 x 2 cells of 4 m filling most of the view, six draws" },
    { "id": "field", "description": "4096 swatches (64 x 64 cells of 4 m, materials and quarter turns hashed) seen from 2 m toward the horizon: the whole mip chain, six instanced draws" }
  ],
  "encodings": [
    { "id": "rgba8", "description": "the KTX2 maps (ETC1S colour and ORM, UASTC normal) transcoded by basisu to RGBA8, 4 bytes a texel: what the mmorpg clients upload" },
    { "id": "bc7", "description": "the same maps transcoded by basisu to BC7, 1 byte a texel; needs texture-compression-bc" }
  ],
  "limitations": [
    "Timings are from one machine shared with other work (each run records its load average): evidence for comparing variants and encodings, never a gate.",
    "At 1280 x 720 the sky passes dominate the frame; gpu_pass_ms separates the lit opaque pass, where the materials cost.",
    "texture_bytes counts the mip chains as uploaded, before driver padding or alignment; the WebGL 2 side counts the RGBA8 levels it hands three.js.",
    "Transcoding runs once per variant and encoding (on the main thread in the browsers); upload_ms is the CPU time of the World::add_* calls (queue writes), not the GPU copy.",
    "The WebGL 2 fallback draws RGBA8 only (three-lighting's textureFromData) and has no per-pass GPU times; its GPU time needs EXT_disjoint_timer_query_webgl2.",
    "No Bevy-side timing of these swatches: Bevy parity and the visual review of the materials are #210's showcase scenes.",
    "ETC2 and ASTC transcodes are not measured: the desktop adapters here offer BC only."
  ]
}
EOF
)

# The kit as its pin names it, https://github.com/<repository>/releases/download/<build>/<tar>:
# the report says which build it measured.
pin=$(jq -c '(.tarUrl | split("/")) as $url
  | {release, build: $url[7], repository: "\($url[3])/\($url[4])", tar: $url[8], tar_sha256: .tarSha256}' \
  assets/kits/procedural-materials.pin.json)
# The kit's descriptor, an attachment of its bundle.
descriptor="$kit/$(jq -er '[.assets[].attachments[]? | select(.name == "procedural-materials-descriptor")][0].path' "$kit/manifest.json")"
# The GPU generation evaluation (#214, scripts/material-gpu-gen.sh) keeps its section.
gpu_generation=$(jq -c '.gpu_generation // null' docs/material-bench.json 2>/dev/null || echo null)
runs=() unmeasured=()
for id in native native-fallback-adapter webgpu-chromium webgpu-firefox webgl2-chromium; do
  [[ -f "$out/$id.json" ]] && runs+=("$out/$id.json")
  [[ -f "$out/$id.unmeasured" ]] && unmeasured+=("$out/$id.unmeasured")
done
jq -n \
  --arg commit "$(cat "$out/commit")" \
  --arg date "$(cat "$out/date")" \
  --argjson pin "$pin" \
  --arg descriptor "$(sha256sum "$descriptor" | cut -d' ' -f1)" \
  --slurpfile descriptor_json "$descriptor" \
  --slurpfile runs <(cat "${runs[@]}" /dev/null) \
  --slurpfile unmeasured <(cat "${unmeasured[@]}" /dev/null) \
  --argjson frames "$frames" \
  --argjson meta "$meta" \
  --argjson gpu_generation "$gpu_generation" \
  '{
    schema: "render-engine-material-bench-v1",
    commit: $commit,
    date: $date,
    kit: ($pin + {
      descriptor_sha256: $descriptor,
      generator: $descriptor_json[0].generator,
      # The materials the bench draws (examples/material_bench/scene.rs MATERIALS), not every
      # material the kit ships: the ones some run measured a swatch of.
      materials: ([$runs[].results[] | select(.workload == "swatch") | .material] as $measured
        | [$descriptor_json[0].materials[] | select(.key as $k | $measured | index($k))
          | {key, material, family, label, metres_per_tile: .metresPerTile, preset_sha256: .presetSha256}]),
      variants: [$descriptor_json[0].variants[] | {variant, size, normal_size: .normalSize}]
    }),
    protocol: ($meta.protocol + {frames: $frames}),
    workloads: $meta.workloads,
    encodings: $meta.encodings,
    runs: $runs,
    unmeasured: $unmeasured,
    limitations: $meta.limitations
  } + (if $gpu_generation == null then {} else {gpu_generation: $gpu_generation} end)' >"$out/report.json"
mv "$out/report.json" docs/material-bench.json
echo "recorded docs/material-bench.json"
