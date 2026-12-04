#!/usr/bin/env bash
# Evidence for #204, not a gate: what the quality profiles' budgets (shadowed point and spot
# lights, cosmetic particles) and their shadow settings cost on examples/budget_scene/scene.rs,
# natively (examples/budget_frame.rs), on WebGPU through render-engine-web (web/budget/, Chromium
# and Firefox) and on WebGL 2 through three-lighting (web/budget/webgl2.js), one JSON line per
# backend and profile. Needs what scripts/build-web.sh needs, `bun install`, a hardware GPU, and for
# Firefox a display (xvfb-run without one). docs/quality-budgets.md records a run.
#
#   bash scripts/budget-bench.sh [browser...]     default: chromium firefox
set -euo pipefail
cd "$(dirname "$0")/.."
browsers=("${@:-chromium firefox}")
read -r -a browsers <<<"${browsers[*]}"
pkg=web/budget/pkg
(cd web && cargo build --release --locked --target wasm32-unknown-unknown --example budget_bench)
wasm-bindgen --target web --no-typescript --out-dir "$pkg" \
  web/target/wasm32-unknown-unknown/release/examples/budget_bench.wasm
wasm-opt -O3 --strip-debug --strip-producers \
  --enable-bulk-memory --enable-multivalue --enable-mutable-globals \
  --enable-nontrapping-float-to-int --enable-reference-types --enable-sign-ext \
  "$pkg/budget_bench_bg.wasm" -o "$pkg/budget_bench_bg.wasm"
echo "== native"
cargo run --release --locked --example budget_frame
for browser in "${browsers[@]}"; do
  for backend in webgpu webgl2; do
    echo "== $browser $backend"
    node web/budget/run.mjs "$browser" "$backend"
  done
done
