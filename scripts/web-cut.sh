#!/usr/bin/env bash
# Evidence for #165, not a gate: the opt-in virtual geometry cut in the browser. The native
# `virtual_geometry` example's terrain (2.1 M source triangles) at its three viewpoints, as its
# source and at cuts of 1, 2 and 4 px selected on the CPU (WebGPU has no counted multi-draw for
# the GPU selection), through render-engine-web in Playwright's Chromium and Firefox WebGPU, and
# natively by the same scene (the native example also times the GPU selection). Not part of CI.
# Needs what scripts/build-web.sh needs, a hardware GPU, and for Firefox a display (xvfb-run
# without one).
#
#   bash scripts/web-cut.sh [browser...]     default: chromium firefox
set -euo pipefail
cd "$(dirname "$0")/.."
browsers=("${@:-chromium firefox}")
read -r -a browsers <<<"${browsers[*]}"
pkg=web/cut/pkg
(cd web && cargo build --release --locked --target wasm32-unknown-unknown --example cut_bench)
wasm-bindgen --target web --no-typescript --out-dir "$pkg" \
  web/target/wasm32-unknown-unknown/release/examples/cut_bench.wasm
wasm-opt -O3 --strip-debug --strip-producers \
  --enable-bulk-memory --enable-multivalue --enable-mutable-globals \
  --enable-nontrapping-float-to-int --enable-reference-types --enable-sign-ext \
  "$pkg/cut_bench_bg.wasm" -o "$pkg/cut_bench_bg.wasm"
echo "== native"
cargo run --release --locked --example virtual_geometry
for browser in "${browsers[@]}"; do
  echo "== $browser"
  node web/scale/run.mjs "$browser" cut
done
