#!/usr/bin/env bash
# First draws of new pipeline variants in the browser (#335): builds render-engine-web's
# `first_draws` example (release, wasm-opt) into web/first-draws/pkg/ and runs
# web/first-draws/run.mjs in Chromium and Firefox: every mode in a fresh browser profile with an
# empty NVIDIA driver shader cache, alternating, `ROUNDS` rounds (default 3), under 4× MSAA and
# temporal anti-aliasing (`AA`, default `msaa,taa`, #371; `MODES` picks the modes; `GROUND=layered` or
# `GROUND=hex` lays a four-layer layered ground, #563). Evidence, not a gate;
# needs the hardware GPU, `bun install`, the tools scripts/build-web.sh lists, and for Firefox a
# display (xvfb-run without one).
set -euo pipefail
cd "$(dirname "$0")/.."
pkg=web/first-draws/pkg
(cd web && cargo build --release --locked --target wasm32-unknown-unknown --example first_draws)
wasm-bindgen --target web --no-typescript --out-dir "$pkg" \
  web/target/wasm32-unknown-unknown/release/examples/first_draws.wasm
wasm-opt -O3 --strip-debug --strip-producers \
  --enable-bulk-memory --enable-multivalue --enable-mutable-globals \
  --enable-nontrapping-float-to-int --enable-reference-types --enable-sign-ext \
  "$pkg/first_draws_bg.wasm" -o "$pkg/first_draws_bg.wasm"
for browser in ${BROWSERS:-chromium firefox}; do
  display=()
  # Firefox has no WebGPU without a display.
  if [[ $browser == firefox && -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null; then
    display=(xvfb-run -a)
  fi
  "${display[@]}" node web/first-draws/run.mjs "$browser" "${ROUNDS:-3}" \
    "${MODES:-first-draw,async,warm-up,async-warm-up}" "${AA:-msaa,taa}"
done
