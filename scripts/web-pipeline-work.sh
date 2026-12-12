#!/usr/bin/env bash
# Compile the production WebGPU renderer and count pipeline requests in a real browser.
set -euo pipefail
cd "$(dirname "$0")/.."
browser=${1:-firefox}
if [[ -n ${RENDER_WORK_DIR:-} ]]; then mkdir -p "$RENDER_WORK_DIR"; fi
cargo build --manifest-path web/Cargo.toml --locked --target wasm32-unknown-unknown --example first_draws
wasm-bindgen --target web --no-typescript --out-dir web/first-draws/pkg \
  "${CARGO_TARGET_DIR:-web/target}/wasm32-unknown-unknown/debug/examples/first_draws.wasm"
display=()
if [[ $browser == firefox && -z ${DISPLAY:-} ]]; then display=(xvfb-run -a); fi
bash scripts/gpu-timing.sh run -- "${display[@]}" node web/first-draws/run.mjs "$browser" 1 tickets msaa
