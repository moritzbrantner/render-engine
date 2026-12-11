#!/usr/bin/env bash
# The production browser adapter on a small shooter frame (#401). Shares the installed
# wasm-bindgen CLI and Playwright browser with the browser gate.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --manifest-path web/Cargo.toml --locked --target wasm32-unknown-unknown --example shooter_showcase
wasm-bindgen --target web --no-typescript --out-dir web/showcase/pkg \
  "${CARGO_TARGET_DIR:-web/target}/wasm32-unknown-unknown/debug/examples/shooter_showcase.wasm"
result=$(SMOKE_DPR=2 node oracle/webgpu-smoke/run.mjs "${1:-target/showcase}" showcase tick1422 task=lifecycle view=eye)
node -e '
  const assert = require("node:assert/strict");
  const { backend, width, height, generation, recoveredFrames } = JSON.parse(process.argv[1]);
  assert.equal(backend, "webgpu");
  assert.deepEqual([width, height, generation], [256, 144, 2]);
  assert.ok(recoveredFrames >= 30);
  console.log(`Production WebGPU canvas ${width}×${height}, ${recoveredFrames} frames after recovery`);
' "$result"
