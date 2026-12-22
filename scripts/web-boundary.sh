#!/usr/bin/env bash
# What crosses between wasm and JavaScript on the WebGL 2 lane, per kind of edit
# (docs/wasm-boundary.md): builds web/examples/boundary_bench and runs web/boundary/run.mjs in
# Node (V8, as Chromium's). CPU only, no GPU lease. Evidence, not a gate.
#   scripts/web-boundary.sh [frames] [cells, e.g. 64,inf] [--json]
# Needs what scripts/build-web.sh needs, except wasm-opt.
set -euo pipefail
cd "$(dirname "$0")/.."
bun run build >&2
(cd web && cargo build --release --locked --target wasm32-unknown-unknown --example boundary_bench)
wasm-bindgen --target web --no-typescript --out-dir target/web-boundary \
  web/target/wasm32-unknown-unknown/release/examples/boundary_bench.wasm
exec node web/boundary/run.mjs target/web-boundary "$@"
