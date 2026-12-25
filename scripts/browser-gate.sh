#!/usr/bin/env bash
# The browser gate (#129, technical decisions D8): render-engine compiled to wasm32 in a browser's
# WebGPU on every oracle scenario, judged against the oracle's PNGs with D3's gates. Lighting
# scenarios (glTF and skinned content fetched by the page included) against Bevy, three of them
# again with `Culling::GpuIndirect` and the clustered diagnostic (whose readbacks must match native),
# the D9 particle scenarios by their tiers and counts against Bevy, and soft particles against
# native render-engine, water reflections with `skip_hidden` on and off (#317), and grass. CI runs it
# in Playwright's Firefox on lavapipe, the oracle's own adapter; scripts/browser-hardware.sh in
# Chromium and Firefox on the GPU. The last step always runs Chromium on its software adapter, for
# its validation: it rejects what Firefox and native wgpu let through.
#
#   bash scripts/browser-gate.sh [out dir]      default target/oracle
#
# The out dir holds a full oracle run (`<scenario>.{bevy,engine}.png`, the particle captures and
# `<scenario>.bevy.json`). SMOKE_BROWSER=firefox|chromium (run.mjs) picks the browser. Needs what
# scripts/webgpu-smoke.sh needs. Every step runs; the exit code is 1 if any failed.
# SMOKE_JOBS=n renders n scenarios at a time, each in a browser of its own (default 1): a page
# starts and compiles its shaders on one core, so on lavapipe the others stand idle. The first
# draws, whose frames are timed, always run alone.
set -uo pipefail
cd "$(dirname "$0")/.."
out="$(realpath "${1:-target/oracle}")"
set -e
(cd oracle/webgpu-smoke && cargo build --release --locked --lib --target wasm32-unknown-unknown)
wasm-bindgen --target web --no-typescript --out-dir oracle/webgpu-smoke/pkg \
  oracle/webgpu-smoke/target/wasm32-unknown-unknown/release/webgpu_smoke.wasm
# A tool, not the engine under test: without link-time optimisation it builds in a third of the time.
(cd oracle/webgpu-smoke && CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked --bin compare)
# Once here instead of once per page: run.mjs would run tsc every time.
node packages/three-lighting/build.mjs
export THREE_LIGHTING_BUILT=1
set +e
compare=oracle/webgpu-smoke/target/release/compare
mapfile -t lighting < <($compare list lighting -)
mapfile -t particles < <($compare list particles -)
# GPU culling on the culling scenario, the 64-light hall and the glTF props (blended and
# CPU-tested instances beside GPU-culled ones).
gpu_culled=(many_instances many_lights textured_props)
# Soft particles against Bevy are `particles_soft` (a D9 scenario, the particle step); these run
# two more scenarios with every emitter soft, against native render-engine.
soft=(particles_textured smoke_and_sparks)
failed=0
failures=$(mktemp)
trap 'rm -f "$failures"' EXIT

# A failure is noted in a file: pages run in subshells too.
run() {
  if ! node oracle/webgpu-smoke/run.mjs "$out" "$@" >/dev/null; then
    echo "run.mjs $*: failed" | tee -a "$failures"
  fi
}

# each <mode> <scenario>... [-- <key=value>...]: `run` for every scenario, SMOKE_JOBS at a time.
each() {
  local mode=$1 names=() name
  shift
  while (($#)) && [[ $1 != -- ]]; do names+=("$1"); shift; done
  (($#)) && shift
  for name in "${names[@]}"; do
    while (($(jobs -rp | wc -l) >= ${SMOKE_JOBS:-1})); do wait -n; done
    run "$mode" "$name" "$@" &
  done
  wait
}

# Fail fast when the browser offers no WebGPU adapter (every scenario would fail the same way).
# Firefox without a display reports "WebGPU is disabled by blocklist": run it under xvfb-run.
# On CI the first Firefox start on a fresh runner sometimes reports the same with a display (about
# half the runs in December 2026, Azure and AWS runners alike), while every later start in that
# job gets lavapipe; so the probe tries three fresh launches before giving up.
echo "== WebGPU adapter (${SMOKE_BROWSER:-chromium})"
probe_ok=0
for attempt in 1 2 3; do
  if probe=$(node oracle/webgpu-smoke/run.mjs "$out" render sun_shadows 2>&1); then probe_ok=1; break; fi
  reason=$(grep -oE 'WebGPU is disabled by blocklist|found no adapters|navigator\.gpu is missing|no WebGPU adapter' <<<"$probe" | head -1)
  echo "attempt $attempt: no working WebGPU adapter (${reason:-see below})"
done
if [[ $probe_ok == 0 ]]; then
  echo "browser gate: ${SMOKE_BROWSER:-chromium} gave no working WebGPU adapter (${reason:-see below}); nothing else was run."
  echo "Firefox needs a display for WebGPU (xvfb-run) and a Vulkan driver (lavapipe on CI)."
  head -c 4000 <<<"$probe"
  exit 1
fi
echo "ok"

echo "== Lighting (${SMOKE_BROWSER:-chromium}): engine on WebGPU vs Bevy"
each render "${lighting[@]}"
$compare images "$out" "${lighting[@]}" || failed=1

echo "== Culling::GpuIndirect and the clustered diagnostic"
SMOKE_TAG=webgpu-gpu each render "${gpu_culled[@]}" -- culling=gpu lights=diagnostic
$compare images "$out" "${gpu_culled[@]/%/:webgpu-gpu}" || failed=1
$compare diagnostics "$out" "${gpu_culled[@]}" || failed=1

echo "== Particles (D9): tiers and counts vs Bevy"
each particles "${particles[@]}"
$compare particles "$out" "${particles[@]}" || failed=1

echo "== Soft particles vs native render-engine"
SMOKE_TAG=webgpu-soft each particles "${soft[@]}" -- soft=0.5
$compare soft "$out" 0.5 "${soft[@]}" || failed=1

# The page fails a run on any WebGPU validation error, a black frame or no reflection plane; a
# browser counts no hidden water, so both settings must give the same image.
echo "== Water reflections with skip_hidden (#317)"
SMOKE_TAG=water-skip run water lake skip=1
SMOKE_TAG=water-all run water lake skip=0
cmp -s "$out/lake.water-skip.rgba" "$out/lake.water-all.rgba" ||
  { echo "water: skip_hidden on and off differ"; failed=1; }

# First draws (#322): a dressed ruin (detail normals, moss, wetness, triplanar, cut-out, blended,
# water) replacing a plain one, in a fresh profile with an empty driver shader cache, its pipelines
# compiled on the frame, in the background, and in the background after the declared warm-up. The
# page fails a run on a validation error, a black frame or a compile that never finishes; once
# compiled, the frames must be the same. The longest frames are printed, not judged.
echo "== First draws: pipelines compiled on the frame, in the background, warmed (#322)"
for run in blocking:async=0 async:async=1 warmed:async=1:warm=1; do
  IFS=: read -r tag a b <<<"$run"
  SMOKE_COLD=1 SMOKE_TAG="first-$tag" run first-draw ruin "$a" ${b:+"$b"}
  node -e 'const d = require(process.argv[1]).diagnostics;
    console.log(`${process.argv[2]}: longest frame ${d.longestMs} ms (frame ${d.longestFrame}), warm-up ${d.warmUpMs} ms, ${d.frames.length} frames`)' \
    "$out/ruin.first-$tag.json" "$tag" 2>/dev/null || true
done
for tag in async warmed; do
  cmp -s "$out/ruin.first-blocking.rgba" "$out/ruin.first-$tag.rgba" ||
    { echo "first draws: the $tag frame differs from the blocking one"; failed=1; }
done

# Grass, stones scattered through it and a ball pressing it down, with and without temporal
# anti-aliasing. The page fails a run on a validation error or when no grass shows.
echo "== Grass (${SMOKE_BROWSER:-chromium})"
for taa in 0 1; do SMOKE_TAG="grass-taa$taa" run grass meadow "taa=$taa"; done

# What Chromium's validation (Dawn) alone rejects, such as one buffer bound twice for writing: that
# left every frame with grass undrawn there, in December 2026, while Firefox drew it. The pages with
# compute passes and features of their own; no image is compared (SwiftShader rounds differently).
echo "== Chromium's validation (software adapter)"
chromium() { SMOKE_BROWSER=chromium SMOKE_FALLBACK=1 SMOKE_TAG="dawn-$1" run "${@:2}"; }
chromium grass-taa0 grass meadow taa=0
chromium grass-taa1 grass meadow taa=1
chromium water water lake
chromium first-draw first-draw ruin async=1

[[ -s $failures ]] && failed=1
exit "$failed"
