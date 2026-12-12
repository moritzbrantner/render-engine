#!/usr/bin/env bash
# Collect separate native test and benchmark profiles, then join them to authored functions.
# Run from the repository root with cargo-llvm-cov and the toolchain's llvm-tools-preview.
set -euo pipefail

mkdir -p target
out=$(mktemp -d "$PWD/target/native-functions.XXXXXX")
echo "Writing native function coverage to $out" >&2
mkdir -p "$out/docs" "$out/workloads"
git rev-parse HEAD >"$out/revision"

# JSON is an unstable rustdoc output format. Use the same compiler as the profiles.
for package in render-engine render-engine-kits; do
    RUSTC_BOOTSTRAP=1 cargo rustdoc --locked -p "$package" --lib --target-dir "$out/doc-build" -- \
        -Z unstable-options --output-format json --document-private-items --document-hidden-items
done
cp "$out"/doc-build/doc/render_engine{,_kits}.json "$out/docs/"

# A fresh directory keeps earlier runs and example instrumentation out of the test counters.
CARGO_LLVM_COV_TARGET_DIR="$out/test-build" WGPU_FORCE_FALLBACK_ADAPTER=1 \
    cargo llvm-cov --workspace --locked --lib --tests --example kit_review --json \
    --output-path "$out/tests.json" -- --test-threads=1

export CARGO_TARGET_DIR="$out/example-build"
coverage_env=$(cargo llvm-cov show-env --sh)
eval "$coverage_env"
llvm="$(rustc --print target-libdir)/../bin"
cargo build --workspace --locked \
    --example first_draws --example mesh_upload --example emitter_cost --example grass_field \
    --example impostor_rays --example kit_species --example parallax --example shooter_frame \
    --example foliage --example virtual_geometry --example budget_frame --example calibrate \
    --example surface_detail --example retained_instances --example water --example scale_frame

trace() {
    local label=$1 example=$2
    shift 2
    local profiles="$out/workloads/$label"
    local binary="$CARGO_TARGET_DIR/debug/examples/$example"
    mkdir "$profiles"
    LLVM_PROFILE_FILE="$profiles/%p-%m.profraw" bash scripts/gpu-timing.sh run -- \
        "$binary" "$@" >"$profiles/run.log" 2>&1 || { cat "$profiles/run.log" >&2; return 1; }
    "$llvm/llvm-profdata" merge -sparse "$profiles/"*.profraw -o "$profiles/merged.profdata"
    "$llvm/llvm-cov" export -skip-expansions -instr-profile="$profiles/merged.profdata" \
        "$binary" >"$out/workloads/$label.json"
}

trace first_draws first_draws --mode warm-up --frames 45 --aa taa
trace mesh_upload mesh_upload
trace saturated emitter_cost --saturated
trace particle_feed emitter_cost --feed
trace particle_allocation emitter_cost --allocate
trace scatter grass_field --scatter-prepare
trace impostor impostor_rays
trace kit_species kit_species kits/tests/fixtures/kit
trace parallax parallax --quality medium --case relief_offset
trace shooter_bloom shooter_frame tests/fixtures/shooter/tick1422.json --bloom --time
trace shooter_ssao shooter_frame tests/fixtures/shooter/tick1422.json --ssao --time
trace water water --time-hidden
trace scale scale_frame --quality medium --render-scale 0.75
trace grass_field grass_field --time --clouds
trace fog foliage --quality high --shafts
trace fog_rays foliage --fog-rays
trace geometry virtual_geometry --levels 3
trace budget budget_frame --quality high
trace calibration calibrate --recalibrate --quick --allow-gpu-culling --allow-gpu-cut --profile "$out/calibration.txt"
trace surface_detail surface_detail --first-draw
trace retained retained_instances

python3 scripts/native-function-coverage.py --rustdoc "$out"/docs/*.json --tests "$out/tests.json" \
    --benchmarks "$out"/workloads/*.json >"$out/functions.csv"
echo "$out/functions.csv"
