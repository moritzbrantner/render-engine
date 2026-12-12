#!/usr/bin/env bash
# Collect separate native test and benchmark profiles, then join them to authored functions.
# Run from the repository root with cargo-llvm-cov and the toolchain's llvm-tools-preview.
set -euo pipefail

mkdir -p target
out=$(mktemp -d "$PWD/target/native-functions.XXXXXX")
echo "Writing native function coverage to $out" >&2
mkdir -p "$out/docs" "$out/workloads" "$out/tests"
git rev-parse HEAD >"$out/revision"

# JSON is an unstable rustdoc output format. Use the same compiler as the profiles.
for package in render-engine render-engine-kits; do
    RUSTC_BOOTSTRAP=1 cargo rustdoc --locked -p "$package" --lib --target-dir "$out/doc-build" -- \
        -Z unstable-options --output-format json --document-private-items --document-hidden-items
done
cp "$out"/doc-build/doc/render_engine{,_kits}.json "$out/docs/"

# Reuse instrumented dependencies while keeping every execution's counters separate.
export CARGO_TARGET_DIR="$out/build"
coverage_env=$(cargo llvm-cov show-env --sh)
eval "$coverage_env"
llvm="$(rustc --print target-libdir)/../bin"
host=$(rustc -vV | sed -n 's/^host: //p')
runner=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
    python3 "$PWD/scripts/trace-native-run.py" test "$out" "$llvm")
cargo test --config "target.$host.runner = $runner" --workspace --locked \
    --lib --tests --example kit_review -- --test-threads=1
cargo build --workspace --locked \
    --example first_draws --example mesh_upload --example emitter_cost --example grass_field \
    --example impostor_rays --example kit_species --example parallax --example shooter_frame \
    --example foliage --example virtual_geometry --example budget_frame --example calibrate \
    --example surface_detail --example retained_instances --example water --example scale_frame

trace() {
    local label=$1 example=$2
    shift 2
    python3 scripts/trace-native-run.py example "$out" "$llvm" "$label" \
        "$CARGO_TARGET_DIR/debug/examples/$example" "$@"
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

python3 scripts/native-function-coverage.py --rustdoc "$out"/docs/*.json --tests "$out"/tests/*.json \
    --benchmarks "$out"/workloads/*.json >"$out/functions.csv"
echo "$out/functions.csv"
