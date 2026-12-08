#!/usr/bin/env bash
# Temporal anti-aliasing, temporal stability evidence (#356; evidence, not a gate): renders
# examples/temporal_aa.rs's slow pan past the oracle's tufts with 4× MSAA, one sample, temporal
# anti-aliasing (one sample, and over MSAA) and as a 64×-supersampled reference, then measures with
# the oracle's FLIP each frame against the reference and each pair of consecutive frames, averaged
# over the pan. Needs a GPU and builds the oracle (Bevy). Renders, so it takes no GPU timing lease.
#
#   bash scripts/temporal-aa.sh [out]
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-target/temporal_aa}"
cargo run --release --locked --example temporal_aa -- "$out"
cargo build --release --locked --manifest-path oracle/Cargo.toml
oracle="${CARGO_TARGET_DIR:-oracle/target}/release/oracle"
flip() { "$oracle" --flip-images "$1" "$2" "$out/heat.png" | sed -n 's/.*flip_mean=\([0-9.]*\).*/\1/p'; }
frames=$(ls "$out"/reference.*.png | wc -l)
for variant in msaa off taa taa-sharpened taa-msaa reference; do
  error=0
  change=0
  for ((f = 0; f < frames; f++)); do
    a=$(printf '%s/%s.%02d.png' "$out" "$variant" "$f")
    if [[ $variant != reference ]]; then
      error=$(echo "$error + $(flip "$(printf '%s/reference.%02d.png' "$out" "$f")" "$a")" | bc -l)
    fi
    if ((f > 0)); then
      change=$(echo "$change + $(flip "$(printf '%s/%s.%02d.png' "$out" "$variant" $((f - 1)))" "$a")" | bc -l)
    fi
  done
  printf '%-9s  FLIP against the reference %s  frame to frame %s\n' "$variant" \
    "$(if [[ $variant == reference ]]; then echo '  –   '; else printf '%.4f' "$(echo "$error / $frames" | bc -l)"; fi)" \
    "$(printf '%.4f' "$(echo "$change / ($frames - 1)" | bc -l)")"
done
