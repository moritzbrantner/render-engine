#!/usr/bin/env bash
# Geometric specular anti-aliasing, temporal stability evidence (#264; evidence, not a gate):
# renders examples/specular_aa.rs's slow pan without and with the filter and as a 16×-supersampled
# reference, then measures with the oracle's FLIP each frame against the reference and each pair
# of consecutive frames, averaged over the pan. Needs a GPU and builds the oracle (Bevy).
#
#   bash scripts/specular-aa.sh [out]                       # the example's defaults
#   SAA_VARIANCE=0.15 SAA_THRESHOLD=0.2 bash scripts/specular-aa.sh   # Filament's values
#   SAA_TILE=0.6 SAA_ROUGHNESS=0.2 bash scripts/specular-aa.sh        # another ground
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-target/specular_aa}"
cargo run --release --locked --example specular_aa -- "$out" >/dev/null
cargo build --release --locked --manifest-path oracle/Cargo.toml
oracle="${CARGO_TARGET_DIR:-target}/release/oracle"
flip() { "$oracle" --flip-images "$1" "$2" "$out/heat.png" | sed -n 's/.*flip_mean=\([0-9.]*\).*/\1/p'; }
frames=$(ls "$out"/reference.*.png | wc -l)
for variant in off on reference; do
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
