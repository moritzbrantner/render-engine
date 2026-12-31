#!/usr/bin/env bash
# The procedural material showcase (#210): renders examples/material_showcase.rs from the pinned
# kit at full resolution and keeps its shots as JPEG with showcase.json in docs/material-showcase/,
# which scripts/build-pages.sh publishes beside the material benchmark. Visual quality, not a gate:
# the oracle's procedural_materials scenarios judge render-engine against Bevy on the same board.
#
#   bash scripts/material-showcase.sh        # needs curl and jq (for the kit), a GPU and ffmpeg
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
bash scripts/fetch-kits.sh procedural-materials
shots=target/material-showcase
cargo run --release --locked --example material_showcase -- --out "$shots"
out=docs/material-showcase
rm -rf "$out" && mkdir -p "$out"
for png in "$shots"/*.png; do
  ffmpeg -loglevel error -y -i "$png" -q:v 3 "$out/$(basename "${png%.png}").jpg"
done
cp "$shots/showcase.json" "$out/"
echo "wrote $out"
