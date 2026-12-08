#!/usr/bin/env bash
# Downloads the asset-tooling bundles `examples/kit_showcase.rs` renders into target/kits/:
# Greyhaven terrain and nature, the crag kit, and the combat and zoo particle flipbooks; and the
# procedural PBR materials `examples/material_bench.rs` measures (asset-tooling #866); and the
# Outpost kit, whose roofs and wear masks `examples/outpost_wear.rs` draws (#215). They are
# asset-tooling's rolling releases (its Decision 7.1.5), so each tar is pinned here by SHA-256
# and the script fails when a release has been replaced; update a pin deliberately.
#
#   bash scripts/fetch-kits.sh                        # needs gh (authenticated) and sha256sum
#   bash scripts/fetch-kits.sh procedural-materials   # only the named releases
set -euo pipefail

repo=moritzbrantner/asset-tooling
dir="$(cd "$(dirname "$0")/.." && pwd)/target/kits"
mkdir -p "$dir"

# release  tar  sha256
pins=(
  "greyhaven-terrain greyhaven.terrain.tar ad81e6bf0f9ffbc449d62686d64fa3f19568d36c76bc480807d0d2f28f88e850"
  "greyhaven-nature greyhaven.nature.tar aa697930e4eb7da79fbd6bef9cd848cf59d26654a127e2e863972dc03aab8bd1"
  "crag-kit crag.kit.tar 2c1a2b06c3118b563500fa674236864d9a27aee3963e48b44e321290726b3209"
  "combat-effects combat-effects.tar e02110b26d2a01a13b2bad3500537511408aa4278492cc226b292cf5babc68f4"
  "zoo-effects zoo-effects.tar c80955de8bde3ccdf4f83e04664310cfa8f9095e87f4f440e08d1d8ec5f86bcf"
  "procedural-materials procedural-materials.tar 2412eb8ecf5f87ecf2e2d8e69cb34750c5c0490eeb4be91d66889faf65a5c42d"
  "outpost-kit outpost.kit.tar 9dd6a025a37324ea4632dc11df13ca2368fcdd44dc7aa4a90e91fbf893271c4c"
  "greyhaven-trees greyhaven-trees.kit.tar 8aca1dd0a6eaf37da86c3be4f605e58ca2b8663ad464613aec05ce44abdaa338"
  "greyhaven-pines greyhaven-pines.kit.tar a8899860e753a5582326dbd1f2e7b8c618968fb0c38179cd3342f3667116deab"
  "greyhaven-meadow greyhaven-meadow.kit.tar 49e095850b62dcca55e2a63a04cb01b5814a025a7a122e6a7962ef27a5a1b4c5"
)

for pin in "${pins[@]}"; do
  read -r release tar sha <<<"$pin"
  if (($# > 0)) && [[ " $* " != *" $release "* ]]; then
    continue
  fi
  out="$dir/$release"
  if [[ -f "$out/.sha256" && "$(cat "$out/.sha256")" == "$sha" ]]; then
    continue
  fi
  rm -rf "$out" && mkdir -p "$out"
  gh release download "$release" -R "$repo" -D "$out" --pattern "$tar"
  # The effect releases carry their descriptor outside the tar as well; keep it.
  gh release download "$release" -R "$repo" -D "$out" --pattern '*.descriptor.json' 2>/dev/null || true
  echo "$sha  $out/$tar" | sha256sum --check --quiet || {
    echo "$release: $tar no longer matches its pin $sha (the rolling release was replaced)" >&2
    exit 1
  }
  tar xf "$out/$tar" -C "$out"
  echo "$sha" >"$out/.sha256"
  echo "fetched $release"
done
