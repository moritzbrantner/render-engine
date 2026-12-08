#!/usr/bin/env bash
# Downloads the asset-tooling bundles `examples/kit_showcase.rs` renders into target/kits/:
# Greyhaven terrain and nature, the crag kit, and the combat and zoo particle flipbooks; and the
# procedural PBR materials `examples/material_bench.rs` measures (asset-tooling #866); and the
# Outpost kit, whose roofs and wear masks `examples/outpost_wear.rs` draws (#215); and the shared
# tiling detail normals (`surface-detail`) the vegetation benchmark puts on its bark (#325). They are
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
  "greyhaven-nature greyhaven.nature.tar 7aedb6b308dbc7a3e0495024c600312f903000fa84c213dd34aeb4cf30adecd3"
  "crag-kit crag.kit.tar 5f5c878ef9c4b325ebe027396a3d8470ac2c283d6ef9b14768b26df6594bfdaf"
  "combat-effects combat-effects.tar e02110b26d2a01a13b2bad3500537511408aa4278492cc226b292cf5babc68f4"
  "zoo-effects zoo-effects.tar c80955de8bde3ccdf4f83e04664310cfa8f9095e87f4f440e08d1d8ec5f86bcf"
  "procedural-materials procedural-materials.tar 2412eb8ecf5f87ecf2e2d8e69cb34750c5c0490eeb4be91d66889faf65a5c42d"
  "outpost-kit outpost.kit.tar 7e48ff9189ca346c76b19f90b9e2252746fd0acf6dd6a136e87e58243e2b4955"
  "greyhaven-trees greyhaven-trees.kit.tar 89a2e2f20f4863d541ed7f83cac585bd92c284e519f775d2b62c29457d99eae3"
  "greyhaven-pines greyhaven-pines.kit.tar c16721ef0b4cd0730a262834607a7f777c47a69985380e7d8ec702344c41ccf7"
  "greyhaven-meadow greyhaven-meadow.kit.tar 49e095850b62dcca55e2a63a04cb01b5814a025a7a122e6a7962ef27a5a1b4c5"
  "surface-detail surface-detail.tar bec5a320856fdfe494917c444eaaf91753900b35e850b8bb14d89198be39242c"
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
