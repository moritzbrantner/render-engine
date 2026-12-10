#!/usr/bin/env bash
# Downloads the asset-tooling bundles `examples/kit_showcase.rs` renders into target/kits/:
# Greyhaven terrain and nature, the crag kit, and the combat and zoo particle flipbooks; and the
# procedural PBR materials `examples/material_bench.rs` measures (asset-tooling #866); and the
# Outpost kit, whose roofs and wear masks `examples/outpost_wear.rs` draws (#215); and the shared
# tiling detail normals (`surface-detail`) the vegetation benchmark puts on its bark (#325); and
# the forest-floor and river-stones kits it scatters through the grass (#368); and the woodland
# bushes, whose octahedral impostors `examples/kit_review` measures beside the trees' and pines'
# (#388). They are asset-tooling's rolling releases (its Decision 7.1.5), so each tar is pinned
# here by SHA-256 and the script fails when a release has been replaced; update a pin deliberately.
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
  "greyhaven-nature greyhaven.nature.tar aa7a84da51a526f02f53a37bea1f3a62eaa705f41b1933f014851ac289ace895"
  "crag-kit crag.kit.tar 41283c11de6f139cce277a3432225006311ec63d1c298c2256dda1905f35da6c"
  "combat-effects combat-effects.tar e02110b26d2a01a13b2bad3500537511408aa4278492cc226b292cf5babc68f4"
  "zoo-effects zoo-effects.tar c80955de8bde3ccdf4f83e04664310cfa8f9095e87f4f440e08d1d8ec5f86bcf"
  "procedural-materials procedural-materials.tar 2412eb8ecf5f87ecf2e2d8e69cb34750c5c0490eeb4be91d66889faf65a5c42d"
  "outpost-kit outpost.kit.tar 155ac4c91d393c265ad6a8e5e3b28032457a79868d2f9986817f6b44913b7719"
  "greyhaven-trees greyhaven-trees.kit.tar 89535ed0b429ccf14eba8d05855ebb07d18dc66e666c44949398c2095ad5672f"
  "greyhaven-pines greyhaven-pines.kit.tar 9e35cf837db2b59a6858d30b031347fc8f85f493d3c9f46ecbdea36878fe7ec0"
  "woodland-bushes woodland-bushes.kit.tar bda6a0d601f0a519116c5d3666d6b09a39181bcb1dd05e947255ea3b7e0843a8"
  "greyhaven-meadow greyhaven-meadow.kit.tar 49e095850b62dcca55e2a63a04cb01b5814a025a7a122e6a7962ef27a5a1b4c5"
  "surface-detail surface-detail.tar bec5a320856fdfe494917c444eaaf91753900b35e850b8bb14d89198be39242c"
  "greyhaven-forest-floor greyhaven-forest-floor.kit.tar 0ef55b832bcdc7de386c302d688e6aed5f3a1b9b9276095aad53a986f3bc9775"
  "river-stones river-stones.kit.tar afc3a821b1fbc1d655faafa345abdcfff4576ca22dece30ae5a1d7a02546bc55"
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
