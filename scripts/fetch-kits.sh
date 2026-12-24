#!/usr/bin/env bash
# Downloads the asset-tooling bundles `examples/kit_showcase.rs` renders into target/kits/:
# Greyhaven terrain and nature, the crag kit, and the combat and zoo particle flipbooks; and the
# procedural PBR materials `examples/material_bench.rs` measures (asset-tooling #866); and the
# Outpost kit, whose roofs and wear masks `examples/outpost_wear.rs` draws (#215); and the shared
# tiling detail normals (`surface-detail`) the vegetation benchmark puts on its bark (#325); and
# the forest-floor and river-stones kits it scatters through the grass (#368); and the woodland
# bushes, whose octahedral impostors `examples/kit_review` measures beside the trees' and pines'
# (#388). They are asset-tooling's rolling releases (its Decision 7.1.5): each run takes the current
# one, checked against the SHA-256 GitHub publishes for it, and records that hash in
# target/kits/<release>/.sha256 for whoever measures with it. A kit already current is left alone,
# and one that cannot be looked up (offline) is used as it is. A row with a hash is pinned to it:
# only the kit a committed measurement describes (docs/material-bench.json); that one fails once the
# release has been replaced, until it is measured again.
#
#   bash scripts/fetch-kits.sh                        # needs gh (authenticated) and sha256sum
#   bash scripts/fetch-kits.sh procedural-materials   # only the named releases
set -euo pipefail

repo=moritzbrantner/asset-tooling
dir="$(cd "$(dirname "$0")/.." && pwd)/target/kits"
mkdir -p "$dir"

# release  tar  [pinned sha256]
kits=(
  "greyhaven-terrain greyhaven.terrain.tar"
  "greyhaven-nature greyhaven.nature.tar"
  "crag-kit crag.kit.tar"
  "combat-effects combat-effects.tar"
  "zoo-effects zoo-effects.tar"
  "procedural-materials procedural-materials.tar 2412eb8ecf5f87ecf2e2d8e69cb34750c5c0490eeb4be91d66889faf65a5c42d"
  "outpost-kit outpost.kit.tar"
  "greyhaven-trees greyhaven-trees.kit.tar"
  "greyhaven-pines greyhaven-pines.kit.tar"
  "woodland-bushes woodland-bushes.kit.tar"
  "greyhaven-meadow greyhaven-meadow.kit.tar"
  "surface-detail surface-detail.tar"
  "greyhaven-forest-floor greyhaven-forest-floor.kit.tar"
  "river-stones river-stones.kit.tar"
)

for kit in "${kits[@]}"; do
  read -r release tar pin <<<"$kit"
  if (($# > 0)) && [[ " $* " != *" $release "* ]]; then
    continue
  fi
  out="$dir/$release"
  have="$(cat "$out/.sha256" 2>/dev/null || true)"
  if [[ -n "$pin" && "$have" == "$pin" ]]; then
    continue
  fi
  if ! published="$(gh api "repos/$repo/releases/tags/$release" \
    --jq ".assets[] | select(.name == \"$tar\") | .digest // empty")"; then
    if [[ -n "$have" && -z "$pin" ]]; then
      echo "$release: the release cannot be looked up; using the kit already here ($have)" >&2
      continue
    fi
    echo "$release: the release cannot be looked up" >&2
    exit 1
  fi
  sha="${published#sha256:}"
  if [[ ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
    echo "$release: the release has no $tar with a SHA-256" >&2
    exit 1
  fi
  if [[ -n "$pin" && "$sha" != "$pin" ]]; then
    echo "$release: $tar no longer matches its pin $pin (the rolling release was replaced)" >&2
    exit 1
  fi
  if [[ "$have" == "$sha" ]]; then
    continue
  fi
  # Beside the kit in use, which stays until the new one is whole.
  new="$out.new"
  rm -rf "$new" && mkdir -p "$new"
  gh release download "$release" -R "$repo" -D "$new" --pattern "$tar"
  # The effect releases carry their descriptor outside the tar as well; keep it.
  gh release download "$release" -R "$repo" -D "$new" --pattern '*.descriptor.json' 2>/dev/null || true
  echo "$sha  $new/$tar" | sha256sum --check --quiet || {
    echo "$release: $tar does not match the SHA-256 GitHub publishes for it; run again (it may just have been replaced)" >&2
    exit 1
  }
  tar xf "$new/$tar" -C "$new"
  echo "$sha" >"$new/.sha256"
  rm -rf "$out" && mv "$new" "$out"
  echo "fetched $release ($sha)"
done
