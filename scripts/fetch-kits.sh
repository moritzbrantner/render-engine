#!/usr/bin/env bash
# Fetches the shared kits a game has pinned (asset-tooling docs/kits-in-games.md, "A game that uses a shared kit").
# This file is the same in every game: it is asset-tooling's consumers/fetch-kits.sh, copied to scripts/fetch-kits.sh.
# Change it there, not in a game.
#
#   scripts/fetch-kits.sh [--pins <folder>] [--into <folder>] [<release>...]
#
# Every <pins>/<release>.pin.json (default assets/kits) names one build of a kit, <release>-v<N>, and its SHA-256:
#
#   { "release": "...", "tarUrl": "...", "tarSha256": "..." }        the bundle as one tar
#   { "release": "...", "filesUrl": "...", "filesSha256": "..." }    the build's SHA256SUMS, for single files;
#                                                                    "files": [...] takes only those
#
# A kit lands in <into>/<release> (default target/kits), or in the pin's "into", a path from the repository's root:
# a tar unpacked, with the tar itself beside it as kit.tar (a page reads the tar: one request a kit), single files as
# they are named. A kit that is already there and whole is left alone, so the script is cheap to run before every build.
# Renovate moves the pins (github>moritzbrantner/asset-tooling//renovate/asset-releases).
set -euo pipefail
cd "$(dirname "$0")/.."

pins=assets/kits into=target/kits wanted=()
while (($#)); do
  case "$1" in
    --pins) pins="${2:?--pins needs a folder}"; shift 2 ;;
    --into) into="${2:?--into needs a folder}"; shift 2 ;;
    -*) echo "usage: scripts/fetch-kits.sh [--pins <folder>] [--into <folder>] [<release>...]" >&2; exit 2 ;;
    *) wanted+=("$1"); shift ;;
  esac
done
for tool in curl jq sha256sum tar; do
  command -v "$tool" >/dev/null || { echo "fetch-kits needs $tool" >&2; exit 1; }
done

download() { curl --fail --location --silent --show-error --retry 3 --retry-connrefused --max-time 600 "$@"; }
sha256() { sha256sum "$1" | cut -d' ' -f1; }

fetch() {
  local pin="$1" release tar_url files_url want dest stamp work
  release="$(jq -er '.release' "$pin")"
  tar_url="$(jq -r '.tarUrl // empty' "$pin")"
  files_url="$(jq -r '.filesUrl // empty' "$pin")"
  dest="$(jq -r '.into // empty' "$pin")"
  dest="${dest:-$into/$release}"
  # The pin's own hash: a kit is fetched again when anything in its pin changes.
  stamp="$(sha256 "$pin")"
  if [[ -f "$dest/.pin" && "$(<"$dest/.pin")" == "$stamp" ]] && (cd "$dest" && sha256sum --check --status .sha256sums 2>/dev/null); then
    return 0
  fi

  work="$scratch/$release"
  mkdir -p "$work/kit"
  if [[ -n "$tar_url" ]]; then
    want="$(jq -er '.tarSha256' "$pin")"
    download --output "$work/kit/kit.tar" "$tar_url"
    echo "$want  kit.tar" >"$work/kit/.sha256sums"
    (cd "$work/kit" && sha256sum --check --status .sha256sums) ||
      { echo "$release: $tar_url is $(sha256 "$work/kit/kit.tar"), and $pin names $want" >&2; return 1; }
    tar -xf "$work/kit/kit.tar" -C "$work/kit" --no-same-owner --no-same-permissions
  elif [[ -n "$files_url" ]]; then
    want="$(jq -er '.filesSha256' "$pin")"
    download --output "$work/SHA256SUMS" "$files_url"
    [[ "$(sha256 "$work/SHA256SUMS")" == "$want" ]] ||
      { echo "$release: $files_url is $(sha256 "$work/SHA256SUMS"), and $pin names $want" >&2; return 1; }
    # The files of the pin's "files", or all of the list; each line of the list is "<sha256>  <name>".
    # jq for Windows ends its lines with a carriage return as well.
    jq -r '.files // [] | .[]' "$pin" | tr -d '\r' >"$work/names"
    if [[ -s "$work/names" ]]; then
      while IFS= read -r name; do
        awk -v name="$name" '$2 == name' "$work/SHA256SUMS" >>"$work/kit/.sha256sums"
      done <"$work/names"
      [[ "$(wc -l <"$work/kit/.sha256sums")" == "$(wc -l <"$work/names")" ]] ||
        { echo "$release: $files_url does not list every file that $pin names" >&2; return 1; }
    else
      cp "$work/SHA256SUMS" "$work/kit/.sha256sums"
    fi
    while read -r _ name; do
      [[ "$name" != */* && "$name" != .* && "$name" != *[\"\\]* ]] || { echo "$release: $files_url lists the path $name" >&2; return 1; }
      printf 'url = "%s/%s"\noutput = "%s"\n' "${files_url%/*}" "$name" "$name"
    done <"$work/kit/.sha256sums" >"$work/downloads"
    (cd "$work/kit" && download --parallel --parallel-max 8 --config ../downloads && sha256sum --check --quiet .sha256sums) ||
      { echo "$release: a file did not arrive or is not the one $files_url lists" >&2; return 1; }
  else
    echo "$pin names neither tarUrl nor filesUrl" >&2
    return 1
  fi
  echo "$stamp" >"$work/kit/.pin"
  rm -rf "$dest"
  mkdir -p "$(dirname "$dest")"
  mv "$work/kit" "$dest"
  echo "kit $release in $dest"
}

scratch="$(mktemp -d "${TMPDIR:-/tmp}/fetch-kits.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
shopt -s nullglob
found=0
for pin in "$pins"/*.pin.json; do
  release="$(jq -er '.release' "$pin")"
  if ((${#wanted[@]})) && [[ " ${wanted[*]} " != *" $release "* ]]; then continue; fi
  found=$((found + 1))
  fetch "$pin"
done
if ((${#wanted[@]} && found != ${#wanted[@]})); then
  echo "no pin in $pins for one of: ${wanted[*]}" >&2
  exit 1
fi
