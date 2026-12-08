#!/usr/bin/env bash
# GPU timing on a machine several agents share (#349). Timings take an exclusive lease, a `flock`
# on one lock file every repository's agents use (`$GPU_TIMING_LOCK`, default
# `$HOME/.cache/gpu-timing.lock`), so two timings never overlap; renders, builds and tests take no
# lease. Build before you time: the lease covers only the measured command.
#
#   bash scripts/gpu-timing.sh run -- <command…>
#       the command under the lease; its output untouched.
#   bash scripts/gpu-timing.sh ab [--rounds N] --a '<command>' --b '<command>'
#       N rounds (default 3) of A and B, alternated (A B, B A, A B, …) under one lease, each
#       output line prefixed `a<round> ` or `b<round> `; take the fastest of each side and quote the
#       spread.
#
# Before and after the lease's work it lists the GPU's other compute apps (`nvidia-smi`), ignoring
# the desktop's (`$GPU_TIMING_IGNORE`, a regular expression), and reports the run CONTAMINATED on
# stderr when there were any: renders and browsers that take no lease still share the GPU, so say
# so beside the numbers rather than quoting them as clean.
set -euo pipefail

lock="${GPU_TIMING_LOCK:-$HOME/.cache/gpu-timing.lock}"
ignore="${GPU_TIMING_IGNORE:-ptyxis|brave|chrome --type=gpu-process.*--enable-crash-reporter|resources|loupe|Xwayland|gnome-shell|firefox-bin}"

usage() {
  sed -n '2,20p' "$0" >&2
  exit 2
}

# The other compute apps on the GPU, one `pid name` a line (none without nvidia-smi).
others() {
  command -v nvidia-smi >/dev/null || return 0
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null |
    grep -v -E "$ignore" | cut -c1-120 || true
}

lease() {
  mkdir -p "$(dirname "$lock")"
  exec 9>"$lock"
  if ! flock -n 9; then
    echo "gpu-timing: waiting for the lease ($lock)" >&2
    flock 9
  fi
  before="$(others)"
}

release() {
  local after
  after="$(others)"
  if [[ -n "$before$after" ]]; then
    echo "gpu-timing: CONTAMINATED, other compute apps shared the GPU:" >&2
    printf '%s\n%s\n' "$before" "$after" | sort -u | sed '/^$/d; s/^/  /' >&2
  else
    echo "gpu-timing: clean (no other compute apps)" >&2
  fi
}

[[ $# -ge 1 ]] || usage
mode="$1"
shift
case "$mode" in
run)
  [[ "${1:-}" == "--" ]] && shift
  [[ $# -ge 1 ]] || usage
  lease
  status=0
  "$@" || status=$?
  release
  exit "$status"
  ;;
ab)
  rounds=3 a="" b=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
    --rounds) rounds="$2"; shift 2 ;;
    --a) a="$2"; shift 2 ;;
    --b) b="$2"; shift 2 ;;
    *) usage ;;
    esac
  done
  [[ -n "$a" && -n "$b" ]] || usage
  lease
  status=0
  for ((round = 1; round <= rounds; round++)); do
    if ((round % 2)); then order="a b"; else order="b a"; fi
    for side in $order; do
      if [[ "$side" == a ]]; then command="$a"; else command="$b"; fi
      bash -c "$command" | sed -u "s/^/$side$round /" || status=$?
    done
  done
  release
  exit "$status"
  ;;
*) usage ;;
esac
