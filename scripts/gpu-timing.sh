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
#
# It also keeps a timing from taking the desktop down. On 2026-12-23 the driver hung until a reboot
# during a benchmark, with Blender and a browser on the GPU too: its first error was that the BAR1
# window was full (256 MiB on a card without resizable BAR), through which every program and the
# desktop map graphics memory. So on NVIDIA a command starts once $GPU_TIMING_BAR1_START MiB (128) of
# it are free, and is stopped, with everything it started, when fewer than $GPU_TIMING_BAR1_STOP MiB
# (48) are, when the kernel logs a driver fault, or when the driver does not answer within 5 s. The
# script then exits with 75. `ab` rests $GPU_TIMING_REST s (2) between its commands.
set -euo pipefail

bar1_start="${GPU_TIMING_BAR1_START:-128}"
bar1_stop="${GPU_TIMING_BAR1_STOP:-48}"
rest="${GPU_TIMING_REST:-2}"
# The exit status of a command stopped or not started for the GPU's sake.
unsafe_status=75

lock="${GPU_TIMING_LOCK:-$HOME/.cache/gpu-timing.lock}"
ignore="${GPU_TIMING_IGNORE:-ptyxis|brave|chrome --type=gpu-process.*--enable-crash-reporter|resources|loupe|Xwayland|gnome-shell|firefox-bin}"

usage() {
  sed -n '2,25p' "$0" >&2
  exit 2
}

# Free MiB of the BAR1 window; nothing where the card reports none. Fails when the driver hangs.
bar1_free() {
  local report
  report="$(timeout 5 nvidia-smi -q -d MEMORY 2>/dev/null)" || return 1
  awk '/BAR1 Memory Usage/ { in_bar1 = 1 } in_bar1 && /Free/ { print $3 + 0; exit }' <<<"$report"
}

# Why it is not safe to time with less than $1 MiB of the window free, by the kernel's log since $2
# (seconds since the epoch); nothing when it is.
unsafe() {
  local free
  if ! free="$(bar1_free)"; then
    echo "the driver does not answer"
  elif [[ -n "$free" ]] && ((free < $1)); then
    echo "only $free MiB of the BAR1 window are free"
  elif journalctl -k --since "@$2" --no-pager 2>/dev/null |
    grep -E 'NVRM: (Xid|.*GPU is probably locked)' >/dev/null; then
    echo "the driver logged a fault"
  fi
}

# Runs a command in a session of its own, and stops the session when the GPU is no longer safe: not
# its process group, which `timeout` and job control leave.
guarded() {
  if ! command -v nvidia-smi >/dev/null; then
    "$@"
    return
  fi
  local since why pid status=0 waited=0
  since="$(date +%s)"
  while why="$(unsafe "$bar1_start" "$since")" && [[ -n "$why" ]]; do
    if [[ "$why" != only* ]] || ((waited >= ${GPU_TIMING_WAIT:-600})); then
      echo "gpu-timing: not started, $why" >&2
      return "$unsafe_status"
    fi
    ((waited > 0)) || echo "gpu-timing: waiting for $bar1_start MiB, $why" >&2
    sleep 5
    waited=$((waited + 5))
  done
  setsid "$@" &
  pid=$!
  # Stopped itself, this leaves nothing running on the GPU.
  trap 'pkill -TERM -s "$pid"; exit 143' INT TERM
  while kill -0 "$pid" 2>/dev/null; do
    why="$(unsafe "$bar1_stop" "$since")"
    if [[ -n "$why" ]]; then
      echo "gpu-timing: STOPPED, $why" >&2
      pkill -TERM -s "$pid" || true
      sleep 2
      pkill -KILL -s "$pid" || true
      # A process inside a hung driver cannot be waited for.
      trap - INT TERM
      return "$unsafe_status"
    fi
    sleep 1
  done
  wait "$pid" || status=$?
  trap - INT TERM
  return "$status"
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
  guarded "$@" || status=$?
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
      guarded bash -c "$command" | sed -u "s/^/$side$round /" || status=$?
      ((status != unsafe_status)) || break 2
      sleep "$rest"
    done
  done
  release
  exit "$status"
  ;;
*) usage ;;
esac
