"""Run native test binaries and benchmark workloads with independent LLVM counters."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def collect(directory, label, llvm, binary, args, benchmark):
    run = directory / label
    run.mkdir()
    env = {**os.environ, "LLVM_PROFILE_FILE": str(run / "%p-%m.profraw")}
    command = [binary, *args]
    if benchmark:
        lease = Path(__file__).resolve().with_name("gpu-timing.sh")
        command = ["bash", lease, "run", "--", *command]
    else:
        env["WGPU_FORCE_FALLBACK_ADAPTER"] = "1"
    print(f"Tracing {label}", file=sys.stderr, flush=True)
    with (run / "run.log").open("w") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print((run / "run.log").read_text(), file=sys.stderr)
        result.check_returncode()
    merged = run / "merged.profdata"
    subprocess.run([llvm / "llvm-profdata", "merge", "-sparse", *run.glob("*.profraw"),
                    "-o", merged], check=True)
    with (directory / f"{label}.json").open("w") as report:
        subprocess.run([llvm / "llvm-cov", "export", "-skip-expansions",
                        f"-instr-profile={merged}", binary], stdout=report, check=True)


def ignored_timings(binary):
    # Listing tests also starts the instrumented binary. Keep its counters out of both groups.
    with tempfile.TemporaryDirectory() as scratch:
        listing = subprocess.check_output(
            [binary, "--ignored", "--list", "--format", "terse"], text=True,
            env={**os.environ, "LLVM_PROFILE_FILE": f"{scratch}/list-%p.profraw"})
    for line in listing.splitlines():
        name, _, kind = line.rpartition(": ")
        if kind == "test" and name.split("::")[-1].startswith("time_"):
            yield name


if __name__ == "__main__":
    mode, out, llvm, *args = sys.argv[1:]
    out, llvm = Path(out), Path(llvm)
    if mode == "example":
        label, binary, *arguments = args
        collect(out / "workloads", label, llvm, binary, arguments, True)
    elif mode == "test":
        binary, *arguments = args
        label = Path(binary).name
        collect(out / "tests", label, llvm, binary, arguments, False)
        for name in ignored_timings(binary):
            collect(out / "workloads", f"{label}.{name.replace('::', '.')}", llvm, binary,
                    ["--ignored", "--exact", name, "--nocapture"], True)
    else:
        raise SystemExit(f"unknown trace mode: {mode}")
