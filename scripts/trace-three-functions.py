"""Trace authored functions in compiled three-lighting modules during tests and benchmarks."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts/three-coverage"
BENCHES = ["cascades.mjs", "taa-history.ts", "batch-shadows.mjs", "cloud-shadows.ts", "color-grading.mjs", "distance-fog.ts", "foliage-wind.ts", "grass-ground.mjs", "impostor-rays.mjs",
           "instanced-shadows.mjs", "kit-species.mjs", "kit-individuals.ts", "kit-lod-bakes.mjs", "particle-feed.mjs", "particle-step.mjs", "foliage-crown.mjs", "day-cycle.ts"]
FRAME_BENCHES = {
    "grading-frames": ("frame-work", "GRADING_FRAME_BENCH", "time WebGL grading transitions"),
    "particle-shader": ("frame-work", "PARTICLE_SHADER_BENCH",
                        "only shaded particle materials update their shaders when lights change"),
    "taa-reset": ("frame-work", "TAA_RESET_BENCH", "time WebGL frames after a temporal reset"),
    "layered-frames": ("layered", "LAYERED_FRAME_BENCH", "time layered shader frames"),
}


def prepare(checkout, out, marker):
    # Test servers resolve assets relative to their checkout. Keep their usual tree and
    # module URLs, including dedicated worker imports; leave the developer's dist untouched.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    for entry in filter(None, tracked):
        relative = Path(os.fsdecode(entry))
        dest = checkout / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    (checkout / "node_modules").symlink_to(ROOT / "node_modules", target_is_directory=True)
    package = checkout / "packages/three-lighting"
    config = package / "tsconfig.json"
    settings = json.loads(config.read_text())
    settings["compilerOptions"]["outDir"] = "plain"
    config.write_text(json.dumps(settings))
    # The tests' build preload and the grass runner may rebuild. They write to plain/.
    subprocess.run(["bun", "run", "build"], cwd=checkout, check=True)
    subprocess.run(["node", TOOLS / "prepare.mjs", package / "plain", package / "dist",
                    out / "inventory.json", marker], check=True)
    shutil.copytree(package / "plain", out / "modules", ignore=shutil.ignore_patterns("*.d.ts"))
    return json.loads((out / "inventory.json").read_text())["definitions"]


def run(label, category, command, checkout, out, marker, observations, env):
    print(f"Tracing {category} {label}", flush=True)
    log = out / f"{category}-{label}.log"
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=checkout, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label} exited with {result.returncode}. See {log}")
    pattern = re.compile(re.escape(marker) + r" (host|page|browser-worker|bun-worker) (\d+)$")
    hits = set()
    for line in log.read_text().splitlines():
        match = pattern.search(line)
        if match:
            realm, index = match.groups()
            hits.add((realm, int(index)))
            observations[int(index)][category].add(f"{label} ({realm})")
    if not hits:
        raise RuntimeError(f"{label}: no three-lighting function entries observed. See {log}")
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="append", choices=sorted(
        p.name.removesuffix(".test.js") for p in (ROOT / "packages/three-lighting").glob("*.test.js")))
    all_benches = [*BENCHES, "grass-web", *FRAME_BENCHES]
    parser.add_argument("--bench", action="append", choices=all_benches)
    args = parser.parse_args()
    default = not args.test and not args.bench
    tests = sorted(p.name.removesuffix(".test.js") for p in
                   (ROOT / "packages/three-lighting").glob("*.test.js")) if default else args.test or []
    benches = all_benches if default else args.bench or []
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="three-functions.", dir=target))
    print(f"Writing function coverage to {out}", flush=True)
    marker = "three-function-" + secrets.token_hex(12)
    # A missing browser must fail the audit, including when tracing just one test.
    env = {**os.environ, "CI": "1", "THREE_TRACE_MARKER": marker}
    for _, flag, _ in FRAME_BENCHES.values():
        env.pop(flag, None)
    (out / "revision").write_bytes(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT))
    with tempfile.TemporaryDirectory(prefix="three-function-checkout-") as directory:
        checkout = Path(directory)
        rows = prepare(checkout, out, marker)
        seen = [{"test": set(), "bench": set()} for _ in rows]
        preloader = TOOLS / "browser.mjs"
        for label in tests:
            hits = run(label, "test", ["bun", "test", "--preload", preloader,
                       f"./packages/three-lighting/{label}.test.js"], checkout, out, marker, seen, env)
            if label == "grass":
                check_workers(hits, rows, "bun-worker", label)
                check_workers(hits, rows, "browser-worker", label)
        for label in benches:
            if label in FRAME_BENCHES:
                suite, flag, test_name = FRAME_BENCHES[label]
                command = ["bash", "scripts/gpu-timing.sh", "run", "--", "bun", "test",
                           "--preload", preloader, f"./packages/three-lighting/{suite}.test.js",
                           "-t", f"^{test_name}$"]
                hits = run(label, "bench", command, checkout, out, marker, seen, {**env, flag: "1"})
                if not any(realm == "page" for realm, _ in hits):
                    raise RuntimeError(f"{label}: no browser page function entries observed")
            elif label == "grass-web":
                scene = ROOT / "target/grass_field"
                if not (scene / "scene.bin").is_file() or not (scene / "scene.json").is_file():
                    raise RuntimeError("Generate the grass scene with cargo run --release --locked --example grass_field")
                shutil.copytree(scene, checkout / "target/grass_field")
                command = ["bash", "scripts/gpu-timing.sh", "run", "--", "node", "--import", preloader,
                           "examples/grass_web/run.mjs"]
                hits = run(label, "bench", command, checkout, out, marker, seen,
                           {**env, "GRASS_MODES": "workers,main", "GRASS_SHOTS": "0"})
                check_workers(hits, rows, "browser-worker", label)
            else:
                if label == "kit-species.mjs":
                    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "render-engine-kits",
                                    "--example", "kit_species", "--target-dir", ROOT / "target"], cwd=ROOT, check=True)
                    dest = checkout / "target/release/examples/kit_species"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to(ROOT / "target/release/examples/kit_species")
                run(label, "bench", ["node", f"scripts/bench-{label}"], checkout, out, marker, seen, env)
        with (out / "functions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["module", "line", "start UTF-16", "end UTF-16", "function",
                             "test workloads entered", "benchmark workloads entered"])
            for row, hit in zip(rows, seen, strict=True):
                writer.writerow([row["file"], row["line"], row["start"], row["end"], row["name"],
                                 "; ".join(sorted(hit["test"])), "; ".join(sorted(hit["bench"]))])
    print(out / "functions.csv")


def check_workers(hits, rows, realm, label):
    if not any(where == realm and rows[i]["file"] == "grass-worker.js" and rows[i]["name"] == "run"
               for where, i in hits):
        raise RuntimeError(f"{label}: no placement job observed in {realm}")


if __name__ == "__main__":
    main()
