"""Record native wgpu workloads and report the authored WGSL functions reachable from their submissions."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMMENT_START = re.compile(r"//|/\*")
BLOCK_DELIMITER = re.compile(r"/\*|\*/")
BRACE = re.compile(r"[{}]")
ORIGIN = re.compile(r"/\*render-origin:([a-f0-9]{64})\*/")


SSAO = "src/renderer/ssao.rs"
SSAO_HEADER = re.compile(r'^const ((?:PREPASS|MAIN_PASS)_(?:INPUT|OUTPUT)): &str = "([^"\\]*)";', re.MULTILINE)


def ssao_headers(source):
    """Keep the original file offsets of SSAO's four verbatim shader headers."""
    masked = list(re.sub(r"[^\n]", " ", source))
    names = set()
    for header in SSAO_HEADER.finditer(source):
        start, end = header.span(2)
        masked[start:end] = source[start:end]
        names.add(header[1])
    if names != {"PREPASS_INPUT", "PREPASS_OUTPUT", "MAIN_PASS_INPUT", "MAIN_PASS_OUTPUT"}:
        raise ValueError(f"{SSAO}: could not identify the four shader headers")
    return "".join(masked)


@cache
def historical_headers(revision):
    # Early captures fingerprinted standalone WGSL and recorded the checkout revision.
    source = subprocess.check_output(["git", "show", f"{revision}:{SSAO}"], cwd=ROOT).decode()
    return hashlib.sha256(ssao_headers(source).encode()).hexdigest()


def shader_sources():
    paths = subprocess.check_output(["git", "ls-files", "-z", "*.wgsl"], cwd=ROOT).split(b"\0")
    sources = {os.fsdecode(p): (ROOT / os.fsdecode(p)).read_bytes().decode("utf-8") for p in paths if p}
    sources[SSAO] = ssao_headers((ROOT / SSAO).read_bytes().decode("utf-8"))
    return sources


def hashes(sources):
    return {path: hashlib.sha256(text.encode()).hexdigest() for path, text in sources.items()}


def capture(args):
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("supply the workload command after --")
    target = args.parent.resolve()
    target.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="shader-work.", dir=target))
    print(out, flush=True)
    meta = {"category": args.category, "name": args.name, "command": command,
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "sources": hashes(shader_sources())}
    with (out / "workload.log").open("w") as log:
        proc = subprocess.run(command, cwd=ROOT, env={**os.environ, "RENDER_SHADER_TRACE_DIR": str(out)},
                              stdout=log, stderr=subprocess.STDOUT)
    meta["returncode"] = proc.returncode
    if proc.returncode:
        meta["capture_error"] = f"workload exited with {proc.returncode}, see {out / 'workload.log'}"
    elif not any(out.glob("device-*/trace.ron")):
        meta["capture_error"] = f"no device recorded in {out}; build the workload with --features shader-trace"
    elif any(b"/*render-origin:" in p.read_bytes() for p in out.glob("device-*/*.wgsl")):
        meta["capture_error"] = "workload contains provenance markers; use separate Cargo target directories"
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    if "capture_error" in meta:
        raise RuntimeError(meta["capture_error"])


def mask_comments(source):
    """Keep offsets and newlines stable, including inside nested WGSL block comments."""
    masked = list(source)
    pos = 0
    while start := COMMENT_START.search(source, pos):
        left = start.start()
        pos = start.end()
        if start[0] == "//":
            end = source.find("\n", pos)
            pos = len(source) if end < 0 else end
        else:
            depth = 1
            for delim in BLOCK_DELIMITER.finditer(source, pos):
                depth += 1 if delim[0] == "/*" else -1
                if depth == 0:
                    pos = delim.end()
                    break
            else:
                raise ValueError("unterminated WGSL block comment")
        masked[left:pos] = re.sub(r"[^\n]", " ", source[left:pos])
    return "".join(masked)


@dataclass(frozen=True)
class Definition:
    path: str
    line: int
    name: str
    text: str
    start: int


def definitions(path, source):
    masked = mask_comments(source)
    for match in re.finditer(r"\bfn\s+(\w+)\s*\(", masked):
        depth = 0
        for brace in BRACE.finditer(masked, match.end()):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                yield Definition(path, source.count("\n", 0, match.start()) + 1, match[1],
                                 source[match.start():brace.end()], match.start())
                break
        else:
            raise ValueError(f"{path}: missing function body for {match[1]}")


def origin_id(d):
    return hashlib.sha256(f"{d.path}\0{d.line}\0{d.text}".encode()).hexdigest()


def prepare(args):
    """Build tracing workloads in a separate source tree to preserve origins through shader rewrites."""
    dest = args.destination.resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("use a new directory outside the repository")
    dest.mkdir(parents=True, exist_ok=False)
    for entry in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0"):
        if not entry:
            continue
        path = os.fsdecode(entry)
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".wgsl") or path == SSAO:
            src = (ROOT / path).read_bytes().decode("utf-8")
            if ORIGIN.search(src):
                raise ValueError(f"{path} already contains tracing markers")
            pieces = []
            offset = 0
            for d in definitions(path, ssao_headers(src) if path == SSAO else src):
                end = d.start + len(d.text)
                pieces.extend((src[offset:end], f"/*render-origin:{origin_id(d)}*/"))
                offset = end
            target.write_bytes(("".join(pieces) + src[offset:]).encode())
        else:
            shutil.copy2(ROOT / path, target, follow_symlinks=False)
    print(dest)


def generated_origins(directories, inventory):
    """Only use tagged provenance when removing tags reproduces the observed module byte for byte."""
    authored = {origin_id(d): d for d in inventory}
    known = {}
    for directory in directories:
        files = list(directory.glob("device-*/*.wgsl"))
        if not files:
            raise ValueError(f"{directory}: no captured WGSL")
        has_markers = False
        for path in files:
            text = path.read_bytes().decode("utf-8")
            annotated = {}
            for d in definitions(str(path), text):
                tag = ORIGIN.match(text, d.start + len(d.text))
                if tag:
                    original = authored.get(tag[1])
                    if original is None:
                        raise ValueError(f"{path}: marker from different shader sources")
                    annotated[d.name] = original
            if annotated:
                has_markers = True
                key = hashlib.sha256(ORIGIN.sub("", text).encode()).digest()
                candidates = known.setdefault(key, defaultdict(set))
                for name, origin in annotated.items():
                    candidates[name].add(origin)
        if not has_markers:
            raise ValueError(f"{directory}: no shader provenance markers")
    return known


def resolve(module_text, function, exact, sources):
    matches = exact[function.text]
    if len(matches) > 1:
        entire_files = [d for d in matches if sources[d.path] in module_text]
        if len(entire_files) == 1:
            return entire_files
        # Identical snippets such as fast_acos_4 occur in independently assembled modules.
        # Attribute the copy only if its surrounding source also identifies one file.
        contextual = []
        for d in matches:
            source = sources[d.path]
            end = d.start + len(d.text)
            if source[max(0, d.start - 128):end + 128] in module_text:
                contextual.append(d)
        if len(contextual) == 1:
            return contextual
    return matches


def report(args):
    # Publish both CSV and command details together, including when a later capture is invalid.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        write_report(args, staging)
        staging.rename(args.out)
    print(args.out / "functions.csv")


def write_report(args, out):
    sources = shader_sources()
    source_hashes = hashes(sources)
    inventory = [d for path, src in sources.items() for d in definitions(path, src)]
    tagged = generated_origins(args.origins, inventory)
    exact = defaultdict(list)
    for d in inventory:
        exact[d.text].append(d)
    hits = defaultdict(lambda: {"test": set(), "bench": set()})
    workloads = []
    with (out / "commands.jsonl").open("w") as detail:
        for directory in args.captures:
            run = json.loads((directory / "run.json").read_text())
            captured = dict(run["sources"])
            if SSAO in source_hashes and SSAO not in captured:
                captured[SSAO] = historical_headers(run["revision"])
            if run.get("capture_error") or run["returncode"] != 0 or captured != source_hashes:
                raise ValueError(f"{directory}: unsuccessful run or different WGSL sources")
            count = 0
            label = run["name"]
            for trace in sorted(directory.glob("device-*/trace.ron")):
                device = trace.parent
                result = subprocess.check_output([args.reader.resolve(), device], text=True)
                modules = {}
                for line in result.splitlines():
                    row = json.loads(line)
                    filename = row["module"]
                    if filename not in modules:
                        src = (device / filename).read_bytes().decode("utf-8")
                        if ORIGIN.search(src):
                            raise ValueError(f"{device / filename}: use unmodified shaders for workload captures")
                        original = tagged.get(hashlib.sha256(src.encode()).digest(), {})
                        mapping = {}
                        for d in definitions(filename, src):
                            origins = original.get(d.name)
                            candidates = (sorted(origins, key=lambda x: (x.path, x.line)) if origins
                                          else resolve(src, d, exact, sources))
                            transformed = bool(origins and any(o.text != d.text for o in origins))
                            mapping[d.name] = (candidates, transformed)
                        modules[filename] = mapping
                    matched = {}
                    variants = []
                    for name in row.pop("reachable"):
                        candidates, transformed = modules[filename][name]
                        if transformed:
                            variants.append(name)
                        matched[name] = [f"{d.path}:{d.line}" for d in candidates]
                        if len(candidates) == 1:
                            hits[candidates[0]][run["category"]].add(label)
                    count += 1
                    detail.write(json.dumps({**row, "workload": label, "category": run["category"],
                                             "capture": str(directory.resolve()), "device": device.name, "definitions": matched, "transformed": variants}) + "\n")
            if count == 0:
                raise ValueError(f"{directory}: no submitted shader stages observed")
            workloads.append({key: run[key] for key in ("name", "category", "revision", "command")})
    with (out / "functions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "line", "function", "reachable in tests", "reachable in benchmarks"])
        for d in inventory:
            writer.writerow([d.path, d.line, d.name, *["; ".join(sorted(hits[d][k])) for k in ("test", "bench")]])
    (out / "workloads.json").write_text(json.dumps(workloads, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    rec = modes.add_parser("record")
    rec.add_argument("--parent", type=Path, default=ROOT / "target", help="parent directory for the trace")
    rec.add_argument("category", choices=["test", "bench"])
    rec.add_argument("name")
    rec.add_argument("command", nargs=argparse.REMAINDER)
    prep = modes.add_parser("prepare")
    prep.add_argument("destination", type=Path, help="new source tree with WGSL provenance comments")
    audit = modes.add_parser("report")
    audit.add_argument("--origins", action="append", default=[], type=Path, help="capture directory from the prepared source tree")
    audit.add_argument("--reader", type=Path, required=True, help="built shader_commands example")
    audit.add_argument("--out", type=Path, required=True, help="new report directory")
    audit.add_argument("captures", nargs="+", type=Path)
    args = cli.parse_args()
    {"record": capture, "report": report, "prepare": prepare}[args.mode](args)
