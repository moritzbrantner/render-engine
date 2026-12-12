"""List native Rust renderer and kit functions observed by test and benchmark profiles."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def inventory(root, documents):
    functions = {}
    for path in documents:
        doc = json.loads(path.read_bytes())
        if not doc["includes_private"]:
            raise ValueError(f"{path}: generate rustdoc JSON with --document-private-items")
        index = doc["index"]
        derived = {
            str(method)
            for item in index.values()
            if "automatically_derived" in item["attrs"] and "impl" in item["inner"]
            for method in item["inner"]["impl"]["items"]
        }
        for item_id, item in index.items():
            span = item["span"]
            if item["crate_id"] or item_id in derived or not span:
                continue
            function = item["inner"].get("function")
            if not function or not function["has_body"]:
                continue
            source = Path(span["filename"])
            if source.is_absolute() and source.is_relative_to(root):
                source = source.relative_to(root)
            if source.is_relative_to("src") or source.is_relative_to("kits/src"):
                functions[source, *span["begin"]] = item["name"], function["header"]["is_const"]
    if not functions:
        raise ValueError("no native renderer or kit function definitions in rustdoc input")
    return functions


def trace(root, path, functions):
    """Match the first LLVM region to the definition, including distinct generic instantiations."""
    observed = {}
    report = json.loads(path.read_bytes())
    for export in report["data"]:
        for entry in export["functions"]:
            if not entry["regions"]:
                continue
            line, column, _, _, _, file_id, *_ = entry["regions"][0]
            source = Path(entry["filenames"][file_id])
            if source.is_absolute():
                if not source.is_relative_to(root):
                    continue
                source = source.relative_to(root)
            key = source, line, column
            if key in functions:
                observed[key] = observed.get(key, False) or entry["count"] > 0
    return observed


def profiles(root, paths, functions):
    results = []
    for path in paths:
        observed = trace(root, path, functions)
        if not observed:
            print(f"{path}: no matching native definitions", file=sys.stderr)
        results.append((path, observed))
    if not any(observed for _, observed in results):
        raise ValueError("none of the supplied profiles in this group match the native inventory")
    return results


def observations(key, profiles):
    entered = [str(path) for path, observed in profiles if observed.get(key)]
    if entered:
        return "entered", "; ".join(entered)
    return ("zero" if any(key in observed for _, observed in profiles) else "unmapped"), ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rustdoc", nargs="+", required=True, type=Path)
    parser.add_argument("--tests", nargs="+", required=True, type=Path)
    parser.add_argument("--benchmarks", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if {p.resolve() for p in args.tests} & {p.resolve() for p in args.benchmarks}:
        parser.error("supply independently collected test and benchmark profiles")
    functions = inventory(root, args.rustdoc)
    tests = profiles(root, args.tests, functions)
    benchmarks = profiles(root, args.benchmarks, functions)
    writer = csv.writer(sys.stdout)
    writer.writerow(["source", "line", "column", "function", "const fn", "tests", "benchmarks",
                     "test profiles entered", "benchmark profiles entered"])
    summary = Counter()
    for key, (name, is_const) in sorted(functions.items()):
        test, test_paths = observations(key, tests)
        bench, bench_paths = observations(key, benchmarks)
        writer.writerow([*key, name, "yes" if is_const else "no", test, bench, test_paths, bench_paths])
        summary[test, bench] += 1
    for (test, bench), count in sorted(summary.items()):
        print(f"{count:4d}  tests={test}  benchmarks={bench}", file=sys.stderr)


if __name__ == "__main__":
    main()
