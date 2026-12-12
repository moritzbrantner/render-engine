import csv
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("shader_coverage", Path(__file__).parents[1] / "trace-shader-functions.py")
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)


class ShaderCoverageTest(unittest.TestCase):
    def test_commented_declarations_and_braces_do_not_change_definitions(self):
        src = "/* /* fn inner() { */ } */\n// fn fake() {}\nfn real() { /* } */ if true {} }"
        only, = coverage.definitions("module", src)
        self.assertEqual((only.name, only.line, only.text), ("real", 3, src.splitlines()[2]))

    def test_report_distinguishes_unobserved_ambiguous_and_generated_helpers(self):
        sources = {
            "first.wgsl": "fn shared() {}\nfn used() {}",
            "second.wgsl": "fn shared() {}\nfn unused() {}",
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = {"category": "test", "name": "draw", "command": ["test"],
                   "revision": "fixture", "sources": coverage.hashes(sources), "returncode": 0}
            capture = root / "capture"
            device = capture / "device-1-0"
            device.mkdir(parents=True)
            (device / "trace.ron").touch()
            (device / "shader.wgsl").write_text("fn shared() {}\nfn generated() {}\nfn used() {}")
            (capture / "run.json").write_text(json.dumps(run))
            row = {"module": "shader.wgsl", "stage": "vertex", "entry": "used", "command": "draw",
                   "count": 1, "reachable": ["used", "shared", "generated"]}
            args = SimpleNamespace(out=root / "report", captures=[capture], reader=root / "reader", origins=[])
            with patch.object(coverage, "shader_sources", return_value=sources), patch.object(
                coverage.subprocess, "check_output", return_value=json.dumps(row)
            ):
                coverage.report(args)
                with (args.out / "functions.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 4)
                self.assertEqual([r["function"] for r in rows if r["reachable in tests"]], ["used"])
                self.assertFalse(any(r["reachable in benchmarks"] for r in rows))
                matches = json.loads((args.out / "commands.jsonl").read_text())["definitions"]
                self.assertEqual(matches["shared"], ["first.wgsl:1", "second.wgsl:1"])
                self.assertEqual(matches["generated"], [])
                marked = root / "marked" / "device-1-0"
                marked.mkdir(parents=True)
                unused = next(d for d in coverage.definitions("second.wgsl", sources["second.wgsl"])
                              if d.name == "unused")
                code = (device / "shader.wgsl").read_text()
                tagged = code.replace("fn generated() {}", f"fn generated() {{}}/*render-origin:{coverage.origin_id(unused)}*/")
                (marked / "data1.wgsl").write_text(tagged)
                args.out = root / "variant-report"
                args.origins = [marked.parent]
                coverage.report(args)
                result = json.loads((args.out / "commands.jsonl").read_text())
                self.assertEqual(result["definitions"]["generated"], ["second.wgsl:2"])
                self.assertEqual(result["transformed"], ["generated"])
                (marked / "data1.wgsl").write_text(tagged + "// a different module")
                args.out = root / "unmatched-variant"
                coverage.report(args)
                result = json.loads((args.out / "commands.jsonl").read_text())
                self.assertEqual(result["definitions"]["generated"], [])
                (device / "shader.wgsl").write_text(tagged)
                args.out = root / "marked-workload"
                with self.assertRaisesRegex(ValueError, "unmodified shaders"):
                    coverage.report(args)
                (device / "shader.wgsl").write_text(code)
                (marked / "data1.wgsl").write_text(code)
                with self.assertRaisesRegex(ValueError, "no shader provenance markers"):
                    coverage.report(args)
                args.origins = []
                run["returncode"] = 1
                (capture / "run.json").write_text(json.dumps(run))
                args.out = root / "failed-report"
                with self.assertRaises(ValueError):
                    coverage.report(args)
                self.assertFalse(args.out.exists())


if __name__ == "__main__":
    unittest.main()
