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
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sources = {
            "first.wgsl": "fn shared() {}\nfn used() {}",
            "second.wgsl": "fn shared() {}\nfn unused() {}",
        }
        self.code = "fn shared() {}\nfn generated() {}\nfn used() {}"
        row = {"module": "shader.wgsl", "stage": "vertex", "entry": "used", "command": "draw",
               "count": 1, "reachable": ["used", "shared", "generated"]}
        for mock in (patch.object(coverage, "shader_sources", return_value=self.sources),
                     patch.object(coverage.subprocess, "check_output", return_value=json.dumps(row))):
            mock.start()
            self.addCleanup(mock.stop)
        self.args = SimpleNamespace(out=self.root / "report", captures=[], reader=self.root / "reader", origins=[])

    def capture(self, category, name, **updates):
        directory = self.root / name
        device = directory / "device-1-0"
        device.mkdir(parents=True)
        (device / "trace.ron").touch()
        shader = device / "shader.wgsl"
        shader.write_text(self.code)
        metadata = {"category": category, "name": name, "command": ["render"], "revision": "fixture",
                    "sources": coverage.hashes(self.sources), "returncode": 0, **updates}
        (directory / "run.json").write_text(json.dumps(metadata))
        self.args.captures.append(directory)
        return shader

    def test_commented_declarations_and_braces_do_not_change_definitions(self):
        src = "/* /* fn inner() { */ } */\n// fn fake() {}\nfn real() { /* } */ if true {} }"
        only, = coverage.definitions("module", src)
        self.assertEqual((only.name, only.line, only.text), ("real", 3, src.splitlines()[2]))

    def test_inline_headers_identify_duplicate_names_at_their_rust_source_lines(self):
        names = ["PREPASS_INPUT", "MAIN_PASS_INPUT", "PREPASS_OUTPUT", "MAIN_PASS_OUTPUT"]
        src = "fn rust_helper() {}\n" + "".join(
            f'const {name}: &str = "\nfn shader() -> u32 {{ return {i}u; }}\n";\n'
            for i, name in enumerate(names)
        )
        headers = coverage.ssao_headers(src)
        defs = list(coverage.definitions("source.rs", headers))
        self.assertEqual([(d.name, d.line) for d in defs], [("shader", line) for line in [3, 6, 9, 12]])
        for d in defs:
            self.assertEqual(src[d.start:d.start + len(d.text)], d.text)

    def test_workloads_are_separate_and_only_unique_origins_get_hits(self):
        self.capture("test", "correctness")
        self.capture("bench", "timing")
        coverage.report(self.args)
        with (self.args.out / "functions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual([(r["function"], r["reachable in tests"], r["reachable in benchmarks"])
                          for r in rows if r["reachable in tests"] or r["reachable in benchmarks"]],
                         [("used", "correctness", "timing")])
        commands = [json.loads(row) for row in (self.args.out / "commands.jsonl").read_text().splitlines()]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertEqual(command["definitions"]["shared"], ["first.wgsl:1", "second.wgsl:1"])
            self.assertEqual(command["definitions"]["generated"], [])

    def test_renamed_helper_requires_an_exact_module_match(self):
        shader = self.capture("test", "draw")
        marked = self.root / "marked" / "device-1-0"
        marked.mkdir(parents=True)
        self.args.origins = [marked.parent]
        origin = next(d for d in coverage.definitions("second.wgsl", self.sources["second.wgsl"])
                      if d.name == "unused")
        tagged = self.code.replace("fn generated() {}", f"fn generated() {{}}/*render-origin:{coverage.origin_id(origin)}*/")
        module = marked / "data1.wgsl"
        module.write_text(tagged)
        coverage.report(self.args)
        result = json.loads((self.args.out / "commands.jsonl").read_text())
        self.assertEqual(result["definitions"]["generated"], ["second.wgsl:2"])
        self.assertEqual(result["transformed"], ["generated"])

        module.write_text(tagged + "// a different module")
        self.args.out = self.root / "unmatched-variant"
        coverage.report(self.args)
        result = json.loads((self.args.out / "commands.jsonl").read_text())
        self.assertEqual(result["definitions"]["generated"], [])

        shader.write_text(tagged)
        self.args.out = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "unmodified shaders"):
            coverage.report(self.args)
        module.write_text(self.code)
        with self.assertRaisesRegex(ValueError, "no shader provenance markers"):
            coverage.report(self.args)

    def test_record_rejects_an_annotated_binary_even_when_the_command_succeeds(self):
        def run(_command, *, cwd, env, stdout, stderr):
            device = Path(env["RENDER_SHADER_TRACE_DIR"]) / "device-1-0"
            device.mkdir()
            (device / "trace.ron").touch()
            (device / "shader.wgsl").write_text("fn a() {}/*render-origin:" + "0" * 64 + "*/")
            return SimpleNamespace(returncode=0)

        args = SimpleNamespace(command=["render"], category="test", name="draw", parent=self.root)
        with patch.object(coverage.subprocess, "run", side_effect=run):
            with self.assertRaisesRegex(RuntimeError, "separate Cargo target directories"):
                coverage.capture(args)
        metadata, = self.root.glob("shader-work.*/run.json")
        self.assertIn("provenance markers", json.loads(metadata.read_text())["capture_error"])

    def test_later_failed_or_stale_capture_does_not_publish_a_partial_report(self):
        self.capture("test", "good")
        for name, updates in [("failed", {"returncode": 1}), ("stale", {"sources": {}})]:
            with self.subTest(name):
                self.capture("bench", name, **updates)
                with self.assertRaisesRegex(ValueError, "unsuccessful run or different WGSL sources"):
                    coverage.report(self.args)
                self.assertFalse(self.args.out.exists())
                self.args.captures.pop()


if __name__ == "__main__":
    unittest.main()
