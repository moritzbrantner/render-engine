"""Regression cases for the native renderer inventory's compiler-location join."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "native-function-coverage.py"))


class NativeFunctionCoverage(unittest.TestCase):
    def test_generic_instances_and_methods_with_the_same_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = Path("kits/src/files.rs")

            def method(line):
                return {"name": "read", "crate_id": 0, "attrs": [],
                        "span": {"filename": str(source), "begin": [line, 5]},
                        "inner": {"function": {"has_body": True, "header": {"is_const": line == 30}}}}

            index = {str(i): method(i * 10) for i in [1, 2, 3, 4]}
            index["5"] = {"attrs": ["automatically_derived"], "crate_id": 0, "span": None,
                          "inner": {"impl": {"items": [4]}}}
            doc = root / "rustdoc.json"
            doc.write_text(json.dumps({"includes_private": True, "index": index}))
            functions = audit["inventory"](root, [doc])
            self.assertEqual(len(functions), 3)
            self.assertEqual(functions[source, 30, 5], ("read", True))

            def entry(name, line, count):
                return {"name": name, "count": count, "filenames": [str(root / source)],
                        "regions": [[line, 5, line, 55, count, 0, 0, 0]]}

            # A closure inside the second method is a separate LLVM entry. Its execution
            # cannot establish that the specific entry counter of the method ran.
            entries = [entry("read<Fn<closure>>", 10, 7), entry("read<Other>", 10, 0),
                       entry("read", 20, 0), entry("read::closure", 22, 8)]
            profile = root / "suite.json"
            profile.write_text(json.dumps({"data": [{"functions": entries}]}))
            profiles = [(profile, audit["trace"](root, profile, functions))]
            self.assertEqual(audit["observations"]((source, 10, 5), profiles), ("entered", str(profile)))
            self.assertEqual(audit["observations"]((source, 20, 5), profiles), ("zero", ""))
            self.assertEqual(audit["observations"]((source, 30, 5), profiles), ("unmapped", ""))


if __name__ == "__main__":
    unittest.main()
