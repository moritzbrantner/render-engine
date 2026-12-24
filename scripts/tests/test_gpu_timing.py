"""scripts/gpu-timing.sh keeps a timing from taking the desktop down, with a stand-in `nvidia-smi`."""

import os
import pathlib
import subprocess
import tempfile
import time
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "gpu-timing.sh"
# Reports the free MiB of the file `free`; for `hang` it never answers.
NVIDIA_SMI = """#!/usr/bin/env bash
[[ "$*" == *query-compute-apps* ]] && exit 0
free="$(cat "$FAKE/free")"
[[ "$free" == hang ]] && exec sleep 60
printf 'FB Memory Usage\\n  Free : 1 MiB\\nBAR1 Memory Usage\\n  Total : 256 MiB\\n  Free : %s MiB\\n' "$free"
"""
JOURNALCTL = '#!/bin/sh\ncat "$FAKE/journal"\n'


def running(pid):
    """Whether `pid` runs: a killed process may stay a zombie until its new parent reaps it."""
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class GpuTiming(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = pathlib.Path(scratch.name)
        for name, text in {"nvidia-smi": NVIDIA_SMI, "journalctl": JOURNALCTL}.items():
            (self.dir / name).write_text(text)
            (self.dir / name).chmod(0o755)
        (self.dir / "journal").write_text("")
        self.free("200")

    def free(self, value):
        (self.dir / "free").write_text(value)

    def start(self, *args, **env):
        env = {
            **os.environ,
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "FAKE": str(self.dir),
            "GPU_TIMING_LOCK": str(self.dir / "lock"),
            "GPU_TIMING_REST": "0",
            **env,
        }
        return subprocess.Popen(
            ["bash", SCRIPT, *args], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    def finish(self, process):
        out, err = process.communicate(timeout=40)
        return process.returncode, out, err

    def start_child(self):
        """A timing whose command started another through `timeout`, which leaves its group."""
        child = self.dir / "child"
        process = self.start("run", "--", "bash", "-c", f"timeout 50 sh -c 'echo $$ > {child}; exec sleep 50'; true")
        deadline = time.time() + 10
        while not (child.exists() and child.read_text().strip()) and time.time() < deadline:
            time.sleep(0.05)
        return process, child.read_text().strip()

    def test_a_safe_command_keeps_its_output_and_status(self):
        status, out, err = self.finish(self.start("run", "--", "bash", "-c", "echo done; exit 7"))
        self.assertEqual((status, out), (7, "done\n"), err)

    def check_stops(self, reason, upset):
        process, child = self.start_child()
        self.assertTrue(running(child))
        upset()
        status, _, err = self.finish(process)
        self.assertEqual(status, 75, err)
        self.assertIn(reason, err)
        self.assertFalse(running(child), "it left a process on the GPU")

    def test_a_filling_window_stops_everything_it_started(self):
        self.check_stops("only 20 MiB", lambda: self.free("20"))

    def test_a_driver_fault_stops_everything_it_started(self):
        fault = "kernel: NVRM: Xid (PCI:0000:07:00): 119, Timeout\n"
        self.check_stops("logged a fault", lambda: (self.dir / "journal").write_text(fault))

    def test_a_hung_driver_stops_everything_it_started(self):
        self.check_stops("does not answer", lambda: self.free("hang"))

    def test_stopping_the_timing_stops_its_command(self):
        process, child = self.start_child()
        process.terminate()
        self.finish(process)
        time.sleep(0.2)
        self.assertFalse(running(child), "it left a process on the GPU")

    def test_it_does_not_start_into_a_full_window(self):
        self.free("100")
        status, out, err = self.finish(self.start("run", "--", "echo", "ran", GPU_TIMING_WAIT="0"))
        self.assertEqual((status, out), (75, ""), err)

    def test_an_ab_run_alternates(self):
        status, out, err = self.finish(self.start("ab", "--rounds", "2", "--a", "echo x", "--b", "echo y"))
        self.assertEqual((status, out), (0, "a1 x\nb1 y\nb2 y\na2 x\n"), err)

    def test_an_ab_run_ends_with_the_command_that_was_stopped(self):
        command = f"echo run >> {self.dir}/runs; echo 20 > {self.dir}/free; sleep 20"
        status, _, err = self.finish(self.start("ab", "--a", command, "--b", command))
        self.assertEqual(status, 75, err)
        self.assertEqual((self.dir / "runs").read_text(), "run\n")


if __name__ == "__main__":
    unittest.main()
