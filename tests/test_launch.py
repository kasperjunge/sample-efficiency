import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.E029 import run
from sample_efficiency.provenance import provenance


class LaunchTests(unittest.TestCase):
    def test_protocol_and_provenance_before_first_update(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "run"
            argv = [
                "run.py",
                "--device",
                "cpu",
                "--directory",
                str(path),
                "--seconds",
                "60",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run, "provenance", return_value={"commit": "test"}),
                patch.object(
                    subprocess, "run", side_effect=subprocess.TimeoutExpired("train", 1)
                ) as launch,
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                run.main()
            record = json.loads((path / "run.json").read_text())
            self.assertEqual(record["provenance"]["commit"], "test")
            self.assertEqual(record["options"]["seeds"], [42, 43])
            command = launch.call_args.args[0]
            self.assertEqual(command[1:3], ["-m", "sample_efficiency.train"])
            self.assertEqual(command[command.index("--steps") + 1], "3251")
            self.assertEqual(command[command.index("--arm") + 1], "A")
            self.assertEqual(command[command.index("--seed") + 1], "42")

    def test_provenance_without_git(self):
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            record = provenance()
        self.assertIsNone(record["commit"])
        self.assertIsNone(record["dirty"])
        self.assertEqual(len(record["sha256"]["uv.lock"]), 64)
