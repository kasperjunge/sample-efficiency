"""The published analysis must work with just its declared inputs."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from reproductions.E029.verify import contrasts


class ReproductionTests(unittest.TestCase):
    def test_isolated_analysis(self):
        package = Path("reproductions/E029")
        manifest = package / "reproduce.toml"
        spec = tomllib.loads(manifest.read_text())
        inputs = json.loads((package / "inputs.json").read_text())
        self.assertEqual(
            inputs["manifest"], hashlib.sha256(manifest.read_bytes()).hexdigest()
        )
        command = spec["reproduction"]["command"]
        with tempfile.TemporaryDirectory() as folder:
            for name in spec["reproduction"]["files"]:
                source = Path(name)
                self.assertEqual(
                    hashlib.sha256(source.read_bytes()).hexdigest(),
                    inputs["files"][name],
                )
                target = Path(folder) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            subprocess.run(
                [sys.executable, "-I", *command[1:]], cwd=folder, check=True, timeout=10
            )
            result = json.loads((Path(folder) / "result.json").read_text())
            expected = spec["expected"]
            self.assertAlmostEqual(
                result[expected["metric"]],
                expected["value"],
                delta=expected["tolerance"],
            )
            self.assertAlmostEqual(result["gain_by_seed"]["42"], 0.012750, delta=5e-7)
            self.assertAlmostEqual(result["gain_by_seed"]["43"], 0.016533, delta=5e-7)

    def test_missing_seed_or_invalid_score(self):
        pair = {"fixed": 1.3, "joint": 1.2}
        protocol = {"seeds": [42, 43]}
        with self.assertRaises(ValueError):
            contrasts({"42": pair}, protocol)
        with self.assertRaises(ValueError):
            contrasts({"42": pair, "43": dict(pair, joint=float("nan"))}, protocol)

    def test_loss_of_advantage_is_visible(self):
        gains = contrasts({"42": {"fixed": 1.2, "joint": 1.3}}, {"seeds": [42]})
        self.assertLess(gains["42"], 0)
