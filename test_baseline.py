import csv
import math
import unittest
from pathlib import Path

from measure import summarize


class BaselineTests(unittest.TestCase):
    def test_recorded_series(self):
        with Path(__file__).with_name("baseline.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 20)
        step = size = 0
        for row in rows:
            self.assertGreater(int(row["step"]), step)
            self.assertGreater(int(row["scored_content_bytes"]), size)
            step, size = int(row["step"]), int(row["scored_content_bytes"])
            self.assertEqual(int(row["targets"]), step * 16 * 512)
            self.assertTrue(0 < float(row["validation_bpb"]) < math.inf)

    def test_readme(self):
        result = summarize(1.25)
        self.assertIn("step 6000 | 195,625,109 bytes | 1.257452 BPB", result)
        self.assertIn("step 6500 | 211,932,947 bytes | 1.244494 BPB", result)
        self.assertIn("105,966,473 scored training bytes", result)
        self.assertIn(result, Path(__file__).with_name("README.md").read_text())

    def test_inclusive_threshold(self):
        self.assertIn("step 6500", summarize(1.2444940623399603))

    def test_outside_range(self):
        self.assertTrue(summarize(3).startswith("First at or below 3: step 200 "))
        self.assertTrue(summarize(1).startswith("No recorded score"))

    def test_invalid_threshold(self):
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                summarize(value)
