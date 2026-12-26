import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pipeline  # noqa: E402


class SplatCapText(unittest.TestCase):
    def run_cap(self, limit):
        lines = []
        with mock.patch.object(pipeline, "gpu_total_gb", return_value=10.7), mock.patch.object(sys, "platform", "darwin"):
            cap = pipeline.engine_splat_cap(3810, True, log=lines.append, pano=True, limit=limit)
        return cap, lines[0]

    def test_shows_quality_limit_when_lower(self):
        cap, line = self.run_cap(1_500_000)
        self.assertGreater(cap, 1_500_000)          # 돌려주는 값(식)은 그대로
        self.assertIn("1.50", line)
        self.assertNotIn(f"{cap / 1e6:.2f}", line)

    def test_shows_formula_when_no_limit(self):
        cap, line = self.run_cap(None)
        self.assertIn(f"{cap / 1e6:.2f}", line)

    def test_shows_formula_when_limit_higher(self):
        cap, line = self.run_cap(9_000_000)
        self.assertIn(f"{cap / 1e6:.2f}", line)
        self.assertNotIn("9.00", line)


if __name__ == "__main__":
    unittest.main()
