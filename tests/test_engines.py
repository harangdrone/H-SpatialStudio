"""Which COLMAP program is used: python -m unittest tests.test_engines"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "app"), str(Path(__file__).resolve().parent.parent / "recon")]
import engines


class Colmap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name) / "engines" / "colmap" / "bin"
        self.bin.mkdir(parents=True)
        (self.bin.parent / "BUILD-INFO.txt").write_text("x")
        for n in ("colmap", "colmap-avx2"):
            (self.bin / (n + engines.EXE)).write_bytes(b"x")
        for p in (mock.patch.object(engines, "app_dir", lambda: Path(self.tmp.name)), mock.patch.dict("os.environ", {"HD_COLMAP": ""})):
            p.start()
            self.addCleanup(p.stop)

    def test_avx2_program_when_the_cpu_has_it(self):
        with mock.patch.object(engines, "cpu_has_avx2", lambda: True):
            self.assertEqual(Path(engines.find_colmap()).stem, "colmap-avx2")

    def test_first_program_without_avx2(self):
        with mock.patch.object(engines, "cpu_has_avx2", lambda: False):
            self.assertEqual(Path(engines.find_colmap()).stem, "colmap")

    def test_first_program_when_the_package_has_no_second_one(self):
        (self.bin / ("colmap-avx2" + engines.EXE)).unlink()
        with mock.patch.object(engines, "cpu_has_avx2", lambda: True):
            self.assertEqual(Path(engines.find_colmap()).stem, "colmap")

    def test_other_systems_are_not_asked(self):
        if sys.platform != "win32":
            self.assertFalse(engines.cpu_has_avx2())


if __name__ == "__main__":
    unittest.main()
