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

    def test_falls_back_once_when_the_avx2_program_does_not_start(self):
        import subprocess
        avx2 = str(self.bin / ("colmap-avx2" + engines.EXE))
        with mock.patch.object(subprocess, "run", lambda *a, **k: mock.Mock(returncode=0xC000001D)):
            got, note = engines.colmap_that_starts(avx2)
        self.assertEqual(Path(got).stem, "colmap")
        self.assertIn("did not start", note)
        with mock.patch.object(subprocess, "run", lambda *a, **k: mock.Mock(returncode=0)):
            self.assertEqual(engines.colmap_that_starts(avx2), (avx2, ""))
        self.assertEqual(engines.colmap_that_starts(str(self.bin / ("colmap" + engines.EXE)))[1], "")

    def test_other_systems_are_not_asked(self):
        if sys.platform != "win32":
            self.assertFalse(engines.cpu_has_avx2())


class EngineAddresses(unittest.TestCase):
    def test_each_platform_has_its_release(self):
        w, m = engines.engine_assets("win-cuda"), engines.engine_assets("mac-arm64")
        for k in ("colmap", "media"):
            self.assertIn("/releases/download/r3/", w[k]["url"])
            self.assertEqual(w[k]["tag"], "r3")
            self.assertIn("/releases/download/r1/", m[k]["url"])
            self.assertEqual(m[k]["tag"], "r1")
            self.assertTrue(w[k]["sha256"].endswith(".zip.sha256") and m[k]["sha256"].endswith(".tar.xz.sha256"))


class FeatureThreads(unittest.TestCase):
    def test_fits_the_memory(self):
        # 12.6-megapixel photos on a PC with 64 GB of which 45 GB are free: far fewer than its 32 threads
        n = engines.feature_threads(12.6, 4096, cores=32, memory=(64.0, 45.0))
        self.assertTrue(8 <= n <= 11, n)
        self.assertLessEqual(n * 2.6, 45.0 * 0.7)                     # measured 2.6 GB a thread
        self.assertEqual(engines.feature_threads(12.6, 4096, cores=32, memory=(8.0, 2.0)), 1)      # never zero
        self.assertEqual(engines.feature_threads(1.2, 1280, cores=8, memory=(16.0, 10.0)), 8)       # small photos: all cores
        self.assertEqual(engines.feature_threads(12.6, 4096, cores=32, memory=(0.0, 0.0)), 4)       # memory unknown: careful
        # a 48-megapixel photo is extracted at 3200 px like a 12-megapixel one: a few threads fewer, not one or two
        self.assertTrue(6 <= engines.feature_threads(48.8, 8064, cores=32, memory=(64.0, 45.0)) <= n)

    def test_raw_360_lens_calibration_fits_the_memory(self):
        # 1920 px fisheye images: about 1.1 GB a thread measured, so a 32-thread PC must not use every thread
        side = 1920
        for total, avail in ((32.0, 20.0), (16.0, 10.0)):
            n = engines.feature_threads(side * side / 1e6, side, cores=32, memory=(total, avail))
            self.assertTrue(1 <= n < 32, n)
            self.assertLessEqual(n * 1.3, avail * 0.7)

    def test_every_feature_extraction_gets_a_thread_count(self):
        import re
        src = (Path(__file__).resolve().parents[1] / "app" / "pipeline.py").read_text(encoding="utf-8")
        calls = [m.start() for m in re.finditer(r'self\.run\(\[colmap, "feature_extractor"', src)]
        self.assertTrue(calls)
        for at in calls:
            self.assertIn("--FeatureExtraction.num_threads", src[at:src.index("env=env", at)])

    def test_memory_is_read_on_this_computer(self):
        total, avail = engines.memory_gb()
        self.assertGreater(total, 1.0)
        self.assertTrue(0 < avail <= total)

    def test_codes_of_a_program_that_ran_out_of_memory(self):
        for c in (0xC0000409, 0xC0000409 - (1 << 32), -9, 137):
            self.assertIn(c, engines.MEMORY_CODES)
        self.assertNotIn(1, engines.MEMORY_CODES)

    def test_largest_photo(self):
        import pipeline
        from PIL import Image
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        (Path(d.name) / "a").mkdir()
        Image.new("RGB", (400, 300)).save(Path(d.name) / "a" / "small.jpg")
        Image.new("RGB", (2000, 1500)).save(Path(d.name) / "big.jpg")
        self.assertEqual(pipeline.largest_photo(Path(d.name)), (3.0, 2000))
        self.assertEqual(pipeline.largest_photo(Path(d.name) / "none"), (12.0, 0))


@unittest.skipIf(sys.platform == "win32", "uses shell scripts as stand-ins for the programs")
class RunFallsBack(unittest.TestCase):
    def test_step_runs_again_with_the_first_program(self):
        import pipeline
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        avx2, plain = Path(d.name) / "colmap-avx2", Path(d.name) / "colmap"
        avx2.write_text("#!/bin/sh\nexit 7\n")
        plain.write_text("#!/bin/sh\necho ran $1 > \"$2\"\n")
        for f in (avx2, plain):
            f.chmod(0o755)
        job = mock.Mock(_cancel=False)
        lines = []
        job.log = lines.append
        job.run = lambda *a, **k: pipeline.Job.run(job, *a, **k)
        with mock.patch.object(pipeline, "ILLEGAL_INSTRUCTION", {7}):
            pipeline.Job.run(job, [avx2, "matcher", Path(d.name) / "out.txt"])
        self.assertEqual((Path(d.name) / "out.txt").read_text().strip(), "ran matcher")
        self.assertTrue(any("running colmap" in x for x in lines), lines)
        # stopped by the user: never read as "ran out of memory", whatever the exit code of the stopped program
        import engines as eng
        plain.write_text("#!/bin/sh\nkill -9 $$\n")
        job._cancel = True
        with self.assertRaises(pipeline.Cancelled):
            pipeline.Job.run(job, [plain, "x"])
        self.assertFalse(issubclass(pipeline.Cancelled, RuntimeError))        # the retry of the feature step catches RuntimeError only
        job._cancel = False
        with self.assertRaises(RuntimeError):
            pipeline.Job.run(job, [plain, "x"])
        self.assertIn(job.last_code, eng.MEMORY_CODES)                         # the same code without a stop does count
        # the position lines that COLMAP prints for a photo stay out of the log, also when the program fails
        plain.write_text("#!/bin/sh\necho '  GPS:             LAT=12.345678, LON=98.765432, ALT=10.000'\necho 'error: last words'\nexit 3\n")
        del lines[:]
        with self.assertRaises(RuntimeError):
            pipeline.Job.run(job, [plain, "x"])
        self.assertTrue(any("last words" in x for x in lines), lines)
        self.assertFalse(any("LAT=" in x or "12.345678" in x for x in lines), lines)
        plain.write_text("#!/bin/sh\necho ran $1 > \"$2\"\n")
        avx2.write_text("#!/bin/sh\nexit 3\n")                     # any other failure is not retried
        with mock.patch.object(pipeline, "ILLEGAL_INSTRUCTION", {7}), self.assertRaises(RuntimeError):
            pipeline.Job.run(job, [avx2, "matcher", Path(d.name) / "out2.txt"])
        self.assertFalse((Path(d.name) / "out2.txt").exists())



@unittest.skipIf(sys.platform == "win32", "uses a shell script as a stand-in for the program")
class MediaNote(unittest.TestCase):
    def test_what_the_program_says_when_done_reaches_the_caller(self):
        import struct
        import osmedia
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        rec = Path(d.name) / "rec.bin"
        rec.write_bytes(struct.pack("<dIIII", 0.5, 0, 2, 1, 1) + bytes([7, 9]))
        exe = Path(d.name) / "hs-media"
        exe.write_text(f"#!/bin/sh\necho 'track 0: Card A, Decoder B' >&2\ncat '{rec}'\n")
        exe.chmod(0o755)
        said, old_find, old_note = [], osmedia.find, osmedia.NOTE
        self.addCleanup(lambda: (setattr(osmedia, "find", old_find), setattr(osmedia, "NOTE", old_note)))
        osmedia.find = lambda: str(exe)
        osmedia.NOTE = said.append
        got = list(osmedia.frames("x.mp4", [0]))
        self.assertEqual((got[0][0], got[0][1], got[0][2].tolist()), (0.5, 0, [[7, 9]]))
        self.assertEqual(said, ["track 0: Card A, Decoder B"])
        exe.write_text("#!/bin/sh\necho 'no decoder' >&2\nexit 2\n")
        with self.assertRaises(osmedia.OSMediaError):
            list(osmedia.frames("x.mp4", [0]))


if __name__ == "__main__":
    unittest.main()
