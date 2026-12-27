import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import media  # noqa: E402


class InputSummary(unittest.TestCase):
    def test_raw_360_with_other_inputs_is_not_listed_as_skipped(self):
        raw = dict(raw360=True, pano=False, duration=126.0)
        drone = dict(pano=False, duration=213.0, gps=True)
        info = media.summary(dict(photos=["a.jpg"] * 12, panos=[], videos=[raw, drone], skipped=[]))
        self.assertEqual(info["skipped"], [])
        self.assertEqual((info["photos"], info["videos"], info["videoGps"]), (12, 2, 1))


if __name__ == "__main__":
    unittest.main()
