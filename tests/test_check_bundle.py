import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_bundle  # noqa: E402


class HomePaths(unittest.TestCase):
    def test_path_after_other_text_is_found(self):
        self.assertEqual(check_bundle.home_names(b"abc/Users/someone/x"), {"someone"})
        self.assertEqual(check_bundle.home_names(b"lib.rs/home/builder1/.cargo"), {"builder1"})
        self.assertEqual(check_bundle.home_names(b"xC:\\Users\\Bob\\src"), {"bob"})

    def test_web_address_is_not_a_path(self):
        self.assertEqual(check_bundle.home_names(b"// https://www.1024cores.net/home/x/ and http://a.example/Users/y/z"), set())

    def test_path_next_to_a_web_address_is_found(self):
        self.assertEqual(check_bundle.home_names(b"https://a.example/doc /home/someone/x"), {"someone"})

    def test_file_exception_is_only_for_that_file(self):
        self.assertIn("benedikt", check_bundle.FOREIGN_BUILDERS["clrloader.dll"])
        self.assertNotIn("benedikt", check_bundle.KNOWN_BUILDERS)


if __name__ == "__main__":
    unittest.main()
