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

    def test_text_run_together_is_found(self):
        self.assertEqual(check_bundle.home_names(b"already borrowed/Users/someone/.cargo/registry"), {"someone"})

    def test_path_right_after_a_web_address_is_found(self):
        self.assertEqual(check_bundle.home_names(b"see https://docs.rs/getrandom/Users/someone/.cargo/registry/"), {"someone"})

    def test_extensions_package_stops_the_check(self):
        import tempfile
        from pathlib import Path as P
        with tempfile.TemporaryDirectory() as d:
            (P(d) / "onnxruntime_extensions").mkdir()
            self.assertTrue(any("outside services" in x for x in check_bundle.check(P(d))))

    def test_only_the_one_known_address_is_not_a_path(self):
        self.assertEqual(check_bundle.home_names(b"// http://www.1024cores.net/home/lock-free-algorithms/queues"), set())
        self.assertEqual(check_bundle.home_names(b"https://a.example/home/someone/x"), {"someone"})
        self.assertEqual(check_bundle.home_names(b"1024cores.net/home/other/x"), {"other"})

    def test_file_exception_needs_name_and_content(self):
        import hashlib
        from pathlib import Path as P
        key = next(k for k in check_bundle.FOREIGN_BUILDERS if k[0] == "clrloader.dll")
        self.assertEqual(check_bundle.foreign_ok(P("ClrLoader.dll"), b"other content"), set())
        self.assertNotIn("benedikt", check_bundle.KNOWN_BUILDERS)
        self.assertEqual(len(key[1]), len(hashlib.sha256(b"").hexdigest()))
        self.assertEqual(check_bundle.foreign_ok(P("THIRD-PARTY-LICENSES.txt"), b"x"), {"radzivon"})


if __name__ == "__main__":
    unittest.main()
