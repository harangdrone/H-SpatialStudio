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


def _macho(uuid: bytes, extra: bytes = b"") -> bytes:
    import struct
    cmd = struct.pack("<II", 0x1b, 24) + uuid
    return b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", 0x0100000c, 0, 6, 1, len(cmd), 0, 0) + cmd + extra


class PythonOrgPaths(unittest.TestCase):
    GOOD = b"\0" + check_bundle.PYORG_PATH + b"installer/variant/x.c\0"
    SO = "Contents/Frameworks/python3__dot__14/lib-dynload/zlib.cpython-314-darwin.so"

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        d = self.home / "lib/python3.14/lib-dynload"
        d.mkdir(parents=True)
        self.uuid = bytes(range(16))
        (d / "zlib.cpython-314-darwin.so").write_bytes(_macho(self.uuid, b"original"))
        (self.home / "Python").write_bytes(_macho(self.uuid))

    def tearDown(self):
        self.tmp.cleanup()

    def names(self, rel, data):
        return check_bundle.unknown_homes(rel, data, self.home)

    def test_same_build_at_the_known_place_passes(self):
        self.assertEqual(self.names(self.SO, _macho(self.uuid, self.GOOD + self.GOOD)), set())
        self.assertEqual(self.names("Contents/Frameworks/Python.framework/Versions/3.14/Python", _macho(self.uuid, self.GOOD)), set())

    def test_another_name_in_the_same_file_stops(self):
        self.assertEqual(self.names(self.SO, _macho(self.uuid, self.GOOD + b"/Users/someone/x\0")), {"someone"})

    def test_another_path_of_the_same_name_stops(self):
        self.assertEqual(self.names(self.SO, _macho(self.uuid, b"\0/Users/nad/other/x.c\0")), {"nad"})
        self.assertEqual(self.names(self.SO, _macho(self.uuid, self.GOOD + b"/Users/nad/other/x.c\0")), {"nad"})

    def test_another_place_stops(self):
        for rel in ("Contents/MacOS/engines/brush/zlib.cpython-314-darwin.so", "licenses/zlib.cpython-314-darwin.so",
                    "_internal/zlib.cpython-314-darwin.so", "Contents/Frameworks/python3__dot__14/lib-dynload/sub/zlib.cpython-314-darwin.so"):
            self.assertEqual(self.names(rel, _macho(self.uuid, self.GOOD)), {"nad"}, rel)

    def test_another_build_stops(self):
        self.assertEqual(self.names(self.SO, _macho(bytes(16), self.GOOD)), {"nad"})
        self.assertEqual(self.names(self.SO, b"not a mach-o file" + self.GOOD), {"nad"})
        self.assertEqual(self.names("Contents/Frameworks/python3__dot__14/lib-dynload/other.so", _macho(self.uuid, self.GOOD)), {"nad"})

    def test_no_python_home_stops(self):
        self.assertEqual(check_bundle.unknown_homes(self.SO, _macho(self.uuid, self.GOOD), None), {"nad"})

    def test_only_an_app_folder_uses_this_rule(self):
        root = Path(self.tmp.name) / "HSpatialStudio"
        f = root / self.SO
        f.parent.mkdir(parents=True)
        f.write_bytes(_macho(self.uuid, self.GOOD))
        self.assertEqual(len(check_bundle.check_release(root)), 1)
        self.assertEqual(check_bundle.check_release(root, self.home), [])


if __name__ == "__main__":
    unittest.main()
