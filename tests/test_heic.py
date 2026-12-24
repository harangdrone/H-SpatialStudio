"""HEIC photos open like camera JPGs: same pixels layout, sRGB colours, EXIF kept, bad files skipped with a reason.

data/quad.heic is a drawn picture (not a photo): 700x500 in two tiles, Display P3, stored sideways (orientation 6),
with a thumbnail, GPS and exposure data. Quadrants: red, green / blue, grey.
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "recon")]
import heic  # noqa: E402
import media  # noqa: E402
from hd_align import read_gps  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

QUAD = ROOT / "tests" / "data" / "quad.heic"
SRGB = [(193, 68, 73), (38, 155, 66), (77, 77, 185), (128, 128, 128)]      # the drawn P3 values in sRGB


def can_decode():
    """The pictures are decoded by the operating system; without its decoder (or the helper program) these tests cannot run."""
    try:
        heic.register()
        with Image.open(QUAD) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001
        return False


def corners(im):
    a = np.asarray(im.convert("RGB")).astype(int); h, w = a.shape[:2]
    return [a[y, x] for y in (h // 4, h * 3 // 4) for x in (w // 4, w * 3 // 4)]


@unittest.skipUnless(can_decode(), "no system HEIC decoder on this computer")
class Heic(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def put(self, name, data=None):
        p = self.d / name
        p.write_bytes(QUAD.read_bytes() if data is None else data)
        return p

    def test_pixels_and_colour(self):
        with Image.open(QUAD) as im:
            self.assertEqual((im.format, im.size, im.getexif()[0x0112]), ("HEIC", (700, 500), 6))
            for got, want in zip(corners(im), SRGB):
                self.assertLess(np.abs(got - want).max(), 6, (got, want))
            up = ImageOps.exif_transpose(im)
        self.assertEqual(up.size, (500, 700))                       # turned once
        self.assertLess(np.abs(corners(up)[1] - SRGB[0]).max(), 6)  # clockwise: top left goes to top right

    def test_prepared_jpg_keeps_exif(self):
        dst = self.d / "out" / "a.jpg"
        media.prep_photo(QUAD, dst, 350)
        with Image.open(dst) as im:
            self.assertEqual((im.format, im.size, im.getexif()[0x0112]), ("JPEG", (350, 250), 6))
        for p in (QUAD, dst):
            la, lo, al, kind = read_gps(p)
            self.assertAlmostEqual(la, 37.5, 6); self.assertAlmostEqual(lo, 127.25, 6); self.assertAlmostEqual(al, 50, 3)
            self.assertAlmostEqual(media.photo_ev(p), 8.6439, 3)
            self.assertEqual(media.photo_time(p).isoformat(), "2026-01-02T03:04:05")

    def test_rotation_comes_from_the_heif_property(self):
        b = QUAD.read_bytes(); i = b.index(b"irot") + 4
        for turn, want in ((0, 1), (1, 8), (2, 3), (3, 6)):         # EXIF inside still says 6
            p = self.put("r.heic", b[:i] + bytes([turn]) + b[i + 1:])
            with Image.open(p) as im:
                self.assertEqual(im.getexif()[0x0112], want)

    def test_decoder_that_turns_the_picture_gives_the_same_pixels(self):
        import osmedia
        from unittest import mock
        real = osmedia.image
        b = QUAD.read_bytes(); i = b.index(b"irot") + 4
        for turn in (0, 1, 2, 3):
            p = self.put("w.heic", b[:i] + bytes([turn]) + b[i + 1:])
            with Image.open(p) as im:
                want, orient = np.asarray(im).copy(), im.getexif()[0x0112]
            turned = lambda path, k=turn: np.ascontiguousarray(np.rot90(real(path), k))   # what a decoder that applies irot returns
            with mock.patch.object(osmedia, "image", turned), mock.patch.object(osmedia, "turns_photos", lambda: True):
                with Image.open(p) as im:
                    got = np.asarray(im)
                    self.assertEqual(im.getexif()[0x0112], orient)
            self.assertEqual(got.shape, want.shape, turn)
            self.assertTrue(np.array_equal(got, want), turn)

    def test_decoder_on_windows_that_does_not_turn_is_told_by_the_size(self):
        import osmedia
        from unittest import mock
        b = QUAD.read_bytes(); i = b.index(b"irot") + 4
        for turn in (1, 3):                                          # quarter turns of a picture that is not square
            p = self.put("n.heic", b[:i] + bytes([turn]) + b[i + 1:])
            with Image.open(p) as im:
                want = np.asarray(im).copy()
            with mock.patch.object(osmedia, "turns_photos", lambda: True):
                with Image.open(p) as im:
                    self.assertTrue(np.array_equal(np.asarray(im), want), turn)

    def test_turned_picture_with_or_without_the_crop(self):
        import osmedia
        from unittest import mock
        real = osmedia.image(str(QUAD))
        box = (10, 20, 690, 480)
        for turn in (0, 1, 2, 3):
            for cropped in (False, True):                           # the decoder turned it, and did or did not cut it to the clean aperture
                with open(QUAD, "rb") as f:
                    ph = heic._Photo(f)
                ph.box, ph.turns, ph.icc, ph.nclx = box, [(b"irot", turn)], None, None
                stored = real[20:480, 10:690] if cropped else real
                with mock.patch.object(osmedia, "image", lambda path, a=np.ascontiguousarray(np.rot90(stored, turn)): a), \
                        mock.patch.object(osmedia, "turns_photos", lambda: True):
                    got = ph.decode("x")
                with mock.patch.object(osmedia, "image", lambda path: real), mock.patch.object(osmedia, "turns_photos", lambda: False):
                    ph.turns = []
                    want = ph.decode("x")
                self.assertTrue(np.array_equal(got, want), (turn, cropped))

    def test_wrong_size_from_the_decoder_says_so(self):
        import osmedia
        from unittest import mock
        with mock.patch.object(osmedia, "image", lambda path: np.zeros((10, 20, 3), np.uint8)):
            with Image.open(QUAD) as im:
                with self.assertRaises(heic.HeicError) as e:
                    im.load()
        self.assertIn("20×10", str(e.exception))

    def test_primary_item_decides(self):
        with open(QUAD, "rb") as f:
            h = heic.Heif(f)
        thumb = next(s for t, s, to in h.refs if t == b"thmb")
        b = QUAD.read_bytes(); i = b.index(b"pitm") + 8
        p = self.put("t.heic", b[:i] + thumb.to_bytes(2, "big") + b[i + 2:])
        with Image.open(p) as im:
            self.assertLess(max(im.size), 700)
            try:
                im.load()
                self.assertLess(max(im.size), 700)
            except heic.HeicError:                                  # the system decoder may not follow the changed item
                pass

    def test_p3_jpg_matches_heic(self):
        with open(QUAD, "rb") as f:
            icc = heic._Photo(f).icc
        im = Image.new("RGB", (64, 64), (179, 77, 77))              # the red quadrant's own P3 value
        im.save(self.d / "p3.jpg", icc_profile=icc, quality=95)
        media.prep_photo(self.d / "p3.jpg", self.d / "o.jpg", 0)
        with Image.open(self.d / "o.jpg") as im:
            self.assertLess(np.abs(np.asarray(im)[32, 32].astype(int) - SRGB[0]).max(), 6)

    def test_same_spot(self):
        self.assertTrue(media.same_spot([(37.5, 127.0, 50.0)] * 5))
        self.assertTrue(media.same_spot([(37.5, 127.0, 50.0), (37.50003, 127.0, 52.0), (37.5, 127.00003, 50.0)]))
        self.assertFalse(media.same_spot([(37.5, 127.0, 50.0), (37.5001, 127.0, 50.0), (37.5, 127.0, 50.0)]))
        self.assertFalse(media.same_spot([(37.5, 127.0, 0.0), (37.5, 127.0, 10.0), (37.5, 127.0, 20.0)]))   # straight up a wall

    def test_scan_counts_and_reasons(self):
        self.put("a.HEIC"); self.put("b.heif"); self.put("named.jpg")
        b = QUAD.read_bytes()
        self.put("text.heic", b"not a photo")
        self.put("cut.heic", b[:len(b) // 3])
        self.put("c.heic"); media.prep_photo(QUAD, self.d / "c.JPG", 0)
        self.put("av.heic", b.replace(b"hvc1", b"xyz1"))
        s = media.scan(self.d)
        self.assertEqual(sorted(p.name for p in s["photos"]), ["a.HEIC", "b.heif", "c.JPG", "named.jpg"])
        text = " | ".join(s["skipped"])
        for n in ("text.heic (", "cut.heic (", "av.heic (", "xyz1", "1"):
            self.assertIn(n, text)

    def test_damaged_picture_data_is_one_photo_only(self):
        b = QUAD.read_bytes(); i = b.index(b"mdat") + 4
        with open(QUAD, "rb") as f:
            o = heic._Photo(f)
            at = o.h.loc[o.tiles[0]][1][0][0]
        self.assertGreater(at, i)
        p = self.put("x.heic", b[:at] + b"\xff" * (len(b) - at))
        with self.assertRaises(media.PhotoError):
            media.prep_photo(p, self.d / "o.jpg", 0)


if __name__ == "__main__":
    unittest.main()
