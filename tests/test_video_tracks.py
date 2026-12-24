"""Pairing of the video tracks of a file with what the system decoder reports."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import media  # noqa: E402
import osmedia  # noqa: E402


def in_file(*ids, dur=20.0):
    return [dict(index=i, id=n, rot=0, duration=dur, fps=30.0, src=None, key=None, codec="?", w=0, h=0) for i, n in enumerate(ids)], True


def preview(ids_and_need, index=7):
    """adds the small preview picture that the camera files carry: a third video track that needs no system decoder"""
    out, need = ids_and_need
    return out + [dict(index=index, id=0, rot=0, duration=20.0, fps=30.0, src="av", key=index, codec="mjpeg", w=688, h=344)], need


def from_system(*tracks, codec="hvc1"):
    return [dict(id=n, codec=codec, width=w, height=h, duration=20.0, start=0, fps=30.0, rotation=rot, decodable=True) for n, w, h, rot in tracks]


class VideoTracks(unittest.TestCase):
    def setUp(self):
        old = media._av_video_streams, osmedia.probe
        self.addCleanup(lambda: (setattr(media, "_av_video_streams", old[0]), setattr(osmedia, "probe", old[1])))

    def given(self, file_ids, system, with_preview=False):
        media._av_video_streams = lambda path: preview(in_file(*file_ids)) if with_preview else in_file(*file_ids)
        if isinstance(system, Exception):
            def fail(path):
                raise system
            osmedia.probe = fail
        else:
            osmedia.probe = lambda path: system

    def test_stitched_360_with_sound_where_the_system_numbers_differ(self):
        self.given([1], from_system((2, 7680, 3840, 0)))
        why = []
        v = media.video_info(Path("merge.mp4"), gps=False, why=why)
        self.assertEqual(why, [])
        self.assertEqual((v["w"], v["h"], v["vsrc"], v["vkey"], v["pano"]), (7680, 3840, "os", 0, True))

    def test_two_lens_file_keeps_the_order_of_the_lenses(self):
        # file tracks 1, 2 · the system calls them 2, 3: by number the first is lost and the second meets the other lens
        self.given([1, 2], from_system((2, 3840, 3840, 0), (3, 3840, 3840, 180)))
        ts = media.video_tracks(Path("a.osv"))
        self.assertEqual([(t["src"], t["key"], t["rot"]) for t in ts], [("os", 0, 0), ("os", 1, 180)])
        why = []
        v = media.raw360_info(Path("a.osv"), gps=False, why=why)
        self.assertEqual(why, [])
        self.assertEqual((v["layout"], v["side"], v["streams"]), ("dual", 3840, [0, 1]))

    def test_two_lens_file_with_a_preview_picture(self):
        # the real camera files: two lens tracks and a small picture; the system lists two tracks, or three with the picture
        lenses = from_system((2, 3840, 3840, 0), (3, 3840, 3840, 180))
        for system in (lenses, lenses + from_system((4, 688, 344, 0), codec="jpeg"), from_system((1, 688, 344, 0), codec="jpeg") + lenses):
            self.given([1, 2], system, with_preview=True)
            ts = media.video_tracks(Path("a.osv"))
            first = system.index(lenses[0])
            self.assertEqual([(t["src"], t["key"], t["rot"]) for t in ts], [("os", first, 0), ("os", first + 1, 180), ("av", 7, 0)])
            v = media.raw360_info(Path("a.osv"), gps=False)
            self.assertEqual((v["layout"], v["side"], v["streams"]), ("dual", 3840, [first, first + 1]))

    def test_files_without_sound(self):
        for size in ((3840, 2160), (5376, 3024)):
            self.given([1], from_system((1,) + size + (0,)))
            v = media.video_info(Path("drone.mp4"), gps=False)
            self.assertEqual((v["w"], v["h"], v["vsrc"], v["vkey"]), size + ("os", 0))

    def test_same_numbers_give_the_same_result_as_before(self):
        self.given([1, 2], from_system((1, 3840, 3840, 0), (2, 3840, 3840, 0)))
        self.assertEqual([t["key"] for t in media.video_tracks(Path("a.osv"))], [0, 1])

    def test_different_track_counts_fall_back_to_numbers(self):
        self.given([1, 2], from_system((2, 3840, 2160, 0)))
        ts = media.video_tracks(Path("x.mp4"))
        self.assertEqual([(t["src"], t["key"]) for t in ts], [(None, None), ("os", 0)])
        self.assertEqual(ts[0]["note"], "video tracks: file 1,2 · system 2:hvc1")

    def test_the_reason_of_a_failed_probe_is_kept(self):
        self.given([1], osmedia.OSMediaError("cannot open the file (0xC00D36C4)"))
        why = []
        self.assertIsNone(media.video_info(Path("x.mp4"), gps=False, why=why))
        self.assertIn("0xC00D36C4", why[0])
        why = []
        self.assertIsNone(media.raw360_info(Path("x.osv"), gps=False, why=why))
        self.assertIn("0xC00D36C4", why[0])


if __name__ == "__main__":
    unittest.main()
