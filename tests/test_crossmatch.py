import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import crossmatch  # noqa: E402


def make_db(path, names, pairs):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
    con.execute("CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
    con.executemany("INSERT OR IGNORE INTO images VALUES (?, ?)", [(i + 1, n) for i, n in enumerate(names)])
    ids = {n: i + 1 for i, n in enumerate(names)}
    for (x, y), r in pairs.items():
        a, b = sorted((ids[x], ids[y]))
        con.execute("INSERT OR REPLACE INTO two_view_geometries VALUES (?, ?)", (a * crossmatch.MAX_ID + b, r))
    con.commit()
    con.close()


class CrossMatch(unittest.TestCase):
    def setUp(self):
        self.pano = [f"pano/v{v}/p_{t:04d}.jpg" for t in range(40) for v in range(3)]
        self.drone = [f"video0/d_{t:04d}.jpg" for t in range(60)]
        self.sources = {"360.mp4": self.pano, "drone.mp4": self.drone}

    def test_moments_group_views_of_one_moment(self):
        g = crossmatch.moments(self.sources)
        self.assertEqual([(n, len(m)) for n, m in g], [("360.mp4", 40), ("drone.mp4", 60)])
        self.assertEqual(g[0][1][5], [f"pano/v{v}/p_0005.jpg" for v in range(3)])

    def test_spread(self):
        self.assertEqual(crossmatch.spread(5, 16), [0, 1, 2, 3, 4])
        s = crossmatch.spread(100, 16)
        self.assertEqual((s[0], s[-1], len(s)), (0, 99, 16))

    def test_names_with_spaces_are_left_out_of_the_pair_list(self):
        g = [("a", [["photo/IMG 1.jpg"], ["photo/IMG_2.jpg"]]), ("b", [["video0/x_1.jpg"]])]
        self.assertEqual(crossmatch.image_pairs(g, [(0, 0, 1, 0), (0, 1, 1, 0)]), [("photo/IMG_2.jpg", "video0/x_1.jpg")])

    def test_one_input_is_left_alone(self):
        self.assertIsNone(crossmatch.link("x.db", {"a": ["a/1.jpg"]}, ".", lambda f: None))

    def run_link(self, truth):
        """truth(pano 순간, drone 순간) → 대응점 수. match 는 목록에 든 쌍만 DB 에 적음."""
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "t.db"
            make_db(db, self.pano + self.drone, {})
            asked = []

            def match(f):
                rows = {}
                for line in Path(f).read_text().split("\n"):
                    if line:
                        x, y = line.split(" ")
                        asked.append((x, y))
                        if "/v1/" in x:
                            rows[(x, y)] = truth(int(x[-8:-4]), int(y[-8:-4]))
                make_db(db, self.pano + self.drone, rows)
            return crossmatch.link(db, self.sources, d, match), asked

    def test_widens_around_a_hit(self):
        # 360 의 20~26 과 드론의 30~36 이 같은 곳(대각선으로) — 처음 격자는 그중 일부만 밟음
        res, asked = self.run_link(lambda p, q: 80 if 20 <= p <= 26 and abs((p - 20) - (q - 30)) <= 1 else 0)
        n, na, nb = res["links"][("360.mp4", "drone.mp4")]
        self.assertGreaterEqual(na, 7)
        self.assertLess(res["pairs"], 40 * 3 * 60 // 2)          # 모든 쌍의 절반보다 적게
        self.assertEqual(len(asked), len(set(asked)))            # 같은 쌍을 두 번 맞추지 않음

    def test_a_stray_pair_does_not_join_two_inputs(self):
        # 360 의 5 와 드론의 40 만 우연히 맞음(다른 곳) → 그 짝을 지워 둘이 붙지 않게
        res, _ = self.run_link(lambda p, q: 40 if (p, q) == (5, 40) or (p, q) == (0, 0) else 0)
        self.assertEqual(res["links"][("360.mp4", "drone.mp4")], (0, 0, 0))
        self.assertEqual(list(res["cut"]), [("360.mp4", "drone.mp4")])
        self.assertLess(res["cut"][("360.mp4", "drone.mp4")], crossmatch.MIN_LINK)

    def test_nothing_in_common(self):
        res, asked = self.run_link(lambda p, q: 3)
        self.assertEqual(res["links"][("360.mp4", "drone.mp4")], (0, 0, 0))
        P = crossmatch.picks
        cells = {(i, j) for k in (16, 32) for i in P(40, k) for j in P(60, k)} | {(i, j) for i in crossmatch.ends(40) for j in crossmatch.ends(60)}   # 끝끼리 → 고르게 → 더 촘촘히, 그리고 끝
        self.assertEqual(res["pairs"], len(cells) * 3)




class JoinCheckUnit(unittest.TestCase):
    def test_views_of_one_moment_are_one_unit(self):
        import joincheck
        self.assertEqual(joincheck.unit("pano/v3/a_000100.jpg"), joincheck.unit("pano/v7/a_000100.jpg"))
        self.assertEqual(joincheck.unit("fish/f0/l0/v2/a_1.jpg"), joincheck.unit("fish/f0/l1/v5/a_1.jpg"))
        self.assertNotEqual(joincheck.unit("pano/v3/a_000100.jpg"), joincheck.unit("pano/v3/a_000200.jpg"))
        self.assertEqual(joincheck.unit("photo/DJI_0001.jpg"), "photo/DJI_0001.jpg")


if __name__ == "__main__":
    unittest.main()
