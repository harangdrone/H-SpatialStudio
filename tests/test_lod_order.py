"""Leaf order of the LOD (tiles · model.rad) maps back to model.ply, and segments follow it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recon"))
import hd_lod  # noqa: E402


def splats(n, rng):
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return dict(pos=rng.uniform(-50, 50, (n, 3)), rot=q, lsc=rng.uniform(-4, -1, (n, 3)), opa=rng.uniform(.1, 1, n),
                dc=rng.normal(size=(n, 3)), sh=[rng.normal(size=(n, 3, 3)).astype(np.float32)])


class LodOrder(unittest.TestCase):
    def test_leaves_point_back(self):
        rng = np.random.default_rng(1)
        full = splats(5000, rng)
        keep = rng.uniform(size=5000) > .2                       # like load_splats dropping some
        S = {k: full[k][keep] for k in hd_lod.KEYS} | {"sh": [full["sh"][0][keep]], "src": np.nonzero(keep)[0]}
        lod = hd_lod.build_lod(S, leaf_max=600)
        L0 = lod["levels"][0]
        self.assertGreater(lod["depth"], 1)
        self.assertEqual(len(L0["src"]), keep.sum())
        self.assertEqual(sorted(L0["src"].tolist()), np.nonzero(keep)[0].tolist())
        np.testing.assert_array_equal(L0["pos"], full["pos"][L0["src"]])
        np.testing.assert_array_equal(L0["dc"], full["dc"][L0["src"]])
        self.assertNotIn("src", lod["levels"][1])

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            seg = rng.integers(0, 7, 5000).astype(np.uint8); conf = rng.integers(0, 256, 5000).astype(np.uint8)
            seg.tofile(d / "segments.bin"); conf.tofile(d / "segments_conf.bin")
            (d / "segments.json").write_text(json.dumps(dict(format="harangdrone.segments/1", count=5000,
                                                              data="segments.bin", confidence="segments_conf.bin")))
            hd_lod.save_lod_order(d, lod)
            meta = json.loads((d / "segments.json").read_text())
            self.assertEqual(meta["lod"], dict(data="segments_lod.bin", confidence="segments_lod_conf.bin",
                                               count=int(keep.sum()), order="leaves"))
            np.testing.assert_array_equal(np.fromfile(d / "segments_lod.bin", np.uint8), seg[L0["src"]])
            np.testing.assert_array_equal(np.fromfile(d / "segments_lod_conf.bin", np.uint8), conf[L0["src"]])
            # model.ply changed (count differs) → lod is dropped, not left stale
            (d / "segments.json").write_text(json.dumps(dict(meta, count=4999)))
            self.assertFalse(hd_lod.segments_to_lod(d))
            self.assertNotIn("lod", json.loads((d / "segments.json").read_text()))
            self.assertFalse((d / "segments_lod.bin").exists())


class TileClasses(unittest.TestCase):
    def test_upper_levels(self):
        rng = np.random.default_rng(2)
        full = splats(3000, rng)
        S = {k: full[k] for k in hd_lod.KEYS} | {"sh": full["sh"], "src": np.arange(3000)}
        lod = hd_lod.build_lod(S, leaf_max=400)
        D = lod["depth"]
        content = []
        def walk(k, j, path):
            lo, hi = lod["tiles"][k][j]; content.append((f"t{path}.glb", k, lo, hi))
            if k:
                for i in range(2):
                    if 2 * j + i < len(lod["tiles"][k - 1]):
                        walk(k - 1, 2 * j + i, path + str(i))
        walk(D, 0, "")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tiles").mkdir()
            seg = rng.integers(0, 7, 3000).astype(np.uint8); conf = rng.integers(1, 256, 3000).astype(np.uint8)
            seg.tofile(d / "segments.bin"); conf.tofile(d / "segments_conf.bin")
            (d / "segments.json").write_text(json.dumps(dict(count=3000, data="segments.bin", confidence="segments_conf.bin")))
            hd_lod.save_lod_order(d, lod, content)
            meta = json.loads((d / "segments.json").read_text())
            t = meta["tiles"]
            self.assertEqual(t["order"], "tile-content")
            self.assertEqual(t["count"], sum(len(lod["levels"][k]["pos"]) for k in range(D + 1)))
            self.assertEqual(sum(n for _, _, n in t["index"]), t["count"])
            ts = np.fromfile(d / "segments_tiles.bin", np.uint8)
            byname = {u: (s0, n) for u, s0, n in t["index"]}
            src0 = lod["levels"][0]["src"]
            for name, k, lo, hi in content:                      # leaves = segments_lod values
                if k == 0:
                    s0, n = byname[name]
                    np.testing.assert_array_equal(ts[s0:s0 + n], seg[src0[lo:hi]])
            # one upper node: weighted vote of its two children
            name, k, lo, hi = next(c for c in content if c[1] == 1)
            s0, _ = byname[name]
            L1, L0 = lod["levels"][1], lod["levels"][0]
            i = 0
            c = int(L1["child"][lo + i]); kids = [c, c + 1][:int(L1["nchild"][lo + i])]
            w = {}
            for q in kids:
                cl = int(seg[src0[q]])
                if cl:
                    w[cl] = w.get(cl, 0) + float(np.clip(L0["opa"][q], 1e-6, .9999) * hd_lod._area(L0["lsc"][q:q + 1])[0]) * conf[src0[q]] / 255
            self.assertEqual(int(ts[s0 + i]), max(w, key=w.get) if w else 0)
            # tiles/ carries its own copy: same fields, model.ply-order paths point one folder up
            tm = json.loads((d / "tiles" / "segments.json").read_text())
            self.assertEqual(tm["tiles"], meta["tiles"])
            self.assertEqual(tm["lod"], meta["lod"])
            self.assertEqual((tm["data"], tm["confidence"]), ("../segments.bin", "../segments_conf.bin"))
            for f in hd_lod.TILES_SEG:
                self.assertEqual((d / "tiles" / f).read_bytes(), (d / f).read_bytes())
            # export without tiles (RAD only) drops the field
            hd_lod.save_lod_order(d, lod, None)
            self.assertNotIn("tiles", json.loads((d / "segments.json").read_text()))
            self.assertFalse((d / "segments_tiles.bin").exists())
            self.assertFalse((d / "tiles" / "segments_tiles.bin").exists())
            self.assertNotIn("tiles", json.loads((d / "tiles" / "segments.json").read_text()))
            # classification gone → no copy left in tiles/
            (d / "segments.json").write_text(json.dumps(dict(count=1, data="segments.bin")))
            hd_lod.segments_to_lod(d)
            self.assertFalse((d / "tiles" / "segments.json").exists())
            self.assertFalse((d / "tiles" / "segments_lod.bin").exists())

    def test_segments_folder(self):
        """New layout: classification files live in segments/; tiles/ copy points at ../segments/ and ../model.ply."""
        rng = np.random.default_rng(3)
        full = splats(2000, rng)
        S = {k: full[k] for k in hd_lod.KEYS} | {"sh": full["sh"], "src": np.arange(2000)}
        lod = hd_lod.build_lod(S, leaf_max=400)
        content = [(f"t{j}.glb", 0, lo, hi) for j, (lo, hi) in enumerate(lod["tiles"][0])]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tiles").mkdir(); sd = d / "segments"; sd.mkdir()
            seg = rng.integers(0, 7, 2000).astype(np.uint8)
            seg.tofile(sd / "segments.bin")
            (sd / "segments.json").write_text(json.dumps(dict(count=2000, source="../model.ply", data="segments.bin")))
            hd_lod.save_lod_order(d, lod, content)
            self.assertEqual(hd_lod.seg_meta_path(d), sd / "segments.json")
            meta = json.loads((sd / "segments.json").read_text())
            self.assertEqual(meta["lod"]["data"], "segments_lod.bin")
            self.assertTrue((sd / "segments_lod.bin").is_file() and (sd / "segments_tiles.bin").is_file())
            self.assertFalse(any(d.glob("segments*.bin")) or (d / "segments.json").exists())
            tm = json.loads((d / "tiles" / "segments.json").read_text())
            self.assertEqual((tm["source"], tm["data"]), ("../model.ply", "../segments/segments.bin"))
            self.assertEqual((d / "tiles" / "segments_lod.bin").read_bytes(), (sd / "segments_lod.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
