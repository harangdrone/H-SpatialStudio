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


if __name__ == "__main__":
    unittest.main()
